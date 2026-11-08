def signal_time_for_clock(clock_t: dt_time) -> dt_time:
    base = pd.Timestamp.combine(pd.Timestamp("1990-01-01").date(), clock_t)
    return (base - pd.Timedelta(minutes=1)).time()


def floor_5m(t: dt_time) -> dt_time:
    total = int(t.hour) * 60 + int(t.minute)
    floored = (total // 5) * 5
    return dt_time(floored // 60, floored % 60)


_entry_start = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_START}")
_entry_end = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_END}")
if _entry_end < _entry_start:
    raise ValueError(f"ENTRY_CLOCK_END {ENTRY_CLOCK_END} is before ENTRY_CLOCK_START {ENTRY_CLOCK_START}")
CLOCK_TIMES = [t.time() for t in pd.date_range(_entry_start, _entry_end, freq="1min")]
print(f"Entry clocks: {CLOCK_TIMES[0].strftime('%H:%M')} -> {CLOCK_TIMES[-1].strftime('%H:%M')} ({len(CLOCK_TIMES)} minutes)")


def mtm_return_pct(row: pd.Series) -> float:
    pct = float(row["pair_credit_pct_spot"])
    d_entry = float(row["d_pair_credit_pct_entry"])
    entry_spot = float(row["entry_spot"])
    cur_credit = float(row["pair_credit"])
    if not np.isfinite(pct) or not np.isfinite(d_entry) or not np.isfinite(entry_spot) or entry_spot == 0:
        return float("nan")
    if not np.isfinite(cur_credit):
        return float("nan")
    entry_credit = (pct - d_entry) * entry_spot
    points = entry_credit * (1.0 - SLIP_ENTRY) - cur_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def first_entry(day_rows: pd.DataFrame) -> dict | None:
    day_rows = day_rows.copy()
    day_rows["bar_time"] = day_rows["Datetime"].dt.time
    by_time = {t: sub for t, sub in day_rows.groupby("bar_time", sort=True)}
    for clock_t in CLOCK_TIMES:
        sig_t = signal_time_for_clock(clock_t)
        cand = by_time.get(sig_t)
        if cand is None or cand.empty:
            continue
        qual = cand.loc[cand[PRED_COL] >= float(ENTRY_PROB_THR)]
        if qual.empty:
            continue
        best = qual.loc[qual[PRED_COL].idxmax()]
        return {
            "entry_clock": clock_t.strftime("%H:%M"),
            "signal_bar": sig_t.strftime("%H:%M"),
            "signal_time": sig_t,
            "wing_k": int(best["wing_k"]),
            "entry_prob": float(best[PRED_COL]),
            "pe_strike": float(best["pe_strike"]),
            "ce_strike": float(best["ce_strike"]),
            "ExpiryDate": pd.Timestamp(best["ExpiryDate"]).normalize(),
            "eod_return_pct": float(best["eod_return_pct"]),
        }
    return None


def _bar_return(day, entry_fill_dt, price_dt, expiry, pe_strike, ce_strike, feat_fallback: float) -> dict:
    """Capital return from option prices at price_dt versus the entry fill. Falls back to the feature MTM."""
    quote = fill_quote(day, price_dt, expiry, pe_strike, ce_strike) if LOOKUP_LEG_PRICES else None
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike) if LOOKUP_LEG_PRICES else None
    ret = float("nan")
    if quote and entry_q and np.isfinite(quote["credit"]) and np.isfinite(entry_q["credit"]):
        ret = capital_return(entry_q["credit"], quote["credit"])
    if not np.isfinite(ret):
        ret = feat_fallback
    out = {
        "return_pct": ret,
        "exit_pe": quote["pe"] if quote else np.nan,
        "exit_ce": quote["ce"] if quote else np.nan,
        "exit_spot": quote["spot"] if quote else np.nan,
        "exit_pair_credit": quote["credit"] if quote else np.nan,
        "entry_pe": entry_q["pe"] if entry_q else np.nan,
        "entry_ce": entry_q["ce"] if entry_q else np.nan,
        "entry_spot": entry_q["spot"] if entry_q else np.nan,
        "entry_pair_credit": entry_q["credit"] if entry_q else np.nan,
    }
    return out


def _pred_below_for_bars(times, preds, end_i, thr, n_bars, step_min) -> bool:
    """Last n_bars predictions are all below thr and about step_min minutes apart."""
    n = int(n_bars)
    if n < 1 or end_i < 0 or int(end_i) + 1 < n:
        return False
    start_i = int(end_i) - n + 1
    max_gap = float(step_min) + 0.5
    for j in range(start_i, int(end_i) + 1):
        if not np.isfinite(preds[j]) or float(preds[j]) >= float(thr):
            return False
        if j > start_i:
            gap = (pd.Timestamp(times[j]) - pd.Timestamp(times[j - 1])).total_seconds() / 60.0
            if gap <= 0 or gap > max_gap:
                return False
    return True


def _pred_exit(path: pd.DataFrame, exit_thr: float, entry_fill_dt, pe_strike, ce_strike, expiry, eod_ret: float) -> dict:
    """Model exit on the 10:00-14:00 path. Does not apply the hard stop."""
    day = pd.Timestamp(entry_fill_dt).normalize()
    eod_dt = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    if path is None or len(path) == 0:
        booked = _bar_return(day, entry_fill_dt, eod_dt, expiry, pe_strike, ce_strike, eod_ret)
        return {
            "exit_clock": "EOD",
            "exit_price_time": eod_dt.strftime("%H:%M"),
            "exit_datetime": eod_dt,
            "exit_reason": "hold_to_eod",
            "exit_pred": np.nan,
            "held_to_eod": True,
            "n_monitor_bars": 0,
            "eod_return_pct": eod_ret,
            **booked,
        }
    path = path.sort_values("Datetime")
    preds = path[PRED_COL].to_numpy(dtype=float)
    times = list(path["Datetime"])
    mtms = [mtm_return_pct(path.iloc[i]) for i in range(len(path))]
    for i in range(len(path)):
        if EXIT_USE_LAG1:
            if i == 0:
                continue
            signal_p = preds[i - 1]
            fill_i = i
            signal_i = i - 1
        else:
            signal_p = preds[i]
            fill_i = i
            signal_i = i
        if not np.isfinite(signal_p):
            continue
        if times[fill_i].time() >= MONITOR_END_T:
            continue
        if not _pred_below_for_bars(
            times, preds, signal_i, exit_thr, EXIT_CONFIRM_BARS, RECOVERY_INTERVAL_MIN
        ):
            continue
        price_dt = pd.Timestamp(times[fill_i]) + pd.Timedelta(minutes=int(PRICE_LAG_MIN))
        booked = _bar_return(day, entry_fill_dt, price_dt, expiry, pe_strike, ce_strike, mtms[fill_i])
        return {
            "exit_clock": times[fill_i].strftime("%H:%M"),
            "exit_price_time": price_dt.strftime("%H:%M"),
            "exit_datetime": price_dt,
            "exit_reason": "stop_pred",
            "exit_pred": float(signal_p),
            "held_to_eod": False,
            "n_monitor_bars": int(len(path)),
            "eod_return_pct": eod_ret,
            **booked,
        }
    booked = _bar_return(day, entry_fill_dt, eod_dt, expiry, pe_strike, ce_strike, eod_ret)
    return {
        "exit_clock": "EOD",
        "exit_price_time": eod_dt.strftime("%H:%M"),
        "exit_datetime": eod_dt,
        "exit_reason": "hold_to_eod",
        "exit_pred": float(preds[-1]) if len(preds) else np.nan,
        "held_to_eod": True,
        "n_monitor_bars": int(len(path)),
        "eod_return_pct": eod_ret,
        **booked,
    }


def recovery_exit(path: pd.DataFrame, exit_thr: float, entry_fill_dt, pe_strike, ce_strike, expiry, eod_ret: float) -> dict:
    """Earlier of the recovery exit, the afternoon trend exit, and the hard stop."""
    model_exit = _pred_exit(path, exit_thr, entry_fill_dt, pe_strike, ce_strike, expiry, eod_ret)
    hard = hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike)
    trend = trend_exit_scan(entry_fill_dt, expiry, pe_strike, ce_strike)
    if hard is not None:
        hard["n_monitor_bars"] = model_exit["n_monitor_bars"]
        hard["eod_return_pct"] = eod_ret
    if trend is not None:
        trend["n_monitor_bars"] = model_exit["n_monitor_bars"]
        trend["eod_return_pct"] = eod_ret
    chosen = _earlier_exit(model_exit, hard)
    chosen = _earlier_exit(chosen, trend)
    return chosen


def run_week(monday: pd.Timestamp, friday: pd.Timestamp, oot_monday: str) -> list[dict]:
    entry_bundle = load_bundle(ENTRY_MODEL_DIR / oot_monday)
    recovery_bundle = load_bundle(RECOVERY_MODEL_DIR / oot_monday)
    entry_cache.features = list(entry_bundle["features"])
    recovery_cache.features = list(recovery_bundle["features"])
    exit_info = pick_exit_threshold(oot_monday)
    entry_rows = entry_cache.rows_between(monday, friday)
    if entry_rows.empty:
        print(f"  {oot_monday}: no entry rows")
        return []
    entry_rows = entry_rows.copy()
    entry_rows[PRED_COL] = predict_proba(entry_bundle, entry_rows)
    recovery_rows = recovery_cache.rows_between(monday, friday)
    trades = []
    for day, gday in entry_rows.groupby("TradeDate", sort=True):
        chosen = first_entry(gday)
        base = {
            "oot_monday": oot_monday,
            "TradeDate": pd.Timestamp(day).date(),
            "weekday": pd.Timestamp(day).day_name(),
            "entry_thr": float(ENTRY_PROB_THR),
            "exit_confirm_bars": int(EXIT_CONFIRM_BARS),
            **exit_info,
        }
        if chosen is None:
            trades.append({**base, "exit_reason": "no_entry", "return_pct": np.nan})
            continue
        er_val, m_val = trend_at(pd.Timestamp(day), chosen["signal_time"])
        skip_reason = None
        if TREND_M_SKIP is not None and np.isfinite(m_val) and m_val >= float(TREND_M_SKIP):
            skip_reason = "trend_m_skip"
        elif (
            np.isfinite(er_val)
            and np.isfinite(m_val)
            and er_val >= float(TREND_ER_MIN)
            and m_val >= float(TREND_M_MIN)
        ):
            skip_reason = "trend_skip"
        if skip_reason is not None:
            trades.append({
                **base,
                "wing_k": chosen["wing_k"],
                "pe_strike": chosen["pe_strike"],
                "ce_strike": chosen["ce_strike"],
                "ExpiryDate": str(chosen["ExpiryDate"].date()),
                "entry_clock": chosen["entry_clock"],
                "signal_bar": chosen["signal_bar"],
                "entry_prob": chosen["entry_prob"],
                "path_eff": er_val,
                "move_vs_r5": m_val,
                "exit_reason": skip_reason,
                "return_pct": np.nan,
            })
            continue
        entry_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), floor_5m(chosen["signal_time"]))
        hh, mm = chosen["entry_clock"].split(":")
        entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), dt_time(int(hh), int(mm)))
        path = recovery_rows
        if path.empty:
            path = pd.DataFrame()
        else:
            path = path.loc[
                (path["TradeDate"] == pd.Timestamp(day).normalize())
                & (path["entry_datetime"] == entry_dt)
                & (np.isclose(path["pe_strike"], chosen["pe_strike"]))
                & (np.isclose(path["ce_strike"], chosen["ce_strike"]))
                & (path["ExpiryDate"] == chosen["ExpiryDate"])
            ]
            if path.empty:
                path = recovery_rows.loc[
                    (recovery_rows["TradeDate"] == pd.Timestamp(day).normalize())
                    & (recovery_rows["entry_datetime"] == entry_dt)
                    & (recovery_rows["wing_k"] == chosen["wing_k"])
                ]
                if not path.empty:
                    path = path.loc[path["ExpiryDate"] == path["ExpiryDate"].min()]
        path = path.loc[
            (path["Datetime"].dt.time >= MONITOR_START_T) & (path["Datetime"].dt.time <= MONITOR_END_T)
        ] if len(path) else path
        trade = {
            **base,
            "wing_k": chosen["wing_k"],
            "pe_strike": chosen["pe_strike"],
            "ce_strike": chosen["ce_strike"],
            "ExpiryDate": str(chosen["ExpiryDate"].date()),
            "entry_clock": chosen["entry_clock"],
            "signal_bar": chosen["signal_bar"],
            "entry_datetime": entry_dt,
            "entry_price_time": entry_fill_dt.strftime("%H:%M"),
            "entry_prob": chosen["entry_prob"],
            "signal_eod_return_pct": chosen["eod_return_pct"],
            "path_eff": er_val,
            "move_vs_r5": m_val,
        }
        if len(path):
            path = path.copy()
            path[PRED_COL] = predict_proba(recovery_bundle, path)
        trade.update(recovery_exit(
            path, exit_info["exit_thr"], entry_fill_dt,
            chosen["pe_strike"], chosen["ce_strike"], chosen["ExpiryDate"],
            float(chosen["eod_return_pct"]),
        ))
        trades.append(trade)
    del entry_bundle, recovery_bundle, entry_rows, recovery_rows
    gc.collect()
    return trades
