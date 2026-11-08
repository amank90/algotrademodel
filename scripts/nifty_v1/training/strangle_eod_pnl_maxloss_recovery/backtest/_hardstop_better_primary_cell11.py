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
    excluded = {int(w) for w in EXCLUDE_WINGS}
    if excluded and "wing_k" in day_rows.columns:
        wing = pd.to_numeric(day_rows["wing_k"], errors="coerce")
        day_rows = day_rows.loc[~wing.isin(excluded)]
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



def first_entry_both(day_rows: pd.DataFrame) -> dict | None:
    """First 09:46-10:16 minute where the combine rule has a wing."""
    day_rows = day_rows.copy()
    day_rows["bar_time"] = day_rows["Datetime"].dt.time
    excluded = {int(w) for w in EXCLUDE_WINGS}
    if excluded and "wing_k" in day_rows.columns:
        wing = pd.to_numeric(day_rows["wing_k"], errors="coerce")
        day_rows = day_rows.loc[~wing.isin(excluded)]
    by_time = {t: sub for t, sub in day_rows.groupby("bar_time", sort=True)}
    for clock_t in CLOCK_TIMES:
        sig_t = signal_time_for_clock(clock_t)
        cand = by_time.get(sig_t)
        if cand is None or cand.empty:
            continue
        p_w = cand["pred_weekly"].to_numpy(dtype=float)
        p_d = cand["pred_daily"].to_numpy(dtype=float)
        finite_w = p_w[np.isfinite(p_w)]
        finite_d = p_d[np.isfinite(p_d)]
        if finite_w.size == 0 or finite_d.size == 0:
            continue
        if COMBINE_MODE == "gate_weekly":
            if float(finite_w.max()) < float(WEEKLY_PROB_THR) or float(finite_d.max()) < float(DAILY_PROB_THR):
                continue
            ok = np.isfinite(p_w) & (p_w >= float(WEEKLY_PROB_THR))
            if not ok.any():
                continue
            score = np.where(ok, p_w, -np.inf)
        else:
            ok = (
                np.isfinite(p_w)
                & np.isfinite(p_d)
                & (p_w >= float(WEEKLY_PROB_THR))
                & (p_d >= float(DAILY_PROB_THR))
            )
            if not ok.any():
                continue
            if COMBINE_MODE == "sum":
                score = np.where(ok, p_w + p_d, -np.inf)
            elif COMBINE_MODE == "max":
                score = np.where(ok, np.maximum(p_w, p_d), -np.inf)
            else:
                raise ValueError(f"unknown COMBINE_MODE {COMBINE_MODE}")
        best_i = int(np.argmax(score))
        best = cand.iloc[best_i]
        return {
            "entry_clock": clock_t.strftime("%H:%M"),
            "signal_bar": sig_t.strftime("%H:%M"),
            "signal_time": sig_t,
            "wing_k": int(best["wing_k"]),
            "entry_prob": float(best["pred_weekly"]),
            "daily_prob": float(best["pred_daily"]),
            "combine_score": float(score[best_i]),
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
        else:
            signal_p = preds[i]
            fill_i = i
        if not np.isfinite(signal_p):
            continue
        if signal_p < float(exit_thr) and times[fill_i].time() < MONITOR_END_T:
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
    """Earlier of the model exit and the 1-minute hard stop. The stop runs from the entry fill through 15:15."""
    model_exit = _pred_exit(path, exit_thr, entry_fill_dt, pe_strike, ce_strike, expiry, eod_ret)
    hard = hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike)
    if hard is None:
        return model_exit
    hard["n_monitor_bars"] = model_exit["n_monitor_bars"]
    hard["eod_return_pct"] = eod_ret
    if pd.Timestamp(hard["exit_datetime"]) <= pd.Timestamp(model_exit["exit_datetime"]):
        return hard
    return model_exit


def trend_exit_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """Leave when ER and M clear the exit cutoffs. Signal at minute T, fill at the T+1 close."""
    if EXIT_TREND_ER_MIN is None or EXIT_TREND_M_MIN is None or not LOOKUP_LEG_PRICES:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    packed = TREND_PATHS.get(day)
    if packed is None:
        return None
    mins, _closes = packed
    entry_m = pd.Timestamp(entry_fill_dt).hour * 60 + pd.Timestamp(entry_fill_dt).minute
    start_m = max(entry_m, EXIT_TREND_START_T.hour * 60 + EXIT_TREND_START_T.minute)
    confirm = max(1, int(EXIT_TREND_CONFIRM))
    streak = 0
    for sig in mins:
        sig = int(sig)
        if sig < start_m or sig >= 15 * 60 + 15:
            continue
        er_val, m_val = trend_at(day, dt_time(sig // 60, sig % 60))
        fill_m = sig + 1
        ok = (
            fill_m <= 15 * 60 + 15
            and np.isfinite(er_val)
            and np.isfinite(m_val)
            and er_val >= float(EXIT_TREND_ER_MIN)
            and m_val >= float(EXIT_TREND_M_MIN)
        )
        exit_q = None
        if ok:
            fill_ts = pd.Timestamp.combine(day.date(), dt_time(fill_m // 60, fill_m % 60))
            exit_q = fill_quote(day, fill_ts, expiry, pe_strike, ce_strike)
            ok = np.isfinite(exit_q["credit"])
        streak = streak + 1 if ok else 0
        if streak < confirm or exit_q is None:
            continue
        ret = capital_return(float(entry_q["credit"]), float(exit_q["credit"]))
        return {
            "return_pct": ret,
            "exit_pe": exit_q["pe"],
            "exit_ce": exit_q["ce"],
            "exit_spot": exit_q["spot"],
            "exit_pair_credit": exit_q["credit"],
            "entry_pe": entry_q["pe"],
            "entry_ce": entry_q["ce"],
            "entry_spot": entry_q["spot"],
            "entry_pair_credit": entry_q["credit"],
            "exit_clock": fill_ts.strftime("%H:%M"),
            "exit_price_time": fill_ts.strftime("%H:%M"),
            "exit_datetime": fill_ts,
            "exit_reason": "trend_exit",
            "exit_pred": np.nan,
            "held_to_eod": False,
            "exit_path_eff": float(er_val),
            "exit_move_vs_r5": float(m_val),
        }
    return None


def _earlier_exit(left: dict | None, right: dict | None) -> dict | None:
    """Keep the earlier timestamp. The hard stop wins when both land on the same minute."""
    if left is None:
        return right
    if right is None:
        return left
    lt = pd.Timestamp(left["exit_datetime"])
    rt = pd.Timestamp(right["exit_datetime"])
    if lt < rt:
        return left
    if rt < lt:
        return right
    if left.get("exit_reason") == "stop_loss":
        return left
    if right.get("exit_reason") == "stop_loss":
        return right
    return left


def hard_stop_or_hold(entry_fill_dt, pe_strike, ce_strike, expiry, eod_ret: float) -> dict:
    """Trend exit or hard stop, whichever is earlier. Otherwise the 15:15 close."""
    day = pd.Timestamp(entry_fill_dt).normalize()
    eod_dt = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    booked = _bar_return(day, entry_fill_dt, eod_dt, expiry, pe_strike, ce_strike, eod_ret)
    hold = {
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
    hard = hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike)
    trend = trend_exit_scan(entry_fill_dt, expiry, pe_strike, ce_strike)
    chosen = _earlier_exit(hard, trend)
    if chosen is None:
        return hold
    chosen["n_monitor_bars"] = 0
    chosen["eod_return_pct"] = eod_ret
    return chosen


def run_week(monday: pd.Timestamp, friday: pd.Timestamp, oot_monday: str) -> list[dict]:
    weekly_bundle = load_bundle(ENTRY_MODEL_DIR / oot_monday)
    week_dir = DAILY_MODEL_DIR / oot_monday
    day_models = {}
    if week_dir.is_dir():
        day_models = {
            p.name: p
            for p in week_dir.iterdir()
            if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists()
        }
    feats = list(weekly_bundle["features"])
    if day_models:
        sample = load_bundle(day_models[sorted(day_models)[0]])
        for name in sample["features"]:
            if name not in feats:
                feats.append(name)
    missing = [
        key
        for key, frame in entry_cache.cache.items()
        if any(name not in frame.columns for name in weekly_bundle["features"])
    ]
    for key in missing:
        del entry_cache.cache[key]
    entry_cache.features = feats
    exit_info = {
        "exit_thr": np.nan,
        "exit_val_winrate": np.nan,
        "exit_thr_rule": "no_recovery_model",
    }
    entry_rows = entry_cache.rows_between(monday, friday)
    if entry_rows.empty:
        print(f"  {oot_monday}: no entry rows")
        return []
    entry_rows = entry_rows.copy()
    entry_rows["pred_weekly"] = predict_proba(weekly_bundle, entry_rows)
    daily_bundles = {name: load_bundle(path) for name, path in day_models.items()}
    trades = []
    excluded_wings = ",".join(str(w) for w in sorted({int(w) for w in EXCLUDE_WINGS}))
    for day, gday in entry_rows.groupby("TradeDate", sort=True):
        gday = gday.copy()
        day_key = pd.Timestamp(day).strftime("%Y-%m-%d")
        if day_key in daily_bundles:
            gday["pred_daily"] = predict_proba(daily_bundles[day_key], gday)
        else:
            gday["pred_daily"] = np.nan
        chosen = first_entry_both(gday)
        reason = COMBINE_MODE if chosen is not None else "no_entry"
        base = {
            "oot_monday": oot_monday,
            "TradeDate": pd.Timestamp(day).date(),
            "weekday": pd.Timestamp(day).day_name(),
            "entry_thr": float(WEEKLY_PROB_THR),
            "daily_thr": float(DAILY_PROB_THR),
            "combine_mode": COMBINE_MODE,
            "excluded_wings": excluded_wings,
            "model_used": "both" if chosen is not None else "none",
            "switch_reason": reason,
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
                "daily_prob": chosen["daily_prob"],
                "path_eff": er_val,
                "move_vs_r5": m_val,
                "exit_reason": skip_reason,
                "return_pct": np.nan,
            })
            continue
        entry_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), floor_5m(chosen["signal_time"]))
        hh, mm = chosen["entry_clock"].split(":")
        entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), dt_time(int(hh), int(mm)))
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
            "daily_prob": chosen["daily_prob"],
            "combine_score": chosen["combine_score"],
            "signal_eod_return_pct": chosen["eod_return_pct"],
            "path_eff": er_val,
            "move_vs_r5": m_val,
        }
        trade.update(hard_stop_or_hold(
            entry_fill_dt,
            chosen["pe_strike"], chosen["ce_strike"], chosen["ExpiryDate"],
            float(chosen["eod_return_pct"]),
        ))
        trades.append(trade)
    del weekly_bundle, daily_bundles, entry_rows
    gc.collect()
    return trades