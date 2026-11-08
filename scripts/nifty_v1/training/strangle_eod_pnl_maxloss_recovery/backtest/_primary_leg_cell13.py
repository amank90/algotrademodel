def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    """1-minute option open from the raw tape. Processed files keep only the close."""
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(pd.Timestamp(day).year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
    if raw.empty:
        return empty
    raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["StrikePrice"] = raw["StrikePrice"].astype("float64")
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    raw["Option_Open"] = pd.to_numeric(raw["Option_Open"], errors="coerce")
    return raw.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def clear_leg_cache() -> None:
    _LEG_CACHE.clear()
    gc.collect()


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    fp = option_path(int(day.year))
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"])
    if not fp.exists():
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need - have)
    try:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        tape = tape.loc[tape["StrikePrice"].round().astype(int).isin(strike_ints)]
    if len(tape):
        tape["Datetime"] = pd.to_datetime(tape["Datetime"])
        tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
        tape["StrikePrice"] = tape["StrikePrice"].astype("float64")
        tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
        opens = _load_option_open(day, strike_ints)
        if len(opens):
            tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left")
        else:
            tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    _LEG_CACHE[day] = tape
    return tape


def leg_quote(day, when, expiry, strike, side: str) -> tuple[float, float]:
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return float("nan"), float("nan")
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["CE_PE"] == side)
        & (np.isclose(tape["StrikePrice"], float(strike)))
        & (tape["ExpiryDate"] == exp)
        & (tape["Datetime"] <= when)
    ]
    if sub.empty:
        return float("nan"), float("nan")
    row = sub.sort_values("Datetime").iloc[-1]
    if pd.Timestamp(row["Datetime"]).floor("min") != when.floor("min"):
        return float("nan"), float("nan")
    return float(row["Option_Close"]), float(row["Spot_Close"])


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def fill_quote(day, when, expiry, pe_strike, ce_strike) -> dict:
    pe, spot_pe = leg_quote(day, when, expiry, pe_strike, "PE")
    ce, spot_ce = leg_quote(day, when, expiry, ce_strike, "CE")
    credit = pe + ce if np.isfinite(pe) and np.isfinite(ce) else float("nan")
    spot = spot_pe if np.isfinite(spot_pe) else spot_ce
    return {"pe": pe, "ce": ce, "credit": credit, "spot": spot}


def hard_stop_limit(ts: pd.Timestamp):
    """Stop in force at ts. Times before HARD_STOP_SWITCH_T use STOP_LOSS_BEFORE."""
    if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
        return STOP_LOSS_BEFORE
    return STOP_LOSS_AFTER


def hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """First open, else that minute's close, whose return is below the stop in force."""
    if (STOP_LOSS_BEFORE is None and STOP_LOSS_AFTER is None) or not LOOKUP_LEG_PRICES:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    start = max(pd.Timestamp(entry_fill_dt).floor("min"), pd.Timestamp.combine(day.date(), HARD_STOP_START_T))
    end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= start) & (minutes <= end)].sort_values()
    for m in minutes:
        limit = hard_stop_limit(pd.Timestamp(m))
        if limit is None:
            continue
        hit = None
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in pe.columns or px_col not in ce.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            credit = pe_px + ce_px
            ret = capital_return(float(entry_q["credit"]), credit)
            if np.isfinite(ret) and ret < float(limit):
                hit = (pe_px, ce_px, credit, ret)
                break
        if hit is None:
            continue
        pe_px, ce_px, credit, ret = hit
        spot_pe = float(pe.at[m, "Spot_Close"])
        spot_ce = float(ce.at[m, "Spot_Close"])
        ts = pd.Timestamp(m)
        return {
            "return_pct": ret,
            "exit_pe": pe_px,
            "exit_ce": ce_px,
            "exit_spot": spot_pe if np.isfinite(spot_pe) else spot_ce,
            "exit_pair_credit": credit,
            "entry_pe": entry_q["pe"],
            "entry_ce": entry_q["ce"],
            "entry_spot": entry_q["spot"],
            "entry_pair_credit": entry_q["credit"],
            "exit_clock": ts.strftime("%H:%M"),
            "exit_price_time": ts.strftime("%H:%M"),
            "exit_datetime": ts,
            "exit_reason": "stop_loss",
            "exit_pred": np.nan,
            "held_to_eod": False,
        }
    return None


def trend_exit_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """Leave when ER and M stay above the afternoon cutoffs. Signal at minute T, fill at the T+1 close."""
    if EXIT_TREND_ER_MIN is None or EXIT_TREND_M_MIN is None or not LOOKUP_LEG_PRICES:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    entry_m = pd.Timestamp(entry_fill_dt).hour * 60 + pd.Timestamp(entry_fill_dt).minute
    start_m = max(entry_m, EXIT_TREND_START_T.hour * 60 + EXIT_TREND_START_T.minute)
    confirm = max(1, int(EXIT_TREND_CONFIRM))
    end_m = 15 * 60 + 15
    streak = 0
    for sig in range(start_m, end_m):
        er_val, m_val = trend_at(day, dt_time(sig // 60, sig % 60))
        fill_m = sig + 1
        ok = (
            fill_m <= end_m
            and np.isfinite(er_val)
            and np.isfinite(m_val)
            and er_val >= float(EXIT_TREND_ER_MIN)
            and m_val >= float(EXIT_TREND_M_MIN)
        )
        exit_q = None
        fill_ts = None
        if ok:
            fill_ts = pd.Timestamp.combine(day.date(), dt_time(fill_m // 60, fill_m % 60))
            exit_q = fill_quote(day, fill_ts, expiry, pe_strike, ce_strike)
            ok = np.isfinite(exit_q["credit"])
        streak = streak + 1 if ok else 0
        if streak < confirm or exit_q is None or fill_ts is None:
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


def attach_leg_prices(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or not LOOKUP_LEG_PRICES:
        return trades
    out = trades.copy()
    for col in ["entry_pe", "entry_ce", "exit_pe", "exit_ce", "entry_spot_tape", "exit_spot_tape"]:
        if col not in out.columns:
            out[col] = np.nan
    taken = out["pe_strike"].notna() if "pe_strike" in out.columns else pd.Series(False, index=out.index)
    for i in out.index[taken]:
        if pd.notna(out.at[i, "entry_pe"]) and pd.notna(out.at[i, "exit_pe"]):
            continue
        row = out.loc[i]
        day = pd.Timestamp(row["TradeDate"])
        exp = row["ExpiryDate"]
        entry_when = row["entry_price_time"] if "entry_price_time" in row.index and pd.notna(row.get("entry_price_time")) else row.get("entry_datetime")
        exit_when = row.get("exit_datetime")
        if isinstance(entry_when, str):
            entry_when = pd.Timestamp.combine(day.date(), dt_time(*[int(x) for x in str(entry_when).split(":")[:2]]))
        if exit_when is None or (isinstance(exit_when, float) and np.isnan(exit_when)):
            continue
        entry_q = fill_quote(day, entry_when, exp, row["pe_strike"], row["ce_strike"])
        exit_q = fill_quote(day, exit_when, exp, row["pe_strike"], row["ce_strike"])
        out.at[i, "entry_pe"] = entry_q["pe"]
        out.at[i, "entry_ce"] = entry_q["ce"]
        out.at[i, "exit_pe"] = exit_q["pe"]
        out.at[i, "exit_ce"] = exit_q["ce"]
        out.at[i, "entry_spot_tape"] = entry_q["spot"]
        out.at[i, "exit_spot_tape"] = exit_q["spot"]
        if np.isfinite(entry_q["credit"]) and np.isfinite(exit_q["credit"]) and not np.isfinite(out.at[i, "return_pct"] if "return_pct" in out.columns else np.nan):
            out.at[i, "return_pct"] = capital_return(entry_q["credit"], exit_q["credit"])
    if "entry_spot" in out.columns:
        out["entry_spot"] = out["entry_spot"].fillna(out["entry_spot_tape"])
    if "exit_spot" in out.columns:
        hold = out["exit_reason"].eq("hold_to_eod") & out["exit_spot_tape"].notna()
        out.loc[hold, "exit_spot"] = out.loc[hold, "exit_spot_tape"]
        out["exit_spot"] = out["exit_spot"].fillna(out["exit_spot_tape"])
    return out
