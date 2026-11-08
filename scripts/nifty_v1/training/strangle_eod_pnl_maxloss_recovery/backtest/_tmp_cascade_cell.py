# --- option tape + first-leg hard stop / afternoon trend exit (pm_exit cascade) ---
_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes if pd.notna(s)}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    empty = pd.DataFrame(
        columns=[
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Option_Open",
            "Spot_Close",
        ]
    )
    fp = NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{int(day.year)}.parquet"
    if not fp.exists() or not need:
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need | have)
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
    if tape.empty:
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
    tape["StrikePrice"] = tape["StrikePrice"].astype(float)
    tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
    rfp = RAW_OPTION_DIR / f"NIFTY_OPTION_{int(day.year)}.parquet"
    if rfp.exists():
        try:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[
                    ("Datetime", ">=", day),
                    ("Datetime", "<", day + pd.Timedelta(days=1)),
                    ("StrikePrice", "in", strike_ints),
                ],
            )
        except Exception:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
            )
            raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
        if len(raw):
            raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
            raw["Datetime"] = pd.to_datetime(raw["Datetime"])
            raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
            raw["StrikePrice"] = raw["StrikePrice"].astype(float)
            raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
            raw = raw.drop_duplicates(
                ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
            )
            tape = tape.merge(
                raw[["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"]],
                on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"],
                how="left",
            )
        else:
            tape["Option_Open"] = np.nan
    else:
        tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    tape = tape.drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )
    _LEG_CACHE[day] = tape
    return tape


def fill_quote(day, when, expiry, pe_strike, ce_strike) -> dict:
    tape = day_option_tape(day, [pe_strike, ce_strike])
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()

    def one(side, strike):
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

    pe, sp = one("PE", pe_strike)
    ce, sc = one("CE", ce_strike)
    credit = pe + ce if np.isfinite(pe) and np.isfinite(ce) else float("nan")
    spot = sp if np.isfinite(sp) else sc
    return {"pe": pe, "ce": ce, "credit": credit, "spot": spot}


def _earlier_exit(left: dict | None, right: dict | None) -> dict | None:
    """Keep the earlier timestamp. Hard stop wins when both land on the same minute."""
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


def primary_hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """First-leg hard stop only (None if never hit). Uses PRIMARY_STOP_LOSS_*."""
    if PRIMARY_STOP_LOSS_BEFORE is None and PRIMARY_STOP_LOSS_AFTER is None:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    start = pd.Timestamp(entry_fill_dt).floor("min")
    end = pd.Timestamp.combine(day.date(), EOD_CLOCK)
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
        limit = primary_hard_stop_limit(pd.Timestamp(m))
        if limit is None:
            continue
        hit = None
        exit_q = None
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
                hit = (credit, ret)
                exit_q = {"pe": pe_px, "ce": ce_px, "credit": credit, "spot": float("nan")}
                break
        if hit is None:
            continue
        credit, ret = hit
        return {
            "return_pct": ret,
            "exit_pe": exit_q["pe"],
            "exit_ce": exit_q["ce"],
            "exit_spot": entry_q["spot"],
            "exit_pair_credit": credit,
            "entry_pe": entry_q["pe"],
            "entry_ce": entry_q["ce"],
            "entry_spot": entry_q["spot"],
            "entry_pair_credit": entry_q["credit"],
            "exit_clock": pd.Timestamp(m).strftime("%H:%M"),
            "exit_price_time": pd.Timestamp(m).strftime("%H:%M"),
            "exit_datetime": pd.Timestamp(m),
            "exit_reason": "stop_loss",
            "exit_pred": np.nan,
            "held_to_eod": False,
            "exit_path_eff": np.nan,
            "exit_move_vs_r5": np.nan,
        }
    return None


def trend_exit_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """Leave when ER and M stay above afternoon cutoffs. Signal at T, fill at T+1 close."""
    if EXIT_TREND_ER_MIN is None or EXIT_TREND_M_MIN is None:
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


def _exit_dict_from_row(row: pd.Series) -> dict:
    return {
        "return_pct": float(row["return_pct"]) if pd.notna(row.get("return_pct")) else float("nan"),
        "exit_pe": row.get("exit_pe"),
        "exit_ce": row.get("exit_ce"),
        "exit_spot": row.get("exit_spot"),
        "exit_pair_credit": row.get("exit_pair_credit"),
        "entry_pe": row.get("entry_pe"),
        "entry_ce": row.get("entry_ce"),
        "entry_spot": row.get("entry_spot"),
        "entry_pair_credit": row.get("entry_pair_credit"),
        "exit_clock": row.get("exit_clock"),
        "exit_price_time": row.get("exit_price_time"),
        "exit_datetime": pd.Timestamp(row["exit_datetime"]),
        "exit_reason": str(row["exit_reason"]),
        "exit_pred": row.get("exit_pred"),
        "held_to_eod": bool(row.get("held_to_eod")) if pd.notna(row.get("held_to_eod")) else False,
        "exit_path_eff": row.get("exit_path_eff"),
        "exit_move_vs_r5": row.get("exit_move_vs_r5"),
    }


def _eod_exit_from_entry(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    eod = pd.Timestamp.combine(day.date(), EOD_CLOCK)
    exit_q = fill_quote(day, eod, expiry, pe_strike, ce_strike)
    if not np.isfinite(exit_q["credit"]):
        return None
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
        "exit_clock": "EOD",
        "exit_price_time": eod.strftime("%H:%M"),
        "exit_datetime": eod,
        "exit_reason": "hold_to_eod",
        "exit_pred": np.nan,
        "held_to_eod": True,
        "exit_path_eff": np.nan,
        "exit_move_vs_r5": np.nan,
    }


def _entry_fill_dt(row: pd.Series) -> pd.Timestamp:
    day = pd.Timestamp(row["TradeDate"]).normalize()
    ept = row.get("entry_price_time")
    if isinstance(ept, str) and ":" in ept:
        hh, mm = [int(x) for x in ept.split(":")[:2]]
        return pd.Timestamp.combine(day.date(), dt_time(hh, mm))
    if pd.notna(row.get("entry_datetime")):
        return pd.Timestamp(row["entry_datetime"])
    raise ValueError("missing entry fill time")


def apply_first_leg_exit_cascade(df: pd.DataFrame) -> pd.DataFrame:
    """Re-resolve first-leg exit = earlier of recovery/EOD book, hard stop, afternoon trend.

    Same cascade as pm_exit `recovery_exit`. Booked stop_pred / hold_to_eod rows supply the
    model leg; stop_loss / trend_exit rows are re-scanned (trend_exit falls back to EOD model).
    """
    out = df.copy()
    filled = out["return_pct"].notna() & out["pe_strike"].notna() & out["exit_datetime"].notna()
    n_changed = 0
    reason_before = out.loc[filled, "exit_reason"].astype(str).value_counts().to_dict()
    for i in out.index[filled]:
        row = out.loc[i]
        reason = str(row["exit_reason"])
        if reason in {"no_entry", "trend_skip", "trend_m_skip"}:
            continue
        try:
            entry_fill = _entry_fill_dt(row)
        except Exception:
            continue
        exp = row["ExpiryDate"]
        pe = float(row["pe_strike"])
        ce = float(row["ce_strike"])
        hard = primary_hard_stop_scan(entry_fill, exp, pe, ce)
        trend = trend_exit_scan(entry_fill, exp, pe, ce)
        if reason in {"stop_pred", "hold_to_eod"}:
            model = _exit_dict_from_row(row)
        elif reason == "stop_loss":
            model = None
        elif reason == "trend_exit":
            model = _eod_exit_from_entry(entry_fill, exp, pe, ce)
        else:
            continue
        chosen = _earlier_exit(_earlier_exit(model, hard), trend)
        if chosen is None:
            continue
        old_dt = pd.Timestamp(row["exit_datetime"])
        new_dt = pd.Timestamp(chosen["exit_datetime"])
        if new_dt != old_dt or str(chosen["exit_reason"]) != reason:
            n_changed += 1
        for k, v in chosen.items():
            if k in out.columns or k in {
                "return_pct",
                "exit_reason",
                "exit_datetime",
                "exit_clock",
                "exit_price_time",
                "exit_pe",
                "exit_ce",
                "exit_spot",
                "exit_pair_credit",
                "entry_pe",
                "entry_ce",
                "entry_spot",
                "entry_pair_credit",
                "exit_pred",
                "held_to_eod",
                "exit_path_eff",
                "exit_move_vs_r5",
            }:
                out.at[i, k] = v
    filled2 = out["return_pct"].notna()
    reason_after = out.loc[filled2, "exit_reason"].astype(str).value_counts().to_dict()
    print(
        f"First-leg EXIT_TREND cascade applied: {n_changed} exits changed | "
        f"before={reason_before} | after={reason_after}"
    )
    return out


def hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    """Second-leg hard stop on open then close; else hold to 15:15."""
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    start = pd.Timestamp(entry_fill_dt).floor("min")
    end = pd.Timestamp.combine(day.date(), EOD_CLOCK)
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
                hit = (credit, ret)
                break
        if hit is None:
            continue
        credit, ret = hit
        return {
            "exit_reason": "stop_loss",
            "exit_datetime": pd.Timestamp(m),
            "return_pct": ret,
            "entry_credit": entry_q["credit"],
            "exit_credit": credit,
            "entry_spot": entry_q["spot"],
        }
    eod = pd.Timestamp.combine(day.date(), EOD_CLOCK)
    eod_q = fill_quote(day, eod, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return {
        "exit_reason": "hold_to_eod",
        "exit_datetime": eod,
        "return_pct": ret,
        "entry_credit": entry_q["credit"],
        "exit_credit": eod_q["credit"],
        "entry_spot": entry_q["spot"],
        "exit_spot": eod_q["spot"],
    }
