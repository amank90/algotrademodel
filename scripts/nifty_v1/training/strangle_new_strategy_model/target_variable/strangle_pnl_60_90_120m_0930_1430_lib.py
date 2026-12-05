"""Strangle forward-return labels: 90m / 120m then +60m … clip to 15:15.

Signal window 09:30–14:30 @ 5m. No 60m label.
If remaining time to SESSION_END is < 2h, all horizons exit at SESSION_END.

Used by target_variable_nifty_strangle_pnl_60_90_120m_0930_1430_5m.ipynb.
"""
from __future__ import annotations

import gc
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

# ── Defaults (notebook may overwrite after import) ───────────────────
SIGNAL_INTERVAL_MIN = 5  # emit target rows every 5 minutes
CALENDAR_INTERVAL_MIN = 1  # trading-day calendar parquet suffix
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5
SESSION_END = dt_time(15, 15)
ENTRY_START = dt_time(9, 30)
ENTRY_END = dt_time(14, 30)
# 90, 120, then hourly 180/240/… ; 60m removed. Built dynamically if None.
HORIZONS_MIN: tuple[int, ...] | None = None
HORIZON_FIRST_MIN = 90
HORIZON_SECOND_MIN = 120
HORIZON_STEP_MIN = 60
# If (SESSION_END - entry) < this many minutes → exit all labels at SESSION_END.
EOD_DIRECT_REMAINING_LT_MIN = 120
WING_MAX = 10
N_ENTRY_EXPIRIES = 2

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
PAIR_COLS = JOIN_KEYS + ["TradeDate", "pe_offset", "ce_offset", "wing_k", "Spot_Close"]
OPTION_READ_COLS = [
    "Datetime",
    "CE_PE",
    "ExpiryDate",
    "StrikePrice",
    "Option_Close",
    "Spot_Close",
    "Spot_Close_Rounded",
]

# Bound by notebook Config
NIFTY_DIR: Path | None = None
CALENDAR_COMBINE_DIR: Path | None = None
OUT_DIR: Path | None = None
YEARS: list[int] | None = None


def bind_paths(
    *,
    nifty_dir: Path,
    calendar_combine_dir: Path,
    out_dir: Path,
    years: list[int] | None = None,
) -> None:
    global NIFTY_DIR, CALENDAR_COMBINE_DIR, OUT_DIR, YEARS
    NIFTY_DIR = Path(nifty_dir)
    CALENDAR_COMBINE_DIR = Path(calendar_combine_dir)
    OUT_DIR = Path(out_dir)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    YEARS = years


def _mins_of(t: dt_time) -> int:
    return int(t.hour) * 60 + int(t.minute)


def default_horizons_min() -> tuple[int, ...]:
    """90, 120, then +60m while still before max hold from ENTRY_START→SESSION_END."""
    max_hold = _mins_of(SESSION_END) - _mins_of(ENTRY_START)
    hs: list[int] = [int(HORIZON_FIRST_MIN), int(HORIZON_SECOND_MIN)]
    h = int(HORIZON_SECOND_MIN) + int(HORIZON_STEP_MIN)
    while h < max_hold:
        hs.append(h)
        h += int(HORIZON_STEP_MIN)
    # Final step that reaches / clips at session end (e.g. 300 < 345 → add 360→clip).
    if hs[-1] < max_hold:
        hs.append(hs[-1] + int(HORIZON_STEP_MIN))
    return tuple(hs)


def active_horizons() -> tuple[int, ...]:
    if HORIZONS_MIN is not None:
        return tuple(int(h) for h in HORIZONS_MIN)
    return default_horizons_min()


def calendar_combine_path(year: int, quarter: int) -> Path:
    assert CALENDAR_COMBINE_DIR is not None
    return (
        CALENDAR_COMBINE_DIR
        / f"NIFTY_COMBINED_STRANGLE_{year}_Q{quarter}_{CALENDAR_INTERVAL_MIN}m.parquet"
    )


def processed_path(year: int) -> Path:
    assert NIFTY_DIR is not None
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def target_path(year: int, quarter: int) -> Path:
    assert OUT_DIR is not None
    return (
        OUT_DIR
        / f"NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_{year}_Q{quarter}_{SIGNAL_INTERVAL_MIN}m.parquet"
    )


def reference_csv_path(year: int, quarter: int) -> Path:
    assert OUT_DIR is not None
    return (
        OUT_DIR
        / f"NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_{year}_Q{quarter}_{SIGNAL_INTERVAL_MIN}m.csv"
    )


def list_combine_quarters() -> list[tuple[int, int]]:
    years = list(YEARS) if YEARS is not None else list(range(2021, 2027))
    out: list[tuple[int, int]] = []
    for year in years:
        if not processed_path(year).exists():
            print(f"  skip year {year}: missing {processed_path(year).name}")
            continue
        for q in (1, 2, 3, 4):
            out.append((year, q))
    return out


def entry_px(raw: float) -> float:
    return float(raw) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)


def exit_px(raw: float) -> float:
    return float(raw) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)


def return_pct_from_points(points: float) -> float:
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def _in_entry_window(ts: pd.Timestamp) -> bool:
    t = pd.Timestamp(ts).time()
    return ENTRY_START <= t <= ENTRY_END


def _is_signal_bar(ts: pd.Timestamp) -> bool:
    """True for clocks on the SIGNAL_INTERVAL_MIN grid inside the entry window."""
    ts = pd.Timestamp(ts)
    if not _in_entry_window(ts):
        return False
    mins = int(ts.hour) * 60 + int(ts.minute)
    start_mins = int(ENTRY_START.hour) * 60 + int(ENTRY_START.minute)
    step = int(SIGNAL_INTERVAL_MIN)
    return ((mins - start_mins) % step) == 0


def _quarter_month_range(quarter: int) -> tuple[int, int]:
    start_m = (int(quarter) - 1) * 3 + 1
    return start_m, start_m + 2


def _session_end_ts(day: pd.Timestamp) -> pd.Timestamp:
    d0 = pd.Timestamp(day).normalize()
    return d0 + pd.Timedelta(hours=SESSION_END.hour, minutes=SESSION_END.minute)


def _remaining_to_session_end_min(entry_ts: pd.Timestamp) -> float:
    end_ts = _session_end_ts(entry_ts)
    return float((end_ts - pd.Timestamp(entry_ts)).total_seconds() / 60.0)


def _direct_eod(entry_ts: pd.Timestamp) -> bool:
    """True when remaining to SESSION_END is < 2h → only label exit at SESSION_END."""
    return _remaining_to_session_end_min(entry_ts) < float(EOD_DIRECT_REMAINING_LT_MIN)


def _planned_exit_ts(entry_ts: pd.Timestamp, horizon_min: int) -> pd.Timestamp:
    """Exit at entry+horizon, clipped to SESSION_END.

    If remaining to SESSION_END is < 2 hours, always use SESSION_END
    (e.g. after 13:30 → 15:15 instead of stepping to 14:30).
    """
    entry_ts = pd.Timestamp(entry_ts)
    end_ts = _session_end_ts(entry_ts)
    if _direct_eod(entry_ts):
        return end_ts
    planned = entry_ts + pd.Timedelta(minutes=int(horizon_min))
    return planned if planned <= end_ts else end_ts


def _last_bar_at_or_before(times: pd.DatetimeIndex, ts: pd.Timestamp) -> pd.Timestamp | None:
    if len(times) == 0:
        return None
    pos = int(times.searchsorted(pd.Timestamp(ts), side="right") - 1)
    if pos < 0:
        return None
    return pd.Timestamp(times[pos])


def add_atm_offset(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    if "Spot_Close_Rounded" not in out.columns:
        out["Spot_Close_Rounded"] = (
            pd.to_numeric(out["Spot_Close"], errors="coerce") / 50.0
        ).round() * 50.0
    keys = ["Datetime", "ExpiryDate"]
    strikes_df = (
        out.groupby(keys, sort=False)["StrikePrice"]
        .apply(lambda s: np.sort(s.unique()))
        .reset_index(name="strikes")
    )
    spot_df = (
        out.groupby(keys, as_index=False)["Spot_Close_Rounded"]
        .first()
        .rename(columns={"Spot_Close_Rounded": "Spot_R"})
    )
    meta = spot_df.merge(strikes_df, on=keys)
    meta["step"] = meta["strikes"].apply(
        lambda arr: float(np.median(np.diff(arr))) if len(arr) > 1 else 50.0
    )
    meta["atm_strike"] = [
        float(arr[np.argmin(np.abs(arr - spot))]) if len(arr) else float(spot)
        for arr, spot in zip(meta["strikes"], meta["Spot_R"], strict=True)
    ]
    out = out.merge(meta[keys + ["atm_strike", "step"]], on=keys, how="left")
    out["ATM_Offset"] = np.round(
        (out["StrikePrice"] - out["atm_strike"]) / out["step"]
    ).astype(int)
    return out.drop(columns=["atm_strike", "step"])


def load_options_day(year: int, day: pd.Timestamp) -> pd.DataFrame:
    path = processed_path(year)
    if not path.exists():
        return pd.DataFrame()
    start = pd.Timestamp(day).normalize()
    end = start + pd.Timedelta(days=1)
    filters = [("Datetime", ">=", start), ("Datetime", "<", end)]
    df = pd.read_parquet(path, engine="pyarrow", filters=filters, columns=OPTION_READ_COLS)
    if df.empty:
        return df
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df["StrikePrice"] = df["StrikePrice"].astype(float)
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    if "Spot_Close_Rounded" in df.columns:
        df["Spot_Close_Rounded"] = pd.to_numeric(df["Spot_Close_Rounded"], errors="coerce")
    df = df.loc[df["Option_Close"] > 0].copy()
    return df


def _entry_expiries(minute_df: pd.DataFrame, trade_date: pd.Timestamp) -> list[pd.Timestamp]:
    day0 = pd.Timestamp(trade_date).normalize()
    exps = sorted(
        {
            pd.Timestamp(e).normalize()
            for e in minute_df["ExpiryDate"].dropna().unique()
            if pd.Timestamp(e).normalize() >= day0
        }
    )
    return exps[: int(N_ENTRY_EXPIRIES)]


def build_pairs_for_day(day_opt: pd.DataFrame, trade_date: pd.Timestamp) -> pd.DataFrame:
    if day_opt.empty:
        return pd.DataFrame(columns=PAIR_COLS)
    day_opt = add_atm_offset(day_opt)
    day0 = pd.Timestamp(trade_date).normalize()
    rows: list[dict] = []
    for minute, g in day_opt.groupby("Datetime", sort=True):
        if not _is_signal_bar(minute):
            continue
        expiries = _entry_expiries(g, day0)
        if not expiries:
            continue
        spot = (
            float(pd.to_numeric(g["Spot_Close"], errors="coerce").dropna().iloc[0])
            if g["Spot_Close"].notna().any()
            else float("nan")
        )
        for exp in expiries:
            g_exp = g.loc[g["ExpiryDate"] == exp]
            pe = (
                g_exp.loc[g_exp["CE_PE"] == "PE"]
                .drop_duplicates("ATM_Offset", keep="last")
                .set_index("ATM_Offset")
            )
            ce = (
                g_exp.loc[g_exp["CE_PE"] == "CE"]
                .drop_duplicates("ATM_Offset", keep="last")
                .set_index("ATM_Offset")
            )
            for wing in range(0, int(WING_MAX) + 1):
                pe_off, ce_off = -wing, wing
                if pe_off not in pe.index or ce_off not in ce.index:
                    continue
                rows.append(
                    {
                        "Datetime": pd.Timestamp(minute),
                        "TradeDate": day0,
                        "pe_strike": float(pe.at[pe_off, "StrikePrice"]),
                        "ce_strike": float(ce.at[ce_off, "StrikePrice"]),
                        "ExpiryDate": exp,
                        "pe_offset": pe_off,
                        "ce_offset": ce_off,
                        "wing_k": wing,
                        "Spot_Close": spot,
                    }
                )
    if not rows:
        return pd.DataFrame(columns=PAIR_COLS)
    return (
        pd.DataFrame(rows)
        .drop_duplicates(subset=JOIN_KEYS, keep="last")
        .sort_values(JOIN_KEYS)
        .reset_index(drop=True)
    )


def _leg_pivot(day_opt: pd.DataFrame, leg: str, expiry: pd.Timestamp) -> pd.DataFrame:
    sub = day_opt.loc[
        (day_opt["CE_PE"] == leg) & (day_opt["ExpiryDate"] == pd.Timestamp(expiry).normalize())
    ]
    if sub.empty:
        return pd.DataFrame()
    return (
        sub.pivot_table(
            index="Datetime",
            columns="StrikePrice",
            values="Option_Close",
            aggfunc="last",
        ).sort_index()
    )


def _filter_session_times(times: pd.DatetimeIndex) -> pd.DatetimeIndex:
    end = SESSION_END
    return times[(times.hour < end.hour) | ((times.hour == end.hour) & (times.minute <= end.minute))]


def simulate_pair_paths_for_day(pairs_day: pd.DataFrame, day_opt: pd.DataFrame) -> list[dict]:
    if pairs_day.empty or day_opt.empty:
        return []

    horizons = active_horizons()
    rows: list[dict] = []
    pe_pivots: dict[pd.Timestamp, pd.DataFrame] = {}
    ce_pivots: dict[pd.Timestamp, pd.DataFrame] = {}

    for expiry, g in pairs_day.groupby("ExpiryDate", sort=False):
        exp = pd.Timestamp(expiry).normalize()
        if exp not in pe_pivots:
            pe_pivots[exp] = _leg_pivot(day_opt, "PE", exp)
            ce_pivots[exp] = _leg_pivot(day_opt, "CE", exp)
        pe_px = pe_pivots[exp]
        ce_px = ce_pivots[exp]
        if pe_px.empty or ce_px.empty:
            continue

        times = pe_px.index.intersection(ce_px.index)
        times = _filter_session_times(pd.DatetimeIndex(times))
        if len(times) == 0:
            continue

        for rec in g.itertuples(index=False):
            entry_ts = pd.Timestamp(rec.Datetime)
            pe_k = float(rec.pe_strike)
            ce_k = float(rec.ce_strike)
            if pe_k not in pe_px.columns or ce_k not in ce_px.columns:
                continue
            if entry_ts not in pe_px.index or entry_ts not in ce_px.index:
                continue

            pe_e = pe_px.at[entry_ts, pe_k]
            ce_e = ce_px.at[entry_ts, ce_k]
            if not (np.isfinite(pe_e) and np.isfinite(ce_e)):
                continue

            pe0 = entry_px(float(pe_e))
            ce0 = entry_px(float(ce_e))
            credit = pe0 + ce0
            if not np.isfinite(credit) or credit <= 0:
                continue

            path_times = times[times >= entry_ts]
            if len(path_times) == 0:
                continue
            pe_path = pe_px.loc[path_times, pe_k].astype(float)
            ce_path = ce_px.loc[path_times, ce_k].astype(float)
            ok = pe_path.notna() & ce_path.notna() & np.isfinite(pe_path) & np.isfinite(ce_path)
            if not bool(ok.any()):
                continue
            path_times = path_times[ok.to_numpy()]
            pe_path = pe_path.loc[path_times]
            ce_path = ce_path.loc[path_times]

            pe_mark = pe_path.to_numpy(dtype=float) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)
            ce_mark = ce_path.to_numpy(dtype=float) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)
            points_arr = (pe0 - pe_mark) + (ce0 - ce_mark)
            ret_arr = points_arr * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0
            points_path = pd.Series(points_arr, index=path_times)
            ret_path = pd.Series(ret_arr, index=path_times)

            rem = _remaining_to_session_end_min(entry_ts)
            row: dict = {
                "Datetime": entry_ts,
                "TradeDate": pd.Timestamp(rec.TradeDate).normalize()
                if hasattr(rec, "TradeDate")
                else entry_ts.normalize(),
                "pe_strike": pe_k,
                "ce_strike": ce_k,
                "ExpiryDate": exp,
                "pe_offset": getattr(rec, "pe_offset", np.nan),
                "ce_offset": getattr(rec, "ce_offset", np.nan),
                "wing_k": getattr(rec, "wing_k", np.nan),
                "Spot_Close": getattr(rec, "Spot_Close", np.nan),
                "pe_entry": pe0,
                "ce_entry": ce0,
                "entry_credit": credit,
                "lot_size": LOT_SIZE,
                "capital_base": CAPITAL_BASE,
                "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
                "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
                "remaining_to_session_end_min": rem,
                "direct_eod": bool(_direct_eod(entry_ts)),
            }

            complete = True
            for h in horizons:
                planned = _planned_exit_ts(entry_ts, h)
                exit_ts = _last_bar_at_or_before(path_times, planned)
                if exit_ts is None:
                    complete = False
                    break
                mask = path_times <= exit_ts
                if not bool(mask.any()):
                    complete = False
                    break
                ret_exit = float(ret_path.loc[exit_ts])
                adv = float(ret_path.loc[mask].min())
                hold_m = float((exit_ts - entry_ts).total_seconds() / 60.0)
                tag = f"{int(h)}m"
                row[f"return_{tag}_pct"] = ret_exit
                row[f"max_adverse_return_pct_{tag}"] = adv
                row[f"exit_datetime_{tag}"] = pd.Timestamp(exit_ts)
                row[f"hold_minutes_{tag}"] = hold_m
                row[f"premium_points_delta_{tag}"] = float(points_path.loc[exit_ts])
                row[f"pnl_rupees_{tag}"] = float(points_path.loc[exit_ts]) * LOT_SIZE

            if complete:
                rows.append(row)
    return rows


def trading_days_in_quarter(year: int, quarter: int) -> list[pd.Timestamp]:
    cal = calendar_combine_path(year, quarter)
    if cal.exists():
        df = pd.read_parquet(cal, columns=["Datetime"], engine="pyarrow")
        days = sorted(pd.to_datetime(df["Datetime"]).dt.normalize().unique())
        return [pd.Timestamp(d) for d in days]
    path = processed_path(year)
    if not path.exists():
        return []
    m0, m1 = _quarter_month_range(quarter)
    start = pd.Timestamp(year=year, month=m0, day=1)
    end = (pd.Timestamp(year=year, month=m1, day=1) + pd.offsets.MonthEnd(0)) + pd.Timedelta(days=1)
    df = pd.read_parquet(
        path,
        engine="pyarrow",
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=["Datetime"],
    )
    if df.empty:
        return []
    days = sorted(pd.to_datetime(df["Datetime"]).dt.normalize().unique())
    return [pd.Timestamp(d) for d in days]


def build_quarter(year: int, quarter: int) -> pd.DataFrame | None:
    if not processed_path(year).exists():
        print(f"  SKIP missing processed options: {processed_path(year).name}")
        return None
    days = trading_days_in_quarter(year, quarter)
    if not days:
        print(f"  SKIP no trading days for {year} Q{quarter}")
        return None

    horizons = active_horizons()
    print(
        f"  days: {len(days)} | entry {ENTRY_START.strftime('%H:%M')}->"
        f"{ENTRY_END.strftime('%H:%M')} every {SIGNAL_INTERVAL_MIN}m | "
        f"horizons={list(horizons)}m | session_end={SESSION_END} | "
        f"direct_eod_if_remaining_lt={EOD_DIRECT_REMAINING_LT_MIN}m"
    )
    all_rows: list[dict] = []
    month_days = 0
    month_pairs = 0
    month_labelled = 0
    month_skip = 0
    cur_month: tuple[int, int] | None = None

    def _flush_month(ym: tuple[int, int] | None) -> None:
        if ym is None:
            return
        y_m, m_m = ym
        print(
            f"    {y_m}-{m_m:02d}: days={month_days} | "
            f"pairs={month_pairs:,} -> labelled={month_labelled:,}"
            + (f" | skipped={month_skip}" if month_skip else "")
        )

    for day in days:
        day_ts = pd.Timestamp(day)
        ym = (int(day_ts.year), int(day_ts.month))
        if cur_month is None:
            cur_month = ym
        elif ym != cur_month:
            _flush_month(cur_month)
            cur_month = ym
            month_days = 0
            month_pairs = 0
            month_labelled = 0
            month_skip = 0

        day_opt = load_options_day(year, day_ts)
        if day_opt.empty:
            month_skip += 1
            continue
        day_pairs = build_pairs_for_day(day_opt, day_ts)
        if day_pairs.empty:
            month_skip += 1
            continue
        day_rows = simulate_pair_paths_for_day(day_pairs, day_opt)
        month_days += 1
        month_pairs += len(day_pairs)
        month_labelled += len(day_rows)
        all_rows.extend(day_rows)
        del day_opt, day_pairs, day_rows
        gc.collect()

    _flush_month(cur_month)

    if not all_rows:
        print("  no labelled rows")
        return None

    out = pd.DataFrame(all_rows)
    out = out.sort_values(JOIN_KEYS).reset_index(drop=True)
    t = out["Datetime"].dt.time
    mean_bits = []
    for h in horizons[:4]:
        col = f"return_{int(h)}m_pct"
        if col in out.columns:
            mean_bits.append(f"ret{int(h)} mean={out[col].mean():+.4f}%")
    print(
        f"  result: {len(out):,} | clocks {t.min()}->{t.max()} | "
        + (" | ".join(mean_bits) if mean_bits else "ok")
    )

    # Sanity: late clocks with remaining < 2h → all horizon exits identical at session end
    direct = out.loc[out["direct_eod"] == True]  # noqa: E712
    if len(direct):
        exit_cols = [f"exit_datetime_{int(h)}m" for h in horizons if f"exit_datetime_{int(h)}m" in direct.columns]
        if len(exit_cols) >= 2:
            same = pd.Series(True, index=direct.index)
            base = direct[exit_cols[0]]
            for c in exit_cols[1:]:
                same &= direct[c] == base
            print(
                f"  sanity direct_eod (<{EOD_DIRECT_REMAINING_LT_MIN}m to {SESSION_END.strftime('%H:%M')}): "
                f"{int(same.sum())}/{len(direct)} rows share identical exits across horizons"
            )
    end_rows = out.loc[out["Datetime"].dt.time == ENTRY_END]
    if len(end_rows) and len(horizons) >= 2:
        c0 = f"exit_datetime_{int(horizons[0])}m"
        c1 = f"exit_datetime_{int(horizons[1])}m"
        same = end_rows[c0] == end_rows[c1]
        print(
            f"  sanity @{ENTRY_END.strftime('%H:%M')}: "
            f"{int(same.sum())}/{len(end_rows)} rows share identical "
            f"{int(horizons[0])}/{int(horizons[1])} exits"
        )
    return out
