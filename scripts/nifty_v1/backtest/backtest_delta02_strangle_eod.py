"""
Delta-0.20 short strangle backtest (minute options + greeks).

Rules
-----
- Universe: ``data/features/v1/nifty/NIFTY_OPTION_PROCESSED_{year}.parquet``
  (1m Option_Close + Delta / greeks).
- Each session: trade **nearest expiry only** (soonest ExpiryDate on/after the
  session date). Short strangle PE/CE with |Delta| *closest to*
  TARGET_ABS_DELTA (default 0.20; approximate).
- Entry window: 09:45 -> 15:15 (first minute both legs exist).
- Hold until 15:15 unless stop-loss:
  both PE and CE mid prices have risen >= STOP_LOSS_PCT (default 30%)
  vs their entry prices (short premium adverse move on *both* legs).
- Per-trade return % (after 0.5%/leg entry+exit slippage, same as baseline_940_w7_sim):
      ((PE_entry - PE_exit) + (CE_entry - CE_exit)) * LOT_SIZE / CAPITAL_BASE * 100

Usage
-----
    python backtest_delta02_strangle_eod.py --start-year 2024 --end-year 2024
    python backtest_delta02_strangle_eod.py --start-year 2024 --end-year 2025 --sl-pct 30
"""
from __future__ import annotations

import argparse
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

from baseline_940_w7_sim import add_atm_offset

REPO_DIR = Path(__file__).resolve().parents[4]
FEATURES_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
OUT_ROOT = REPO_DIR / "data" / "backtest" / "v1" / "nifty" / "delta02_strangle_eod"

ENTRY_TIME = dt_time(9, 45)
SESSION_END = dt_time(15, 15)
TARGET_ABS_DELTA = 0.20
STOP_LOSS_PCT = 30.0  # both legs must rise this % vs entry
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
MAX_DTE_DAYS = 10.0  # sanity cap; selection is always the single nearest expiry
# Conservative live-style costs (mid bar — not bid/ask); same as baseline_940_w7_sim.py
SLIPPAGE_ENTRY_PCT = 0.5  # per leg; short entry receives less premium
SLIPPAGE_EXIT_PCT = 0.5   # per leg; buyback exit pays more

READ_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE_PE",
    "Option_Close",
    "Spot_Close",
    "Spot_Close_Rounded",
    "Delta",
    "IV",
    "OpenInterest",
    "TimeToExpiry",
]


def processed_path(features_dir: Path, year: int) -> Path:
    return features_dir / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def _time_ge(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() >= t


def _time_le(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() <= t


def load_option_day(features_dir: Path, trade_date: pd.Timestamp) -> pd.DataFrame:
    path = processed_path(features_dir, int(trade_date.year))
    if not path.is_file():
        return pd.DataFrame()
    start = pd.Timestamp(trade_date).normalize()
    end = start + pd.Timedelta(days=1)
    import pyarrow.parquet as pq

    available = set(pq.read_schema(path).names)
    cols = [c for c in READ_COLS if c in available]
    df = pd.read_parquet(
        path,
        engine="pyarrow",
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=cols,
    )
    if df.empty:
        return df
    df = df.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Delta"] = pd.to_numeric(df["Delta"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    if "Spot_Close_Rounded" in df.columns:
        df["Spot_Close_Rounded"] = pd.to_numeric(df["Spot_Close_Rounded"], errors="coerce")
    if "TimeToExpiry" in df.columns:
        df["TimeToExpiry"] = pd.to_numeric(df["TimeToExpiry"], errors="coerce")
    df = df.loc[df["Option_Close"].fillna(0) > 0].copy()
    df["_exp_norm"] = df["ExpiryDate"].dt.normalize()
    df = add_atm_offset(df)
    return df.sort_values(["Datetime", "CE_PE", "ExpiryDate", "StrikePrice"])


def trading_dates_for_years(
    features_dir: Path,
    start_year: int,
    end_year: int,
    *,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    import pyarrow.compute as pc
    import pyarrow.dataset as ds

    dates: list[pd.Timestamp] = []
    lo = pd.Timestamp(start_date).normalize() if start_date is not None else None
    hi = pd.Timestamp(end_date).normalize() if end_date is not None else None
    for year in range(int(start_year), int(end_year) + 1):
        path = processed_path(features_dir, year)
        if not path.is_file():
            print(f"  warn: missing {path.name}")
            continue
        dataset = ds.dataset(path, format="parquet")
        table = dataset.to_table(columns=["Datetime"])
        days = pc.unique(pc.floor_temporal(table["Datetime"], unit="day"))
        for d in days.to_pylist():
            td = pd.Timestamp(d).normalize()
            if td.weekday() >= 5:
                continue
            if lo is not None and td < lo:
                continue
            if hi is not None and td > hi:
                continue
            dates.append(td)
    return sorted(set(dates))


def select_near_expiry(minute_df: pd.DataFrame, trade_date: pd.Timestamp) -> pd.Timestamp | None:
    """Single nearest expiry on/after trade_date (nearest-only policy)."""
    trade_day = pd.Timestamp(trade_date).normalize()
    sub = minute_df.dropna(subset=["_exp_norm"]).copy()
    if sub.empty:
        return None
    rows = []
    for exp, g in sub.groupby("_exp_norm"):
        exp_ts = pd.Timestamp(exp).normalize()
        dte = float((exp_ts - trade_day).days)
        if dte < 0:
            continue
        if MAX_DTE_DAYS is not None and dte > float(MAX_DTE_DAYS):
            continue
        tte = float("nan")
        if "TimeToExpiry" in g.columns:
            tte = float(pd.to_numeric(g["TimeToExpiry"], errors="coerce").min())
            if np.isfinite(tte) and tte <= 0:
                continue
        rows.append({"_exp_norm": exp_ts, "dte": dte, "tte": tte, "n": len(g)})
    if not rows:
        return None
    by_exp = pd.DataFrame(rows)
    # Prefer smallest TimeToExpiry when present, else smallest calendar DTE
    if by_exp["tte"].notna().any():
        by_exp = by_exp.sort_values(["tte", "dte", "_exp_norm"], na_position="last")
    else:
        by_exp = by_exp.sort_values(["dte", "_exp_norm"])
    return pd.Timestamp(by_exp.iloc[0]["_exp_norm"])


def filter_nearest_expiry(df: pd.DataFrame, expiry: pd.Timestamp) -> pd.DataFrame:
    """Keep only the chosen nearest-expiry contracts."""
    exp = pd.Timestamp(expiry).normalize()
    return df.loc[df["_exp_norm"] == exp].copy()


def pick_delta_leg(
    minute_df: pd.DataFrame,
    leg: str,
    expiry: pd.Timestamp,
    target_abs_delta: float,
) -> pd.Series | None:
    """Pick strike whose Delta is closest to +/- target (approximate |Delta|)."""
    target = -float(target_abs_delta) if leg == "PE" else float(target_abs_delta)
    exp = pd.Timestamp(expiry).normalize()
    sub = minute_df.loc[
        (minute_df["CE_PE"] == leg)
        & (minute_df["_exp_norm"] == exp)
        & minute_df["Delta"].notna()
        & (minute_df["Option_Close"] > 0)
    ]
    if sub.empty:
        return None
    # Prefer correct sign (PE negative, CE positive)
    if leg == "PE":
        signed = sub.loc[sub["Delta"] < 0]
    else:
        signed = sub.loc[sub["Delta"] > 0]
    use = signed if not signed.empty else sub
    idx = (use["Delta"] - target).abs().idxmin()
    return use.loc[idx]


def price_at(
    minute_df: pd.DataFrame,
    leg: str,
    expiry: pd.Timestamp,
    strike: float,
) -> float:
    exp = pd.Timestamp(expiry).normalize()
    sub = minute_df.loc[
        (minute_df["CE_PE"] == leg)
        & (minute_df["_exp_norm"] == exp)
        & (minute_df["StrikePrice"].astype(float) == float(strike))
    ]
    if sub.empty:
        return float("nan")
    return float(sub.iloc[0]["Option_Close"])


def return_pct_from_points(premium_points_delta: float) -> float:
    """(Σ Δpts) * lot / capital * 100."""
    return float(premium_points_delta) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def _entry_px_live(raw_px: float) -> float:
    """Short entry fill: receive less than mid."""
    return float(raw_px) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)


def _exit_px_live(raw_px: float) -> float:
    """Short exit fill (buyback): pay more than mid."""
    return float(raw_px) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)


def simulate_day(
    day_df: pd.DataFrame,
    trade_date: pd.Timestamp,
    *,
    target_abs_delta: float,
    stop_loss_pct: float,
) -> dict:
    empty = {
        "trade_date": trade_date.date(),
        "traded": False,
        "skip_reason": "no_option_rows",
        "expiry_mode": "nearest",
    }
    if day_df.empty:
        return empty

    minutes = sorted(day_df["Datetime"].unique())
    entry_minutes = [
        m
        for m in minutes
        if _time_ge(pd.Timestamp(m), ENTRY_TIME) and _time_le(pd.Timestamp(m), SESSION_END)
    ]
    if not entry_minutes:
        return {**empty, "skip_reason": "no_entry_window"}

    # Lock nearest expiry from the first entry-window minute that has listed options
    expiry = None
    for m in entry_minutes:
        mdf0 = day_df.loc[day_df["Datetime"] == m]
        expiry = select_near_expiry(mdf0, trade_date)
        if expiry is not None:
            break
    if expiry is None:
        return {**empty, "skip_reason": "no_nearest_expiry"}

    # Restrict the entire session to nearest expiry only
    day_near = filter_nearest_expiry(day_df, expiry)
    if day_near.empty:
        return {**empty, "skip_reason": "no_nearest_expiry_rows"}
    dte_days = float((pd.Timestamp(expiry).normalize() - pd.Timestamp(trade_date).normalize()).days)

    minutes = sorted(day_near["Datetime"].unique())
    entry_minutes = [
        m
        for m in minutes
        if _time_ge(pd.Timestamp(m), ENTRY_TIME) and _time_le(pd.Timestamp(m), SESSION_END)
    ]

    pe_row = ce_row = None
    entry_ts = None
    for m in entry_minutes:
        mdf = day_near.loc[day_near["Datetime"] == m]
        pe = pick_delta_leg(mdf, "PE", expiry, target_abs_delta)
        ce = pick_delta_leg(mdf, "CE", expiry, target_abs_delta)
        if pe is None or ce is None:
            continue
        pe_row, ce_row, entry_ts = pe, ce, pd.Timestamp(m)
        break

    if pe_row is None or ce_row is None or entry_ts is None:
        return {
            **empty,
            "skip_reason": "no_delta_legs",
            "expiry": pd.Timestamp(expiry).date(),
            "dte_days": dte_days,
        }

    pe_strike = float(pe_row["StrikePrice"])
    ce_strike = float(ce_row["StrikePrice"])
    pe_entry_mid = float(pe_row["Option_Close"])
    ce_entry_mid = float(ce_row["Option_Close"])
    pe_entry = _entry_px_live(pe_entry_mid)
    ce_entry = _entry_px_live(ce_entry_mid)
    pe_delta = float(pe_row["Delta"])
    ce_delta = float(ce_row["Delta"])
    spot_entry = float(pe_row.get("Spot_Close", ce_row.get("Spot_Close", np.nan)))
    pe_atm_offset = int(pe_row["ATM_Offset"])
    ce_atm_offset = int(ce_row["ATM_Offset"])
    pe_wing = abs(pe_atm_offset)
    ce_wing = abs(ce_atm_offset)
    wing_offset = int(round(float(np.median([pe_wing, ce_wing]))))

    # SL signal on raw mids; PnL uses slipped fills
    pe_sl = pe_entry_mid * (1.0 + stop_loss_pct / 100.0)
    ce_sl = ce_entry_mid * (1.0 + stop_loss_pct / 100.0)

    hold_minutes = [
        m
        for m in minutes
        if pd.Timestamp(m) > entry_ts and _time_le(pd.Timestamp(m), SESSION_END)
    ]
    exit_ts = None
    exit_reason = "eod"
    pe_exit_mid = ce_exit_mid = float("nan")
    spot_exit = float("nan")

    for m in hold_minutes:
        mdf = day_near.loc[day_near["Datetime"] == m]
        pe_px = price_at(mdf, "PE", expiry, pe_strike)
        ce_px = price_at(mdf, "CE", expiry, ce_strike)
        if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
            continue
        pe_exit_mid, ce_exit_mid = pe_px, ce_px
        spot_exit = float(mdf["Spot_Close"].iloc[0]) if "Spot_Close" in mdf.columns else np.nan
        exit_ts = pd.Timestamp(m)
        # SL when *both* legs have risen >= stop_loss_pct
        if pe_px >= pe_sl and ce_px >= ce_sl:
            exit_reason = "stop_loss"
            break
        if _time_ge(pd.Timestamp(m), SESSION_END):
            exit_reason = "eod"
            break

    if exit_ts is None or not (np.isfinite(pe_exit_mid) and np.isfinite(ce_exit_mid)):
        return {
            "trade_date": trade_date.date(),
            "traded": False,
            "skip_reason": "no_exit_prices",
            "expiry_mode": "nearest",
            "entry_datetime": entry_ts,
            "expiry": pd.Timestamp(expiry).date(),
            "dte_days": dte_days,
            "pe_strike": pe_strike,
            "ce_strike": ce_strike,
        }

    pe_exit = _exit_px_live(pe_exit_mid)
    ce_exit = _exit_px_live(ce_exit_mid)
    points_delta = (pe_entry - pe_exit) + (ce_entry - ce_exit)
    ret_pct = return_pct_from_points(points_delta)
    hold_mins = (exit_ts - entry_ts).total_seconds() / 60.0

    return {
        "trade_date": trade_date.date(),
        "traded": True,
        "skip_reason": "",
        "expiry_mode": "nearest",
        "entry_datetime": entry_ts,
        "exit_datetime": exit_ts,
        "exit_reason": exit_reason,
        "hold_mins": hold_mins,
        "expiry": pd.Timestamp(expiry).date(),
        "dte_days": dte_days,
        "spot_entry": spot_entry,
        "spot_exit": spot_exit,
        "pe_strike": pe_strike,
        "ce_strike": ce_strike,
        "pe_atm_offset": pe_atm_offset,
        "ce_atm_offset": ce_atm_offset,
        "pe_wing": pe_wing,
        "ce_wing": ce_wing,
        "wing_offset": wing_offset,
        "pe_delta_entry": pe_delta,
        "ce_delta_entry": ce_delta,
        "pe_entry_mid": pe_entry_mid,
        "ce_entry_mid": ce_entry_mid,
        "pe_entry": pe_entry,
        "ce_entry": ce_entry,
        "pe_exit_mid": pe_exit_mid,
        "ce_exit_mid": ce_exit_mid,
        "pe_exit": pe_exit,
        "ce_exit": ce_exit,
        "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
        "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
        "pe_sl_level": pe_sl,
        "ce_sl_level": ce_sl,
        "entry_credit_pts": pe_entry + ce_entry,
        "exit_debit_pts": pe_exit + ce_exit,
        "premium_points_delta": points_delta,
        "pnl_rupees": points_delta * LOT_SIZE,
        "return_pct": ret_pct,
        "lot_size": LOT_SIZE,
        "capital_base": CAPITAL_BASE,
        "target_abs_delta": target_abs_delta,
        "stop_loss_pct": stop_loss_pct,
    }


ENTRY_TIME_BUCKET_MINUTES = 30  # e.g. 09:30-10:00, 10:00-10:30


def _hhmm_from_minutes(m: int) -> str:
    m = int(m) % (24 * 60)
    return f"{m // 60:02d}:{m % 60:02d}"


def entry_time_bucket(ts: pd.Timestamp, *, bucket_minutes: int = ENTRY_TIME_BUCKET_MINUTES) -> str:
    """Clock-aligned bucket label, e.g. 09:45 -> '09:30-10:00' with 30m buckets."""
    t = pd.Timestamp(ts)
    mins = t.hour * 60 + t.minute
    start = (mins // int(bucket_minutes)) * int(bucket_minutes)
    end = start + int(bucket_minutes)
    return f"{_hhmm_from_minutes(start)}-{_hhmm_from_minutes(end)}"


def summarize_entry_time_distribution(
    trades: pd.DataFrame,
    *,
    bucket_minutes: int = ENTRY_TIME_BUCKET_MINUTES,
) -> pd.DataFrame:
    """Count trades and PnL stats by entry-time bucket."""
    if trades.empty or "entry_datetime" not in trades.columns:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_datetime"] = pd.to_datetime(t["entry_datetime"])
    t["entry_time"] = t["entry_datetime"].dt.strftime("%H:%M")
    t["entry_time_bucket"] = t["entry_datetime"].map(
        lambda ts: entry_time_bucket(ts, bucket_minutes=bucket_minutes)
    )
    n_total = len(t)
    g = t.groupby("entry_time_bucket", sort=True)
    out = g.agg(
        n_trades=("return_pct", "count"),
        pct_trades=("return_pct", "count"),
        win_rate_pct=("return_pct", lambda s: 100.0 * (s > 0).mean()),
        avg_return_pct=("return_pct", "mean"),
        return_pct=("return_pct", "sum"),
        pnl_rupees=("pnl_rupees", "sum"),
        sl_pct=("exit_reason", lambda s: 100.0 * (s == "stop_loss").mean()),
        eod_pct=("exit_reason", lambda s: 100.0 * (s == "eod").mean()),
    ).reset_index()
    out["pct_trades"] = 100.0 * out["pct_trades"] / n_total
    return out


def _atm_offsets_from_legs(
    minute_df: pd.DataFrame,
    expiry: pd.Timestamp,
    pe_strike: float,
    ce_strike: float,
) -> dict[str, int] | None:
    exp = pd.Timestamp(expiry).normalize()
    pe = minute_df.loc[
        (minute_df["CE_PE"] == "PE")
        & (minute_df["_exp_norm"] == exp)
        & (minute_df["StrikePrice"].astype(float) == float(pe_strike))
    ]
    ce = minute_df.loc[
        (minute_df["CE_PE"] == "CE")
        & (minute_df["_exp_norm"] == exp)
        & (minute_df["StrikePrice"].astype(float) == float(ce_strike))
    ]
    if pe.empty or ce.empty or "ATM_Offset" not in minute_df.columns:
        return None
    pe_off = int(pe.iloc[0]["ATM_Offset"])
    ce_off = int(ce.iloc[0]["ATM_Offset"])
    pe_wing = abs(pe_off)
    ce_wing = abs(ce_off)
    return {
        "pe_atm_offset": pe_off,
        "ce_atm_offset": ce_off,
        "pe_wing": pe_wing,
        "ce_wing": ce_wing,
        "wing_offset": int(round(float(np.median([pe_wing, ce_wing])))),
    }


def enrich_trades_atm_offsets(
    trades: pd.DataFrame,
    features_dir: Path,
) -> pd.DataFrame:
    """Fill ATM offset columns from strikes when missing (e.g. stale notebook trades)."""
    if trades.empty:
        return trades
    out = trades.copy()
    for c in ("pe_atm_offset", "ce_atm_offset", "pe_wing", "ce_wing", "wing_offset"):
        if c not in out.columns:
            out[c] = np.nan

    if "pe_atm_offset" in out.columns:
        mask = out["pe_wing"].isna() & out["pe_atm_offset"].notna()
        out.loc[mask, "pe_wing"] = out.loc[mask, "pe_atm_offset"].abs()
    if "ce_atm_offset" in out.columns:
        mask = out["ce_wing"].isna() & out["ce_atm_offset"].notna()
        out.loc[mask, "ce_wing"] = out.loc[mask, "ce_atm_offset"].abs()
    mask = out["wing_offset"].isna() & out["pe_wing"].notna() & out["ce_wing"].notna()
    if mask.any():
        out.loc[mask, "wing_offset"] = [
            int(round(float(np.median([p, c]))))
            for p, c in zip(out.loc[mask, "pe_wing"], out.loc[mask, "ce_wing"], strict=True)
        ]

    need = out["wing_offset"].isna()
    if not need.any():
        return out

    needed_cols = {"trade_date", "entry_datetime", "expiry", "pe_strike", "ce_strike"}
    if not needed_cols.issubset(out.columns):
        return out

    day_cache: dict[int, pd.DataFrame] = {}
    for idx in out.index[need]:
        row = out.loc[idx]
        td = pd.Timestamp(row["trade_date"]).normalize()
        cache_key = int(td.value)
        if cache_key not in day_cache:
            day_cache[cache_key] = load_option_day(features_dir, td)
        day = day_cache[cache_key]
        if day.empty:
            continue
        entry_ts = pd.Timestamp(row["entry_datetime"])
        mdf = day.loc[day["Datetime"] == entry_ts]
        if mdf.empty:
            continue
        offs = _atm_offsets_from_legs(mdf, row["expiry"], row["pe_strike"], row["ce_strike"])
        if offs is None:
            continue
        for k, v in offs.items():
            out.at[idx, k] = v
    return out


def summarize_atm_offset_win_loss(
    trades: pd.DataFrame,
    *,
    offset_col: str,
) -> pd.DataFrame:
    """Win vs loss counts by absolute ATM offset (1, 2, 3, 4, ...)."""
    if trades.empty or offset_col not in trades.columns:
        return pd.DataFrame()
    t = trades.copy()
    t["is_win"] = t["return_pct"] > 0
    t[offset_col] = pd.to_numeric(t[offset_col], errors="coerce")
    t = t.dropna(subset=[offset_col])
    if t.empty:
        return pd.DataFrame()
    t[offset_col] = t[offset_col].astype(int)
    n_total = len(t)
    rows: list[dict] = []
    for off, g in t.groupby(offset_col, sort=True):
        n_win = int(g["is_win"].sum())
        n_loss = int(len(g) - n_win)
        rows.append(
            {
                "atm_offset": int(off),
                "n_win": n_win,
                "n_loss": n_loss,
                "n_trades": len(g),
                "pct_wins": 100.0 * n_win / len(g),
                "pct_losses": 100.0 * n_loss / len(g),
                "pct_of_trades": 100.0 * len(g) / n_total,
                "win_rate_pct": 100.0 * n_win / len(g),
                "avg_return_pct": float(g["return_pct"].mean()),
            }
        )
    return pd.DataFrame(rows)


def summarize_atm_offset_distributions(
    trades: pd.DataFrame,
    *,
    features_dir: Path | None = None,
) -> dict[str, pd.DataFrame]:
    """PE / CE / median-wing ATM offset win-loss tables."""
    t = trades
    if features_dir is not None:
        t = enrich_trades_atm_offsets(trades, features_dir)
    return {
        "wing_median": summarize_atm_offset_win_loss(t, offset_col="wing_offset"),
        "pe": summarize_atm_offset_win_loss(t, offset_col="pe_wing"),
        "ce": summarize_atm_offset_win_loss(t, offset_col="ce_wing"),
    }


def atm_offset_distribution_long(trades: pd.DataFrame) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    for leg, col in (
        ("wing_median", "wing_offset"),
        ("PE", "pe_wing"),
        ("CE", "ce_wing"),
    ):
        d = summarize_atm_offset_win_loss(trades, offset_col=col)
        if d.empty:
            continue
        d = d.copy()
        d["leg"] = leg
        parts.append(d)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def _period_summary(trades: pd.DataFrame, period: str) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    g = trades.groupby(period, sort=True)
    out = g.agg(
        n_trades=("return_pct", "count"),
        win_rate_pct=("return_pct", lambda s: 100.0 * (s > 0).mean()),
        return_pct=("return_pct", "sum"),
        avg_return_pct=("return_pct", "mean"),
        pnl_rupees=("pnl_rupees", "sum"),
        sl_pct=("exit_reason", lambda s: 100.0 * (s == "stop_loss").mean()),
        eod_pct=("exit_reason", lambda s: 100.0 * (s == "eod").mean()),
    ).reset_index()
    out["cum_return_pct"] = out["return_pct"].cumsum()
    return out


def print_trade(tr: dict, i: int, n: int) -> None:
    print(
        f"  trade {i}/{n}: date={tr['trade_date']} "
        f"entry={pd.Timestamp(tr['entry_datetime']).strftime('%H:%M')} "
        f"exit={pd.Timestamp(tr['exit_datetime']).strftime('%H:%M')} "
        f"reason={tr['exit_reason']} "
        f"PE {int(tr['pe_strike'])} d={tr['pe_delta_entry']:+.3f} "
        f"{tr['pe_entry']:.2f}->{tr['pe_exit']:.2f} | "
        f"CE {int(tr['ce_strike'])} d={tr['ce_delta_entry']:+.3f} "
        f"{tr['ce_entry']:.2f}->{tr['ce_exit']:.2f} | "
        f"dPts={tr['premium_points_delta']:+.2f} "
        f"pnlRs={tr['pnl_rupees']:+,.0f} "
        f"ret={tr['return_pct']:+.4f}% "
        f"hold={tr['hold_mins']:.0f}m"
    )


def run_backtest(
    *,
    start_year: int,
    end_year: int,
    features_dir: Path,
    out_dir: Path,
    target_abs_delta: float,
    stop_loss_pct: float,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
) -> pd.DataFrame:
    print("=" * 72)
    print("Delta ~0.20 short strangle EOD backtest | nearest expiry ONLY")
    range_s = f"years {start_year}-{end_year}"
    if start_date is not None or end_date is not None:
        range_s += (
            f" | dates {start_date.date() if start_date is not None else '...'}"
            f"->{end_date.date() if end_date is not None else '...'}"
        )
    print(
        f"  {range_s} | entry {ENTRY_TIME.strftime('%H:%M')}-"
        f"{SESSION_END.strftime('%H:%M')} | SL both legs +{stop_loss_pct:.0f}% | "
        f"lot={LOT_SIZE} | capital={CAPITAL_BASE:,.0f} | expiry=nearest | "
        f"slip {SLIPPAGE_ENTRY_PCT}/{SLIPPAGE_EXIT_PCT}%/leg"
    )
    print(
        f"  return% = (PE_entry-PE_exit + CE_entry-CE_exit) * {LOT_SIZE} / "
        f"{CAPITAL_BASE:.0f} * 100  (fills after entry/exit slippage)"
    )
    print("=" * 72)

    dates = trading_dates_for_years(
        features_dir,
        start_year,
        end_year,
        start_date=start_date,
        end_date=end_date,
    )
    print(f"sessions: {len(dates)}")
    if not dates:
        return pd.DataFrame()

    rows: list[dict] = []
    for i, td in enumerate(dates, start=1):
        day = load_option_day(features_dir, td)
        res = simulate_day(
            day,
            td,
            target_abs_delta=target_abs_delta,
            stop_loss_pct=stop_loss_pct,
        )
        rows.append(res)
        if i % 50 == 0 or i == len(dates):
            n_ok = sum(1 for r in rows if r.get("traded"))
            print(f"  scanned {i}/{len(dates)} days | traded={n_ok}")

    all_df = pd.DataFrame(rows)
    trades = all_df.loc[all_df["traded"] == True].copy() if len(all_df) else all_df
    if trades.empty:
        print("No trades.")
        out_dir.mkdir(parents=True, exist_ok=True)
        all_df.to_csv(out_dir / f"all_rows_{start_year}_{end_year}.csv", index=False)
        return all_df

    trades["entry_datetime"] = pd.to_datetime(trades["entry_datetime"])
    trades["exit_datetime"] = pd.to_datetime(trades["exit_datetime"])
    trades["trade_date"] = pd.to_datetime(trades["trade_date"])
    trades["year"] = trades["trade_date"].dt.year
    trades["year_month"] = trades["trade_date"].dt.to_period("M").astype(str)
    # ISO week Monday key
    trades["week_start"] = (
        trades["trade_date"] - pd.to_timedelta(trades["trade_date"].dt.weekday, unit="D")
    ).dt.strftime("%Y-%m-%d")
    trades["cum_return_pct"] = trades["return_pct"].cumsum()
    trades["entry_time"] = trades["entry_datetime"].dt.strftime("%H:%M")
    trades["entry_time_bucket"] = trades["entry_datetime"].map(entry_time_bucket)

    print("\n--- Per-trade ---")
    n = len(trades)
    for i, (_, tr) in enumerate(trades.iterrows(), start=1):
        print_trade(tr.to_dict(), i, n)

    entry_dist = summarize_entry_time_distribution(trades)
    print(f"\n--- Entry time distribution ({ENTRY_TIME_BUCKET_MINUTES}m buckets) ---")
    if entry_dist.empty:
        print("  (no trades)")
    else:
        print(
            entry_dist.to_string(
                index=False,
                formatters={
                    "pct_trades": "{:.1f}".format,
                    "win_rate_pct": "{:.1f}".format,
                    "avg_return_pct": "{:+.4f}".format,
                    "return_pct": "{:+.4f}".format,
                    "sl_pct": "{:.1f}".format,
                    "eod_pct": "{:.1f}".format,
                },
            )
        )
        top_mins = trades["entry_time"].value_counts().head(8)
        print("\n  Top entry minutes:")
        for minute, cnt in top_mins.items():
            print(f"    {minute}: {cnt} trades ({100.0 * cnt / n:.1f}%)")

    trades = enrich_trades_atm_offsets(trades, features_dir)
    atm_dist = summarize_atm_offset_distributions(trades)
    print("\n--- ATM offset win/loss (median wing |offset|) ---")
    if atm_dist["wing_median"].empty:
        print("  (no trades)")
    else:
        print(
            atm_dist["wing_median"].to_string(
                index=False,
                formatters={
                    "pct_wins": "{:.1f}".format,
                    "pct_losses": "{:.1f}".format,
                    "pct_of_trades": "{:.1f}".format,
                    "win_rate_pct": "{:.1f}".format,
                    "avg_return_pct": "{:+.4f}".format,
                },
            )
        )
    print("\n--- ATM offset win/loss (PE |offset|) ---")
    if not atm_dist["pe"].empty:
        print(
            atm_dist["pe"].to_string(
                index=False,
                formatters={
                    "pct_wins": "{:.1f}".format,
                    "pct_losses": "{:.1f}".format,
                    "pct_of_trades": "{:.1f}".format,
                    "win_rate_pct": "{:.1f}".format,
                    "avg_return_pct": "{:+.4f}".format,
                },
            )
        )
    print("\n--- ATM offset win/loss (CE |offset|) ---")
    if not atm_dist["ce"].empty:
        print(
            atm_dist["ce"].to_string(
                index=False,
                formatters={
                    "pct_wins": "{:.1f}".format,
                    "pct_losses": "{:.1f}".format,
                    "pct_of_trades": "{:.1f}".format,
                    "win_rate_pct": "{:.1f}".format,
                    "avg_return_pct": "{:+.4f}".format,
                },
            )
        )

    weekly = _period_summary(trades, "week_start")
    monthly = _period_summary(trades, "year_month")
    yearly = _period_summary(trades, "year")

    print("\n--- Weekly summary ---")
    print(
        weekly.to_string(
            index=False,
            formatters={
                "return_pct": "{:+.4f}".format,
                "avg_return_pct": "{:+.4f}".format,
                "cum_return_pct": "{:+.4f}".format,
                "win_rate_pct": "{:.1f}".format,
            },
        )
    )

    print("\n--- Monthly summary ---")
    print(
        monthly.to_string(
            index=False,
            formatters={
                "return_pct": "{:+.4f}".format,
                "avg_return_pct": "{:+.4f}".format,
                "cum_return_pct": "{:+.4f}".format,
                "win_rate_pct": "{:.1f}".format,
            },
        )
    )

    print("\n--- Yearly summary ---")
    print(
        yearly.to_string(
            index=False,
            formatters={
                "return_pct": "{:+.4f}".format,
                "avg_return_pct": "{:+.4f}".format,
                "cum_return_pct": "{:+.4f}".format,
                "win_rate_pct": "{:.1f}".format,
            },
        )
    )

    total_ret = float(trades["return_pct"].sum())
    print("\n--- Overall ---")
    print(
        f"  trades={n} | win%={(trades['return_pct'] > 0).mean()*100:.1f} | "
        f"SL%={(trades['exit_reason']=='stop_loss').mean()*100:.1f} | "
        f"EOD%={(trades['exit_reason']=='eod').mean()*100:.1f}"
    )
    print(f"  cumulative return% = {total_ret:+.4f}%")
    print(f"  cumulative PnL Rs  = {trades['pnl_rupees'].sum():+,.2f}")
    print(
        f"  (same scale: {total_ret/100.0:+.6f} of capital Rs {CAPITAL_BASE:,.0f})"
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{start_year}_{end_year}_d{target_abs_delta:.2f}_sl{stop_loss_pct:.0f}"
    trades_path = out_dir / f"trades_{tag}.csv"
    weekly_path = out_dir / f"weekly_{tag}.csv"
    monthly_path = out_dir / f"monthly_{tag}.csv"
    yearly_path = out_dir / f"yearly_{tag}.csv"
    entry_dist_path = out_dir / f"entry_time_dist_{tag}.csv"
    atm_offset_dist_path = out_dir / f"atm_offset_dist_{tag}.csv"
    all_path = out_dir / f"all_rows_{tag}.csv"
    trades.to_csv(trades_path, index=False)
    weekly.to_csv(weekly_path, index=False)
    monthly.to_csv(monthly_path, index=False)
    yearly.to_csv(yearly_path, index=False)
    if not entry_dist.empty:
        entry_dist.to_csv(entry_dist_path, index=False)
    atm_offset_long = atm_offset_distribution_long(trades)
    if not atm_offset_long.empty:
        atm_offset_long.to_csv(atm_offset_dist_path, index=False)
    all_df.to_csv(all_path, index=False)
    saved = [trades_path, weekly_path, monthly_path, yearly_path]
    if not entry_dist.empty:
        saved.append(entry_dist_path)
    if not atm_offset_long.empty:
        saved.append(atm_offset_dist_path)
    print("\nSaved:\n  " + "\n  ".join(str(p) for p in saved))
    return trades


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Delta-0.20 short strangle EOD backtest")
    p.add_argument("--start-year", type=int, required=True, help="Inclusive start year")
    p.add_argument("--end-year", type=int, required=True, help="Inclusive end year")
    p.add_argument(
        "--features-dir",
        type=Path,
        default=FEATURES_DIR,
        help="Directory with NIFTY_OPTION_PROCESSED_{year}.parquet",
    )
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--target-abs-delta", type=float, default=TARGET_ABS_DELTA)
    p.add_argument(
        "--sl-pct",
        type=float,
        default=STOP_LOSS_PCT,
        help="Stop when BOTH legs are up this %% vs entry",
    )
    p.add_argument("--start-date", type=str, default=None, help="Optional YYYY-MM-DD")
    p.add_argument("--end-date", type=str, default=None, help="Optional YYYY-MM-DD")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.end_year < args.start_year:
        raise SystemExit("end-year must be >= start-year")
    start_date = pd.Timestamp(args.start_date) if args.start_date else None
    end_date = pd.Timestamp(args.end_date) if args.end_date else None
    run_backtest(
        start_year=args.start_year,
        end_year=args.end_year,
        features_dir=args.features_dir,
        out_dir=args.out_dir,
        target_abs_delta=args.target_abs_delta,
        stop_loss_pct=args.sl_pct,
        start_date=start_date,
        end_date=end_date,
    )


if __name__ == "__main__":
    main()
