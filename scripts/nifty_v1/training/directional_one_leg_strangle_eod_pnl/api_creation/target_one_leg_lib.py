"""Incremental buy-next-nearest target update for one trade date.

Writes/merges into:
  data/features/v1/nifty/target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400/
Same labeling rules as Part A of pipeline_buy_next_nearest_... notebook.
"""
from __future__ import annotations

from datetime import time as dt_time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import REPO_DIR
from processed_options_lib import year_output_path

NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
FILE_STEM = "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400"
SAVE_INTERVAL_MIN = 1

SIDE_MODE = "buy"
LOT_SIZE = 65
SLIPPAGE_ENTRY_PCT = 0.05
SLIPPAGE_EXIT_PCT = 0.05
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(14, 0)
SESSION_END = dt_time(15, 15)
WING_MIN = 0
WING_MAX = 10
HORIZONS: list[tuple[int, str]] = [(10, "10m"), (15, "15m"), (20, "20m"), (30, "30m")]

ENTRY_START_MIN = ENTRY_START.hour * 60 + ENTRY_START.minute
ENTRY_END_MIN = ENTRY_END.hour * 60 + ENTRY_END.minute
EOD_MIN = SESSION_END.hour * 60 + SESSION_END.minute

OPTION_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE_PE",
    "Option_Close",
    "Spot_Close",
]


def target_path(year: int, quarter: int) -> Path:
    return OUT_DIR / f"{FILE_STEM}_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def _minute_stamp(day: pd.Timestamp, minute: int) -> pd.Timestamp:
    return pd.Timestamp(day) + pd.Timedelta(minutes=int(minute))


def _wide(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    use = frame.drop_duplicates(["minute", "StrikePrice"], keep="last")
    wide = use.pivot(index="minute", columns="StrikePrice", values="Option_Close").sort_index()
    wide.columns = wide.columns.astype(float)
    return wide


def _side_arrays(wide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if wide.empty:
        return np.empty(0, dtype=int), np.empty(0, dtype=float), np.empty((0, 0), dtype=float)
    return (
        wide.index.to_numpy(dtype=int),
        wide.columns.to_numpy(dtype=float),
        wide.to_numpy(dtype=float),
    )


def _exit_minute_at_or_before(minutes: np.ndarray, entry_min: int, horizon_min: int) -> int | None:
    target = int(entry_min) + int(horizon_min)
    if target > EOD_MIN:
        target = EOD_MIN
    win = minutes[(minutes > entry_min) & (minutes <= target)]
    if len(win) == 0:
        return None
    return int(win[-1])


def _leg_rows(
    day: pd.Timestamp,
    side: str,
    minutes: np.ndarray,
    strikes: np.ndarray,
    values: np.ndarray,
    entry_min: int,
    strike: float,
    wing_k: int,
    expiry: pd.Timestamp,
    spot: float,
    atm: float,
    step: float,
) -> dict | None:
    if len(minutes) == 0:
        return None
    col_hit = np.flatnonzero(np.isclose(strikes, strike))
    if len(col_hit) == 0:
        return None
    entry_hit = np.flatnonzero(minutes == entry_min)
    if len(entry_hit) == 0:
        return None
    entry_i = int(entry_hit[0])
    col = int(col_hit[0])
    raw0 = float(values[entry_i, col])
    if not (np.isfinite(raw0) and raw0 > 0):
        return None

    entry_px = raw0 * (1.0 + SLIPPAGE_ENTRY_PCT / 100.0)
    if not (np.isfinite(entry_px) and entry_px > 0):
        return None

    row: dict = {
        "Datetime": _minute_stamp(day, entry_min),
        "TradeDate": pd.Timestamp(day),
        "side": side,
        "wing_k": int(wing_k),
        "strike": float(strike),
        "ExpiryDate": pd.Timestamp(expiry),
        "Spot_Close": float(spot),
        "atm_strike": float(atm),
        "strike_step": float(step),
        "entry_premium": float(entry_px),
        "lot_size": LOT_SIZE,
        "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
        "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
        "trade_side": SIDE_MODE,
    }

    min_to_i = {int(m): i for i, m in enumerate(minutes)}
    for hmin, suf in HORIZONS:
        exit_m = _exit_minute_at_or_before(minutes, entry_min, hmin)
        if exit_m is None or exit_m not in min_to_i:
            return None
        raw_x = float(values[min_to_i[exit_m], col])
        if not (np.isfinite(raw_x) and raw_x > 0):
            return None
        exit_px = raw_x * (1.0 - SLIPPAGE_EXIT_PCT / 100.0)
        points = exit_px - entry_px
        ret = float(100.0 * points / entry_px) if entry_px > 0 else float("nan")
        row[f"exit_datetime_{suf}"] = _minute_stamp(day, exit_m)
        row[f"exit_premium_{suf}"] = float(exit_px)
        row[f"premium_points_delta_{suf}"] = float(points)
        row[f"pnl_rupees_{suf}"] = float(points) * float(LOT_SIZE)
        row[f"return_{suf}_pct"] = ret
        row[f"premium_pnl_{suf}_pct"] = ret
    return row


def simulate_day(day: pd.Timestamp, day_opt: pd.DataFrame) -> list[dict]:
    if day_opt.empty:
        return []
    day = pd.Timestamp(day).normalize()
    opt = day_opt.loc[day_opt["ExpiryDate"] >= day]
    if opt.empty:
        return []
    expiries = sorted(pd.to_datetime(opt["ExpiryDate"]).dt.normalize().unique())
    if len(expiries) < 2:
        return []
    next_nearest = pd.Timestamp(expiries[1])
    sub = opt.loc[opt["ExpiryDate"] == next_nearest]
    if sub.empty:
        return []
    pe_w = _wide(sub.loc[sub["CE_PE"] == "PE", ["minute", "StrikePrice", "Option_Close"]])
    ce_w = _wide(sub.loc[sub["CE_PE"] == "CE", ["minute", "StrikePrice", "Option_Close"]])
    pe_m, pe_s, pe_v = _side_arrays(pe_w)
    ce_m, ce_s, ce_v = _side_arrays(ce_w)
    spot = sub.groupby("minute")["Spot_Close"].last()
    entry_minutes = [
        int(m)
        for m in sorted(set(pe_m.tolist()).union(ce_m.tolist()))
        if ENTRY_START_MIN <= int(m) <= ENTRY_END_MIN
    ]
    rows: list[dict] = []
    for entry_min in entry_minutes:
        spot_px = float(spot.get(entry_min, np.nan))
        if not np.isfinite(spot_px):
            continue
        listed: list[float] = []
        for minutes, strikes, values in ((pe_m, pe_s, pe_v), (ce_m, ce_s, ce_v)):
            hit = np.flatnonzero(minutes == entry_min)
            if len(hit) == 0:
                continue
            quote = values[int(hit[0])]
            listed.extend(float(s) for s, px in zip(strikes, quote) if np.isfinite(px) and px > 0)
        if not listed:
            continue
        strikes = np.unique(np.asarray(listed, dtype=float))
        atm = float(strikes[int(np.argmin(np.abs(strikes - spot_px)))])
        step = float(np.median(np.diff(strikes))) if len(strikes) > 1 else 50.0
        if not np.isfinite(step) or step <= 0:
            step = 50.0
        for wing_k in range(WING_MIN, WING_MAX + 1):
            put_row = _leg_rows(
                day, "PE", pe_m, pe_s, pe_v, entry_min, atm - wing_k * step, wing_k,
                next_nearest, spot_px, atm, step,
            )
            call_row = _leg_rows(
                day, "CE", ce_m, ce_s, ce_v, entry_min, atm + wing_k * step, wing_k,
                next_nearest, spot_px, atm, step,
            )
            if put_row is not None:
                rows.append(put_row)
            if call_row is not None:
                rows.append(call_row)
    return rows


def load_trade_day_options(trade_date: pd.Timestamp) -> pd.DataFrame:
    day = pd.Timestamp(trade_date).normalize()
    year = int(day.year)
    fp = year_output_path(year)
    if not fp.exists():
        raise FileNotFoundError(f"PROCESSED missing for {year}: {fp}")
    start = day
    end = day + pd.Timedelta(days=1)
    df = pd.read_parquet(
        fp,
        columns=OPTION_COLS,
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        engine="pyarrow",
    )
    if df.empty:
        return df
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df["StrikePrice"] = df["StrikePrice"].astype(float)
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    df = df.loc[df["Option_Close"] > 0].copy()
    minute = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df = df.loc[(minute >= ENTRY_START_MIN) & (minute <= EOD_MIN)].copy()
    df["minute"] = (df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute).astype(int)
    df["TradeDate"] = df["Datetime"].dt.normalize()
    return df


def latest_processed_trade_date(year: int | None = None) -> pd.Timestamp | None:
    """Latest calendar day present in PROCESSED (session bars)."""
    from processed_options_lib import _parquet_max_datetime, latest_raw_option_year

    y = int(year) if year is not None else latest_raw_option_year()
    if y is None:
        return None
    mx = _parquet_max_datetime(year_output_path(y))
    if mx is None:
        return None
    return pd.Timestamp(mx).normalize()


def trade_date_already_labelled(day: pd.Timestamp, out_pq: Path | None = None) -> bool:
    """True if quarter target already has any rows for this TradeDate."""
    day = pd.Timestamp(day).normalize()
    fp = out_pq or target_path(int(day.year), int((day.month - 1) // 3 + 1))
    if not fp.exists():
        return False
    try:
        existing = pd.read_parquet(fp, columns=["TradeDate"])
    except Exception:
        return False
    if existing.empty:
        return False
    td = pd.to_datetime(existing["TradeDate"]).dt.normalize()
    return bool((td == day).any())


def latest_labelled_trade_date() -> pd.Timestamp | None:
    """Max TradeDate across all quarter target parquets (None if empty/missing)."""
    if not OUT_DIR.is_dir():
        return None
    mx: pd.Timestamp | None = None
    for fp in sorted(OUT_DIR.glob(f"{FILE_STEM}_*_Q*_*.parquet")):
        try:
            s = pd.read_parquet(fp, columns=["TradeDate"])["TradeDate"]
        except Exception:
            continue
        if s.empty:
            continue
        cand = pd.Timestamp(pd.to_datetime(s).max()).normalize()
        if mx is None or cand > mx:
            mx = cand
    return mx


def processed_trade_dates_between(
    start: pd.Timestamp,
    through: pd.Timestamp,
) -> list[pd.Timestamp]:
    """
    Distinct session days in PROCESSED with option bars in [start, through] (inclusive).
    Years spanned by the window are scanned via Datetime-only parquet filters.
    """
    start = pd.Timestamp(start).normalize()
    through = pd.Timestamp(through).normalize()
    if through < start:
        return []
    days: set[pd.Timestamp] = set()
    for year in range(int(start.year), int(through.year) + 1):
        fp = year_output_path(year)
        if not fp.exists():
            continue
        win_start = max(start, pd.Timestamp(year=year, month=1, day=1))
        win_end = min(through, pd.Timestamp(year=year, month=12, day=31)) + pd.Timedelta(
            days=1
        )
        try:
            df = pd.read_parquet(
                fp,
                columns=["Datetime"],
                filters=[
                    ("Datetime", ">=", win_start),
                    ("Datetime", "<", win_end),
                ],
                engine="pyarrow",
            )
        except Exception:
            continue
        if df.empty:
            continue
        for d in pd.to_datetime(df["Datetime"]).dt.normalize().unique():
            days.add(pd.Timestamp(d).normalize())
    return sorted(d for d in days if start <= d <= through)


def catch_up_target_through(
    through: str | pd.Timestamp,
    *,
    start_after: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """
    Append target labels for PROCESSED trade days through `through`.

    Each day uses update_target_for_day, which writes only labelled minutes
    that are not already in the quarter parquet.
    start_after: optional lower bound (exclusive). Default = latest labelled day
    inclusive, so missing minutes on that day are filled
    (or 60 calendar days before `through` if target is empty).
    """
    through_ts = pd.Timestamp(through).normalize()
    latest = latest_labelled_trade_date()
    if start_after is not None:
        start = pd.Timestamp(start_after).normalize() + pd.Timedelta(days=1)
    elif latest is not None and latest > through_ts:
        result = {
            "ok": True,
            "through": str(through_ts.date()),
            "latest_labelled_before": str(latest.date()),
            "start": str(through_ts.date()),
            "wrote_days": [],
            "skipped_days": [],
            "failed_days": [],
            "n_wrote": 0,
            "n_skipped": 0,
            "up_to_date": True,
            "note": (
                f"target already past training cutoff {through_ts.date()} "
                f"(latest {latest.date()}) — nothing to label"
            ),
        }
        return result
    elif latest is not None:
        start = latest
    else:
        start = through_ts - pd.Timedelta(days=60)

    result: dict[str, Any] = {
        "ok": True,
        "through": str(through_ts.date()),
        "latest_labelled_before": None if latest is None else str(latest.date()),
        "start": str(start.date()),
        "wrote_days": [],
        "skipped_days": [],
        "failed_days": [],
        "n_wrote": 0,
        "n_skipped": 0,
        "up_to_date": False,
    }

    if start > through_ts:
        result["up_to_date"] = True
        result["note"] = (
            f"target already through {latest.date() if latest is not None else 'n/a'} "
            f"(>= {through_ts.date()}) — nothing to label"
        )
        return result

    candidates = processed_trade_dates_between(start, through_ts)
    result["n_candidates"] = len(candidates)
    if not candidates:
        result["up_to_date"] = True
        result["note"] = (
            f"no PROCESSED trade days in [{start.date()}, {through_ts.date()}] "
            "— nothing to label"
        )
        return result

    for day in candidates:
        day_res = update_target_for_day(trade_date=day)
        entry = {
            "trade_date": str(day.date()),
            "wrote": bool(day_res.get("wrote")),
            "skipped": bool(day_res.get("skipped")),
            "note": day_res.get("note"),
            "labelled_rows": day_res.get("labelled_rows", 0),
        }
        if not day_res.get("ok", True):
            result["ok"] = False
            result["failed_days"].append(entry)
        elif day_res.get("wrote"):
            result["wrote_days"].append(entry)
            result["n_wrote"] += 1
        else:
            result["skipped_days"].append(entry)
            result["n_skipped"] += 1

    latest_after = latest_labelled_trade_date()
    result["latest_labelled_after"] = (
        None if latest_after is None else str(latest_after.date())
    )
    result["up_to_date"] = (
        latest_after is not None and latest_after >= through_ts
    ) or (result["n_wrote"] == 0 and result["ok"] and not result["failed_days"])
    result["note"] = (
        f"labelled {result['n_wrote']} new day(s) through {through_ts.date()}; "
        f"skipped {result['n_skipped']} (already present or no rows)"
    )
    return result


def update_target_for_day(trade_date: str | pd.Timestamp | None = None) -> dict[str, Any]:
    """
    Label one *new* trade date into the quarter target parquet.

    Skips entirely (no write) if that TradeDate is already labelled — no duplicates.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    if trade_date is None:
        day = latest_processed_trade_date()
        if day is None:
            return {
                "ok": True,
                "skipped": True,
                "wrote": False,
                "note": "no PROCESSED trade date found — skipped",
            }
    else:
        day = pd.Timestamp(trade_date).normalize()

    year = int(day.year)
    quarter = int((day.month - 1) // 3 + 1)
    out_pq = target_path(year, quarter)

    result: dict[str, Any] = {
        "ok": True,
        "trade_date": str(day.date()),
        "year": year,
        "quarter": quarter,
        "target_path": str(out_pq),
        "skipped": False,
        "wrote": False,
        "labelled_rows": 0,
    }

    try:
        day_opt = load_trade_day_options(day)
    except FileNotFoundError as e:
        result["skipped"] = True
        result["note"] = str(e)
        return result

    result["processed_day_rows"] = int(len(day_opt))
    if day_opt.empty:
        result["skipped"] = True
        result["note"] = f"no PROCESSED option rows for {day.date()} — skipped"
        return result

    rows = simulate_day(day, day_opt)
    result["labelled_rows"] = int(len(rows))
    if not rows:
        result["skipped"] = True
        result["note"] = (
            f"no target rows for {day.date()} "
            "(need next-nearest expiry + full horizon exits) — skipped"
        )
        return result

    new_df = pd.DataFrame(rows)
    new_df["Datetime"] = pd.to_datetime(new_df["Datetime"])
    new_df["TradeDate"] = pd.to_datetime(new_df["TradeDate"]).dt.normalize()
    new_df["side"] = new_df["side"].astype(str).str.upper()
    new_df["wing_k"] = new_df["wing_k"].astype(int)
    # Safety: unique per entry minute × side × wing
    new_df = new_df.drop_duplicates(
        subset=["Datetime", "side", "wing_k"], keep="last"
    ).reset_index(drop=True)

    if out_pq.exists():
        old = pd.read_parquet(out_pq)
        old["Datetime"] = pd.to_datetime(old["Datetime"])
        old["TradeDate"] = pd.to_datetime(old["TradeDate"]).dt.normalize()
        old["side"] = old["side"].astype(str).str.upper()
        old["wing_k"] = old["wing_k"].astype(int)
        existing = old.loc[
            old["TradeDate"] == day, ["Datetime", "side", "wing_k"]
        ].drop_duplicates()
        if not existing.empty:
            keyed = new_df.merge(
                existing.assign(_have=1),
                on=["Datetime", "side", "wing_k"],
                how="left",
            )
            new_df = keyed.loc[keyed["_have"].isna()].drop(columns=["_have"])
        if new_df.empty:
            result["skipped"] = True
            result["labelled_rows"] = 0
            result["note"] = (
                f"target already has every labelled minute for {day.date()} "
                "— skipped (no write, no duplicacy)"
            )
            return result
        merged = pd.concat([old, new_df], ignore_index=True)
        result["mode"] = "append_missing_minutes"
        result["labelled_rows"] = int(len(new_df))
    else:
        merged = new_df
        result["mode"] = "create_quarter"

    merged = merged.drop_duplicates(
        subset=["Datetime", "side", "wing_k"], keep="last"
    )
    merged = merged.sort_values(["Datetime", "side", "wing_k"]).reset_index(drop=True)
    merged.to_parquet(out_pq, index=False)
    result["wrote"] = True
    result["quarter_rows_after"] = int(len(merged))
    result["n_pe"] = int((new_df["side"] == "PE").sum())
    result["n_ce"] = int((new_df["side"] == "CE").sum())
    for _, suf in HORIZONS:
        col = f"return_{suf}_pct"
        result[f"{suf}_mean"] = float(new_df[col].mean())
        result[f"{suf}_winrate"] = float((new_df[col] > 0).mean())
    return result
