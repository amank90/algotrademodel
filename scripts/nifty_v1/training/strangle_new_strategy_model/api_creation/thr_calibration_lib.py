"""EOD: leak-safe week60 entry thr calibration (calibrated probability threshold).

For each OOT Monday `mon` (default: next/latest Monday needing update):
  thr_raw = argmax over thr grid of sum(return_120m_pct) on scored candidates with
            TradeDate in [mon-60d, mon), wing_k in {1,2,3,4}, p120 >= thr
  thr_applied = clip(0.72 + 0.70*(thr_raw-0.72), 0.75, 0.90)

Writes/updates:
  thr_week_lb60d_a070_floor075.parquet
  thr_raw_week_lb60d.parquet

Skips if that oot_monday already has thr_applied (no duplicacy). Reloads ThrStore after write.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import (
    SCORED_BOOK_DIR,
    STRATEGY,
    THR_PARQUET,
    THR_RAW_PARQUET,
    thr_applied_from_raw,
)
from thr_store import THR

THR_GRID = np.round(np.arange(0.55, 0.86, 0.01), 2)
WINGS_ALLOW = tuple(int(x) for x in STRATEGY["wings_allow"])


def _scored_entries_path():
    return SCORED_BOOK_DIR / "scored_entries_trend.parquet"


def _load_scored_for_fit() -> pd.DataFrame:
    fp = _scored_entries_path()
    if not fp.is_file():
        raise FileNotFoundError(f"scored entries missing: {fp}")
    cols = [
        "trade_id",
        "TradeDate",
        "wing_k",
        "p120",
        "return_120m_pct",
        "broke_sess_high",
        "broke_sess_low",
        "broke_roll15_high",
        "broke_roll15_low",
        "mins_below_support_15",
        "mins_above_resist_15",
    ]
    df = pd.read_parquet(fp, columns=cols)
    df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    df["wing_k"] = df["wing_k"].astype(int)
    df["p120"] = pd.to_numeric(df["p120"], errors="coerce")
    df["return_120m_pct"] = pd.to_numeric(df["return_120m_pct"], errors="coerce")
    # locked trend filters
    m = df["wing_k"].isin(WINGS_ALLOW)
    if bool(STRATEGY.get("block_sess_break", True)):
        m &= (df["broke_sess_high"].fillna(0) == 0) & (df["broke_sess_low"].fillna(0) == 0)
    if bool(STRATEGY.get("block_roll15_break", True)):
        m &= (df["broke_roll15_high"].fillna(0) == 0) & (df["broke_roll15_low"].fillna(0) == 0)
    sr = float(STRATEGY.get("max_sr_mins_15", 5.0))
    m &= df["mins_below_support_15"].fillna(0) <= sr
    m &= df["mins_above_resist_15"].fillna(0) <= sr
    return df.loc[m].copy()


def _monday_already_calibrated(oot_monday: str) -> bool:
    if not THR_PARQUET.is_file():
        return False
    df = pd.read_parquet(THR_PARQUET, columns=["oot_monday"])
    mons = set(pd.to_datetime(df["oot_monday"]).dt.strftime("%Y-%m-%d"))
    return str(pd.Timestamp(oot_monday).date()) in mons


def fit_thr_raw_for_monday(oot_monday: str | pd.Timestamp, scored: pd.DataFrame) -> dict[str, Any]:
    mon = pd.Timestamp(oot_monday).normalize()
    lo = mon - pd.Timedelta(days=int(STRATEGY["thr_lookback_days"]))
    fit = scored.loc[(scored["TradeDate"] >= lo) & (scored["TradeDate"] < mon)]
    if fit.empty:
        return {
            "ok": True,
            "skipped": True,
            "oot_monday": str(mon.date()),
            "note": "no scored lookback rows — skipped",
        }

    best_thr = float(STRATEGY["thr_floor"])
    best_sum = -np.inf
    best_n = 0
    for thr in THR_GRID:
        hit = fit.loc[fit["p120"] >= float(thr)]
        if len(hit) < 5:
            continue
        s = float(hit["return_120m_pct"].sum())
        if s > best_sum:
            best_sum = s
            best_thr = float(thr)
            best_n = int(len(hit))

    applied = float(thr_applied_from_raw(best_thr))
    return {
        "ok": True,
        "skipped": False,
        "oot_monday": str(mon.date()),
        "lookback_start": str(lo.date()),
        "lookback_end_exclusive": str(mon.date()),
        "n_fit_rows": int(len(fit)),
        "n_trades_at_best": best_n,
        "thr_raw": best_thr,
        "thr_applied": applied,
        "sum_ret_at_best": float(best_sum) if np.isfinite(best_sum) else None,
    }


def _append_week_thr(oot_monday: str, thr_raw: float, thr_applied: float) -> None:
    mon = str(pd.Timestamp(oot_monday).date())
    # applied file (trade_id flattened like existing — one row per trade_id in scored week if present)
    scored_fp = _scored_entries_path()
    trade_ids: list[int] = []
    if scored_fp.is_file():
        e = pd.read_parquet(scored_fp, columns=["trade_id", "oot_monday"])
        e["oot_monday"] = pd.to_datetime(e["oot_monday"]).dt.strftime("%Y-%m-%d")
        trade_ids = e.loc[e["oot_monday"] == mon, "trade_id"].astype(int).tolist()
    if not trade_ids:
        trade_ids = [0]

    new_app = pd.DataFrame(
        {
            "trade_id": trade_ids,
            "oot_monday": mon,
            "thr_raw_week60": float(thr_raw),
            "thr_applied": float(thr_applied),
        }
    )
    new_raw = pd.DataFrame(
        {
            "trade_id": trade_ids,
            "oot_monday": mon,
            "thr_raw": float(thr_raw),
        }
    )

    THR_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    if THR_PARQUET.is_file():
        old = pd.read_parquet(THR_PARQUET)
        old["oot_monday"] = pd.to_datetime(old["oot_monday"]).dt.strftime("%Y-%m-%d")
        old = old.loc[old["oot_monday"] != mon]
        app = pd.concat([old, new_app], ignore_index=True)
    else:
        app = new_app
    app.to_parquet(THR_PARQUET, index=False)

    if THR_RAW_PARQUET.is_file():
        oldr = pd.read_parquet(THR_RAW_PARQUET)
        oldr["oot_monday"] = pd.to_datetime(oldr["oot_monday"]).dt.strftime("%Y-%m-%d")
        oldr = oldr.loc[oldr["oot_monday"] != mon]
        raw = pd.concat([oldr, new_raw], ignore_index=True)
    else:
        raw = new_raw
    raw.to_parquet(THR_RAW_PARQUET, index=False)


def calibrate_thr_for_monday(oot_monday: str | pd.Timestamp | None = None) -> dict[str, Any]:
    """
    Calibrate thr for one OOT Monday. Default: Monday of (latest scored TradeDate + 7d)
    or the latest Monday already in scored book that is missing from thr parquet.
    """
    try:
        scored = _load_scored_for_fit()
    except FileNotFoundError as e:
        return {"ok": True, "skipped": True, "wrote": False, "note": str(e)}

    if scored.empty:
        return {"ok": True, "skipped": True, "wrote": False, "note": "scored entries empty"}

    if oot_monday is None:
        # prefer first missing Monday after last calibrated, else next Monday after latest trade
        last_day = pd.Timestamp(scored["TradeDate"].max()).normalize()
        candidate = last_day - pd.Timedelta(days=int(last_day.weekday()))  # Monday of last trade week
        # if last trade week already calibrated, try next Monday
        if _monday_already_calibrated(str(candidate.date())):
            candidate = candidate + pd.Timedelta(days=7)
        oot_monday = candidate

    mon = str(pd.Timestamp(oot_monday).date())
    if _monday_already_calibrated(mon):
        return {
            "ok": True,
            "skipped": True,
            "wrote": False,
            "oot_monday": mon,
            "note": f"thr already calibrated for {mon} — skipped (no duplicacy)",
        }

    fit = fit_thr_raw_for_monday(mon, scored)
    if fit.get("skipped"):
        fit["wrote"] = False
        return fit

    _append_week_thr(mon, float(fit["thr_raw"]), float(fit["thr_applied"]))
    # reload in-process store
    reload = THR.load()
    fit["wrote"] = True
    fit["thr_reload"] = reload
    fit["thr_parquet"] = str(THR_PARQUET)
    return fit
