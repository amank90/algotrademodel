"""EOD: append latest-day strangle target rows + wing winrate table (no duplicates).

Target dir (training label / winrate source):
  data/features/v1/nifty/target_variable_strangle_pnl_90_120_hourly_1515_0930_1430/

Winrate artifact (leak-safe prior sessions, return_120m_pct > 0):
  data/features/v1/nifty/strangle_wing_winrate_120m.parquet
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import REPO_DIR

NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_90_120_hourly_1515_0930_1430"
CALENDAR_COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_1m"
WINRATE_PATH = NIFTY_DIR / "strangle_wing_winrate_120m.parquet"

_LIB_DIR = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_new_strategy_model"
    / "target_variable"
)


def _import_target_lib():
    if str(_LIB_DIR) not in sys.path:
        sys.path.insert(0, str(_LIB_DIR))
    import strangle_pnl_60_90_120m_0930_1430_lib as T  # noqa: WPS433

    return T


def _latest_processed_day() -> pd.Timestamp | None:
    years = []
    for fp in NIFTY_DIR.glob("NIFTY_OPTION_PROCESSED_*.parquet"):
        stem = fp.stem.rsplit("_", 1)[-1]
        if stem.isdigit() and len(stem) == 4:
            years.append(int(stem))
    if not years:
        return None
    y = max(years)
    fp = NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{y}.parquet"
    try:
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(fp)
        # Datetime col stats
        names = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
        if "Datetime" not in names:
            return None
        col_idx = names.index("Datetime")
        mx = None
        for rg in range(pf.num_row_groups):
            stats = pf.metadata.row_group(rg).column(col_idx).statistics
            if stats is not None and getattr(stats, "has_max", False) and stats.max is not None:
                cand = pd.Timestamp(stats.max)
                if mx is None or cand > mx:
                    mx = cand
        if mx is not None:
            return pd.Timestamp(mx).normalize()
    except Exception:
        pass
    s = pd.read_parquet(fp, columns=["Datetime"])["Datetime"]
    if s.empty:
        return None
    return pd.Timestamp(pd.to_datetime(s).max()).normalize()


def trade_date_already_in_target(day: pd.Timestamp) -> bool:
    day = pd.Timestamp(day).normalize()
    year = int(day.year)
    quarter = int((day.month - 1) // 3 + 1)
    T = _import_target_lib()
    T.bind_paths(
        nifty_dir=NIFTY_DIR,
        calendar_combine_dir=CALENDAR_COMBINE_DIR,
        out_dir=TARGET_DIR,
        years=[year],
    )
    fp = T.target_path(year, quarter)
    if not fp.exists():
        return False
    old = pd.read_parquet(fp, columns=["TradeDate"])
    td = pd.to_datetime(old["TradeDate"]).dt.normalize()
    return bool((td == day).any())


_TARGET_KEYS = ["Datetime", "wing_k", "pe_strike", "ce_strike", "ExpiryDate"]


def _same_day_labels(old_day: pd.DataFrame, new_day: pd.DataFrame) -> bool:
    """True when recomputed rows for a day match the stored rows (keys + numeric labels)."""
    if len(old_day) != len(new_day):
        return False
    cols = [c for c in new_day.columns if c in old_day.columns]
    a = old_day[cols].copy()
    b = new_day[cols].copy()
    for df in (a, b):
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df["wing_k"] = df["wing_k"].astype(int)
        for c in ("pe_strike", "ce_strike"):
            df[c] = df[c].astype(float)
    a = a.sort_values(_TARGET_KEYS).reset_index(drop=True)
    b = b.sort_values(_TARGET_KEYS).reset_index(drop=True)
    if not a[_TARGET_KEYS].equals(b[_TARGET_KEYS]):
        return False
    for c in cols:
        if c in _TARGET_KEYS:
            continue
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            av = a[c].to_numpy(dtype=float)
            bv = b[c].to_numpy(dtype=float)
            if not np.allclose(av, bv, rtol=1e-9, atol=1e-9, equal_nan=True):
                return False
    return True


def update_target_for_day(
    trade_date: str | pd.Timestamp | None = None,
    *,
    refill_existing: bool = False,
) -> dict[str, Any]:
    """Label one trade date into the strangle target parquet.

    Days already in the target are skipped unless `refill_existing`: then the
    day is relabelled from PROCESSED and its rows are replaced only when the
    labels changed (a day first labelled from partial minutes).
    """
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    if trade_date is None:
        day = _latest_processed_day()
        if day is None:
            return {
                "ok": True,
                "skipped": True,
                "wrote": False,
                "note": "no PROCESSED day found — skipped",
            }
    else:
        day = pd.Timestamp(trade_date).normalize()

    year = int(day.year)
    quarter = int((day.month - 1) // 3 + 1)
    T = _import_target_lib()
    T.bind_paths(
        nifty_dir=NIFTY_DIR,
        calendar_combine_dir=CALENDAR_COMBINE_DIR,
        out_dir=TARGET_DIR,
        years=[year],
    )
    out_pq = T.target_path(year, quarter)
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

    already = trade_date_already_in_target(day)
    if already and not refill_existing:
        result["skipped"] = True
        result["note"] = f"target already has {day.date()} — skipped (no write, no duplicacy)"
        return result

    day_opt = T.load_options_day(year, day)
    result["processed_day_rows"] = int(len(day_opt))
    if day_opt.empty:
        result["skipped"] = True
        result["note"] = f"no PROCESSED option rows for {day.date()} — skipped"
        return result

    pairs = T.build_pairs_for_day(day_opt, day)
    rows = T.simulate_pair_paths_for_day(pairs, day_opt) if not pairs.empty else []
    result["labelled_rows"] = int(len(rows))
    if not rows:
        result["skipped"] = True
        result["note"] = f"no target rows for {day.date()} — skipped"
        return result

    new_df = pd.DataFrame(rows)
    new_df["TradeDate"] = pd.to_datetime(new_df["TradeDate"]).dt.normalize()
    new_df = new_df.drop_duplicates(subset=_TARGET_KEYS, keep="last")

    if out_pq.exists():
        old = pd.read_parquet(out_pq)
        old["TradeDate"] = pd.to_datetime(old["TradeDate"]).dt.normalize()
        day_mask = old["TradeDate"] == day
        if already:
            old_day = old.loc[day_mask]
            result["rows_before"] = int(len(old_day))
            if _same_day_labels(old_day, new_df):
                result["skipped"] = True
                result["note"] = f"target {day.date()} already complete — labels unchanged (no write)"
                return result
            result["mode"] = "refill_existing_day"
            result["rows_added"] = int(len(new_df) - len(old_day))
        else:
            result["mode"] = "append_new_day"
        merged = pd.concat([old.loc[~day_mask], new_df], ignore_index=True)
    else:
        merged = new_df
        result["mode"] = "create_quarter"

    merged = merged.drop_duplicates(subset=_TARGET_KEYS, keep="last").sort_values(
        ["Datetime", "wing_k"]
    ).reset_index(drop=True)
    tmp = out_pq.with_name(out_pq.name + ".tmp")
    merged.to_parquet(tmp, index=False)
    tmp.replace(out_pq)
    result["wrote"] = True
    result["quarter_rows_after"] = int(len(merged))
    if "return_120m_pct" in new_df.columns:
        result["winrate_120m_day"] = float((new_df["return_120m_pct"] > 0).mean())
    return result


def rebuild_wing_winrate_table(*, years: list[int] | None = None) -> dict[str, Any]:
    """
    Prior hit-rate from target return_120m_pct > 0, per wing_k.
    shift(1) + rolling 3d/7d (same leak-safe idea as one-leg).
    """
    fps = sorted(TARGET_DIR.glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_5m.parquet"))
    if years is not None:
        ys = set(int(y) for y in years)
        fps = [fp for fp in fps if any(f"_{y}_Q" in fp.name for y in ys)]
    if not fps:
        return {"ok": True, "skipped": True, "wrote": False, "note": "no target parquets"}

    frames = []
    for fp in fps:
        try:
            df = pd.read_parquet(
                fp, columns=["Datetime", "TradeDate", "wing_k", "return_120m_pct"]
            )
        except Exception:
            continue
        if df.empty:
            continue
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        # prefer first entry clock of day ~09:45 if present, else keep all then dedupe day
        df = df.copy()
        df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
        df["wing_k"] = df["wing_k"].astype(int)
        # one row per (TradeDate, wing_k): last 09:45-ish bar of that day
        morning = df.loc[df["Datetime"].dt.time == pd.Timestamp("09:45").time()]
        use = morning if not morning.empty else df
        use = use.drop_duplicates(["TradeDate", "wing_k"], keep="last")
        frames.append(use[["TradeDate", "wing_k", "return_120m_pct"]])

    if not frames:
        return {"ok": True, "skipped": True, "wrote": False, "note": "no usable target rows"}

    daily = pd.concat(frames, ignore_index=True)
    daily = daily.drop_duplicates(["TradeDate", "wing_k"], keep="last")
    parts = []
    for _, g in daily.groupby("wing_k", sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (pd.to_numeric(g["return_120m_pct"], errors="coerce") > 0).astype(float)
        for window in (3, 7):
            g[f"wing_winrate_{window}d"] = (
                g["win"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    out_cols = ["TradeDate", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]
    WINRATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    out[out_cols].to_parquet(WINRATE_PATH, index=False)
    return {
        "ok": True,
        "skipped": False,
        "wrote": True,
        "path": str(WINRATE_PATH),
        "rows": int(len(out)),
        "max_trade_date": str(pd.to_datetime(out["TradeDate"]).max().date()),
    }


def latest_labelled_trade_date() -> pd.Timestamp | None:
    """Max TradeDate across strangle target quarter parquets."""
    if not TARGET_DIR.is_dir():
        return None
    mx: pd.Timestamp | None = None
    for fp in sorted(
        TARGET_DIR.glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_5m.parquet")
    ):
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
    """Distinct PROCESSED session days in [start, through] inclusive."""
    start = pd.Timestamp(start).normalize()
    through = pd.Timestamp(through).normalize()
    if through < start:
        return []
    days: set[pd.Timestamp] = set()
    for year in range(int(start.year), int(through.year) + 1):
        fp = NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"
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
    rebuild_winrate: bool = True,
) -> dict[str, Any]:
    """
    Append strangle target for every PROCESSED trade day through `through`
    that is not already labelled. Optionally rebuild wing winrate table after.
    """
    through_ts = pd.Timestamp(through).normalize()
    latest = latest_labelled_trade_date()
    if start_after is not None:
        start = pd.Timestamp(start_after).normalize() + pd.Timedelta(days=1)
    elif latest is not None:
        start = latest + pd.Timedelta(days=1)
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
        if rebuild_winrate:
            result["wing_winrate"] = rebuild_wing_winrate_table()
        return result

    candidates = processed_trade_dates_between(start, through_ts)
    result["n_candidates"] = len(candidates)
    if not candidates:
        result["up_to_date"] = True
        result["note"] = (
            f"no PROCESSED trade days in [{start.date()}, {through_ts.date()}] "
            "— nothing to label"
        )
        if rebuild_winrate:
            result["wing_winrate"] = rebuild_wing_winrate_table()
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
    if rebuild_winrate and (result["n_wrote"] > 0 or True):
        result["wing_winrate"] = rebuild_wing_winrate_table()
    return result
