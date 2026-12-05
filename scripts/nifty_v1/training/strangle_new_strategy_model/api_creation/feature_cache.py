"""Load pre-scored entry candidates + path steps from the trend scored book (historical replay)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import SCORED_BOOK_DIR

_ENTRIES: pd.DataFrame | None = None
_PATH_STEPS: pd.DataFrame | None = None
# trade_date -> list of path step dicts warmed at /session/prepare
_DAY_PATH: dict[str, list[dict[str, Any]]] = {}


def _entries_path() -> Path:
    return Path(SCORED_BOOK_DIR) / "scored_entries_trend.parquet"


def _path_steps_path() -> Path:
    return Path(SCORED_BOOK_DIR) / "scored_path_steps_trend.parquet"


def load_scored_entries(*, force: bool = False) -> pd.DataFrame:
    global _ENTRIES
    if _ENTRIES is not None and not force:
        return _ENTRIES
    fp = _entries_path()
    if not fp.is_file():
        raise FileNotFoundError(f"scored entries missing: {fp}")
    df = pd.read_parquet(fp)
    if "entry_datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["entry_datetime"])
    elif "Datetime" in df.columns:
        df["Datetime"] = pd.to_datetime(df["Datetime"])
    else:
        raise KeyError("scored entries need entry_datetime or Datetime")
    _ENTRIES = df
    return _ENTRIES


def load_scored_path_steps(*, force: bool = False) -> pd.DataFrame:
    global _PATH_STEPS
    if _PATH_STEPS is not None and not force:
        return _PATH_STEPS
    fp = _path_steps_path()
    if not fp.is_file():
        raise FileNotFoundError(f"scored path steps missing: {fp}")
    df = pd.read_parquet(fp).copy()
    df["pred_datetime"] = pd.to_datetime(df["pred_datetime"])
    df["exit_datetime"] = pd.to_datetime(df["exit_datetime"])
    _PATH_STEPS = df
    return _PATH_STEPS


def warm_path_scores_for_day(trade_date) -> dict[str, Any]:
    """
    Load scored path p_path rows for trade_date into RAM (called from /session/prepare).
    Decide exit can then resolve p_path automatically without the client sending it.
    """
    td = str(pd.Timestamp(trade_date).date())
    entries = load_scored_entries()
    paths = load_scored_path_steps()
    day_entries = entries.loc[entries["Datetime"].dt.date.astype(str) == td]
    if day_entries.empty:
        _DAY_PATH[td] = []
        return {"trade_date": td, "n_entries": 0, "n_path_steps": 0, "warmed": True}
    ids = set(int(x) for x in day_entries["trade_id"].tolist())
    day_paths = paths.loc[paths["trade_id"].isin(ids)].copy()
    # attach entry_datetime + wing_k for lookup
    meta = day_entries.set_index("trade_id")[["Datetime", "wing_k"]]
    rows: list[dict[str, Any]] = []
    for _, r in day_paths.iterrows():
        tid = int(r["trade_id"])
        if tid not in meta.index:
            continue
        m = meta.loc[tid]
        # meta may be Series if duplicate trade_id; take first
        if isinstance(m, pd.DataFrame):
            m = m.iloc[0]
        rows.append(
            {
                "trade_id": tid,
                "entry_datetime": str(pd.Timestamp(m["Datetime"]).floor("min")),
                "wing_k": int(m["wing_k"]),
                "pred_datetime": str(pd.Timestamp(r["pred_datetime"]).floor("min")),
                "exit_datetime": str(pd.Timestamp(r["exit_datetime"]).floor("min")),
                "horizon_min": int(r["horizon_min"]),
                "p_path": float(r["p_path"]),
            }
        )
    _DAY_PATH[td] = rows
    return {
        "trade_date": td,
        "n_entries": int(len(day_entries)),
        "n_path_steps": int(len(rows)),
        "warmed": True,
        "sample_pred_clocks": sorted({r["pred_datetime"] for r in rows})[:6],
    }


def p_path_from_scored_book(
    *,
    entry_ts: pd.Timestamp | str,
    pred_ts: pd.Timestamp | str,
    wing_k: int | None = None,
    horizon_min: int | None = None,
) -> dict[str, Any] | None:
    """
    Resolve historical p_path from scored_path_steps warmed at prepare (or load on demand).
    Match: entry_datetime + pred_datetime (+ optional wing_k / horizon_min).
    """
    entry_ts = pd.Timestamp(entry_ts).floor("min")
    pred_ts = pd.Timestamp(pred_ts).floor("min")
    td = str(entry_ts.date())
    if td not in _DAY_PATH:
        warm_path_scores_for_day(td)
    rows = _DAY_PATH.get(td) or []
    hits = [
        r
        for r in rows
        if r["entry_datetime"] == str(entry_ts) and r["pred_datetime"] == str(pred_ts)
    ]
    if wing_k is not None:
        wk = int(wing_k)
        hits = [r for r in hits if int(r["wing_k"]) == wk]
    if horizon_min is not None:
        hm = int(horizon_min)
        hits = [r for r in hits if int(r["horizon_min"]) == hm]
    if not hits:
        return None
    # prefer lowest wing if multiple
    hits = sorted(hits, key=lambda r: (int(r["wing_k"]), int(r["horizon_min"])))
    return hits[0]


def candidates_at(
    ts: pd.Timestamp,
    *,
    wings: list[int] | None = None,
    pe_close: float | None = None,
    ce_close: float | None = None,
    spot_close: float | None = None,
    expiry: str | None = None,
) -> list[dict[str, Any]]:
    """
    Return scored-book rows at entry_datetime==ts as decide candidates.
    Scored book has p120 + filters but not live premiums — overlay pe/ce/spot from request.
    """
    df = load_scored_entries()
    ts = pd.Timestamp(ts).floor("min")
    sub = df.loc[df["Datetime"] == ts].copy()
    if sub.empty:
        ts5 = ts.floor("5min")
        sub = df.loc[df["Datetime"] == ts5].copy()
    if wings is not None:
        sub = sub.loc[sub["wing_k"].astype(int).isin([int(w) for w in wings])]
    out: list[dict[str, Any]] = []
    for _, r in sub.iterrows():
        row = {k: r[k] for k in r.index}
        row["wing_k"] = int(r["wing_k"])
        row["pe_strike"] = float(r["pe_strike"])
        row["ce_strike"] = float(r["ce_strike"])
        row["p120"] = float(r["p120"])
        row["expiry"] = str(pd.Timestamp(r["ExpiryDate"]).date()) if "ExpiryDate" in r else expiry
        if pe_close is not None:
            row["pe_close"] = float(pe_close)
        if ce_close is not None:
            row["ce_close"] = float(ce_close)
        if spot_close is not None:
            row["spot_close"] = float(spot_close)
        out.append(row)
    return out


def status() -> dict[str, Any]:
    fp = _entries_path()
    pp = _path_steps_path()
    return {
        "scored_book_dir": str(SCORED_BOOK_DIR),
        "entries_file": str(fp),
        "path_steps_file": str(pp),
        "exists": fp.is_file(),
        "path_steps_exists": pp.is_file(),
        "loaded_rows": int(len(_ENTRIES)) if _ENTRIES is not None else None,
        "loaded_path_rows": int(len(_PATH_STEPS)) if _PATH_STEPS is not None else None,
        "warmed_path_days": {k: len(v) for k, v in _DAY_PATH.items()},
        "note": (
            "Scored book supplies p120 (+ filters) and historical p_path at path checkpoints. "
            "pe_close/ce_close still come from /decide body. "
            "/session/prepare warms that day's path scores so exit decide can omit p_path."
        ),
    }
