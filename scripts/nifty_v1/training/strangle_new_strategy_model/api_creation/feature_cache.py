"""Load pre-scored entry clocks + path steps from the weekly fine-tune book (historical replay)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import (  # noqa: F401 — COMBINE used below
    COMBINE_ENTRY_DIR,
    SCORED_BOOK_DIR,
    SCORED_ENTRIES_PARQUET,
    SCORED_PATH_STEPS_PARQUET,
)

_ENTRIES: pd.DataFrame | None = None
_PATH_STEPS: pd.DataFrame | None = None
# trade_date -> list of path step dicts warmed at /session/prepare
_DAY_PATH: dict[str, list[dict[str, Any]]] = {}
# quarter key -> combine frame (PROCESSED-derived entry features)
_COMBINE: dict[str, pd.DataFrame] = {}

_TREND_FILTER_COLS = (
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "mins_below_support_15",
    "mins_above_resist_15",
)


def _entries_path() -> Path:
    return Path(SCORED_ENTRIES_PARQUET)


def _path_steps_path() -> Path:
    return Path(SCORED_PATH_STEPS_PARQUET)


def scored_book_available() -> bool:
    return _entries_path().is_file() and _path_steps_path().is_file()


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
    if not scored_book_available():
        _DAY_PATH[td] = []
        return {
            "trade_date": td,
            "n_entries": 0,
            "n_path_steps": 0,
            "warmed": False,
            "skipped": True,
            "note": (
                "scored_book parquet not on disk — prepare continues; "
                "historical p_path warm skipped (pass p_path or path_features on exit)"
            ),
            "entries_file": str(_entries_path()),
        }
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
    Return scored-book rows at entry_datetime==ts as decide candidates (the book keeps
    only the max min(p90, p120) wing per clock).
    Scored book has p90/p120 + filters but not live premiums — overlay pe/ce/spot from request.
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
        row["p90"] = float(r["p90"])
        row["expiry"] = str(pd.Timestamp(r["ExpiryDate"]).date()) if "ExpiryDate" in r else expiry
        if pe_close is not None:
            row["pe_close"] = float(pe_close)
        if ce_close is not None:
            row["ce_close"] = float(ce_close)
        if spot_close is not None:
            row["spot_close"] = float(spot_close)
        out.append(row)
    return out


def _combine_quarter_key(ts: pd.Timestamp) -> str:
    ts = pd.Timestamp(ts)
    q = (int(ts.month) - 1) // 3 + 1
    return f"{int(ts.year)}_Q{q}"


def combine_entry_path(ts: pd.Timestamp) -> Path:
    key = _combine_quarter_key(ts)
    return (
        Path(COMBINE_ENTRY_DIR)
        / f"NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{key}_5m.parquet"
    )


def load_combine_quarter(ts: pd.Timestamp, *, force: bool = False) -> pd.DataFrame:
    """Load PROCESSED-derived combine features for the quarter containing ts."""
    key = _combine_quarter_key(ts)
    if key in _COMBINE and not force:
        return _COMBINE[key]
    fp = combine_entry_path(ts)
    if not fp.is_file():
        raise FileNotFoundError(f"combine entry features missing: {fp}")
    df = pd.read_parquet(fp)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if "ExpiryDate" in df.columns:
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
    _COMBINE[key] = df
    return df


def combine_feature_row(
    ts: pd.Timestamp,
    *,
    wing_k: int,
    pe_strike: float | None = None,
    ce_strike: float | None = None,
) -> dict[str, Any] | None:
    """
    One wing's entry feature row from combine (built from NIFTY_OPTION_PROCESSED_*).
    Match wing_k (+ optional strikes). Does **not** include p90/p120 — call the entry models.
    """
    ts = pd.Timestamp(ts).floor("min")
    try:
        df = load_combine_quarter(ts)
    except FileNotFoundError:
        return None
    sub = df.loc[(df["Datetime"] == ts) & (df["wing_k"].astype(int) == int(wing_k))]
    if sub.empty:
        sub = df.loc[
            (df["Datetime"] == ts.floor("5min"))
            & (df["wing_k"].astype(int) == int(wing_k))
        ]
    if sub.empty:
        return None
    if pe_strike is not None and ce_strike is not None and len(sub) > 1:
        hit = sub.loc[
            (sub["pe_strike"].astype(float) == float(pe_strike))
            & (sub["ce_strike"].astype(float) == float(ce_strike))
        ]
        if not hit.empty:
            sub = hit
    r = sub.iloc[0]
    out = {k: r[k] for k in r.index}
    out["wing_k"] = int(r["wing_k"])
    out.pop("p120", None)  # never trust a stale score col if present
    out.pop("p90", None)
    return out


def status() -> dict[str, Any]:
    fp = _entries_path()
    pp = _path_steps_path()
    return {
        "scored_book_dir": str(SCORED_BOOK_DIR),
        "combine_entry_dir": str(COMBINE_ENTRY_DIR),
        "entries_file": str(fp),
        "path_steps_file": str(pp),
        "exists": fp.is_file(),
        "path_steps_exists": pp.is_file(),
        "combine_exists": Path(COMBINE_ENTRY_DIR).is_dir(),
        "loaded_rows": int(len(_ENTRIES)) if _ENTRIES is not None else None,
        "loaded_path_rows": int(len(_PATH_STEPS)) if _PATH_STEPS is not None else None,
        "loaded_combine_quarters": list(_COMBINE.keys()),
        "warmed_path_days": {k: len(v) for k, v in _DAY_PATH.items()},
        "note": (
            "Entry features come from combine_data_strangle_fwd_* (PROCESSED-derived); "
            "API runs the entry90 + entry120 models for p90/p120. Scored book is only for historical path "
            "p_path warm at prepare / optional use_scored_book. "
            "pe_close/ce_close still come from /decide body."
        ),
    }
