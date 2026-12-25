"""On-the-fly strangle entry features (114) from PROCESSED + spot/VIX.

Uses the same math as offline `combine_lean_0945_1315_5m_lib` (levels/deltas/SR/winrate),
but computes for the decide candidates at one clock — no combine parquet as primary.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import ENTRY_MODEL_DIR, REPO_DIR

_FEATURE_LIB = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_new_strategy_model"
    / "feature"
)

_C = None
_VIX: pd.DataFrame | None = None
_TREND: pd.DataFrame | None = None
_WINRATE: pd.DataFrame | None = None
_ENTRY_FEATS: list[str] | None = None


def _lib():
    global _C
    if _C is None:
        if str(_FEATURE_LIB) not in sys.path:
            sys.path.insert(0, str(_FEATURE_LIB))
        import combine_lean_0945_1315_5m_lib as C  # noqa: WPS433

        _C = C
    return _C


def entry_feature_cols() -> list[str]:
    """Prefer active model features.csv (114); else MODEL_FEATURE_COLS minus known drops."""
    global _ENTRY_FEATS
    if _ENTRY_FEATS is not None:
        return _ENTRY_FEATS
    # try latest / any week features.csv
    drops = {
        "is_nearest_expiry",
        "minutes_to_eod",
        "mins_above_resist_30",
        "mins_below_support_30",
        "wing_winrate_3d_180m",
        "wing_winrate_7d_180m",
    }
    weeks = sorted(
        [p for p in Path(ENTRY_MODEL_DIR).iterdir() if p.is_dir()],
        reverse=True,
    )
    for week_dir in weeks:
        fp = week_dir / "features.csv"
        if fp.is_file():
            _ENTRY_FEATS = pd.read_csv(fp).iloc[:, 0].astype(str).tolist()
            return _ENTRY_FEATS
    C = _lib()
    _ENTRY_FEATS = [c for c in C.MODEL_FEATURE_COLS if c not in drops]
    return _ENTRY_FEATS


def _ensure_priors(*, years: list[int] | None = None) -> None:
    """Load VIX + trend SR + winrate once (shared across decides).

    Always cover the full combine span for winrate. Locking to the first
    decide's years (e.g. [2023,2024]) made later years merge NaN winrates
    and drifted p120 vs BT.
    """
    global _VIX, _TREND, _WINRATE
    C = _lib()
    repo = REPO_DIR
    if _VIX is None:
        _VIX = C.load_vix(repo)
    if _TREND is None:
        _TREND = C.build_trend_sr(repo)
    full_years = list(range(2021, int(pd.Timestamp.today().year) + 1))
    if years:
        # still allow expand, never shrink below full span
        ys = sorted(set(full_years) | set(int(y) for y in years))
    else:
        ys = full_years
    if _WINRATE is None:
        _WINRATE = C.build_winrate_table(repo, ys)
    else:
        # if an older warm missed later years, rebuild once
        have = set(pd.to_datetime(_WINRATE["TradeDate"]).dt.year.unique().tolist())
        need = set(ys)
        if not need.issubset(have):
            _WINRATE = C.build_winrate_table(repo, sorted(have | need))


def warm_feature_priors(*, years: list[int] | None = None) -> dict[str, Any]:
    """Optional warm at prepare / server start (trend+winrate are heavy)."""
    _ensure_priors(years=years)
    return {
        "ok": True,
        "n_trend_rows": int(len(_TREND)) if _TREND is not None else 0,
        "n_winrate_rows": int(len(_WINRATE)) if _WINRATE is not None else 0,
        "n_entry_features": len(entry_feature_cols()),
    }


def build_candidate_features(
    candidates: list[dict[str, Any]],
    *,
    datetime: pd.Timestamp | str,
    expiry: str,
    spot_close: float | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Compute full entry feature rows on the fly for each candidate wing.

    Returns (rows, meta). Each row keeps request premiums/strikes and adds 114 feats.
    """
    C = _lib()
    ts = pd.Timestamp(datetime).floor("min")
    td = ts.normalize()
    exp = pd.Timestamp(expiry).normalize()
    _ensure_priors(years=[td.year, td.year - 1])

    if not candidates:
        return [], {"ok": False, "note": "no candidates"}

    rows_tgt = []
    kept: list[dict[str, Any]] = []
    for c in candidates:
        try:
            wing_k = int(c["wing_k"])
            pe_strike = float(c["pe_strike"])
            ce_strike = float(c["ce_strike"])
        except Exception:
            # Missing wing fields — leave the wing out; do not invent strikes.
            continue
        kept.append(c)
        rows_tgt.append(
            {
                "Datetime": ts,
                "TradeDate": td,
                "ExpiryDate": exp,
                "wing_k": wing_k,
                "pe_strike": pe_strike,
                "ce_strike": ce_strike,
                "pe_offset": float(c.get("pe_offset", np.nan)),
                "ce_offset": float(c.get("ce_offset", np.nan)),
                "Spot_Close": float(
                    spot_close
                    if spot_close is not None
                    else c.get("spot_close", np.nan)
                ),
                # labels unused
                "return_90m_pct": np.nan,
                "return_120m_pct": np.nan,
                "return_180m_pct": np.nan,
                "max_adverse_return_pct_90m": np.nan,
                "max_adverse_return_pct_120m": np.nan,
                "hold_minutes_90m": np.nan,
                "hold_minutes_120m": np.nan,
                "direct_eod": np.nan,
                "remaining_to_session_end_min": np.nan,
                "y_pos_90m": np.nan,
                "y_pos_120m": np.nan,
            }
        )
    if not rows_tgt:
        return [], {"ok": False, "note": "no complete wings in input"}
    candidates = kept
    tgt = pd.DataFrame(rows_tgt)
    # expiry rank among candidates' day — treat request expiry as next-nearest if needed
    tgt["is_nearest_expiry"] = 0.0
    tgt["is_next_nearest_expiry"] = 1.0
    tgt["tte_days"] = (exp - td).days

    contracts = tgt[C.CONTRACT_KEYS].drop_duplicates()
    days = [td]
    tape = C.load_option_tape_for_contracts(REPO_DIR, days, contracts)
    if tape.empty:
        return [], {
            "ok": False,
            "note": f"no PROCESSED tape for contracts at {td.date()}",
            "feature_source": "onthefly_failed",
        }

    out = C.enrich_levels_and_deltas(tgt, tape, _VIX)
    out = out.merge(_TREND, on="Datetime", how="left")
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    eod_min = C.SESSION_EOD.hour * 60 + C.SESSION_EOD.minute
    out["minutes_left_session"] = (
        eod_min - (out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute)
    ).astype(float)

    wr = _WINRATE.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    wr["clock"] = wr["clock"].astype(str)
    out["clock"] = out["Datetime"].dt.strftime("%H:%M")
    out = out.merge(wr, on=["TradeDate", "wing_k", "clock"], how="left")
    out = out.drop(columns=["clock"], errors="ignore")

    feats = entry_feature_cols()
    meta = {
        "ok": True,
        "feature_source": "onthefly_processed",
        "n_features": len(feats),
        "n_rows": int(len(out)),
        "n_tape_rows": int(len(tape)),
    }

    built: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        # match by wing_k (+ strikes)
        sub = out.loc[out["wing_k"].astype(int) == int(c["wing_k"])]
        if len(sub) > 1 and c.get("pe_strike") is not None:
            hit = sub.loc[
                (sub["pe_strike"].astype(float) == float(c["pe_strike"]))
                & (sub["ce_strike"].astype(float) == float(c["ce_strike"]))
            ]
            if not hit.empty:
                sub = hit
        if sub.empty:
            continue
        r = sub.iloc[0]
        row = dict(c)
        for col in feats:
            if col in r.index:
                val = r[col]
                row[col] = float(val) if pd.notna(val) else float("nan")
            else:
                row.setdefault(col, float("nan"))
        # keep live premiums for trade
        for k in (
            "pe_close",
            "ce_close",
            "pe_oi",
            "ce_oi",
            "pe_volume",
            "ce_volume",
            "pe_strike",
            "ce_strike",
            "wing_k",
            "expiry",
        ):
            if k in c and c[k] is not None:
                row[k] = c[k]
        # trend filters for strategy gate (subset of SR)
        for k in (
            "broke_sess_high",
            "broke_sess_low",
            "broke_roll15_high",
            "broke_roll15_low",
            "mins_below_support_15",
            "mins_above_resist_15",
        ):
            if k in r.index and pd.notna(r[k]):
                row[k] = float(r[k])
        row.pop("p120", None)
        built.append(row)

    meta["n_built"] = len(built)
    return built, meta
