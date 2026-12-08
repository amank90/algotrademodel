"""API-built entry signals: p120 + trend filters (client must not send these).

Primary source (historical): **PROCESSED-derived combine features**
  `combine_data_strangle_fwd_0945_1315_lean_5m` → merge 114 cols → `predict_entry` → p120
  Trend filters taken from the same combine row.

Fallbacks:
  - spot SR from NIFTY_SPOT + session ring (filters only)
  - greek enrich + predict_entry when combine row missing (live / gap)
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

CLIENT_BUILT_IN_KEYS = (
    "p120",
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "mins_below_support_15",
    "mins_above_resist_15",
)

_TREND_KEYS = (
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "mins_below_support_15",
    "mins_above_resist_15",
)

# Label / ID cols not needed on the model row (keep strikes/wing for decide)
_SKIP_COMBINE_KEYS = {
    "return_90m_pct",
    "return_120m_pct",
    "return_180m_pct",
    "max_adverse_return_pct_90m",
    "max_adverse_return_pct_120m",
    "hold_minutes_90m",
    "hold_minutes_120m",
    "y_pos_90m",
    "y_pos_120m",
    "y_pos_180m",
    "direct_eod",
    "p120",
    "p90",
}


def strip_client_built_in_signals(row: dict[str, Any]) -> dict[str, Any]:
    out = dict(row)
    for k in CLIENT_BUILT_IN_KEYS:
        out.pop(k, None)
    return out


def _roll_hl_before(
    mins: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    i0: int,
    i: int,
    minute: int,
    window_min: int,
) -> tuple[float, float]:
    target = minute - int(window_min)
    j0 = i0
    for j in range(i - 1, i0 - 1, -1):
        if int(mins[j]) <= target:
            break
        j0 = j
    if i <= j0:
        return np.nan, np.nan
    return float(np.nanmax(highs[j0:i])), float(np.nanmin(lows[j0:i]))


def trend_filters_from_bars(
    bars: list[tuple[pd.Timestamp, float, float, float]],
    now: pd.Timestamp,
) -> dict[str, float]:
    """Compute locked trend filters at `now` from 1m spot bars (ts, close, high, low)."""
    now = pd.Timestamp(now).floor("min")
    day = now.normalize()
    rows = [
        (pd.Timestamp(ts).floor("min"), float(c), float(h), float(lo))
        for ts, c, h, lo in bars
        if pd.Timestamp(ts).normalize() == day and pd.Timestamp(ts) <= now
    ]
    if not rows:
        return {k: (0.0 if "broke" in k else float("nan")) for k in _TREND_KEYS}

    rows = sorted(rows, key=lambda x: x[0])
    by_min: dict[int, tuple[float, float, float]] = {}
    for ts, c, h, lo in rows:
        m = int(ts.hour * 60 + ts.minute)
        by_min[m] = (c, h, lo)
    mins = np.array(sorted(by_min.keys()), dtype=np.int32)
    closes = np.array([by_min[int(m)][0] for m in mins], dtype=np.float64)
    highs = np.array([by_min[int(m)][1] for m in mins], dtype=np.float64)
    lows = np.array([by_min[int(m)][2] for m in mins], dtype=np.float64)

    anchor = 9 * 60 + 15
    i0 = int(np.flatnonzero(mins == anchor)[0]) if np.any(mins == anchor) else 0

    target_min = int(now.hour * 60 + now.minute)
    hits = np.flatnonzero(mins == target_min)
    if len(hits) == 0:
        hits = np.flatnonzero(mins <= target_min)
        if len(hits) == 0:
            return {k: (0.0 if "broke" in k else float("nan")) for k in _TREND_KEYS}
        i = int(hits[-1])
    else:
        i = int(hits[0])

    sess_hi = -np.inf
    sess_lo = np.inf
    hist: list[tuple[int, int, int]] = []
    out = {k: (0.0 if "broke" in k else float("nan")) for k in _TREND_KEYS}
    for j in range(i0, i + 1):
        minute = int(mins[j])
        hi = float(highs[j])
        lo = float(lows[j])
        px = float(closes[j])

        resist = sess_hi if np.isfinite(sess_hi) and sess_hi > -np.inf else np.nan
        support = sess_lo if np.isfinite(sess_lo) and sess_lo < np.inf else np.nan
        roll15_hi, roll15_lo = _roll_hl_before(mins, highs, lows, i0, j, minute, 15)

        broke_hi = float(px > resist) if np.isfinite(resist) else 0.0
        broke_lo = float(px < support) if np.isfinite(support) else 0.0
        broke_r15_hi = float(px > roll15_hi) if np.isfinite(roll15_hi) else 0.0
        broke_r15_lo = float(px < roll15_lo) if np.isfinite(roll15_lo) else 0.0

        if np.isfinite(hi):
            sess_hi = hi if sess_hi == -np.inf else max(sess_hi, hi)
        if np.isfinite(lo):
            sess_lo = lo if sess_lo == np.inf else min(sess_lo, lo)

        hist.append((minute, int(broke_hi), int(broke_lo)))
        recent = [h for h in hist if minute - 15 < h[0] <= minute]
        mins_above = float(sum(h[1] for h in recent))
        mins_below = float(sum(h[2] for h in recent))

        if j == i:
            out = {
                "broke_sess_high": broke_hi,
                "broke_sess_low": broke_lo,
                "broke_roll15_high": broke_r15_hi,
                "broke_roll15_low": broke_r15_lo,
                "mins_above_resist_15": mins_above,
                "mins_below_support_15": mins_below,
            }
    return out


def hydrate_spot_bars_for_day(
    trade_date,
    *,
    up_to: pd.Timestamp,
    existing: list[tuple[pd.Timestamp, float, float, float]] | None = None,
) -> list[tuple[pd.Timestamp, float, float, float]]:
    """Merge session spot_ring with NIFTY_SPOT 09:15..up_to for filter math."""
    from market_data import load_spot

    up_to = pd.Timestamp(up_to).floor("min")
    day = pd.Timestamp(trade_date).normalize()
    by_ts: dict[pd.Timestamp, tuple[pd.Timestamp, float, float, float]] = {}

    try:
        spot = load_spot()
        sub = spot.loc[
            (spot["day"] == day)
            & (spot["minute"] >= 9 * 60 + 15)
            & (spot["Datetime"] <= up_to)
        ].sort_values("Datetime")
        for _, r in sub.iterrows():
            ts = pd.Timestamp(r["Datetime"]).floor("min")
            by_ts[ts] = (
                ts,
                float(r["Close"]),
                float(r["High"]) if np.isfinite(r["High"]) else float(r["Close"]),
                float(r["Low"]) if np.isfinite(r["Low"]) else float(r["Close"]),
            )
    except Exception:
        pass

    for ts, c, h, lo in existing or []:
        ts = pd.Timestamp(ts).floor("min")
        if ts.normalize() != day or ts > up_to:
            continue
        by_ts[ts] = (ts, float(c), float(h), float(lo))

    return [by_ts[k] for k in sorted(by_ts.keys())]


def _merge_combine_features(
    candidate: dict[str, Any],
    feat_row: dict[str, Any],
) -> dict[str, Any]:
    """Overlay PROCESSED-combine features; keep request premiums / strikes."""
    keep = {
        k: candidate[k]
        for k in (
            "wing_k",
            "pe_strike",
            "ce_strike",
            "pe_close",
            "ce_close",
            "pe_oi",
            "ce_oi",
            "pe_volume",
            "ce_volume",
            "expiry",
            "spot_close",
        )
        if k in candidate and candidate[k] is not None
    }
    out = dict(candidate)
    for k, v in feat_row.items():
        if k in _SKIP_COMBINE_KEYS:
            continue
        if k in keep:
            continue
        out[k] = v
    out.update(keep)
    out.pop("p120", None)
    return out


def enrich_candidates_built_in_signals(
    candidates: list[dict[str, Any]],
    *,
    datetime: pd.Timestamp | str,
    spot_ring: list[tuple[pd.Timestamp, float, float, float]] | None = None,
    trade_date=None,
    predict_entry=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Strip client p120/filters; fill from PROCESSED combine features (+ predict_entry).

    predict_entry: optional callable(row)->float (ModelStore.predict_entry). If omitted,
    p120 is left unset so the caller can predict after greek enrich.
    """
    from feature_cache import combine_feature_row

    ts = pd.Timestamp(datetime).floor("min")
    td = trade_date or ts.date()
    bars = hydrate_spot_bars_for_day(td, up_to=ts, existing=spot_ring)
    spot_filters = trend_filters_from_bars(bars, ts)

    meta: dict[str, Any] = {
        "stripped_client_signals": True,
        "feature_source_policy": "processed_combine_then_predict",
        "spot_filter_source": "nifty_spot+ring" if bars else "none",
        "n_spot_bars": len(bars),
        "combine_feature_wings": [],
        "combine_predict_wings": [],
        "spot_filter_wings": [],
        "missing_p120_wings": [],
    }

    out: list[dict[str, Any]] = []
    for raw in candidates:
        c = strip_client_built_in_signals(raw)
        wk = int(c["wing_k"])
        pe_s = float(c["pe_strike"]) if c.get("pe_strike") is not None else None
        ce_s = float(c["ce_strike"]) if c.get("ce_strike") is not None else None
        feat = combine_feature_row(ts, wing_k=wk, pe_strike=pe_s, ce_strike=ce_s)
        if feat is not None:
            c = _merge_combine_features(c, feat)
            meta["combine_feature_wings"].append(wk)
            for k in _TREND_KEYS:
                if k in feat and feat[k] is not None and pd.notna(feat[k]):
                    c[k] = float(feat[k])
            if predict_entry is not None:
                try:
                    c["p120"] = float(predict_entry(c))
                    meta["combine_predict_wings"].append(wk)
                except Exception:
                    meta["missing_p120_wings"].append(wk)
            else:
                meta["missing_p120_wings"].append(wk)
        else:
            for k, v in spot_filters.items():
                c.setdefault(k, v)
            meta["spot_filter_wings"].append(wk)
            if c.get("p120") is None:
                meta["missing_p120_wings"].append(wk)
        # ensure filters present
        for k, v in spot_filters.items():
            c.setdefault(k, v)
        out.append(c)
    return out, meta
