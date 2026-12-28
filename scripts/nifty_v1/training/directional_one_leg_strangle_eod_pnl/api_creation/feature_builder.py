"""
Feature builder: day-static from prepare_day + on-the-fly from each new bar.

Precomputed (once / morning):
  tte_days, day_of_week, is_expiry_day, wing_winrate_*, 09:16/prior anchors

On-the-fly (every minute from 09:45+):
  spot/VIX path & S-R block, option levels/greeks, short lags, dsp_0916, etc.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from config import FEATURE_COLS, STRATEGY
from session_state import SessionState


def _pct_chg(now: float, then: float, *, as_pct: bool) -> float:
    if not (np.isfinite(now) and np.isfinite(then)):
        return float("nan")
    if as_pct:
        if then == 0:
            return float("nan")
        return (now / then - 1.0) * 100.0
    return now - then


def _lookup_wing_at(hist: list, ts: pd.Timestamp, lag_min: int):
    target = ts - pd.Timedelta(minutes=int(lag_min))
    hit = None
    for s in hist:
        if s.ts <= target:
            hit = s
        else:
            break
    return hit


def _spot_at(state: SessionState, ts: pd.Timestamp, lag_min: int) -> float:
    target = ts - pd.Timedelta(minutes=int(lag_min))
    # if lag reaches before first live bar, fall back to 0916/0915 anchors
    px = np.nan
    for b in state.spot_bars:
        if b.ts <= target:
            px = b.close
        else:
            break
    if not np.isfinite(px):
        if target.time() <= pd.Timestamp("1990-01-01 09:16").time() and np.isfinite(state.spot_0916):
            return float(state.spot_0916)
        if np.isfinite(state.spot_0915):
            return float(state.spot_0915)
    return float(px)


def _vix_at(state: SessionState, ts: pd.Timestamp, lag_min: int) -> float:
    target = ts - pd.Timedelta(minutes=int(lag_min))
    keys = [k for k in state.vix_by_min if k <= target]
    if keys:
        return float(state.vix_by_min[max(keys)])
    if np.isfinite(state.vix_0916):
        return float(state.vix_0916)
    return float("nan")


def atm_strike(spot: float, step: float | None = None) -> float:
    step = float(STRATEGY["strike_step"] if step is None else step)
    # Ties go to the lower strike, as in target labeling.
    return float(np.ceil(float(spot) / step - 0.5) * step)


def wing_strike(spot: float, side: str, wing_k: int, step: float | None = None) -> float:
    atm = atm_strike(spot, step)
    step = float(STRATEGY["strike_step"] if step is None else step)
    k = int(wing_k)
    if str(side).upper() == "CE":
        return atm + k * step
    return atm - k * step


def build_spot_features(state: SessionState, ts: pd.Timestamp) -> dict[str, float]:
    """On-the-fly spot/VIX/S-R block."""
    empty = {
        "path_eff": float("nan"),
        "move_vs_r5": float("nan"),
        "broke_sess_high": 0.0,
        "broke_sess_low": 0.0,
        "broke_roll30_high": 0.0,
        "broke_roll30_low": 0.0,
        "range_loc": float("nan"),
        "break_up_thrust": 0.0,
        "break_dn_thrust": 0.0,
        "break_up_age_min": 0.0,
        "break_dn_age_min": 0.0,
        "false_break_up_15m": 0.0,
        "false_break_dn_15m": 0.0,
        "broke_vwap": 0.0,
        "dist_vwap_pct": float("nan"),
        "mins_above_resist_15": 0.0,
        "mins_below_support_15": 0.0,
        "extension_from_break_pct": 0.0,
        "d_spot_pct_5m": float("nan"),
        "d_spot_pct_15m": float("nan"),
        "d_spot_pct_30m": float("nan"),
        "d_spot_pct_0916": float("nan"),
        "d_spot_pct_prior_eod": float("nan"),
        "d_vix_5m": float("nan"),
        "d_vix_15m": float("nan"),
        "d_vix_30m": float("nan"),
        "d_vix_0916": float("nan"),
        "d_vix_prior_eod": float("nan"),
    }
    if not state.spot_bars:
        return empty

    bar = state.spot_bars[-1]
    for b in state.spot_bars:
        if b.ts <= ts:
            bar = b
    px = float(bar.close)
    minute = int(ts.hour * 60 + ts.minute)

    p0 = float(state.spot_0915) if np.isfinite(state.spot_0915) else float("nan")
    path_eff = abs(px - p0) / state._path_acc if np.isfinite(p0) and state._path_acc > 0 else float("nan")
    move_vs_r5 = float("nan")
    if (
        np.isfinite(px)
        and np.isfinite(state.prior_eod_spot)
        and state.prior_eod_spot > 0
        and np.isfinite(state.r5_norm)
        and state.r5_norm > 0
    ):
        move_vs_r5 = abs(px - float(state.prior_eod_spot)) / (
            float(state.prior_eod_spot) * float(state.r5_norm)
        )

    if state._hist:
        h = state._hist[-1]
        broke_hi, broke_lo = float(h[4]), float(h[5])
        resist, support = h[2], h[3]
    else:
        broke_hi = broke_lo = 0.0
        resist = support = np.nan

    roll_hi = roll_lo = np.nan
    for b in reversed(state.spot_bars):
        if b.ts > ts:
            continue
        if int(b.ts.hour * 60 + b.ts.minute) <= minute - 30:
            break
        if b.ts == bar.ts:
            continue
        roll_hi = b.high if not np.isfinite(roll_hi) else max(roll_hi, b.high)
        roll_lo = b.low if not np.isfinite(roll_lo) else min(roll_lo, b.low)
    broke_r30_hi = float(px > roll_hi) if np.isfinite(roll_hi) else 0.0
    broke_r30_lo = float(px < roll_lo) if np.isfinite(roll_lo) else 0.0

    sess_hi = state._sess_hi if state._sess_hi > -np.inf else np.nan
    sess_lo = state._sess_lo if state._sess_lo < np.inf else np.nan
    rng = sess_hi - sess_lo if np.isfinite(sess_hi) and np.isfinite(sess_lo) else np.nan
    range_loc = (px - sess_lo) / rng if np.isfinite(rng) and rng > 0 else float("nan")

    scale = state.prior_day_range if np.isfinite(state.prior_day_range) and state.prior_day_range > 0 else np.nan
    break_up_thrust = max(0.0, px - resist) / scale if np.isfinite(resist) and np.isfinite(scale) else 0.0
    break_dn_thrust = max(0.0, support - px) / scale if np.isfinite(support) and np.isfinite(scale) else 0.0

    if state._up_break_min is not None and np.isfinite(state._up_break_px) and px >= state._up_break_px:
        break_up_age = float(minute - state._up_break_min)
    else:
        break_up_age = 0.0
    if state._dn_break_min is not None and np.isfinite(state._dn_break_px) and px <= state._dn_break_px:
        break_dn_age = float(minute - state._dn_break_min)
    else:
        break_dn_age = 0.0

    false_up = float(
        np.isfinite(state._false_up_level)
        and minute <= state._false_up_until
        and px < state._false_up_level
        and any(h[4] == 1 for h in state._hist if minute - 15 <= h[0] < minute)
    )
    false_dn = float(
        np.isfinite(state._false_dn_level)
        and minute <= state._false_dn_until
        and px > state._false_dn_level
        and any(h[5] == 1 for h in state._hist if minute - 15 <= h[0] < minute)
    )

    vwap = state._tp_sum / state._tp_n if state._tp_n > 0 else np.nan
    broke_vwap = float(px > vwap) if np.isfinite(vwap) else 0.0
    dist_vwap = (px - vwap) / px * 100.0 if np.isfinite(vwap) and px > 0 else float("nan")

    recent = [h for h in state._hist if minute - 15 < h[0] <= minute]
    mins_above = float(sum(h[4] for h in recent))
    mins_below = float(sum(h[5] for h in recent))

    if broke_hi > 0 and np.isfinite(state._up_break_px) and state._up_break_px > 0:
        extension = (px - state._up_break_px) / state._up_break_px * 100.0
    elif broke_lo > 0 and np.isfinite(state._dn_break_px) and state._dn_break_px > 0:
        extension = (px - state._dn_break_px) / state._dn_break_px * 100.0
    else:
        extension = 0.0

    vix_now = state.latest_vix()
    return {
        "path_eff": float(path_eff),
        "move_vs_r5": float(move_vs_r5),
        "broke_sess_high": float(broke_hi),
        "broke_sess_low": float(broke_lo),
        "broke_roll30_high": float(broke_r30_hi),
        "broke_roll30_low": float(broke_r30_lo),
        "range_loc": float(range_loc),
        "break_up_thrust": float(break_up_thrust),
        "break_dn_thrust": float(break_dn_thrust),
        "break_up_age_min": float(break_up_age),
        "break_dn_age_min": float(break_dn_age),
        "false_break_up_15m": float(false_up),
        "false_break_dn_15m": float(false_dn),
        "broke_vwap": float(broke_vwap),
        "dist_vwap_pct": float(dist_vwap),
        "mins_above_resist_15": float(mins_above),
        "mins_below_support_15": float(mins_below),
        "extension_from_break_pct": float(extension),
        "d_spot_pct_5m": _pct_chg(px, _spot_at(state, ts, 5), as_pct=True),
        "d_spot_pct_15m": _pct_chg(px, _spot_at(state, ts, 15), as_pct=True),
        "d_spot_pct_30m": _pct_chg(px, _spot_at(state, ts, 30), as_pct=True),
        "d_spot_pct_0916": _pct_chg(px, state.spot_0916, as_pct=True),
        "d_spot_pct_prior_eod": _pct_chg(px, state.prior_eod_spot, as_pct=True),
        "d_vix_5m": _pct_chg(vix_now, _vix_at(state, ts, 5), as_pct=False),
        "d_vix_15m": _pct_chg(vix_now, _vix_at(state, ts, 15), as_pct=False),
        "d_vix_30m": _pct_chg(vix_now, _vix_at(state, ts, 30), as_pct=False),
        "d_vix_0916": _pct_chg(vix_now, state.vix_0916, as_pct=False),
        "d_vix_prior_eod": _pct_chg(vix_now, state.prior_eod_vix, as_pct=False),
    }


def build_candidate_features(
    state: SessionState,
    ts: pd.Timestamp,
    *,
    trade_date: date | None = None,
    expiry: str | date | None = None,
    input_wings: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Merge precomputed day template + on-the-fly bar features for each wing.

    Only wings present on this minute are scored. A wing missing from the
    current input is not filled from an older snap or a nearest strike.
    """
    ts = pd.Timestamp(ts).floor("min")
    present: set[tuple[str, int]] | None = None
    if input_wings is not None:
        present = set()
        for w in input_wings:
            try:
                present.add((str(w["side"]).upper(), int(w["wing_k"])))
            except Exception:
                continue
    # day-static from prepare (fallback compute if prepare skipped)
    if state.day_feats:
        day = {
            "tte_days": float(state.day_feats.get("tte_days", np.nan)),
            "day_of_week": float(state.day_feats.get("day_of_week", np.nan)),
            "is_expiry_day": float(state.day_feats.get("is_expiry_day", np.nan)),
        }
        exp = pd.Timestamp(expiry or state.expiry or (trade_date or ts.date())).normalize()
    else:
        td = trade_date or (state.trade_date or ts.date())
        exp = pd.Timestamp(expiry or state.expiry or td).normalize()
        day = {
            "tte_days": float((exp.date() - pd.Timestamp(td).date()).days),
            "day_of_week": float(pd.Timestamp(td).weekday()),
            "is_expiry_day": float(pd.Timestamp(td).normalize() == exp),
        }

    spot = state.latest_spot()
    vix = state.latest_vix()
    spot_feats = build_spot_features(state, ts)

    rows: list[dict[str, Any]] = []
    for (side, wing_k), hist in state.wing_hist.items():
        if present is not None and (str(side).upper(), int(wing_k)) not in present:
            continue
        snap = None
        for s in hist:
            if s.ts <= ts:
                snap = s
            else:
                break
        if snap is None or pd.Timestamp(snap.ts).floor("min") != ts:
            continue
        credit = snap.option_close / spot if np.isfinite(spot) and spot > 0 else float("nan")
        s15 = _lookup_wing_at(hist, ts, 15)
        prior = state.prior_eod_wing.get((side, wing_k), {})
        wr = state.wing_winrate.get((side, wing_k), {})

        def lag_metric(attr: str, lag: int) -> float:
            s = _lookup_wing_at(hist, ts, lag)
            now = getattr(snap, attr) if attr != "credit_pct_spot" else credit
            if s is None:
                # fall back to prior-eod wing for long lags when feed starts at 09:45
                if lag >= 30 and attr in prior:
                    then = prior.get(attr if attr != "credit_pct_spot" else "credit_pct_spot", np.nan)
                    return _pct_chg(now, then, as_pct=False)
                return float("nan")
            then = (
                getattr(s, attr)
                if attr != "credit_pct_spot"
                else (s.option_close / spot if np.isfinite(spot) and spot > 0 else float("nan"))
            )
            return _pct_chg(now, then, as_pct=False)

        def vs_0916(attr: str) -> float:
            # without early ticks: use first snap of day as 0916 proxy, else prior
            s0916 = None
            for s in hist:
                if s.ts.time() <= pd.Timestamp("1990-01-01 09:16").time():
                    s0916 = s
                if s.ts.time() > pd.Timestamp("1990-01-01 09:16").time():
                    break
            now = getattr(snap, attr) if attr != "credit_pct_spot" else credit
            if s0916 is None:
                then = prior.get(attr if attr != "credit_pct_spot" else "credit_pct_spot", np.nan)
                return _pct_chg(now, then, as_pct=False)
            then = (
                getattr(s0916, attr)
                if attr != "credit_pct_spot"
                else (s0916.option_close / spot if np.isfinite(spot) and spot > 0 else float("nan"))
            )
            return _pct_chg(now, then, as_pct=False)

        def vs_prior(attr: str) -> float:
            now = getattr(snap, attr) if attr != "credit_pct_spot" else credit
            then = prior.get(attr, np.nan)
            return _pct_chg(now, then, as_pct=False)

        vega_15 = getattr(s15, "vega", np.nan) if s15 is not None else np.nan
        gamma_15 = getattr(s15, "gamma", np.nan) if s15 is not None else np.nan

        row: dict[str, Any] = {
            "side": side,
            "wing_k": int(wing_k),
            "strike": float(snap.strike),
            "ExpiryDate": str(exp.date()),
            "option_close": float(snap.option_close),
            **day,  # precomputed
            "is_call": 1.0 if side == "CE" else 0.0,
            "vix_close": float(vix),
            "iv": float(snap.iv),
            "abs_delta": float(snap.abs_delta),
            "vega": float(snap.vega),
            "gamma": float(snap.gamma),
            "vega_chg_15m": _pct_chg(snap.vega, vega_15, as_pct=False),
            "gamma_chg_15m": _pct_chg(snap.gamma, gamma_15, as_pct=False),
            "credit_pct_spot": float(credit),
            "break_aligned_with_side": float(
                spot_feats["broke_sess_high"] if side == "CE" else spot_feats["broke_sess_low"]
            ),
            # precomputed per-wing
            "wing_winrate_3d": float(wr.get("wing_winrate_3d", np.nan)),
            "wing_winrate_7d": float(wr.get("wing_winrate_7d", np.nan)),
            "d_iv_5m": lag_metric("iv", 5),
            "d_iv_15m": lag_metric("iv", 15),
            "d_iv_30m": lag_metric("iv", 30),
            "d_iv_0916": vs_0916("iv"),
            "d_iv_prior_eod": vs_prior("iv"),
            "d_abs_delta_5m": lag_metric("abs_delta", 5),
            "d_abs_delta_15m": lag_metric("abs_delta", 15),
            "d_abs_delta_30m": lag_metric("abs_delta", 30),
            "d_abs_delta_0916": vs_0916("abs_delta"),
            "d_abs_delta_prior_eod": vs_prior("abs_delta"),
            "d_vega_5m": lag_metric("vega", 5),
            "d_vega_15m": lag_metric("vega", 15),
            "d_vega_30m": lag_metric("vega", 30),
            "d_vega_0916": vs_0916("vega"),
            "d_vega_prior_eod": vs_prior("vega"),
            "d_gamma_5m": lag_metric("gamma", 5),
            "d_gamma_15m": lag_metric("gamma", 15),
            "d_gamma_30m": lag_metric("gamma", 30),
            "d_gamma_0916": vs_0916("gamma"),
            "d_gamma_prior_eod": vs_prior("gamma"),
            "d_credit_pct_5m": lag_metric("credit_pct_spot", 5),
            "d_credit_pct_15m": lag_metric("credit_pct_spot", 15),
            "d_credit_pct_30m": lag_metric("credit_pct_spot", 30),
            "d_credit_pct_0916": vs_0916("credit_pct_spot"),
            "d_credit_pct_prior_eod": vs_prior("credit_pct_spot"),
        }
        row.update(spot_feats)
        for c in FEATURE_COLS:
            row.setdefault(c, float("nan"))
        rows.append(row)
    return rows


def align_onthefly_to_joined(
    onthefly_rows: list[dict[str, Any]],
    joined_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Historical BT parity helper.

    Joined/combine may omit some wings and leave lag features as NaN. Onthefly can
    fill those and score extra exact-ATM wings, which changes andgate winners.
    Restrict to the joined wing set and overwrite FEATURE_COLS from joined (finite
    values + NaN masks) so model inputs match the training distribution. Tiny
    onthefly float drift (credit lags / vwap) is enough to flip andgate winners.
    Live hybrid should not call this.
    """
    if not joined_rows:
        return list(onthefly_rows)
    by_j: dict[tuple[str, int], dict[str, Any]] = {}
    for j in joined_rows:
        try:
            key = (str(j["side"]).upper(), int(j["wing_k"]))
        except Exception:
            continue
        by_j[key] = j
    out: list[dict[str, Any]] = []
    for r in onthefly_rows:
        try:
            key = (str(r["side"]).upper(), int(r["wing_k"]))
        except Exception:
            continue
        j = by_j.get(key)
        if j is None:
            continue
        row = dict(r)
        for c in FEATURE_COLS:
            jv = j.get(c)
            if jv is None:
                row[c] = float("nan")
                continue
            try:
                fv = float(jv)
            except Exception:
                row[c] = float("nan")
                continue
            row[c] = fv if np.isfinite(fv) else float("nan")
        out.append(row)
    return out
