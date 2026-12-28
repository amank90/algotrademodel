"""Locked AND-gate entry + TP/rev/hold exit (same knobs as tuned notebook)."""
from __future__ import annotations

from datetime import time as dt_time
from typing import Any

import numpy as np
import pandas as pd

from config import HORIZONS, STRATEGY
from model_store import ModelStore
from session_state import OpenTrade, SessionState


def _in_entry_window(t: dt_time) -> bool:
    return STRATEGY["entry_clock_start"] <= t <= STRATEGY["entry_clock_end"]


def premium_return_pct(entry_debit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_debit) or not np.isfinite(exit_credit) or entry_debit <= 0:
        return float("nan")
    entry_px = float(entry_debit) * (1.0 + float(STRATEGY["slip_entry"]))
    exit_px = float(exit_credit) * (1.0 - float(STRATEGY["slip_exit"]))
    if entry_px <= 0:
        return float("nan")
    return (exit_px / entry_px - 1.0) * 100.0


def entry_details_from_trade(tr: OpenTrade) -> dict[str, Any]:
    """Portable entry block — client must pass this back on every exit/hold call."""
    return {
        "side": tr.side,
        "wing_k": int(tr.wing_k),
        "strike": float(tr.strike),
        "expiry": str(tr.expiry),
        "entry_ts": str(tr.entry_ts),
        "entry_premium": float(tr.entry_premium),
        "entry_spot": float(tr.entry_spot),
        "entry_i": int(tr.entry_i),
    }


def open_trade_from_entry_details(ed: dict[str, Any]) -> OpenTrade:
    required = ("side", "wing_k", "strike", "expiry", "entry_ts", "entry_premium", "entry_spot")
    missing = [k for k in required if ed.get(k) is None]
    if missing:
        raise KeyError(f"entry_details missing fields: {missing}")
    return OpenTrade(
        side=str(ed["side"]).upper(),
        wing_k=int(ed["wing_k"]),
        strike=float(ed["strike"]),
        expiry=str(ed["expiry"]),
        entry_ts=pd.Timestamp(ed["entry_ts"]),
        entry_premium=float(ed["entry_premium"]),
        entry_spot=float(ed["entry_spot"]),
        entry_i=int(ed.get("entry_i", 1)),
    )


def apply_entry_details(state: SessionState, ed: dict[str, Any] | None) -> OpenTrade:
    """Restore open trade from client-passed entry_details (mandatory for exit)."""
    if not ed:
        raise KeyError(
            "entry_details required for exit — use entry_details from a prior enter response"
        )
    tr = open_trade_from_entry_details(ed)
    state.open_trade = tr
    # In-trade again: cooldown free_at only applies after a flat exit
    state.free_at = None
    if state.n_entries_today < tr.entry_i:
        state.n_entries_today = tr.entry_i
    return tr


def filter_exact_atm_wings(
    rows: list[dict[str, Any]],
    spot: float,
) -> list[dict[str, Any]]:
    """
    Keep only legs whose strike matches ATM±wing_k×step (same as target labeling).

    Drops nearest-strike substitutes — those are not real wing_k contracts in BT/target,
    and they can steal the andgate (e.g. fake PE9 beating real PE8).
    """
    from feature_builder import wing_strike

    if not np.isfinite(spot) or spot <= 0:
        return list(rows)
    out: list[dict[str, Any]] = []
    for r in rows:
        try:
            side = str(r["side"]).upper()
            wing_k = int(r["wing_k"])
            strike = float(r["strike"])
            px = float(r.get("option_close", np.nan))
        except Exception:
            continue
        if not (np.isfinite(px) and px > 0):
            continue
        expected = float(wing_strike(float(spot), side, wing_k))
        if abs(strike - expected) > 0.51:
            continue
        out.append(r)
    return out


def score_candidates(
    store: ModelStore,
    feature_rows: list[dict[str, Any]],
    monday: str | None = None,
) -> list[dict[str, Any]]:
    if not store.loaded:
        raise RuntimeError("models not loaded; POST /models/load with model_upload=true first")
    preds = store.predict_sides(feature_rows, monday=monday)
    out = []
    for row, p in zip(feature_rows, preds):
        r = dict(row)
        r.update(p)
        out.append(r)
    return out


def andgate_select(scored: list[dict[str, Any]]) -> dict[str, Any] | None:
    thr = STRATEGY["thr_by_h"]
    dsp_thr = float(STRATEGY["force_dsp0916"])
    qual = []
    for r in scored:
        ok = True
        for h in HORIZONS:
            key = f"pred_p_{h}"
            if key not in r or not np.isfinite(r[key]) or float(r[key]) < float(thr[h]):
                ok = False
                break
        if not ok:
            continue
        dsp = float(r.get("d_spot_pct_0916", np.nan))
        side = str(r["side"]).upper()
        if not np.isfinite(dsp):
            continue
        if side == "CE" and dsp < dsp_thr:
            continue
        if side == "PE" and dsp > -dsp_thr:
            continue
        preds = [float(r[f"pred_p_{h}"]) for h in HORIZONS]
        r = dict(r)
        r["rank_score"] = float(np.mean(preds))
        qual.append(r)
    if not qual:
        return None
    return max(qual, key=lambda x: x["rank_score"])


def evaluate_exit(
    state: SessionState,
    *,
    now: pd.Timestamp,
    option_close: float,
    spot_close: float,
) -> dict[str, Any]:
    tr = state.open_trade
    if tr is None:
        return {
            "action": "flat",
            "reason": "no_open_trade",
            "error": "entry must be done first; pass entry_details from enter response",
        }

    ed = entry_details_from_trade(tr)
    held = int((pd.Timestamp(now) - pd.Timestamp(tr.entry_ts)).total_seconds() // 60)
    ret = premium_return_pct(tr.entry_premium, float(option_close))
    spot_ret = (
        (float(spot_close) / float(tr.entry_spot) - 1.0) * 100.0
        if np.isfinite(tr.entry_spot) and tr.entry_spot != 0
        else float("nan")
    )
    tp = float(STRATEGY["take_profit_pct"])
    rev = float(STRATEGY["rev_spot_pct"])
    hold_m = int(STRATEGY["hold_minutes"])
    side = tr.side.upper()

    reason = None
    if np.isfinite(ret) and ret >= tp:
        reason = "take_profit"
    elif np.isfinite(spot_ret):
        if side == "CE" and spot_ret <= -rev:
            reason = "rev_spot"
        elif side == "PE" and spot_ret >= rev:
            reason = "rev_spot"
    if reason is None and held >= hold_m:
        reason = f"hold_{hold_m}m"

    if reason is None:
        return {
            "action": "hold",
            "side": tr.side,
            "wing_k": tr.wing_k,
            "strike": tr.strike,
            "held_minutes": held,
            "premium_return_pct": ret,
            "spot_return_pct": spot_ret,
            "entry_premium": tr.entry_premium,
            "mark_premium": float(option_close),
            "entry_details": ed,  # keep passing on subsequent exit calls
        }

    # close
    state.open_trade = None
    state.free_at = pd.Timestamp(now) + pd.Timedelta(minutes=int(STRATEGY["reentry_cooldown_min"]))
    return {
        "action": "exit",
        "exit_reason": reason,
        "side": tr.side,
        "wing_k": tr.wing_k,
        "strike": tr.strike,
        "held_minutes": held,
        "premium_return_pct": ret,
        "spot_return_pct": spot_ret,
        "entry_premium": tr.entry_premium,
        "exit_premium": float(option_close),
        "free_at": str(state.free_at),
        "entry_details": ed,  # closed trade's entry snapshot
    }


def evaluate_entry(
    state: SessionState,
    store: ModelStore,
    *,
    now: pd.Timestamp,
    scored_rows: list[dict[str, Any]],
    monday: str | None = None,
    fill=None,
) -> dict[str, Any]:
    if not store.loaded:
        raise RuntimeError("models not loaded; POST /models/load with model_upload=true first")
    t = pd.Timestamp(now).time()
    if not _in_entry_window(t):
        return {"action": "no_entry", "reason": "outside_entry_window"}
    if state.open_trade is not None:
        return {
            "action": "no_entry",
            "reason": "already_in_trade",
            "entry_details": entry_details_from_trade(state.open_trade),
        }
    max_e = int(STRATEGY["max_entries_per_day"])
    if state.n_entries_today >= max_e:
        return {
            "action": "no_entry",
            "reason": "max_entries_reached",
            "entries_today": int(state.n_entries_today),
            "max_entries_per_day": max_e,
            "entries_remaining": 0,
        }
    if state.free_at is not None and pd.Timestamp(now) < pd.Timestamp(state.free_at):
        # Same as notebook: REENTRY_COOLDOWN_MIN=15 after any exit (free_at = exit_dt + 15m)
        cd_min = int(STRATEGY["reentry_cooldown_min"])
        free_at = pd.Timestamp(state.free_at)
        mins_left = max(
            0,
            int(np.ceil((free_at - pd.Timestamp(now)).total_seconds() / 60.0)),
        )
        return {
            "action": "no_entry",
            "reason": "in_cooldown_period",
            "message": (
                f"in cooldown period — next entry allowed at {free_at} "
                f"({cd_min}m after last exit; {mins_left}m remaining)"
            ),
            "free_at": str(free_at),
            "cooldown_minutes": cd_min,
            "minutes_remaining": mins_left,
            "entries_today": int(state.n_entries_today),
            "max_entries_per_day": max_e,
            "entries_remaining": max(0, max_e - int(state.n_entries_today)),
        }

    week = monday or store.active_week()
    spot = float(state.latest_spot())
    candidates = filter_exact_atm_wings(scored_rows, spot)
    scored = score_candidates(store, candidates, monday=week)
    best = andgate_select(scored)
    if best is None:
        return {
            "action": "no_entry",
            "reason": "andgate_not_met",
            "week": week,
            "n_candidates": len(scored),
            "n_wings_in": len(scored_rows),
            "n_exact_atm_wings": len(candidates),
            "entries_today": int(state.n_entries_today),
            "max_entries_per_day": max_e,
            "entries_remaining": max(0, max_e - int(state.n_entries_today)),
        }

    # hard cap: never exceed max_entries_per_day
    entry_i = state.n_entries_today + 1
    if entry_i > max_e:
        return {
            "action": "no_entry",
            "reason": "max_entries_reached",
            "entries_today": int(state.n_entries_today),
            "max_entries_per_day": max_e,
            "entries_remaining": 0,
        }
    entry_px, entry_spot = float(best["option_close"]), float(state.latest_spot())
    if fill is not None:
        entry_px, entry_spot = fill(str(best["side"]).upper(), float(best["strike"]))
        if not (np.isfinite(entry_px) and entry_px > 0):
            return {"action": "no_entry", "reason": "no_fill_price"}
    state.n_entries_today = entry_i
    state.open_trade = OpenTrade(
        side=str(best["side"]).upper(),
        wing_k=int(best["wing_k"]),
        strike=float(best["strike"]),
        expiry=str(best.get("ExpiryDate") or state.expiry),
        entry_ts=pd.Timestamp(now),
        entry_premium=float(entry_px),
        entry_spot=float(entry_spot),
        entry_i=entry_i,
    )
    ed = entry_details_from_trade(state.open_trade)
    return {
        "action": "enter",
        "week": week,
        "side": ed["side"],
        "wing_k": ed["wing_k"],
        "strike": ed["strike"],
        "expiry": ed["expiry"],
        "entry_i": ed["entry_i"],
        "entry_premium": ed["entry_premium"],
        "entry_spot": ed["entry_spot"],
        "entry_ts": ed["entry_ts"],
        "entry_details": ed,  # client must store & pass this for exit
        "entries_today": int(state.n_entries_today),
        "max_entries_per_day": max_e,
        "entries_remaining": max(0, max_e - int(state.n_entries_today)),
        "rank_score": float(best["rank_score"]),
        "d_spot_pct_0916": float(best.get("d_spot_pct_0916", np.nan)),
        "pred": {h: float(best.get(f"pred_p_{h}", np.nan)) for h in HORIZONS},
        "thr": dict(STRATEGY["thr_by_h"]),
        "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call.",
    }


def decide(
    state: SessionState,
    store: ModelStore,
    *,
    now: pd.Timestamp,
    feature_rows: list[dict[str, Any]],
    mark_option_close: float | None = None,
    spot_close: float | None = None,
    monday: str | None = None,
    entry_details: dict[str, Any] | None = None,
    mode: str = "auto",
) -> dict[str, Any]:
    """
    mode=entry → AND-gate entry (requires loaded models)
    mode=exit  → requires entry_details from a prior enter
    mode=auto  → exit if entry_details provided / open trade, else entry
    """
    if not store.loaded:
        raise RuntimeError("models not loaded; POST /models/load with model_upload=true first")

    mode = str(mode or "auto").lower()
    if mode == "exit" or (mode == "auto" and entry_details is not None):
        apply_entry_details(state, entry_details)
        px = mark_option_close
        if px is None and state.open_trade is not None:
            for r in feature_rows:
                if (
                    str(r.get("side")).upper() == state.open_trade.side
                    and int(r.get("wing_k", -1)) == state.open_trade.wing_k
                ):
                    px = float(r["option_close"])
                    break
        if px is None:
            return {
                "action": "hold",
                "reason": "missing_mark_premium",
                "entry_details": entry_details,
            }
        spot = float(spot_close) if spot_close is not None else float(state.latest_spot())
        return evaluate_exit(state, now=now, option_close=float(px), spot_close=spot)

    if mode == "auto" and state.open_trade is not None:
        # in-memory open trade without client entry_details — still require details for clarity
        return {
            "action": "hold",
            "reason": "pass_entry_details_for_exit",
            "entry_details": entry_details_from_trade(state.open_trade),
            "note": "open trade exists in session; call mode=exit with entry_details",
        }

    return evaluate_entry(state, store, now=now, scored_rows=feature_rows, monday=monday)
