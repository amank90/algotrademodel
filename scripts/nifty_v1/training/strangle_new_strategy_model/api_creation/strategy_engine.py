"""3-model short-strangle decide: min(p90,p120) wing pick, week thr + wing set, trend filters, path exit, 5m SL."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from config import STRATEGY
from feature_cache import p_path_from_scored_book
from model_store import ModelStore
from session_state import OpenStrangle, SessionState
from thr_store import ThrStore


def wing_pair_strikes(spot: float, wing_k: int) -> tuple[float, float]:
    """Exact PE/CE strikes for a wing: ATM −/+ wing_k × strike step."""
    step = float(STRATEGY["strike_step"])
    atm = float(round(float(spot) / step) * step)
    k = int(wing_k)
    return atm - k * step, atm + k * step


def filter_present_exact_strangles(
    candidates: list[dict[str, Any]] | None,
    spot: float,
) -> list[dict[str, Any]]:
    """
    Keep only wings present in the input, with both legs and exact ATM strikes.

    A missing wing is left out. A nearest-strike substitute is not treated as
    that wing_k.
    """
    out: list[dict[str, Any]] = []
    spot_ok = np.isfinite(spot) and float(spot) > 0
    for c in candidates or []:
        try:
            wing_k = int(c["wing_k"])
            pe_strike = float(c["pe_strike"])
            ce_strike = float(c["ce_strike"])
            pe_close = float(c["pe_close"])
            ce_close = float(c["ce_close"])
        except Exception:
            continue
        if not (np.isfinite(pe_close) and pe_close > 0 and np.isfinite(ce_close) and ce_close > 0):
            continue
        if spot_ok:
            pe_exp, ce_exp = wing_pair_strikes(float(spot), wing_k)
            if abs(pe_strike - pe_exp) > 0.51 or abs(ce_strike - ce_exp) > 0.51:
                continue
        row = dict(c)
        row["wing_k"] = wing_k
        row["pe_strike"] = pe_strike
        row["ce_strike"] = ce_strike
        row["pe_close"] = pe_close
        row["ce_close"] = ce_close
        out.append(row)
    return out


def capital_return_pct(
    entry_pe: float,
    entry_ce: float,
    exit_pe: float,
    exit_ce: float,
    *,
    slip_entry: float | None = None,
    slip_exit: float | None = None,
    lot: int | None = None,
    capital: float | None = None,
) -> float:
    se = float(STRATEGY["slip_entry"] if slip_entry is None else slip_entry)
    sx = float(STRATEGY["slip_exit"] if slip_exit is None else slip_exit)
    lot = int(STRATEGY["lot_size"] if lot is None else lot)
    capital = float(STRATEGY["capital"] if capital is None else capital)
    entry_credit = (float(entry_pe) + float(entry_ce)) * (1.0 - se)
    exit_credit = (float(exit_pe) + float(exit_ce)) * (1.0 + sx)
    points = entry_credit - exit_credit
    return float(points * lot / capital * 100.0)


def _in_entry_window(ts: pd.Timestamp) -> bool:
    t = ts.time()
    return STRATEGY["entry_clock_start"] <= t <= STRATEGY["entry_clock_end"]


def _in_feed_window(ts: pd.Timestamp) -> bool:
    t = ts.time()
    return STRATEGY["feed_start"] <= t <= STRATEGY["feed_end"]


def is_decide_5m_bar(ts: pd.Timestamp) -> bool:
    """Exit/SL/path decide clocks must land on 5m marks (BT mtm_5m grain)."""
    ts = pd.Timestamp(ts).floor("min")
    step = int(STRATEGY.get("decide_bar_min", 5))
    return int(ts.minute) % step == 0 and int(ts.second) == 0


def is_entry_clock(ts: pd.Timestamp) -> bool:
    """
    Locked BT entry clocks: 15m grid inside 09:45–13:15
    (09:45, 10:00, …, 13:15). Exit/SL still 5m.
    """
    ts = pd.Timestamp(ts).floor("min")
    if not _in_entry_window(ts):
        return False
    step = int(STRATEGY.get("entry_clock_step_min", 15))
    return int(ts.minute) % step == 0 and int(ts.second) == 0


def clock_guard(ts: pd.Timestamp, *, for_entry: bool) -> dict[str, Any] | None:
    """Return a reject dict if clock invalid; else None."""
    ts = pd.Timestamp(ts).floor("min")
    if not _in_feed_window(ts):
        return {"action": "no_entry", "reason": "outside_feed_window", "datetime": str(ts)}
    if for_entry:
        if not _in_entry_window(ts):
            return {
                "action": "no_entry",
                "reason": "outside_entry_window",
                "datetime": str(ts),
                "message": "entry only 09:45-13:15",
            }
        if not is_entry_clock(ts):
            return {
                "action": "no_entry",
                "reason": "not_on_entry_clock",
                "datetime": str(ts),
                "message": (
                    f"entry clocks are every {STRATEGY.get('entry_clock_step_min', 15)}m "
                    f"from 09:45-13:15 - in-between times not allowed"
                ),
            }
        return None
    # exit / SL / path
    if not is_decide_5m_bar(ts):
        return {
            "action": "hold",
            "reason": "not_on_5m_bar",
            "datetime": str(ts),
            "message": (
                f"exit/SL/path only on {STRATEGY.get('decide_bar_min', 5)}m marks "
                f"(got {ts.strftime('%H:%M:%S')}) - in-between times not allowed"
            ),
        }
    return None


def path_model_schedule(entry_ts: pd.Timestamp) -> list[dict[str, Any]]:
    """When the path (2nd) model is eligible: one row per horizon."""
    rows = []
    for pred_dt, exit_dt, horizon in path_pred_exit_times(entry_ts):
        rows.append(
            {
                "horizon_min": horizon,
                "pred_datetime": str(pred_dt),
                "scheduled_exit_datetime": str(exit_dt),
                "note": (
                    f"call path model at/after {pred_dt.strftime('%H:%M')} "
                    f"(= exit {exit_dt.strftime('%H:%M')} - {STRATEGY['path_pred_lead_min']}m lead)"
                ),
            }
        )
    return rows


def _sr_mins(row: dict[str, Any]) -> float:
    a = row.get("mins_below_support_15")
    b = row.get("mins_above_resist_15")
    if a is None or b is None or not np.isfinite(float(a)) or not np.isfinite(float(b)):
        return float("inf")
    return float(a) + float(b)


def passes_trend_filters(row: dict[str, Any]) -> tuple[bool, str | None]:
    if STRATEGY["block_sess_break"]:
        if int(row.get("broke_sess_high") or 0) == 1 or int(row.get("broke_sess_low") or 0) == 1:
            return False, "sess_break"
    if STRATEGY["block_roll15_break"]:
        if int(row.get("broke_roll15_high") or 0) == 1 or int(row.get("broke_roll15_low") or 0) == 1:
            return False, "roll15_break"
    if _sr_mins(row) > float(STRATEGY["max_sr_mins_15"]):
        return False, "sr_mins_15"
    return True, None


def path_pred_exit_times(entry_ts: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    """Return list of (pred_datetime, exit_datetime, horizon_min)."""
    lead = int(STRATEGY["path_pred_lead_min"])
    eod = pd.Timestamp.combine(entry_ts.date(), STRATEGY["eod_exit"])
    out = []
    for h in STRATEGY["path_horizons_min"]:
        exit_dt = min(entry_ts + pd.Timedelta(minutes=int(h)), eod)
        pred_dt = exit_dt - pd.Timedelta(minutes=lead)
        if pred_dt <= entry_ts:
            continue
        out.append((pred_dt, exit_dt, int(h)))
    return out


def evaluate_entry(
    state: SessionState,
    store: ModelStore,
    thr_store: ThrStore,
    *,
    now: pd.Timestamp,
    candidates: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    candidates: each must include wing_k, pe_strike, ce_strike, pe_close, ce_close,
    spot_close (send wings 0-4; other wings are ignored). p90, p120
    + trend filters are filled by /decide before this runs; the models are called
    here only when p90 / p120 are still missing.
    """
    if not store.loaded or store.active is None:
        raise RuntimeError("models not loaded; POST /models/load first")
    if not state.prepared:
        raise RuntimeError("session not prepared")
    now = pd.Timestamp(now).floor("min")
    bad = clock_guard(now, for_entry=True)
    if bad is not None:
        return bad

    mx = int(STRATEGY["max_entries_per_day"])
    if state.entries_today >= mx:
        return {
            "action": "no_entry",
            "reason": "max_entries_reached",
            "entries_today": state.entries_today,
            "max_entries_per_day": mx,
            "entries_remaining": 0,
        }
    if state.open_trade is not None:
        return {
            "action": "no_entry",
            "reason": "already_in_trade",
            "entry_details": state.open_trade_dict(),
        }
    if state.free_at is not None and now < pd.Timestamp(state.free_at):
        free = pd.Timestamp(state.free_at)
        mins = int(np.ceil((free - now).total_seconds() / 60.0))
        return {
            "action": "no_entry",
            "reason": "in_cooldown_period",
            "free_at": str(free),
            "minutes_remaining": mins,
            "cooldown_minutes": int(STRATEGY["reentry_cooldown_min"]),
            "message": (
                f"in cooldown period - next entry allowed at {free} "
                f"({STRATEGY['reentry_cooldown_min']}m after last exit; {mins}m remaining)"
            ),
        }

    allow = tuple(int(x) for x in thr_store.wings_for_week(store.active.monday))
    thr = thr_store.thr_for_week(store.active.monday)
    spot = float(state.latest_spot())
    universe = set(int(w) for w in STRATEGY["wing_universe"])
    present = [
        c for c in filter_present_exact_strangles(candidates, spot) if int(c["wing_k"]) in universe
    ]
    scored: list[dict[str, Any]] = []
    for c in sorted(present, key=lambda r: int(r["wing_k"])):
        row = dict(c)
        if row.get("p120") is None:
            row["p120"] = store.predict_entry(row)
        if row.get("p90") is None:
            row["p90"] = store.predict_entry90(row)
        row["p120"] = float(row["p120"])
        row["p90"] = float(row["p90"])
        row["score_min"] = min(row["p90"], row["p120"])
        scored.append(row)

    base = {
        "thr_applied": thr,
        "wings_allow": list(allow),
        "n_candidates": len(candidates or []),
        "n_exact_wings": len(present),
        "wings_scored": [int(r["wing_k"]) for r in scored],
    }
    if not scored:
        return {"action": "no_entry", "reason": "no_exact_wings", **base}

    # one wing per clock: max min(p90, p120), ties → lower wing
    best = dict(max(scored, key=lambda r: (r["score_min"], -int(r["wing_k"]))))
    pick = {
        "picked_wing": int(best["wing_k"]),
        "p90": best["p90"],
        "p120": best["p120"],
        "score_min": best["score_min"],
    }
    if int(best["wing_k"]) not in allow:
        return {
            "action": "no_entry",
            "reason": "picked_wing_not_allowed",
            **base,
            **pick,
            "message": f"top min(p90,p120) wing {best['wing_k']} not in week wings {list(allow)}",
        }
    if best["p120"] < thr:
        return {
            "action": "no_entry",
            "reason": "andgate_not_met",
            **base,
            **pick,
            "message": "picked wing p120 below week thr",
        }
    ok, why = passes_trend_filters(best)
    if not ok:
        return {
            "action": "no_entry",
            "reason": "trend_filter",
            "filter_fail": why,
            **base,
            **pick,
        }
    pe = float(best["pe_close"])
    ce = float(best["ce_close"])
    state.entries_today += 1
    ot = OpenStrangle(
        wing_k=int(best["wing_k"]),
        pe_strike=float(best["pe_strike"]),
        ce_strike=float(best["ce_strike"]),
        expiry=str(best.get("expiry") or state.expiry or ""),
        entry_ts=str(now),
        entry_pe=pe,
        entry_ce=ce,
        entry_spot=float(best.get("spot_close") or state.latest_spot()),
        entry_i=int(state.entries_today),
        p120=float(best["p120"]),
        thr_applied=float(thr),
        p90=float(best["p90"]),
        score_min=float(best["score_min"]),
    )
    state.open_trade = ot
    return {
        "action": "enter",
        "reason": "enter",
        **base,
        **pick,
        "entry_details": state.open_trade_dict(),
    }


def _path_model_payload(
    *,
    called: bool,
    path_action: str,
    p_path: float | None = None,
    source: str = "none",
    horizon_min: int | None = None,
    pred_datetime: str | None = None,
    scheduled_exit_datetime: str | None = None,
    thr_path: float | None = None,
    message: str | None = None,
) -> dict[str, Any]:
    thr = float(STRATEGY["thr_path"] if thr_path is None else thr_path)
    out: dict[str, Any] = {
        "called": bool(called),
        "path_action": path_action,  # hold | latch_exit | exit | skipped_*
        "p_path": float(p_path) if p_path is not None else None,
        "thr_path": thr,
        "source": source,  # request | predict_path | none
        "horizon_min": horizon_min,
        "pred_datetime": pred_datetime,
        "scheduled_exit_datetime": scheduled_exit_datetime,
    }
    if message:
        out["message"] = message
    if p_path is not None:
        out["below_thr"] = float(p_path) < thr
    return out


def evaluate_exit(
    state: SessionState,
    store: ModelStore,
    *,
    now: pd.Timestamp,
    pe_close: float,
    ce_close: float,
    path_features: dict[str, Any] | None = None,
    p_path: float | None = None,
    live: bool = False,
) -> dict[str, Any]:
    if state.open_trade is None:
        return {
            "action": "hold",
            "reason": "flat",
            "message": "no open trade",
            "path_model": _path_model_payload(
                called=False, path_action="skipped_flat", message="no open trade"
            ),
        }
    now = pd.Timestamp(now).floor("min")
    bad = clock_guard(now, for_entry=False)
    if bad is not None:
        return {
            "action": "hold",
            "reason": bad["reason"],
            "datetime": str(now),
            "message": bad.get("message"),
            "entry_details": state.open_trade_dict(),
            "path_model": _path_model_payload(
                called=False,
                path_action="skipped_not_on_5m_bar",
                message=bad.get("message"),
            ),
        }
    ot = state.open_trade
    entry_ts = pd.Timestamp(ot.entry_ts)
    schedule = path_model_schedule(entry_ts)

    # 1) 5m hard SL on capital return (BT mtm_5m grain)
    ret = capital_return_pct(ot.entry_pe, ot.entry_ce, pe_close, ce_close)
    if ret < float(STRATEGY["sl_5m"]):
        closed = _close(
            state,
            now=now,
            pe_close=pe_close,
            ce_close=ce_close,
            exit_reason="stop_loss_5m",
            ret=ret,
        )
        closed["path_model"] = _path_model_payload(
            called=False,
            path_action="skipped_sl",
            message="hard SL hit before/without path model call",
        )
        closed["path_schedule"] = schedule
        return closed

    # 2) path soft-exit schedule / trigger
    checks = path_pred_exit_times(entry_ts)
    path_block = _path_model_payload(
        called=False,
        path_action="skipped_not_due",
        message="before first path pred clock",
    )
    # Request p_path applies to at most one newly scored checkpoint this call.
    # Do not reuse it across later horizons (that reused first-hold score).
    request_p_path = p_path
    request_p_path_consumed = False

    for pred_dt, exit_dt, horizon in checks:
        if now < pred_dt:
            # do not clobber a hold/latch scored earlier in this same call
            if not path_block.get("called"):
                path_block = _path_model_payload(
                    called=False,
                    path_action="skipped_not_due",
                    horizon_min=horizon,
                    pred_datetime=str(pred_dt),
                    scheduled_exit_datetime=str(exit_dt),
                    message=f"path model next due at {pred_dt.strftime('%H:%M')}",
                )
            break

        # due checkpoint: score path once if not yet latched
        if ot.soft_exit_at is None and now >= pred_dt:
            # skip horizons already evaluated on a prior decide call
            if ot.last_path_pred_ts is not None and pd.Timestamp(ot.last_path_pred_ts) >= pred_dt:
                continue

            source = "none"
            scored = None
            path_error = None
            if request_p_path is not None and not request_p_path_consumed:
                scored = request_p_path
                source = "request"
                request_p_path_consumed = True
            elif path_features is not None:
                scored = store.predict_path(path_features)
                source = "predict_path"
            else:
                hit = None
                if not live:
                    # historical replay: p_path warmed at /session/prepare from scored_path_steps
                    hit = p_path_from_scored_book(
                        entry_ts=ot.entry_ts,
                        pred_ts=pred_dt,
                        wing_k=int(ot.wing_k),
                        horizon_min=int(horizon),
                    )
                if hit is not None:
                    scored = float(hit["p_path"])
                    source = "scored_book"
                elif live:
                    try:
                        from feature_builder import build_path_features

                        feats = build_path_features(ot, pred_dt, exit_dt, int(horizon))
                        scored = store.predict_path(feats)
                        source = "live_path_features"
                    except Exception as e:
                        path_error = str(e)

            if scored is None:
                path_block = _path_model_payload(
                    called=False,
                    path_action="skipped_missing_score",
                    source=source,
                    horizon_min=horizon,
                    pred_datetime=str(pred_dt),
                    scheduled_exit_datetime=str(exit_dt),
                    message=(
                        f"path checkpoint due but path features failed: {path_error}"
                        if path_error
                        else "path checkpoint due - omit p_path only if session prepare warmed "
                        "scored path book for this entry, else pass p_path or path_features"
                    ),
                )
            else:
                scored_f = float(scored)
                thr_p = float(STRATEGY["thr_path"])
                if scored_f < thr_p:
                    ot.soft_exit_at = str(exit_dt)
                    ot.soft_exit_reason = "path_exit"
                    ot.last_p_path = scored_f
                    ot.last_path_horizon_min = int(horizon)
                    ot.last_path_pred_ts = str(pred_dt)
                    ot.last_path_action = "latch_exit"
                    path_block = _path_model_payload(
                        called=True,
                        path_action="latch_exit",
                        p_path=scored_f,
                        source=source,
                        horizon_min=horizon,
                        pred_datetime=str(pred_dt),
                        scheduled_exit_datetime=str(exit_dt),
                        message=(
                            f"p_path {scored_f:.4f} < thr_path {thr_p} -> soft-exit latched at "
                            f"{exit_dt.strftime('%H:%M')}; action until then = hold"
                        ),
                    )
                else:
                    ot.last_p_path = scored_f
                    ot.last_path_horizon_min = int(horizon)
                    ot.last_path_pred_ts = str(pred_dt)
                    ot.last_path_action = "hold"
                    path_block = _path_model_payload(
                        called=True,
                        path_action="hold",
                        p_path=scored_f,
                        source=source,
                        horizon_min=horizon,
                        pred_datetime=str(pred_dt),
                        scheduled_exit_datetime=str(exit_dt),
                        message=(
                            f"p_path {scored_f:.4f} >= thr_path {thr_p} -> hold; "
                            "next horizon may re-score later"
                        ),
                    )
                # only evaluate the first due unscored checkpoint this call
                # (then fall through to soft-exit / EOD checks)
                # catch-up: if more overdue checkpoints remain, continue loop next
                # only when this one latched; on hold, keep going so late
                # calls still walk every overdue horizon once.

        if ot.soft_exit_at is not None and now >= pd.Timestamp(ot.soft_exit_at):
            if path_block.get("called") is not True and ot.last_p_path is not None:
                path_block = _path_model_payload(
                    called=True,
                    path_action="exit",
                    p_path=ot.last_p_path,
                    source="latched",
                    horizon_min=ot.last_path_horizon_min,
                    pred_datetime=ot.last_path_pred_ts,
                    scheduled_exit_datetime=ot.soft_exit_at,
                    message="soft-exit time reached -> exit",
                )
            else:
                path_block = {
                    **path_block,
                    "path_action": "exit",
                    "message": "soft-exit time reached -> exit",
                }
            closed = _close(
                state,
                now=now,
                pe_close=pe_close,
                ce_close=ce_close,
                exit_reason=ot.soft_exit_reason or "path_exit",
                ret=ret,
                p_path=p_path if p_path is not None else ot.last_p_path,
                horizon_min=horizon,
            )
            closed["path_model"] = path_block
            closed["path_schedule"] = schedule
            return closed

        if path_block.get("called") or path_block.get("path_action") == "skipped_missing_score":
            break

    # 3) EOD / last path
    eod = pd.Timestamp.combine(now.date(), STRATEGY["eod_exit"])
    if now >= eod:
        closed = _close(
            state,
            now=now,
            pe_close=pe_close,
            ce_close=ce_close,
            exit_reason="hold_to_last_path",
            ret=ret,
            p_path=p_path if p_path is not None else ot.last_p_path,
        )
        if path_block.get("called"):
            closed["path_model"] = {**path_block, "path_action": "exit"}
        else:
            closed["path_model"] = _path_model_payload(
                called=False,
                path_action="exit",
                p_path=ot.last_p_path,
                message="EOD exit (hold_to_last_path)",
            )
        closed["path_schedule"] = schedule
        return closed

    # waiting on latched soft exit
    if ot.soft_exit_at is not None and now < pd.Timestamp(ot.soft_exit_at):
        if path_block.get("path_action") not in ("latch_exit", "hold") or not path_block.get("called"):
            path_block = _path_model_payload(
                called=False,
                path_action="hold",
                p_path=ot.last_p_path,
                source="latched",
                horizon_min=ot.last_path_horizon_min,
                pred_datetime=ot.last_path_pred_ts,
                scheduled_exit_datetime=ot.soft_exit_at,
                message=f"soft-exit latched - hold until {ot.soft_exit_at}",
            )

    return {
        "action": "hold",
        "reason": "hold",
        "premium_return_pct": ret,
        "entry_details": state.open_trade_dict(),
        "sl_5m": float(STRATEGY["sl_5m"]),
        "path_model": path_block,
        "path_schedule": schedule,
        "next_path_checks": [
            {"pred": str(p), "exit": str(e), "horizon_min": h}
            for p, e, h in checks
            if p >= now
        ][:3],
    }


def _close(
    state: SessionState,
    *,
    now: pd.Timestamp,
    pe_close: float,
    ce_close: float,
    exit_reason: str,
    ret: float,
    p_path: float | None = None,
    horizon_min: int | None = None,
) -> dict[str, Any]:
    ot = state.open_trade
    assert ot is not None
    details = state.open_trade_dict()
    cd = int(STRATEGY["reentry_cooldown_min"])
    state.free_at = pd.Timestamp(now) + pd.Timedelta(minutes=cd)
    state.open_trade = None
    out = {
        "action": "exit",
        "exit_reason": exit_reason,
        "premium_return_pct": ret,
        "exit_pe": float(pe_close),
        "exit_ce": float(ce_close),
        "exit_credit": float(pe_close) + float(ce_close),
        "entry_details": details,
        "free_at": str(state.free_at),
        "held_minutes": int(
            (pd.Timestamp(now) - pd.Timestamp(details["entry_ts"])).total_seconds() // 60
        ),
    }
    if p_path is not None:
        out["p_path"] = float(p_path)
    if horizon_min is not None:
        out["horizon_min"] = int(horizon_min)
    return out


def decide(
    state: SessionState,
    store: ModelStore,
    thr_store: ThrStore,
    *,
    now: pd.Timestamp,
    mode: str = "auto",
    candidates: list[dict[str, Any]] | None = None,
    pe_close: float | None = None,
    ce_close: float | None = None,
    path_features: dict[str, Any] | None = None,
    p_path: float | None = None,
    entry_details: dict[str, Any] | None = None,
    live: bool = False,
) -> dict[str, Any]:
    mode = str(mode).lower()
    now = pd.Timestamp(now).floor("min")

    if entry_details and state.open_trade is None and mode in ("exit", "auto"):
        apply_entry_details(state, entry_details)

    if mode == "entry":
        return evaluate_entry(state, store, thr_store, now=now, candidates=candidates or [])
    if mode == "exit":
        if pe_close is None or ce_close is None:
            raise KeyError("exit requires pe_close and ce_close")
        return evaluate_exit(
            state,
            store,
            now=now,
            pe_close=float(pe_close),
            ce_close=float(ce_close),
            path_features=path_features,
            p_path=p_path,
            live=live,
        )

    # auto
    if state.open_trade is not None:
        if pe_close is None or ce_close is None:
            raise KeyError("open trade: pe_close and ce_close required")
        return evaluate_exit(
            state,
            store,
            now=now,
            pe_close=float(pe_close),
            ce_close=float(ce_close),
            path_features=path_features,
            p_path=p_path,
            live=live,
        )
    return evaluate_entry(state, store, thr_store, now=now, candidates=candidates or [])


def apply_entry_details(state: SessionState, details: dict[str, Any]) -> None:
    state.open_trade = OpenStrangle(
        wing_k=int(details["wing_k"]),
        pe_strike=float(details["pe_strike"]),
        ce_strike=float(details["ce_strike"]),
        expiry=str(details.get("expiry") or state.expiry or ""),
        entry_ts=str(details["entry_ts"]),
        entry_pe=float(details["entry_pe"]),
        entry_ce=float(details["entry_ce"]),
        entry_spot=float(details.get("entry_spot") or np.nan),
        entry_i=int(details.get("entry_i") or state.entries_today or 1),
        p120=float(details.get("p120") or np.nan),
        thr_applied=float(details.get("thr_applied") or np.nan),
        p90=float(details["p90"]) if details.get("p90") is not None else None,
        score_min=float(details["score_min"]) if details.get("score_min") is not None else None,
        soft_exit_at=details.get("soft_exit_at"),
        soft_exit_reason=details.get("soft_exit_reason"),
        last_p_path=(
            float(details["last_p_path"])
            if details.get("last_p_path") is not None
            else None
        ),
        last_path_horizon_min=(
            int(details["last_path_horizon_min"])
            if details.get("last_path_horizon_min") is not None
            else None
        ),
        last_path_pred_ts=details.get("last_path_pred_ts"),
        last_path_action=details.get("last_path_action"),
    )
