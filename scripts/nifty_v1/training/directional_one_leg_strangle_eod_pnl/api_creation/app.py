"""
Fast Flask API for directional buy (AND-gate next-nearest one-leg).

Typical day (live_hybrid):
  POST /models/load {"model_upload":true,"prediction_data_mode":"live_hybrid"}
  POST /session/prepare {"trade_date","expiry"}
  POST /decide       every minute 09:15-14:15 (stores the minute; enters 09:46-14:00 on the prior minute's signal, exits until 14:15)

Historical testing:
  POST /models/load {"model_upload":true,"prediction_data_mode":"historical"}
"""
from __future__ import annotations

import fcntl
import os
import sys
import threading
import time
from datetime import date, time as dt_time
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from config import (
    EOD_DATA_DAY_OF_WEEK,
    EOD_DATA_HOUR,
    EOD_DATA_MINUTE,
    EOD_PROCESSED_ENABLED,
    EOD_TARGET_ENABLED,
    MODEL_DIR,
    ON_THE_FLY_FEATURE_KEYS,
    PRECOMPUTED_FEATURE_KEYS,
    SCHEDULER_LOCK_PATH,
    STRATEGY,
    WEEKLY_TRAIN_DAY_OF_WEEK,
    WEEKLY_TRAIN_ENABLED,
    WEEKLY_TRAIN_HOUR,
    WEEKLY_TRAIN_MINUTE,
)
import live_features
from api_event_log import record_response
from day_cache import CACHE
from feature_builder import align_onthefly_to_joined, atm_strike, build_candidate_features, wing_strike
from feature_cache import load_joined_feature_rows
from live_tape import LIVE_TAPE
from model_store import STORE
from prediction_data import (
    get_mode as get_prediction_mode,
    hydrate_cache_for_prediction,
    is_live_hybrid,
    set_mode as set_prediction_mode,
    status as prediction_status,
)
from session_state import STATE, OpenTrade
from strategy_engine import apply_entry_details, entry_details_from_trade, evaluate_entry, evaluate_exit

app = Flask(__name__)

# Optional APScheduler (weekly train). Import soft-fail if package missing.
_scheduler = None
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")
except Exception:
    BackgroundScheduler = None  # type: ignore
    _scheduler = None

FEED_START = STRATEGY["feed_start"]
FEED_END = STRATEGY["feed_end"]
ENTRY_START = STRATEGY["entry_clock_start"]
ENTRY_END = STRATEGY["entry_clock_end"]


def _ok(payload: dict[str, Any], status: int = 200, t0: float | None = None):
    out = dict(payload)
    if t0 is not None:
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return jsonify(out), status


def _err(msg: str, status: int = 400, t0: float | None = None):
    return _ok({"ok": False, "error": msg}, status=status, t0=t0)


@app.after_request
def _log_important_hit(resp):
    """Keep an append-only log of load, prepare, decide, entry, exit, reentry, and failures."""
    try:
        if request.path in ("/models/load", "/session/prepare", "/session/reset", "/decide"):
            body = request.get_json(silent=True) or {}
            payload = resp.get_json(silent=True) or {}
            record_response(
                path=request.path,
                status=int(resp.status_code),
                body=body if isinstance(body, dict) else {},
                payload=payload if isinstance(payload, dict) else {},
            )
    except Exception:
        pass
    return resp


def _require_models_loaded() -> None:
    if not STORE.loaded or STORE.active is None:
        raise RuntimeError(
            "POST /models/load is mandatory first — send {\"model_upload\": true, \"week\": \"YYYY-MM-DD\"} "
            "(or year/month/week / asof) before /session/prepare or /decide"
        )


def _require_session_prepared(trade_date: date | None = None) -> None:
    if not STATE.prepared or STATE.trade_date is None:
        raise RuntimeError(
            "POST /session/prepare is mandatory before /decide — "
            "send {\"trade_date\": \"YYYY-MM-DD\", \"expiry\": \"YYYY-MM-DD\"} first"
        )
    if trade_date is not None and STATE.trade_date != trade_date:
        raise RuntimeError(
            f"session prepared for {STATE.trade_date}, but decide datetime is {trade_date}. "
            f"POST /session/prepare for {trade_date} first"
        )


@app.get("/health")
def health():
    return _ok(
        {
            "ok": True,
            "models_loaded": STORE.loaded,
            "model_dir": str(MODEL_DIR),
            "oot_week": STORE.active.monday if STORE.active else None,
            "prediction_data_mode": get_prediction_mode(),
            "cache": CACHE.snapshot(),
            "session": STATE.snapshot_status(),
        }
    )


@app.get("/cache/status")
def cache_status():
    return _ok({"ok": True, "cache": CACHE.snapshot()})


@app.post("/cache/upsert")
def cache_upsert():
    """Write historical bars + day priors into the RAM cache."""
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    td = body.get("trade_date")
    if not td:
        return _err("trade_date required", 400, t0)
    trade_date = pd.Timestamp(td).date()
    CACHE.set_day(trade_date, expiry=body.get("expiry"))
    priors = body.get("priors") or {}
    for k in (
        "prior_eod_spot",
        "prior_eod_vix",
        "prior_day_range",
        "r5_norm",
        "prior_eod_wings",
        "wing_winrates",
        "expiry",
    ):
        if k in body and k not in priors:
            priors[k] = body[k]
    CACHE.set_priors(priors)
    n = CACHE.upsert_bars(body.get("bars") or [])
    anchors = CACHE.anchors_0915_0916()
    return _ok(
        {
            "ok": True,
            "upserted_bars": n,
            "anchors_from_cache": anchors,
            "cache": CACHE.snapshot(),
        },
        t0=t0,
    )


@app.post("/cache/clear")
def cache_clear():
    t0 = time.perf_counter()
    CACHE.clear()
    return _ok({"ok": True, "cache": CACHE.snapshot()}, t0=t0)


@app.get("/strategy/config")
def strategy_config():
    cfg = dict(STRATEGY)
    for k in ("entry_clock_start", "entry_clock_end", "feed_start", "feed_end"):
        if k in cfg:
            cfg[k] = str(cfg[k])
    return _ok(
        {
            "ok": True,
            "strategy": cfg,
            "prediction_data_mode": get_prediction_mode(),
            "api_window": {
                "accepts_from": str(FEED_START),
                "accepts_to": str(FEED_END),
                "entry_from": str(ENTRY_START),
                "entry_to": str(ENTRY_END),
                "required_fields": ["datetime", "spot_close", "vix_close", "wings"],
                "wing_fields": ["side", "wing_k", "strike", "option_close"],
                "entry_fields": ["side", "strike", "entry_premium"],
            },
            "model_dir": str(MODEL_DIR),
            "feature_tiers": {
                "precomputed": list(PRECOMPUTED_FEATURE_KEYS),
                "on_the_fly": list(ON_THE_FLY_FEATURE_KEYS),
            },
        }
    )


@app.post("/models/load")
def models_load():
    """
    Load ONE OOT-week model only (4 horizons) and optionally set prediction data mode.

    Body must include model_upload=true so callers can tag this as a model-load payload.

      {"model_upload": true}                         → latest week; mode unchanged / config default
      {"model_upload": true, "prediction_data_mode": "live_hybrid"}
      {"model_upload": true, "prediction_data_mode": "historical",
       "year":2026, "month":"Oct", "week":2}
      {"model_upload": true, "asof":"2026-10-15"} / {"week":"2026-10-12"}

    prediction_data_mode: "historical" (replay) | "live_hybrid" (same-day live+hist).
    Alias: "mode" if it is exactly historical|live_hybrid (not decide entry/exit mode).
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    if "model_upload" not in body:
        return _err(
            "model_upload key required (set model_upload=true to identify model-load input)",
            400,
            t0,
        )
    if body.get("model_upload") is not True and str(body.get("model_upload")).lower() not in ("1", "true", "yes"):
        return _err("model_upload must be true", 400, t0)
    if body.get("group") is not None:
        return _err(
            "group is not used — pass year/month/week for OOT, or only model_upload for latest week",
            400,
            t0,
        )

    pred_mode = body.get("prediction_data_mode")
    if pred_mode is None and str(body.get("mode", "")).lower().strip() in (
        "historical",
        "live_hybrid",
    ):
        pred_mode = body.get("mode")
    if pred_mode is not None:
        try:
            set_prediction_mode(str(pred_mode))
        except Exception as e:
            return _err(str(e), 400, t0)

    year = body.get("year")
    month = body.get("month")
    week_of_month = body.get("week_of_month")
    week = body.get("week")
    asof = body.get("asof") or body.get("trade_date")
    try:
        info = STORE.load_week(
            year=int(year) if year is not None else None,
            month=month,
            week_of_month=int(week_of_month) if week_of_month is not None else None,
            week=week,
            asof=asof,
        )
    except Exception as e:
        return _err(str(e), 400, t0)
    return _ok(
        {
            "ok": True,
            "model_upload": True,
            "prediction_data_mode": get_prediction_mode(),
            "prediction": prediction_status(),
            **info,
        },
        t0=t0,
    )


def _session_prepare_body(body: dict[str, Any], *, t0: float | None = None):
    """
    Morning prepare (once per trade day):
      - requires POST /models/load first
      - trade_date must fall in loaded OOT week (Mon–Fri)
      - historical mode: 09:15/09:16 + priors from canonical raw
      - live_hybrid mode: priors from historical; same-day bars come from /decide
      - same-day re-prepare keeps entries_today unless reset_entries=true
    """
    try:
        _require_models_loaded()
    except Exception as e:
        return _err(str(e), 400, t0)
    td = body.get("trade_date")
    if not td:
        return _err("trade_date required (YYYY-MM-DD)", 400, t0)
    trade_date = pd.Timestamp(td).date()
    expiry = body.get("expiry") or CACHE.expiry
    if not expiry:
        return _err("expiry required (next-nearest expiry YYYY-MM-DD)", 400, t0)
    try:
        pred_win = STORE.assert_trade_date_in_window(trade_date)
    except Exception as e:
        return _err(str(e), 400, t0)

    auto_raw = body.get("auto_from_disk", True)
    auto_from_disk = auto_raw is True or str(auto_raw).lower() in ("1", "true", "yes")

    disk_info: dict[str, Any] | None = None
    if auto_from_disk:
        try:
            disk_info = hydrate_cache_for_prediction(
                CACHE,
                trade_date,
                expiry=str(expiry),
                overwrite_priors=True,
                overwrite_bars=True,
            )
        except Exception as e:
            if not np.isfinite(CACHE.spot_at(dt_time(9, 16))):
                hint = "Update raw spot/vix/options or POST /cache/upsert."
                return _err(f"auto hydrate failed: {e}. {hint}", 400, t0)
            disk_info = {
                "source": "cache_fallback",
                "prediction_data_mode": get_prediction_mode(),
                "error": str(e),
            }

    priors = body.get("priors") or {}
    for k in (
        "prior_eod_spot",
        "prior_eod_vix",
        "prior_day_range",
        "r5_norm",
        "prior_eod_wings",
        "wing_winrates",
    ):
        if k in body and k not in priors:
            priors[k] = body[k]
    if priors:
        CACHE.set_priors(priors)

    reset_raw = body.get("reset_entries", False)
    reset_entries = reset_raw is True or str(reset_raw).lower() in ("1", "true", "yes")
    try:
        live = is_live_hybrid()
        hydrate_ts = pd.Timestamp.combine(trade_date, FEED_START if live else ENTRY_START)
        prep = STATE.prepare_day(
            trade_date,
            expiry=str(expiry),
            priors=priors,
            cache=CACHE,
            hydrate_up_to=hydrate_ts,
            reset_entries=reset_entries,
        )
        _LAST_CLOSED.clear()
        _LAST_ENTER.clear()
        live_inputs = None
        if live:
            from upstox_price import PRICE

            if reset_entries:
                LIVE_TAPE.clear_state(trade_date)
            LIVE_TAPE.load_day(trade_date)
            live_features.start_day(STATE)
            _restore_state(trade_date)
            live_inputs = {"prior_eod_strikes": live_features.warm_prior_eod(STATE), "upstox": PRICE.status()}
    except Exception as e:
        return _err(str(e), 400, t0)
    if not live and not np.isfinite(STATE.spot_0916):
        return _err(
            "spot@09:16 still missing after prepare — ensure NIFTY_SPOT has that day "
            "or POST /cache/upsert with 09:16 (needed for d_spot_pct_0916 AND-gate)",
            400,
            t0,
        )
    entries = STATE.entries_status()
    return _ok(
        {
            "ok": True,
            "prepared": prep,
            "prediction_data_mode": get_prediction_mode(),
            "auto_from_disk": auto_from_disk,
            "disk_hydrate": disk_info,
            "stored_minutes": LIVE_TAPE.status() if live else None,
            "live_inputs": live_inputs,
            "oot_week": STORE.active.monday if STORE.active else None,
            "prediction_window": pred_win,
            "entries_today": entries["entries_today"],
            "max_entries_per_day": entries["max_entries_per_day"],
            "entries_remaining": entries["entries_remaining"],
            "entries_preserved": bool(prep.get("entries_preserved")),
            "cache": CACHE.snapshot(),
            "session": STATE.snapshot_status(),
        },
        t0=t0,
    )


@app.post("/session/prepare")
def session_prepare():
    """
    Morning prepare. Same-day re-prepare keeps entries_today / open_trade / free_at.
    Pass reset_entries=true (or use /session/reset) to wipe the day budget.
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    if not isinstance(body, dict):
        body = {}
    return _session_prepare_body(body, t0=t0)


@app.post("/session/reset")
def session_reset():
    """Same as /session/prepare but always wipes entries_today / open_trade / free_at."""
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    if not isinstance(body, dict):
        body = {}
    body = {**body, "reset_entries": True}
    return _session_prepare_body(body, t0=t0)


@app.get("/session/status")
def session_status():
    return _ok(
        {
            "ok": True,
            "session": STATE.snapshot_status(),
            "models_loaded": STORE.loaded,
            "oot_week": STORE.active.monday if STORE.active else None,
            "day_feats": STATE.day_feats,
            "stored_minutes": LIVE_TAPE.status() if is_live_hybrid() else None,
        }
    )


_DECIDE_LOCK = threading.Lock()
_ENTRY_KEYS = ("side", "strike", "entry_premium")
# last closed trade, so a repeated request for it does not reopen it
_LAST_CLOSED: dict[str, Any] = {}
# last enter response, so a retried entry minute returns the same answer
_LAST_ENTER: dict[str, Any] = {}


def _minute_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts.floor("min")


def _num(row: dict[str, Any], key: str) -> float:
    try:
        v = float(row[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{key} required") from None
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{key} must be a positive number")
    return v


def _side(row: dict[str, Any]) -> str:
    side = str(row.get("side") or "").upper()
    if side not in ("CE", "PE"):
        raise ValueError("side must be CE or PE")
    return side


def _wing_of(spot: float, side: str, strike: float) -> int:
    step = float(STRATEGY["strike_step"])
    diff = strike - atm_strike(spot)
    return int(round((diff if side == "CE" else -diff) / step))


def _parse_wings(body: dict[str, Any], spot: float) -> list[dict[str, Any]]:
    raw = body.get("wings")
    if not isinstance(raw, list):
        raise ValueError("wings list required (CE/PE wings 0-10)")
    out = []
    for w in raw:
        if not isinstance(w, dict):
            raise ValueError("each wing must be an object")
        side, strike = _side(w), _num(w, "strike")
        wing_k = int(w["wing_k"]) if w.get("wing_k") is not None else _wing_of(spot, side, strike)
        out.append({"side": side, "wing_k": wing_k, "strike": strike, "option_close": _num(w, "option_close")})
    return out


def _parse_entry(raw: Any) -> dict[str, Any] | None:
    if not raw:
        return None
    if not isinstance(raw, dict):
        raise ValueError("entry must be an object")
    return {"side": _side(raw), "strike": _num(raw, "strike"), "entry_premium": _num(raw, "entry_premium")}


def _entry_out(ot) -> dict[str, Any]:
    return {"side": ot.side, "strike": float(ot.strike), "entry_premium": float(ot.entry_premium)}


def _same_entry(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return (
        a["side"] == b["side"]
        and abs(float(a["strike"]) - float(b["strike"])) < 1e-6
        and abs(float(a["entry_premium"]) - float(b["entry_premium"])) < 1e-6
    )


def _save_state() -> None:
    if not is_live_hybrid():
        return
    LIVE_TAPE.save_state(
        {
            "entries_today": STATE.n_entries_today,
            "free_at": str(STATE.free_at) if STATE.free_at is not None else None,
            "open_trade": entry_details_from_trade(STATE.open_trade) if STATE.open_trade else None,
            "last_closed": _LAST_CLOSED or None,
            "last_enter": _LAST_ENTER or None,
        }
    )


def _restore_state(trade_date) -> None:
    saved = LIVE_TAPE.load_state(trade_date)
    if not saved:
        return
    STATE.n_entries_today = int(saved.get("entries_today") or 0)
    if saved.get("open_trade"):
        apply_entry_details(STATE, saved["open_trade"])
    STATE.free_at = pd.Timestamp(saved["free_at"]) if saved.get("free_at") else None
    _LAST_CLOSED.update(saved.get("last_closed") or {})
    _LAST_ENTER.update(saved.get("last_enter") or {})


def _hist_px(ts: pd.Timestamp, expiry: str, strike: float, side: str) -> float:
    from option_greeks import lookup_processed_greeks

    g = lookup_processed_greeks(datetime=ts, expiry=expiry, strike=strike, side=side)
    return float(g["option_close_processed"]) if g else float("nan")


def _find_entry_ts(entry: dict[str, Any], ts: pd.Timestamp, expiry: str) -> pd.Timestamp | None:
    """Recover the entry minute of a trade the service no longer holds."""
    day = ts.date()
    hold = pd.Timedelta(minutes=int(STRATEGY["hold_minutes"]))
    start = max(pd.Timestamp.combine(day, ENTRY_START), ts - hold)
    end = min(ts, pd.Timestamp.combine(day, ENTRY_END))
    best, best_gap = None, float("inf")
    for t in pd.date_range(start, end, freq="min"):
        if is_live_hybrid():
            px = LIVE_TAPE.option_at(t, expiry, entry["strike"], entry["side"])
        else:
            px = _hist_px(t, expiry, entry["strike"], entry["side"])
        if not np.isfinite(px):
            continue
        gap = abs(px - entry["entry_premium"])
        if gap <= best_gap:
            best, best_gap = t, gap
    return best


def _spot_at(ts: pd.Timestamp) -> float:
    for b in reversed(STATE.spot_bars):
        if b.ts <= ts:
            return float(b.close)
    bar = LIVE_TAPE.bars.get(ts) if is_live_hybrid() else None
    return float(bar["close"]) if bar else float("nan")


def _sync_entry(entry: dict[str, Any], ts: pd.Timestamp, expiry: str) -> None:
    ot = STATE.open_trade
    if ot is not None and ot.side == entry["side"] and ot.strike == entry["strike"]:
        ot.entry_premium = entry["entry_premium"]
        return
    entry_ts = _find_entry_ts(entry, ts, expiry)
    if entry_ts is None:
        raise ValueError("entry does not match any trade opened today")
    entry_spot = _spot_at(entry_ts)
    if not np.isfinite(entry_spot):
        raise ValueError(f"no spot stored for entry minute {entry_ts}")
    STATE.n_entries_today = max(STATE.n_entries_today, 1)
    STATE.free_at = None
    STATE.open_trade = OpenTrade(
        side=entry["side"],
        wing_k=_wing_of(entry_spot, entry["side"], entry["strike"]),
        strike=entry["strike"],
        expiry=expiry,
        entry_ts=entry_ts,
        entry_premium=entry["entry_premium"],
        entry_spot=entry_spot,
        entry_i=STATE.n_entries_today,
    )
    _save_state()


def _open_mark(ot, ts: pd.Timestamp, wings: list[dict[str, Any]]) -> float:
    """Current price of the entered strike: from wings, else Upstox (live) or PROCESSED."""
    for w in wings:
        if w["side"] == ot.side and w["strike"] == ot.strike:
            return w["option_close"]
    if is_live_hybrid():
        from upstox_price import PRICE

        px = PRICE.price(ot.expiry, ot.strike, ot.side, ts)
    else:
        px = _hist_px(ts, ot.expiry, ot.strike, ot.side)
    if not (np.isfinite(px) and px > 0):
        raise ValueError(f"no current price for entered {ot.side} {ot.strike:g} at {ts}")
    return float(px)


def _hist_ingest(ts: pd.Timestamp, expiry: str, spot: float, hi: float, lo: float, vix, wings) -> None:
    from intraday_hydrate import hydrate_state_gap_to

    try:
        hydrate_state_gap_to(STATE, until_ts=ts, expiry=expiry, include_wings=bool(wings), anchor_wings=wings or None)
    except Exception:
        pass
    if not STATE.spot_bars or STATE.spot_bars[-1].ts < ts:
        STATE.update_spot_vix(ts, spot_close=spot, spot_high=hi, spot_low=lo, vix_close=vix)
    if wings:
        STATE.update_wings(ts, wings)


def _candidates(spot: float, price) -> list[dict[str, Any]]:
    """Exact ATM±k strikes that have a price."""
    cands = []
    for side in ("CE", "PE"):
        for k in STRATEGY["input_wings"]:
            strike = float(wing_strike(spot, side, k))
            px = price(side, strike)
            if px is not None and np.isfinite(px):
                cands.append({"side": side, "wing_k": int(k), "strike": strike, "option_close": px})
    return cands


def _live_entry(ts: pd.Timestamp, expiry: str, spot: float) -> dict[str, Any]:
    """Score the previous minute's signal and fill on this minute, as the backtest does."""
    sig = ts - pd.Timedelta(minutes=1)
    if sig.time() < ENTRY_START:
        return {"action": "no_entry", "reason": "warmup"}
    bar = LIVE_TAPE.bars.get(sig)
    if bar is None:
        return {"action": "no_entry", "reason": "missing_signal_minute"}
    cands = _candidates(bar["close"], lambda side, strike: LIVE_TAPE.option_at(sig, expiry, strike, side))
    if not cands:
        return {"action": "no_entry", "reason": "no_exact_wings"}
    live_features.sync_spot(STATE, sig)
    if not np.isfinite(STATE.spot_0916):
        return {"action": "no_entry", "reason": "missing_spot_0916"}
    rows = live_features.build_features(STATE, sig, expiry, cands)
    return evaluate_entry(
        STATE, STORE, now=ts, scored_rows=rows,
        fill=lambda side, strike: (live_features.price_at(ts, expiry, strike, side), spot),
    )


def _entry_decision(ts: pd.Timestamp, expiry: str, spot: float, wings: list[dict[str, Any]], bar) -> dict[str, Any]:
    blocked = STATE.n_entries_today >= int(STRATEGY["max_entries_per_day"]) or (
        STATE.free_at is not None and ts < pd.Timestamp(STATE.free_at)
    )
    if blocked:
        return evaluate_entry(STATE, STORE, now=ts, scored_rows=[])
    if is_live_hybrid():
        return _live_entry(ts, expiry, spot)
    marks = {(w["side"], w["strike"]): w["option_close"] for w in wings}
    cands = _candidates(spot, lambda side, strike: marks.get((side, strike)))
    if not cands:
        return {"action": "no_entry", "reason": "no_exact_wings"}
    from option_greeks import enrich_wings_with_greeks

    cands = enrich_wings_with_greeks(cands, datetime=ts, expiry=expiry, spot_close=spot, prefer_processed=True)
    _hist_ingest(ts, expiry, spot, *bar, cands)
    rows = build_candidate_features(STATE, ts, expiry=expiry, input_wings=cands)
    try:
        joined = load_joined_feature_rows(ts, wings=cands, expiry=expiry)
    except Exception:
        joined = None
    if joined and rows:
        rows = align_onthefly_to_joined(rows, joined)
    return evaluate_entry(STATE, STORE, now=ts, scored_rows=rows)


def _light(ts: pd.Timestamp, res: dict[str, Any]) -> dict[str, Any]:
    action = res.get("action")
    out: dict[str, Any] = {
        "ok": True,
        "datetime": str(ts),
        "action": action,
        "reason": res.get("exit_reason") or res.get("reason") or action,
    }
    details = res.get("entry_details") or {}
    if action == "enter":
        out["wing_k"] = details.get("wing_k")
        out["entry"] = {k: details.get(k) for k in _ENTRY_KEYS}
        out["pred"] = res.get("pred")
        out["d_spot_pct_0916"] = res.get("d_spot_pct_0916")
    elif action in ("hold", "exit"):
        ret = res.get("premium_return_pct")
        if ret is not None and np.isfinite(ret):
            out["return_pct"] = round(float(ret), 4)
        if res.get("held_minutes") is not None:
            out["held_minutes"] = res["held_minutes"]
        if action == "hold" and details.get("entry_ts"):
            hold = pd.Timedelta(minutes=int(STRATEGY["hold_minutes"]))
            out["exit_at"] = str(pd.Timestamp(details["entry_ts"]) + hold)
        if action == "exit":
            out["exit_premium"] = res.get("exit_premium")
            out["entry"] = {k: details.get(k) for k in _ENTRY_KEYS}
    elif res.get("free_at"):
        out["free_at"] = res["free_at"]
    return out


@app.post("/decide")
def decide_route():
    """
    Call every minute 09:15-14:15. Each call stores the minute for rolling features.

    Input:
      {"datetime", "expiry", "spot_close", "spot_high", "spot_low", "vix_close",
       "wings": [{"side", "wing_k", "strike", "option_close"}, ...],
       "entry": {"side", "strike", "entry_premium"}}   # only while in a trade

    Send CE/PE wings 0-10 on every call. If the entered strike is not among them,
    its current price comes from Upstox.

    Live entry fills 09:46-14:00 on the previous minute's signal (09:45-13:59);
    exit is checked every minute until 14:15.
    """
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return _err("JSON body required")
    with _DECIDE_LOCK:
        try:
            _require_models_loaded()
            if not body.get("datetime"):
                return _err("datetime required")
            ts = _minute_ts(body["datetime"])
            if not (FEED_START <= ts.time() <= FEED_END):
                return _err(f"datetime {ts.strftime('%H:%M')} outside 09:15-14:15")
            STORE.assert_trade_date_in_window(ts.date())
            _require_session_prepared(ts.date())
            expiry = str(pd.Timestamp(body.get("expiry") or STATE.expiry).date())
            spot = _num(body, "spot_close")
            live = is_live_hybrid()
            vix = _num(body, "vix_close") if live else body.get("vix_close")
            hi = _num(body, "spot_high") if body.get("spot_high") is not None else spot
            lo = _num(body, "spot_low") if body.get("spot_low") is not None else spot
            wings = _parse_wings(body, spot)
            entry = _parse_entry(body.get("entry"))
        except Exception as e:
            return _err(str(e))

        STATE.expiry = expiry
        if live:
            legs = [(w["strike"], w["side"], w["option_close"]) for w in wings]
            LIVE_TAPE.record(ts, expiry, spot_close=spot, spot_high=hi, spot_low=lo, vix_close=vix, legs=legs)
            scoring = entry is None and STATE.open_trade is None and ENTRY_START < ts.time() <= ENTRY_END
            if not scoring:
                live_features.sync_spot(STATE, ts)
        elif entry is not None or STATE.open_trade is not None or not (ENTRY_START <= ts.time() <= ENTRY_END):
            _hist_ingest(ts, expiry, spot, hi, lo, vix, None)

        try:
            if entry is not None:
                if STATE.open_trade is None and _LAST_CLOSED and _same_entry(_LAST_CLOSED["entry"], entry):
                    return _ok(_LAST_CLOSED["response"])
                _sync_entry(entry, ts, expiry)

            ot = STATE.open_trade
            if ot is not None:
                if entry is None and ts == pd.Timestamp(ot.entry_ts) and _LAST_ENTER.get("datetime") == str(ts):
                    return _ok(_LAST_ENTER)
                if ts <= pd.Timestamp(ot.entry_ts):
                    res = {"action": "hold", "reason": "stored", "entry_details": entry_details_from_trade(ot)}
                else:
                    px = _open_mark(ot, ts, wings)
                    closed = _entry_out(ot)
                    res = evaluate_exit(STATE, now=ts, option_close=px, spot_close=spot)
                    out = _light(ts, res)
                    if res.get("action") == "exit":
                        _LAST_CLOSED.clear()
                        _LAST_CLOSED.update({"entry": closed, "response": out})
                        _save_state()
                    return _ok(out)
            elif ts.time() < ENTRY_START:
                res = {"action": "no_entry", "reason": "warmup"}
            elif ts.time() > ENTRY_END:
                res = {"action": "no_entry", "reason": "stored"}
            else:
                res = _entry_decision(ts, expiry, spot, wings, (hi, lo, vix))
                if not live and (not STATE.spot_bars or STATE.spot_bars[-1].ts < ts):
                    _hist_ingest(ts, expiry, spot, hi, lo, vix, None)
                if res.get("action") == "enter":
                    out = _light(ts, res)
                    _LAST_CLOSED.clear()
                    _LAST_ENTER.clear()
                    _LAST_ENTER.update(out)
                    _save_state()
                    return _ok(out)
        except ValueError as e:
            return _err(str(e))
        except Exception as e:
            return _err(f"decide failed: {e}", 500)
        return _ok(_light(ts, res))


@app.post("/trade/force_flat")
def trade_force_flat():
    STATE.open_trade = None
    _save_state()
    return _ok({"ok": True, "session": STATE.snapshot_status()})


@app.get("/data/source")
def data_source_status():
    from data_source import source_status
    from live_parquet_store import status as live_parquet_status

    return _ok(
        {
            "ok": True,
            "prediction": prediction_status(),
            "data_source": source_status(),
            "live_parquet": live_parquet_status(),
            "weekly_train": {
                "enabled": WEEKLY_TRAIN_ENABLED,
                "day_of_week": WEEKLY_TRAIN_DAY_OF_WEEK,
                "hour": WEEKLY_TRAIN_HOUR,
                "minute": WEEKLY_TRAIN_MINUTE,
            },
            "eod_data": {
                "processed_enabled": EOD_PROCESSED_ENABLED,
                "target_enabled": EOD_TARGET_ENABLED,
                "day_of_week": EOD_DATA_DAY_OF_WEEK,
                "hour": EOD_DATA_HOUR,
                "minute": EOD_DATA_MINUTE,
                "scheduler": "apscheduler_cron",
            },
            "daily_data": {
                "fetch_and_promote": "data-fetch API (niftyspotfutureoptioncurrentdaydatafetchcode_/data_fetch_api.py, port 8103)",
            },
            "scheduler": scheduler_status(),
        }
    )


@app.get("/data/daily/status")
def data_daily_status():
    from daily_data_jobs import status as daily_status
    from eod_data_jobs import read_last_status as eod_last_status

    return _ok({"ok": True, "daily_data": daily_status(), "eod_data": eod_last_status(), "scheduler": scheduler_status()})


@app.post("/data/parquet/compact")
def data_parquet_compact():
    t0 = time.perf_counter()
    from live_parquet_store import compact_live_parquets

    return _ok(compact_live_parquets(), t0=t0)


@app.post("/data/overlay/materialize")
def data_overlay_materialize():
    t0 = time.perf_counter()
    from data_source import materialize_training_overlay

    return _ok(materialize_training_overlay(), t0=t0)


@app.get("/train/weekly/status")
def train_weekly_status():
    from weekly_train_job import last_run, read_last_status

    return _ok(
        {
            "ok": True,
            "last_status": read_last_status(),
            "last_run": last_run(),
            "scheduler_enabled": WEEKLY_TRAIN_ENABLED,
        }
    )


@app.get("/train/validate")
def train_validate_pipeline():
    """
    Validate weekly-train wiring vs pipeline_buy_next_nearest_..._aug24_nov2026 outputs
    (layout, features, MODEL_GROUP vs MODEL_DIR, optional overlap-week summary diff).
    """
    t0 = time.perf_counter()
    from validate_train_pipeline import validate_train_pipeline

    week = request.args.get("week")
    result = validate_train_pipeline(sample_week=week or None)
    status = 200 if result.get("ok") else 409
    return _ok(result, status=status, t0=t0)


@app.post("/train/weekly")
def train_weekly_run():
    """
    Manually trigger the weekly train job.
    Body optional: {"oot_monday":"YYYY-MM-DD","train":true,"force":false,"plan_only":false}
    ("execute_notebook" is accepted as a legacy alias for "train").
    plan_only=true is read-only: target week + data readiness, nothing written.
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    from weekly_train_job import plan_weekly_train, run_weekly_train

    def _flag(name: str, default: bool) -> bool:
        v = body.get(name, default)
        if isinstance(v, str):
            return v.lower() in ("1", "true", "yes")
        return bool(v)

    if _flag("plan_only", False):
        return _ok({"ok": True, "plan": plan_weekly_train(oot_monday=body.get("oot_monday"))}, t0=t0)

    train = _flag("train", _flag("execute_notebook", True))
    result = run_weekly_train(
        oot_monday=body.get("oot_monday"),
        train=train,
        force=_flag("force", False),
    )
    status = 200 if result.get("ok") else 500
    return _ok(result, status=status, t0=t0)


_scheduler_lock_fh = None
_scheduler_note = "not started"


def _add_cron(job_id: str, func, *, day_of_week: str, hour: int, minute: int, desc: str) -> None:
    _scheduler.add_job(
        func,
        trigger="cron",
        day_of_week=day_of_week,
        hour=int(hour),
        minute=int(minute),
        id=job_id,
        name=desc,
        replace_existing=True,
        max_instances=1,
        coalesce=True,
        misfire_grace_time=15 * 60,
    )
    print(f"Scheduler: {job_id:<17} {day_of_week} {int(hour):02d}:{int(minute):02d} Asia/Kolkata — {desc}")


def _acquire_scheduler_lock() -> bool:
    """One scheduler per machine: the first API process to start holds the lock for its lifetime."""
    global _scheduler_lock_fh
    SCHEDULER_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(SCHEDULER_LOCK_PATH, "a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        fh.close()
        return False
    fh.seek(0)
    fh.truncate()
    fh.write(f"pid={os.getpid()}\n")
    fh.flush()
    _scheduler_lock_fh = fh
    return True


def start_schedulers() -> None:
    """
    Register cron jobs (Asia/Kolkata): mon-fri 18:00 PROCESSED + target, sun 18:30 weekly train.
    The daily step no-ops on NSE holidays (see daily_data_jobs.py). Fetch + promote
    run in the separate data-fetch API (niftyspotfutureoptioncurrentdaydatafetchcode_/data_fetch_api.py).
    """
    global _scheduler_note
    if _scheduler is None:
        _scheduler_note = "APScheduler not installed"
        print("Scheduler:", _scheduler_note)
        return
    if _scheduler.running:
        return
    if not _acquire_scheduler_lock():
        _scheduler_note = f"not started — another API process holds {SCHEDULER_LOCK_PATH}"
        print("Scheduler:", _scheduler_note)
        return
    from daily_data_jobs import run_step
    from weekly_train_job import run_weekly_train

    if EOD_PROCESSED_ENABLED or EOD_TARGET_ENABLED:
        _add_cron("daily_eod", partial(run_step, "eod"), day_of_week=EOD_DATA_DAY_OF_WEEK,
                  hour=EOD_DATA_HOUR, minute=EOD_DATA_MINUTE, desc="PROCESSED + target for today")
    else:
        print("Scheduler: EOD PROCESSED/target disabled (EOD_*_ENABLED=False)")
    if WEEKLY_TRAIN_ENABLED:
        _add_cron("weekly_train", partial(run_weekly_train, train=True), day_of_week=WEEKLY_TRAIN_DAY_OF_WEEK,
                  hour=WEEKLY_TRAIN_HOUR, minute=WEEKLY_TRAIN_MINUTE, desc="train next Monday's OOT week")
    else:
        print("Scheduler: weekly train disabled (WEEKLY_TRAIN_ENABLED=False)")
    _scheduler.start()
    _scheduler_note = f"running in pid {os.getpid()}"


def scheduler_status() -> dict[str, Any]:
    if _scheduler is None or not _scheduler.running:
        return {"running": False, "note": _scheduler_note}
    return {
        "running": True,
        "note": _scheduler_note,
        "jobs": [
            {"id": j.id, "name": j.name, "next_run": None if j.next_run_time is None else j.next_run_time.isoformat()}
            for j in _scheduler.get_jobs()
        ],
    }


if __name__ == "__main__":
    try:
        info = STORE.load_week()  # latest OOT week on disk
        print("Preloaded:", info.get("oot_week"), info.get("n_boosters"), "boosters")
    except Exception as e:
        print("Preload skipped:", e)
    start_schedulers()
    app.run(host="0.0.0.0", port=8088, threaded=True)
elif os.path.basename(sys.argv[0] if sys.argv else "") == "gunicorn":
    start_schedulers()
