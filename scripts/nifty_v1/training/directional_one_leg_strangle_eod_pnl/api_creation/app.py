"""
Fast Flask API for directional buy (AND-gate next-nearest one-leg).
One week of models preloaded; day cache + live /decide 09:45–14:00.

Typical day (live_hybrid):
  09:30  POST /models/load {"model_upload":true,"prediction_data_mode":"live_hybrid"}
  09:30  POST /session/prepare {"trade_date","expiry","reset_entries":true}
  09:45–14:00  POST /feed/minute and POST /decide each minute


Historical testing (default):
  POST /models/load {"model_upload":true}  # prediction_data_mode defaults to historical
"""
from __future__ import annotations

import fcntl
import os
import sys
import time
from datetime import date, time as dt_time
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from config import (
    DAILY_DATA_DAY_OF_WEEK,
    DAILY_DATA_PIPELINE_ENABLED,
    DAILY_FETCH_NIFTY_TIME,
    DAILY_FETCH_VIX_TIME,
    DAILY_PROMOTE_TIME,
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
from api_event_log import record_response
from day_cache import CACHE
from feature_builder import align_onthefly_to_joined, build_candidate_features
from feature_cache import load_joined_feature_rows
from minute_store import MINUTE_STORE
from model_store import STORE
from prediction_data import (
    allow_joined_features,
    get_mode as get_prediction_mode,
    hydrate_cache_for_prediction,
    is_live_hybrid,
    live_day_status,
    set_mode as set_prediction_mode,
    status as prediction_status,
)
from session_state import STATE
from strategy_engine import apply_entry_details, decide, evaluate_entry, evaluate_exit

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


def _ok(payload: dict[str, Any], status: int = 200, t0: float | None = None):
    out = dict(payload)
    if t0 is not None:
        out["latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return jsonify(out), status


def _err(msg: str, status: int = 400, t0: float | None = None):
    return _ok({"ok": False, "error": msg}, status=status, t0=t0)


@app.after_request
def _log_important_hit(resp):
    """Keep an append-only log of load, prepare, feed, decide, entry, exit, reentry, and failures."""
    try:
        if request.path in ("/models/load", "/session/prepare", "/session/reset", "/decide") or (
            request.method == "POST" and request.path == "/feed/minute"
        ):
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


def _require_expiry_and_time(body: dict[str, Any]) -> pd.Timestamp:
    """Every live call must send expiry + datetime; time must be in [09:45, 14:00]."""
    if not body.get("expiry"):
        raise KeyError("expiry required (next-nearest expiry YYYY-MM-DD)")
    raw_ts = body.get("datetime") or body.get("timestamp") or body.get("time")
    if not raw_ts:
        raise KeyError("datetime required (e.g. '2026-10-15 09:45:00'); alias: timestamp / time")
    ts = pd.Timestamp(raw_ts).floor("min")
    t = ts.time()
    if t < FEED_START or t > FEED_END:
        raise ValueError(
            f"datetime time {t} outside API window "
            f"{FEED_START.strftime('%H:%M')}–{FEED_END.strftime('%H:%M')}"
        )
    return ts


# Raw-style wing wire format (same spirit as NIFTY_OPTION_* tape).
# IV / delta / gamma / vega are NEVER required from the client — API fills them
# from NIFTY_OPTION_PROCESSED_* (historical) or Black–Scholes compute (live).
REQUIRED_WING_FIELDS = ("side", "wing_k", "strike", "option_close")
# oi / volume are optional — directional-buy model does not score them
WING_K_RANGE = range(0, 11)  # 0..10 inclusive
_CLIENT_GREEK_KEYS = ("iv", "delta", "abs_delta", "vega", "gamma", "theta")


def _wing_oi(w: dict[str, Any]) -> Any:
    if w.get("oi") is not None:
        return w["oi"]
    if w.get("OI") is not None:
        return w["OI"]
    if w.get("OpenInterest") is not None:
        return w["OpenInterest"]
    return None


def _wing_volume(w: dict[str, Any]) -> Any:
    if w.get("volume") is not None:
        return w["volume"]
    if w.get("Volume") is not None:
        return w["Volume"]
    return None


def _wing_option_close(w: dict[str, Any]) -> Any:
    if w.get("option_close") is not None:
        return w["option_close"]
    if w.get("Close") is not None:
        return w["Close"]
    if w.get("Option_Close") is not None:
        return w["Option_Close"]
    return None


def _wing_strike(w: dict[str, Any]) -> Any:
    if w.get("strike") is not None:
        return w["strike"]
    if w.get("StrikePrice") is not None:
        return w["StrikePrice"]
    return None


def _prefer_processed_greeks() -> bool:
    """Historical replay → PROCESSED tape; live_hybrid → compute on the fly."""
    return not is_live_hybrid()


def _enrich_wings_greeks(
    wings: list[dict[str, Any]],
    body: dict[str, Any],
    *,
    datetime: Any | None = None,
) -> list[dict[str, Any]]:
    from option_greeks import enrich_wings_with_greeks

    ts = datetime or body.get("datetime") or body.get("timestamp") or body.get("time")
    if ts is None:
        raise KeyError("datetime required to enrich option greeks")
    expiry = body.get("expiry")
    if not expiry:
        raise KeyError("expiry required to enrich option greeks")
    spot = body.get("spot_close")
    if spot is None:
        spot = STATE.latest_spot() if STATE.spot_bars else float("nan")
    if spot is None or not np.isfinite(float(spot)):
        raise KeyError("spot_close required to enrich option greeks")
    return enrich_wings_with_greeks(
        wings,
        datetime=ts,
        expiry=expiry,
        spot_close=float(spot),
        prefer_processed=_prefer_processed_greeks(),
    )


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


def _require_exit_wing(body: dict[str, Any], entry_details: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Exit needs only the traded wing (or mark_option_close).
    If wings[] is sent, must include the entered side/wing_k with option_close.
    Greeks/IV are not accepted from the client — API fills them.
    """
    side = str(entry_details["side"]).upper()
    wing_k = int(entry_details["wing_k"])
    wings = body.get("wings")
    if not wings:
        if body.get("mark_option_close") is None:
            raise KeyError(
                "exit: pass mark_option_close OR wings[] with the entered leg "
                f"({side} wing_k={wing_k})"
            )
        return []
    if not isinstance(wings, list):
        raise KeyError("wings must be a list")
    matched = None
    for i, w in enumerate(wings):
        if not isinstance(w, dict):
            raise KeyError(f"wings[{i}] must be an object")
        if str(w.get("side", "")).upper() != side or int(w.get("wing_k", -1)) != wing_k:
            continue
        oc = _wing_option_close(w)
        if oc is None and body.get("mark_option_close") is None:
            raise KeyError(
                f"exit wing {side}:{wing_k} missing option_close/Close (or pass mark_option_close)"
            )
        # normalize strike from entry if omitted; drop any client greeks
        norm = {k: v for k, v in w.items() if k not in _CLIENT_GREEK_KEYS}
        norm["side"] = side
        norm["wing_k"] = wing_k
        strike = _wing_strike(norm)
        if strike is None:
            strike = float(entry_details["strike"])
        norm["strike"] = float(strike)
        if oc is None:
            oc = float(body["mark_option_close"])
        norm["option_close"] = float(oc)
        oi_val = _wing_oi(norm)
        vol_val = _wing_volume(norm)
        norm["oi"] = float(oi_val) if oi_val is not None else float("nan")
        norm["volume"] = float(vol_val) if vol_val is not None else float("nan")
        matched = norm
        break
    if matched is None:
        raise KeyError(
            f"exit wings[] must include the entered leg {side} wing_k={wing_k} "
            "(full 22-wing chain not required on exit)"
        )
    return _enrich_wings_greeks([matched], body)


def _require_ce_pe_wings(body: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Entry input: the CE/PE wings actually present, wing_k 0..10, raw option style:
      side, wing_k, strike (or StrikePrice), option_close (or Close)
    A missing wing is left out. The API does not fill it with a nearest strike.
    oi / volume are optional and unused by the directional-buy model.
    Optional raw OHLC aliases accepted; IV/greeks must not be relied on —
    any client greeks are stripped and replaced by PROCESSED lookup or BS compute.
    """
    wings = body.get("wings")
    if not isinstance(wings, list) or not wings:
        raise KeyError(
            "wings required for entry — pass the available CE/PE options for wing_k 0..10"
        )

    seen: dict[tuple[str, int], dict[str, Any]] = {}
    for i, w in enumerate(wings):
        if not isinstance(w, dict):
            raise KeyError(f"wings[{i}] must be an object")
        # normalize aliases before required-field check
        norm = {k: v for k, v in w.items() if k not in _CLIENT_GREEK_KEYS}
        if "side" not in norm and norm.get("CE_PE") is not None:
            norm["side"] = norm["CE_PE"]
        if "side" not in norm and norm.get("CE/PE") is not None:
            norm["side"] = norm["CE/PE"]
        strike = _wing_strike(norm)
        oc = _wing_option_close(norm)
        if strike is None:
            raise KeyError(f"wings[{i}] missing 'strike' (alias: StrikePrice)")
        if oc is None:
            raise KeyError(f"wings[{i}] missing 'option_close' (aliases: Close, Option_Close)")
        if norm.get("wing_k") is None:
            raise KeyError(f"wings[{i}] missing 'wing_k'")
        oi_val = _wing_oi(norm)
        vol_val = _wing_volume(norm)
        side = str(norm["side"]).upper()
        if side not in ("CE", "PE"):
            raise KeyError(f"wings[{i}].side must be CE or PE, got '{norm['side']}'")
        wing_k = int(norm["wing_k"])
        if wing_k not in WING_K_RANGE:
            raise KeyError(f"wings[{i}].wing_k must be 0..10, got {wing_k}")
        norm["side"] = side
        norm["wing_k"] = wing_k
        norm["strike"] = float(strike)
        norm["option_close"] = float(oc)
        if oi_val is not None:
            norm["oi"] = float(oi_val)
        if vol_val is not None:
            norm["volume"] = float(vol_val)
        key = (side, wing_k)
        seen[key] = norm

    return _enrich_wings_greeks(list(seen.values()), body)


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
    """
    Host feeder: write historical bars + day priors into RAM cache.
    This is where 09:15 / 09:16 (and any pre-09:45 history) live.
    Live /decide must NOT send those anchors.
    """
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
            "note": (
                "d_spot_pct_0916 uses spot@09:16 from cache for the AND-gate "
                "(CE if >= +0.05%, PE if <= -0.05%). Live requests do not pass 09:16."
            ),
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
                "required_fields": ["expiry", "datetime"],
                "required_wing_fields": list(REQUIRED_WING_FIELDS),
                "optional_wing_fields": ["oi", "volume"],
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
      - live_hybrid mode: priors from historical; morning/intraday from live day parquet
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
                hint = (
                    "In live_hybrid: POST /feed/minute for 09:15/09:16 (or keep historical "
                    "NIFTY_SPOT for that morning). In historical: update raw spot/vix or "
                    "POST /cache/upsert."
                )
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
        feed_start_ts = pd.Timestamp.combine(trade_date, FEED_START)
        prep = STATE.prepare_day(
            trade_date,
            expiry=str(expiry),
            priors=priors,
            cache=CACHE,
            hydrate_up_to=feed_start_ts,
            reset_entries=reset_entries,
        )
    except Exception as e:
        return _err(str(e), 400, t0)
    if not np.isfinite(STATE.spot_0916):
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
            "live_day": live_day_status(trade_date) if is_live_hybrid() else None,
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
        }
    )


def _ingest_snapshot(body: dict[str, Any], *, require_prepared: bool = False) -> pd.Timestamp:
    """Live path: only realtime bar fields. Anchors/history come from CACHE."""
    ts = _require_expiry_and_time(body)
    expiry = str(body["expiry"])
    td = ts.date()
    if require_prepared:
        _require_session_prepared(td)
        STATE.expiry = expiry
    elif STATE.trade_date is None or not STATE.prepared or STATE.trade_date != td:
        feed_start_ts = pd.Timestamp.combine(td, FEED_START)
        STATE.prepare_day(
            td,
            expiry=expiry,
            priors={},
            cache=CACHE,
            hydrate_up_to=feed_start_ts,
        )
        if not np.isfinite(STATE.spot_0916):
            raise ValueError(
                "spot@09:16 missing in cache — POST /session/prepare first "
                "(or /cache/upsert with 09:15/09:16)"
            )
    else:
        STATE.expiry = expiry

    spot = body.get("spot_close")
    if spot is None:
        raise KeyError("spot_close required")
    wings = body.get("wings") or []
    if wings and any(
        w.get("iv") is None or w.get("greek_source") is None
        for w in wings
        if isinstance(w, dict)
    ):
        # Enrich before gap-fill so fixed-strike wing history can use decide strikes.
        wings = _enrich_wings_greeks(
            wings, {**body, "datetime": str(ts), "spot_close": float(spot)}
        )
        body["wings"] = wings

    # Historical / restart gap-fill: replay spot+VIX (+ PROCESSED wings) for
    # minutes before this decide bar so onthefly lags/path match a continuous
    # /feed/minute stream. Anchor to the wings actually sent; do not invent
    # a nearest strike for a wing missing from this input.
    try:
        from intraday_hydrate import hydrate_state_gap_to

        hydrate_state_gap_to(
            STATE,
            until_ts=ts,
            expiry=expiry,
            include_wings=True,
            anchor_wings=wings if wings else None,
        )
    except Exception:
        pass

    STATE.update_spot_vix(
        ts,
        spot_close=float(spot),
        spot_high=body.get("spot_high"),
        spot_low=body.get("spot_low"),
        vix_close=body.get("vix_close"),
    )
    if wings:
        STATE.update_wings(ts, wings)
    # also keep cache current with live bar (optional continuity)
    CACHE.set_day(td, expiry=expiry)
    CACHE.upsert_bars(
        [
            {
                "datetime": str(ts),
                "spot_close": float(spot),
                "spot_high": body.get("spot_high"),
                "spot_low": body.get("spot_low"),
                "vix_close": body.get("vix_close"),
                "wings": wings,
            }
        ]
    )
    return ts


@app.post("/session/tick")
def session_tick():
    """Ingest one minute (from 09:45+) without deciding."""
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        ts = _ingest_snapshot(body)
    except Exception as e:
        return _err(str(e), 400, t0)
    return _ok({"ok": True, "datetime": str(ts), "session": STATE.snapshot_status()}, t0=t0)


@app.post("/feed/minute")
def feed_minute():
    """
    Hit every minute to archive live market data (no model / no decide).

    Required body:
      datetime (or timestamp), expiry, spot_close, vix_close,
      wings[] — available CE/PE wing_k 0..10 raw-style (option_close; no IV/greeks; oi/volume optional).
      A wing missing from the input is stored as missing; it is not replaced by a nearest strike.

    Optional: spot_high, spot_low, update_session=true (also push into STATE for /decide)

    Stored in-memory + appended to:
      data/live_feed/v1/nifty/one_leg_andgate_minute/{trade_date}.jsonl
    Also mirrored into DayCache.
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        raw_ts = body.get("datetime") or body.get("timestamp") or body.get("time")
        if not raw_ts:
            raise KeyError("datetime required (e.g. '2026-11-04 10:00:00')")
        if not body.get("expiry"):
            raise KeyError("expiry required")
        if body.get("spot_close") is None:
            raise KeyError("spot_close required")
        if body.get("vix_close") is None:
            raise KeyError("vix_close required")
        wings = _require_ce_pe_wings(body)
        info = MINUTE_STORE.store(
            datetime=raw_ts,
            expiry=str(body["expiry"]),
            spot_close=float(body["spot_close"]),
            vix_close=float(body["vix_close"]),
            wings=wings,
            spot_high=body.get("spot_high"),
            spot_low=body.get("spot_low"),
            cache=CACHE,
        )
        update_session = body.get("update_session", True)
        do_session = update_session is True or str(update_session).lower() in ("1", "true", "yes")
        session_note = None
        if do_session:
            # Best-effort: keep live rings warm if session already prepared for this day
            try:
                ts = pd.Timestamp(raw_ts).floor("min")
                td = ts.date()
                if STATE.prepared and STATE.trade_date == td:
                    STATE.expiry = str(body["expiry"])
                    STATE.update_spot_vix(
                        ts,
                        spot_close=float(body["spot_close"]),
                        spot_high=body.get("spot_high"),
                        spot_low=body.get("spot_low"),
                        vix_close=body.get("vix_close"),
                    )
                    STATE.update_wings(ts, wings)
                    session_note = "session_updated"
                else:
                    session_note = "session_not_prepared_skip_STATE"
            except Exception as e:
                session_note = f"session_update_error: {e}"
        info["session_note"] = session_note
        info["feed"] = MINUTE_STORE.status()
    except Exception as e:
        return _err(str(e), 400, t0)
    return _ok(info, t0=t0)


@app.get("/feed/status")
def feed_status():
    return _ok({"ok": True, "feed": MINUTE_STORE.status()})


@app.get("/feed/minute")
def feed_minute_get():
    """Fetch one stored minute: ?datetime=2026-11-04 10:00:00"""
    t0 = time.perf_counter()
    raw = request.args.get("datetime") or request.args.get("timestamp")
    if not raw:
        return _err("query param datetime required", 400, t0)
    rec = MINUTE_STORE.get(raw)
    if rec is None:
        return _err(f"no in-memory minute for {raw}", 404, t0)
    return _ok({"ok": True, "minute": rec}, t0=t0)


@app.post("/features/preview")
def features_preview():
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        ts = _ingest_snapshot(body)
        rows = build_candidate_features(
            STATE,
            ts,
            expiry=body.get("expiry") or STATE.expiry,
            input_wings=body.get("wings") or [],
        )
    except Exception as e:
        return _err(str(e), 400, t0)
    slim = [
        {
            "side": r["side"],
            "wing_k": r["wing_k"],
            "strike": r["strike"],
            "option_close": r["option_close"],
            "d_spot_pct_0916": r.get("d_spot_pct_0916"),
            "vix_close": r.get("vix_close"),
            "path_eff": r.get("path_eff"),
            "credit_pct_spot": r.get("credit_pct_spot"),
            "tte_days": r.get("tte_days"),
            "day_of_week": r.get("day_of_week"),
        }
        for r in rows
    ]
    return _ok({"ok": True, "datetime": str(ts), "n": len(slim), "candidates": slim}, t0=t0)


@app.post("/decide")
def decide_route():
    """
    Hot path: ingest bar → features → enter/exit/hold.

    Mandatory:
      - POST /models/load
      - POST /session/prepare for the same trade_date
      - expiry + datetime in [09:45, 14:00]

    Entry: available CE/PE wings 0..10 raw-style (option_close; oi/volume optional; API fills IV/greeks).
    A wing absent from the input is not scored and is not replaced by a nearest strike.
    If the model does not enter, result.action is no_entry (not hold) with a reason.
    Exit: entry_details + only the entered wing (or mark_option_close).
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        _require_models_loaded()
        ts_check = _require_expiry_and_time(body)
        STORE.assert_trade_date_in_window(ts_check.date())
        _require_session_prepared(ts_check.date())
    except Exception as e:
        return _err(str(e), 400, t0)

    mode = str(body.get("mode", "auto")).lower()
    entry_details = body.get("entry_details") or body.get("entry")
    if mode == "exit" and not entry_details:
        return _err(
            "exit requires entry_details from a prior enter response "
            "(side, wing_k, strike, expiry, entry_ts, entry_premium, entry_spot)",
            400,
            t0,
        )

    # Entry (and auto without entry_details) scores the wings present in the input.
    needs_full_wings = mode == "entry" or (mode == "auto" and not entry_details)
    if needs_full_wings:
        try:
            body["wings"] = _require_ce_pe_wings(body)
        except Exception as e:
            return _err(str(e), 400, t0)
    elif mode == "exit" or (mode == "auto" and entry_details):
        try:
            body["wings"] = _require_exit_wing(body, entry_details)
        except Exception as e:
            return _err(str(e), 400, t0)

    feature_source = "live"
    joined_blocked = False
    try:
        ts = _ingest_snapshot(body, require_prepared=True)
        # Always on-the-fly features (historical + live). Joined only if override env set.
        use_joined = body.get("use_joined_features", False)
        want_joined = use_joined is True or str(use_joined).lower() in ("1", "true", "yes")
        rows = None
        if want_joined and needs_full_wings and allow_joined_features(body_flag=True):
            rows = load_joined_feature_rows(
                ts,
                wings=body.get("wings") or [],
                expiry=str(body.get("expiry") or STATE.expiry),
            )
            if rows:
                feature_source = "joined_cache"
        elif want_joined:
            joined_blocked = True
        if not rows:
            rows = build_candidate_features(
                STATE,
                ts,
                expiry=body.get("expiry") or STATE.expiry,
                input_wings=body.get("wings") or [],
            )
            feature_source = "live_hybrid" if is_live_hybrid() else "onthefly"
            # Historical: align NaN/wing set to joined training rows when present so
            # andgate matches BT (live_hybrid keeps full onthefly).
            if (
                needs_full_wings
                and not is_live_hybrid()
                and rows
            ):
                try:
                    joined_ref = load_joined_feature_rows(
                        ts,
                        wings=body.get("wings") or [],
                        expiry=str(body.get("expiry") or STATE.expiry),
                    )
                except Exception:
                    joined_ref = None
                if joined_ref:
                    rows = align_onthefly_to_joined(rows, joined_ref)
                    feature_source = "onthefly_aligned_joined"
    except Exception as e:
        return _err(str(e), 400, t0)

    try:
        if mode == "exit":
            apply_entry_details(STATE, entry_details)
            # Prefer explicit client mark (body), then request wing, then feature rows.
            # Feature-row option_close can be stale from the entry bar if hist lags.
            px = body.get("mark_option_close")
            if px is None and body.get("wings"):
                px = body["wings"][0].get("option_close")
            if px is None and STATE.open_trade is not None:
                for r in rows:
                    if (
                        str(r["side"]).upper() == STATE.open_trade.side
                        and int(r["wing_k"]) == STATE.open_trade.wing_k
                    ):
                        px = r.get("option_close")
                        break
            if px is None:
                return _err(
                    "exit: mark_option_close required, or wings[] with entered leg option_close",
                    400,
                    t0,
                )
            result = evaluate_exit(
                STATE,
                now=ts,
                option_close=float(px),
                spot_close=float(body.get("spot_close", STATE.latest_spot())),
            )
        elif mode == "entry":
            result = evaluate_entry(STATE, STORE, now=ts, scored_rows=rows)
        else:
            result = decide(
                STATE,
                STORE,
                now=ts,
                feature_rows=rows,
                mark_option_close=body.get("mark_option_close"),
                spot_close=body.get("spot_close"),
                entry_details=entry_details,
                mode=mode,
            )
    except KeyError as e:
        return _err(str(e), 400, t0)
    except Exception as e:
        return _err(f"decide failed: {e}", 500, t0)

    entries = STATE.entries_status()
    out = {
        "ok": True,
        "datetime": str(ts),
        "mode": mode,
        "prediction_data_mode": get_prediction_mode(),
        "oot_week": STORE.active_week(),
        "train_end": STORE.meta.get("train_end"),
        "oot_start": STORE.meta.get("oot_start"),
        "feature_source": feature_source,
        "joined_features_blocked": joined_blocked,
        "entries_today": entries["entries_today"],
        "max_entries_per_day": entries["max_entries_per_day"],
        "entries_remaining": entries["entries_remaining"],
        "result": result,
        "session": STATE.snapshot_status(),
    }
    # surface entry_details at top-level for easy client consumption
    if isinstance(result, dict) and result.get("entry_details") is not None:
        out["entry_details"] = result["entry_details"]
    return _ok(out, t0=t0)


@app.post("/trade/force_flat")
def trade_force_flat():
    t0 = time.perf_counter()
    STATE.open_trade = None
    return _ok({"ok": True, "session": STATE.snapshot_status()}, t0=t0)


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
                "enabled": DAILY_DATA_PIPELINE_ENABLED,
                "day_of_week": DAILY_DATA_DAY_OF_WEEK,
                "fetch_nifty": "%02d:%02d" % DAILY_FETCH_NIFTY_TIME,
                "fetch_vix": "%02d:%02d" % DAILY_FETCH_VIX_TIME,
                "promote": "%02d:%02d" % DAILY_PROMOTE_TIME,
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
    Register all cron jobs (Asia/Kolkata):
      mon-fri 17:00 fetch NIFTY, 17:15 fetch VIX, 17:30 promote, 18:00 PROCESSED + target
      sun 18:30 weekly train
    Daily steps no-op on NSE holidays (see daily_data_jobs.py).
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

    if DAILY_DATA_PIPELINE_ENABLED:
        for step, (hh, mm), desc in (
            ("fetch_nifty", DAILY_FETCH_NIFTY_TIME, "fetch NIFTY spot/futures/options for today"),
            ("fetch_vix", DAILY_FETCH_VIX_TIME, "fetch India VIX for today"),
            ("promote", DAILY_PROMOTE_TIME, "promote today's data/algotrading CSVs into raw files"),
        ):
            _add_cron(f"daily_{step}", partial(run_step, step), day_of_week=DAILY_DATA_DAY_OF_WEEK,
                      hour=hh, minute=mm, desc=desc)
    else:
        print("Scheduler: daily fetch/promote disabled (DAILY_DATA_PIPELINE_ENABLED=False)")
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
