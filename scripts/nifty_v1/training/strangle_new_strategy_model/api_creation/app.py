"""
Flask API — short-strangle week60 thr + path exit + 5m SL
(backtest_strangle_month_adaptive_5m_sl lock).

Typical day:
  POST /models/load {"model_upload":true,"prediction_data_mode":"historical","week":"YYYY-MM-DD"}
  POST /session/prepare {"trade_date","expiry"}
  POST /feed/minute  {datetime, expiry, spot, vix, pe/ce marks...}
  POST /decide       {mode, datetime, candidates|use_scored_book, pe_close, ce_close, ...}

Port: config.API_PORT (default 8089).
"""
from __future__ import annotations

import time
from datetime import time as dt_time
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from config import (
    API_PORT,
    EOD_DATA_DAY_OF_WEEK,
    EOD_DATA_HOUR,
    EOD_DATA_MINUTE,
    EOD_TARGET_WINRATE_ENABLED,
    EOD_THR_CALIBRATION_ENABLED,
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    STRATEGY,
    WEEKLY_TRAIN_DAY_OF_WEEK,
    WEEKLY_TRAIN_ENABLED,
    WEEKLY_TRAIN_HOUR,
    WEEKLY_TRAIN_MINUTE,
    WRITE_LIVE_PARQUET_ON_FEED,
)
from api_event_log import record_response
from day_cache import CACHE
from feature_cache import (
    candidates_at,
    status as scored_status,
    warm_path_scores_for_day,
)
from live_parquet_store import append_minute as parquet_append
from live_parquet_store import status as live_parquet_status
from minute_store import MINUTE_STORE
from model_store import STORE
from prediction_data import (
    get_mode as get_prediction_mode,
    hydrate_cache_for_prediction,
    is_live_hybrid,
    live_day_status,
    set_mode as set_prediction_mode,
    status as prediction_status,
)
from session_state import STATE
from strategy_engine import (
    apply_entry_details,
    clock_guard,
    decide,
    evaluate_entry,
    evaluate_exit,
)
from thr_store import THR

app = Flask(__name__)

FEED_START = STRATEGY["feed_start"]
FEED_END = STRATEGY["feed_end"]


def _ok(payload: dict[str, Any], *, status: int = 200, t0: float | None = None):
    if t0 is not None:
        payload = {**payload, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
    return jsonify(payload), status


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


def _require_models() -> None:
    if not STORE.loaded:
        raise RuntimeError('POST /models/load with {"model_upload": true} first')


def _leg_close(row: dict[str, Any], *keys: str) -> float | None:
    for k in keys:
        if row.get(k) is not None:
            try:
                return float(row[k])
            except Exception:
                return None
    return None


def _present_candidates(body: dict[str, Any]) -> list[dict[str, Any]]:
    """
    Wings actually sent on this request.

    A missing wing is not added. A pair missing PE or CE strike/close is dropped.
    Strikes are not rewritten to a nearest quote.
    """
    raw = body.get("candidates") or []
    if not raw and body.get("wing_k") is not None:
        raw = [body]
    out: list[dict[str, Any]] = []
    seen: set[int] = set()
    for c in raw:
        if not isinstance(c, dict):
            continue
        try:
            wing_k = int(c["wing_k"])
            pe_strike = float(c["pe_strike"])
            ce_strike = float(c["ce_strike"])
        except Exception:
            continue
        pe_close = _leg_close(c, "pe_close", "pe_option_close")
        ce_close = _leg_close(c, "ce_close", "ce_option_close")
        if pe_close is None or ce_close is None:
            continue
        row = dict(c)
        row["wing_k"] = wing_k
        row["pe_strike"] = pe_strike
        row["ce_strike"] = ce_strike
        row["pe_close"] = pe_close
        row["ce_close"] = ce_close
        seen.add(wing_k)
        out.append(row)
    return out


def _require_prepared(trade_date) -> None:
    if not STATE.prepared or STATE.trade_date is None:
        raise RuntimeError("POST /session/prepare is mandatory before /decide")
    if STATE.trade_date != trade_date:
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
            "entry_model_dir": str(ENTRY_MODEL_DIR),
            "path_model_dir": str(PATH_MODEL_DIR),
            "oot_week": STORE.active_week(),
            "prediction_data_mode": get_prediction_mode(),
            "strategy_tag": STRATEGY.get("tag"),
            "cache": CACHE.snapshot(),
            "session": STATE.snapshot_status(),
        }
    )


@app.get("/strategy/config")
def strategy_config():
    cfg = dict(STRATEGY)
    for k in ("entry_clock_start", "entry_clock_end", "feed_start", "feed_end", "eod_exit"):
        if k in cfg:
            cfg[k] = str(cfg[k])
    return _ok(
        {
            "ok": True,
            "strategy": cfg,
            "prediction_data_mode": get_prediction_mode(),
            "thr": THR.status(),
        }
    )


@app.post("/models/load")
def models_load():
    """
    Load one OOT week (entry120 + path) and optional prediction_data_mode.

      {"model_upload": true, "prediction_data_mode": "historical"}
      {"model_upload": true, "prediction_data_mode": "live_hybrid", "week": "2026-08-10"}
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    if body.get("model_upload") is not True and str(body.get("model_upload")).lower() not in (
        "1",
        "true",
        "yes",
    ):
        return _err("model_upload must be true", 400, t0)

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
        thr_info = THR.load()
    except Exception as e:
        return _err(str(e), 400, t0)
    thr_week = THR.thr_for_week(STORE.active_week() or "")
    return _ok(
        {
            "ok": True,
            "model_upload": True,
            "prediction_data_mode": get_prediction_mode(),
            "prediction": prediction_status(),
            "thr_applied": thr_week,
            "thr": thr_info,
            **info,
        },
        t0=t0,
    )


@app.post("/session/prepare")
@app.post("/session/reset")
def session_prepare():
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        _require_models()
    except Exception as e:
        return _err(str(e), 400, t0)
    td = body.get("trade_date")
    if not td:
        return _err("trade_date required", 400, t0)
    trade_date = pd.Timestamp(td).date()
    expiry = body.get("expiry") or CACHE.expiry
    if not expiry:
        return _err("expiry required", 400, t0)
    try:
        pred_win = STORE.assert_trade_date_in_window(trade_date)
    except Exception as e:
        return _err(str(e), 400, t0)

    reset_entries = request.path.endswith("/reset") or bool(body.get("reset_entries"))
    try:
        disk = hydrate_cache_for_prediction(CACHE, trade_date, expiry=str(expiry))
        feed_start_ts = pd.Timestamp.combine(trade_date, FEED_START)
        prep = STATE.prepare_day(
            trade_date,
            expiry=str(expiry),
            cache=CACHE,
            reset_entries=reset_entries,
            hydrate_up_to=feed_start_ts,
        )
        # Optional: historical path p_path from scored_book. Missing parquet is OK —
        # live/onthefly entry still works; exit then needs p_path or path_features.
        path_warm = warm_path_scores_for_day(trade_date)
    except Exception as e:
        return _err(str(e), 400, t0)
    if not np.isfinite(STATE.spot_0916):
        return _err("spot@09:16 missing after prepare", 400, t0)
    return _ok(
        {
            "ok": True,
            "prepared": prep,
            "path_scores_warmed": path_warm,
            "prediction_data_mode": get_prediction_mode(),
            "disk_hydrate": disk,
            "live_day": live_day_status(trade_date) if is_live_hybrid() else None,
            "prediction_window": pred_win,
            "thr_applied": THR.thr_for_week(STORE.active_week() or ""),
            **STATE.entries_status(),
            "cache": CACHE.snapshot(),
            "session": STATE.snapshot_status(),
        },
        t0=t0,
    )


@app.get("/session/status")
def session_status():
    return _ok({"ok": True, "session": STATE.snapshot_status(), "cache": CACHE.snapshot()})


@app.post("/feed/minute")
def feed_minute():
    """Archive spot/vix + optional open-leg marks; keep session rings warm."""
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    for k in ("datetime", "expiry", "spot_close", "vix_close"):
        if k not in body:
            return _err(f"{k} required", 400, t0)
    ts = pd.Timestamp(body["datetime"]).floor("min")
    if not (FEED_START <= ts.time() <= FEED_END):
        return _err(f"datetime time {ts.time()} outside API window {FEED_START}–{FEED_END}", 400, t0)

    payload = dict(body)
    payload["datetime"] = str(ts)
    present = _present_candidates(body)
    if body.get("candidates") is not None or body.get("wing_k") is not None:
        payload["candidates"] = present
    stored = MINUTE_STORE.append(payload)
    pq = None
    if WRITE_LIVE_PARQUET_ON_FEED:
        pq = parquet_append(
            datetime=ts,
            expiry=str(body["expiry"]),
            spot_close=float(body["spot_close"]),
            vix_close=float(body["vix_close"]),
            pe_close=body.get("pe_close"),
            ce_close=body.get("ce_close"),
            pe_strike=body.get("pe_strike"),
            ce_strike=body.get("ce_strike"),
            spot_high=body.get("spot_high"),
            spot_low=body.get("spot_low"),
            candidates=present or None,
        )
    CACHE.set_day(ts.date(), expiry=str(body["expiry"]))
    CACHE.upsert_bars(
        [
            {
                "datetime": str(ts),
                "spot_close": float(body["spot_close"]),
                "spot_high": body.get("spot_high", body["spot_close"]),
                "spot_low": body.get("spot_low", body["spot_close"]),
                "vix_close": body.get("vix_close"),
            }
        ]
    )
    session_note = None
    if body.get("update_session", True) and STATE.prepared and STATE.trade_date == ts.date():
        STATE.push_minute(
            ts,
            spot_close=float(body["spot_close"]),
            spot_high=body.get("spot_high"),
            spot_low=body.get("spot_low"),
            vix_close=float(body["vix_close"]),
            pe_close=body.get("pe_close"),
            ce_close=body.get("ce_close"),
        )
        session_note = "session_updated"
    elif body.get("update_session", True):
        session_note = "session_not_prepared_skip_STATE"

    return _ok(
        {
            "ok": True,
            "stored": True,
            **stored,
            "parquet": pq,
            "session_note": session_note,
            "feed": MINUTE_STORE.status(),
        },
        t0=t0,
    )


@app.get("/feed/status")
def feed_status():
    return _ok({"ok": True, "feed": MINUTE_STORE.status(), "live_parquet": live_parquet_status()})


@app.get("/feed/minute")
def feed_get():
    dt = request.args.get("datetime")
    if not dt:
        return _err("datetime query required", 400)
    row = MINUTE_STORE.get(dt)
    if not row:
        return _err(f"minute not in memory: {dt}", 404)
    return _ok({"ok": True, "minute": row})


@app.post("/decide")
def decide_route():
    """
    Entry: candidates[] with wing_k + raw pe/ce strikes+closes (+ oi/volume).
    Send the wings that are actually quoted. A missing wing is not filled,
    and a nearest-strike substitute is not scored as that wing.
    Do **not** send pe_IV/ce_IV/vegas/gammas or p120 / broke_* / mins_*.
    All ~114 entry features are built **on the fly** from PROCESSED + spot/VIX
    (same math as combine_lean) → predict_entry → p120 — historical and live.
    Optional use_scored_book=true still overlays scored p120 for replay.
    Exit/auto with open trade: pe_close + ce_close.
    Path score: omit p_path to use scored_book warmed at /session/prepare (historical),
    or pass path_features (predict_path) / p_path (override).
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    try:
        _require_models()
        if "datetime" not in body or "expiry" not in body:
            return _err("expiry + datetime required", 400, t0)
        ts = pd.Timestamp(body["datetime"]).floor("min")
        if not (FEED_START <= ts.time() <= FEED_END):
            return _err(
                f"datetime time {ts.time()} outside API window {FEED_START}–{FEED_END}",
                400,
                t0,
            )
        STORE.assert_trade_date_in_window(ts.date())
        _require_prepared(ts.date())
    except Exception as e:
        return _err(str(e), 400, t0)

    mode = str(body.get("mode", "auto")).lower()
    # Clock lock (BT): entry = 15m grid 09:45–13:15; exit/SL/path = 5m bars only.
    restoring_open = bool(body.get("entry_details")) and STATE.open_trade is None
    in_trade = STATE.open_trade is not None or restoring_open
    for_entry = mode == "entry" or (mode == "auto" and not in_trade)
    if for_entry:
        bad_clock = clock_guard(ts, for_entry=True)
        if bad_clock is not None:
            return _err(
                bad_clock.get("message")
                or f"{bad_clock.get('reason')} at {ts.strftime('%H:%M')}",
                400,
                t0,
            )
    else:
        # exit / auto-with-open: hard-reject off-5m (in-between not allowed)
        bad_x = clock_guard(ts, for_entry=False)
        if bad_x is not None:
            return _err(
                bad_x.get("message")
                or f"exit/SL/path only on 5m marks (got {ts.strftime('%H:%M')})",
                400,
                t0,
            )

    STATE.push_minute(
        ts,
        spot_close=float(body.get("spot_close") or STATE.latest_spot() or np.nan),
        spot_high=body.get("spot_high"),
        spot_low=body.get("spot_low"),
        vix_close=body.get("vix_close"),
        pe_close=body.get("pe_close"),
        ce_close=body.get("ce_close"),
    )

    use_scored = body.get("use_scored_book", False)
    want_scored = use_scored is True or str(use_scored).lower() in ("1", "true", "yes")
    feature_source = "request"
    request_candidates = _present_candidates(body)
    candidates = list(request_candidates)
    if want_scored and mode in ("entry", "auto") and STATE.open_trade is None:
        try:
            wings = (
                [int(c["wing_k"]) for c in request_candidates]
                if request_candidates
                else list(STRATEGY["wings_allow"])
            )
            candidates = candidates_at(
                ts,
                wings=wings,
                pe_close=body.get("pe_close"),
                ce_close=body.get("ce_close"),
                spot_close=body.get("spot_close"),
                expiry=str(body.get("expiry")),
            )
            feature_source = "scored_book"
            if candidates and (body.get("pe_close") is None or body.get("ce_close") is None):
                return _err(
                    "use_scored_book entry requires pe_close + ce_close on the request "
                    "(scored book has p120/filters but not live premiums)",
                    400,
                    t0,
                )
        except Exception as e:
            return _err(f"scored book load failed: {e}", 400, t0)

    # Built-in: strip client p120 + trend filters; fill from scored book / spot SR
    signals_meta: dict = {}
    greek_enriched = False
    if candidates and mode in ("entry", "auto") and STATE.open_trade is None and not want_scored:
        try:
            from feature_builder import build_candidate_features
            from option_greeks import strip_pair_client_greeks

            candidates = [strip_pair_client_greeks(c) for c in candidates]
            spot_px = float(body.get("spot_close") or STATE.latest_spot() or np.nan)
            built, signals_meta = build_candidate_features(
                candidates,
                datetime=ts,
                expiry=str(body.get("expiry")),
                spot_close=spot_px if np.isfinite(spot_px) else None,
            )
            if built:
                for row in built:
                    try:
                        row["p120"] = float(STORE.predict_entry(row))
                    except Exception as e:
                        signals_meta.setdefault("predict_errors", []).append(str(e))
                candidates = built
                feature_source = "onthefly_processed"
            else:
                # last-resort: greek enrich only (incomplete features)
                from option_greeks import enrich_strangle_candidates

                candidates = enrich_strangle_candidates(
                    candidates,
                    datetime=ts,
                    expiry=str(body.get("expiry")),
                    spot_close=spot_px if np.isfinite(spot_px) else None,
                    prefer_processed=not is_live_hybrid(),
                )
                for c in candidates:
                    try:
                        c["p120"] = float(STORE.predict_entry(c))
                    except Exception:
                        pass
                greek_enriched = True
                feature_source = "onthefly_greeks_fallback"
                signals_meta = {
                    **(signals_meta or {}),
                    "fallback": "greeks_only",
                    "note": (signals_meta or {}).get("note"),
                }
        except Exception as e:
            return _err(f"built-in entry signal enrich failed: {e}", 400, t0)

    try:
        if mode == "exit":
            if body.get("entry_details"):
                apply_entry_details(STATE, body["entry_details"])
            pe = body.get("pe_close")
            ce = body.get("ce_close")
            if pe is None or ce is None:
                return _err("exit requires pe_close and ce_close", 400, t0)
            result = evaluate_exit(
                STATE,
                STORE,
                now=ts,
                pe_close=float(pe),
                ce_close=float(ce),
                path_features=body.get("path_features"),
                p_path=body.get("p_path"),
            )
        elif mode == "entry":
            result = evaluate_entry(
                STATE, STORE, THR, now=ts, candidates=candidates
            )
        else:
            result = decide(
                STATE,
                STORE,
                THR,
                now=ts,
                mode="auto",
                candidates=candidates,
                pe_close=body.get("pe_close"),
                ce_close=body.get("ce_close"),
                path_features=body.get("path_features"),
                p_path=body.get("p_path"),
                entry_details=body.get("entry_details"),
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
        "thr_applied": THR.thr_for_week(STORE.active_week() or ""),
        "feature_source": feature_source,
        "greeks_filled": greek_enriched,
        "signals_filled": bool(signals_meta),
        "signals_meta": signals_meta or None,
        "entries_today": entries["entries_today"],
        "max_entries_per_day": entries["max_entries_per_day"],
        "entries_remaining": entries["entries_remaining"],
        "result": result,
        "session": STATE.snapshot_status(),
    }
    if isinstance(result, dict) and result.get("entry_details") is not None:
        out["entry_details"] = result["entry_details"]
    # Hoist path (2nd) model block for clients
    if isinstance(result, dict) and result.get("path_model") is not None:
        out["path_model"] = result["path_model"]
        out["path_action"] = result["path_model"].get("path_action")
        out["p_path"] = result["path_model"].get("p_path")
    if isinstance(result, dict) and result.get("path_schedule") is not None:
        out["path_schedule"] = result["path_schedule"]
    return _ok(out, t0=t0)


@app.post("/trade/force_flat")
def force_flat():
    STATE.open_trade = None
    return _ok({"ok": True, "session": STATE.snapshot_status()})


@app.get("/data/source")
def data_source():
    return _ok(
        {
            "ok": True,
            "prediction": prediction_status(),
            "thr": THR.status(),
            "scored_book": scored_status(),
            "live_parquet": live_parquet_status(),
            "weekly_train": {
                "enabled": WEEKLY_TRAIN_ENABLED,
                "day_of_week": WEEKLY_TRAIN_DAY_OF_WEEK,
                "hour": WEEKLY_TRAIN_HOUR,
                "minute": WEEKLY_TRAIN_MINUTE,
            },
            "eod_data": {
                "target_winrate_enabled": EOD_TARGET_WINRATE_ENABLED,
                "thr_calibration_enabled": EOD_THR_CALIBRATION_ENABLED,
                "day_of_week": EOD_DATA_DAY_OF_WEEK,
                "hour": EOD_DATA_HOUR,
                "minute": EOD_DATA_MINUTE,
                "scheduler": "apscheduler_cron",
            },
        }
    )


@app.get("/train/weekly/status")
def train_weekly_status():
    from weekly_train_job import last_run

    return _ok({"ok": True, "last_run": last_run(), "scheduler_enabled": WEEKLY_TRAIN_ENABLED})


@app.get("/train/validate")
def train_validate_pipeline():
    """Validate entry+path model dirs, notebook patch points, and week60 thr fine-tune."""
    t0 = time.perf_counter()
    from validate_train_pipeline import validate_train_pipeline

    week = request.args.get("week")
    result = validate_train_pipeline(sample_week=week or None)
    status = 200 if result.get("ok") else 409
    return _ok(result, status=status, t0=t0)


@app.get("/train/validate_thr")
def train_validate_thr():
    t0 = time.perf_counter()
    from validate_thr_pipeline import validate_thr_pipeline

    result = validate_thr_pipeline()
    status = 200 if result.get("ok") else 409
    return _ok(result, status=status, t0=t0)


@app.post("/train/weekly")
def train_weekly_run():
    """
    Trigger weekly train job.
    Body: {"oot_monday":"YYYY-MM-DD","execute_notebook":false}
    Default dry-run patches notebook only (does not retrain).
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    from weekly_train_job import run_weekly_train

    execute = body.get("execute_notebook", False)
    if isinstance(execute, str):
        execute = execute.lower() in ("1", "true", "yes")
    result = run_weekly_train(
        oot_monday=body.get("oot_monday"),
        execute_notebook=bool(execute),
    )
    status = 200 if result.get("ok") else 500
    return _ok(result, status=status, t0=t0)


# Optional APScheduler (weekly train + EOD). Soft-fail if package missing.
_scheduler = None
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")
except Exception:
    BackgroundScheduler = None  # type: ignore
    _scheduler = None


def _start_weekly_scheduler() -> None:
    """Register weekly train cron when WEEKLY_TRAIN_ENABLED (default OFF)."""
    global _scheduler
    if not WEEKLY_TRAIN_ENABLED:
        print(
            "Weekly train scheduler: disabled "
            f"(WEEKLY_TRAIN_ENABLED=False; would be "
            f"{WEEKLY_TRAIN_DAY_OF_WEEK} "
            f"{WEEKLY_TRAIN_HOUR:02d}:{WEEKLY_TRAIN_MINUTE:02d} Asia/Kolkata)"
        )
        return
    if _scheduler is None:
        print("Weekly train scheduler: APScheduler not installed")
        return
    from weekly_train_job import run_weekly_train

    try:
        _scheduler.remove_job("weekly_train")
    except Exception:
        pass
    _scheduler.add_job(
        lambda: run_weekly_train(execute_notebook=True),
        trigger="cron",
        day_of_week=WEEKLY_TRAIN_DAY_OF_WEEK,
        hour=int(WEEKLY_TRAIN_HOUR),
        minute=int(WEEKLY_TRAIN_MINUTE),
        id="weekly_train",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    if not _scheduler.running:
        _scheduler.start()
    print(
        f"Weekly train scheduler: every {WEEKLY_TRAIN_DAY_OF_WEEK} "
        f"{WEEKLY_TRAIN_HOUR:02d}:{WEEKLY_TRAIN_MINUTE:02d} Asia/Kolkata"
    )


def _start_eod_data_scheduler() -> None:
    """Register EOD target/winrate + thr calibration cron when either flag is on."""
    global _scheduler
    either = EOD_TARGET_WINRATE_ENABLED or EOD_THR_CALIBRATION_ENABLED
    if not either:
        print(
            "EOD data scheduler: disabled "
            "(EOD_TARGET_WINRATE_ENABLED=False, EOD_THR_CALIBRATION_ENABLED=False)"
        )
        return
    if _scheduler is None:
        print("EOD data scheduler: APScheduler not installed")
        return
    from eod_data_jobs import run_eod_data_refresh

    try:
        _scheduler.remove_job("eod_data_refresh")
    except Exception:
        pass
    _scheduler.add_job(
        run_eod_data_refresh,
        trigger="cron",
        day_of_week=EOD_DATA_DAY_OF_WEEK,
        hour=int(EOD_DATA_HOUR),
        minute=int(EOD_DATA_MINUTE),
        id="eod_data_refresh",
        replace_existing=True,
        max_instances=1,
        coalesce=True,
    )
    if not _scheduler.running:
        _scheduler.start()
    print(
        f"EOD data scheduler: {EOD_DATA_DAY_OF_WEEK} "
        f"{EOD_DATA_HOUR:02d}:{EOD_DATA_MINUTE:02d} Asia/Kolkata "
        f"(target_winrate={EOD_TARGET_WINRATE_ENABLED}, "
        f"thr_calibration={EOD_THR_CALIBRATION_ENABLED})"
    )


if __name__ == "__main__":
    try:
        info = STORE.load_week()
        THR.load()
        print("Preloaded:", info.get("oot_week"), "entry+path")
    except Exception as e:
        print("Preload skipped:", e)
    _start_weekly_scheduler()
    _start_eod_data_scheduler()
    app.run(host="0.0.0.0", port=int(API_PORT), threaded=True)
