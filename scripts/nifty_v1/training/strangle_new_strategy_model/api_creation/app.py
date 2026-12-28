"""
Flask API — 3-model short strangle: entry90 + entry120 wing pick (max min(p90,p120)),
weekly thr + wing set (weekly_finetune_job), path exit + 5m SL
(backtest_strangle_3model_dyn_wing0_5m_sl lock).

Typical day:
  POST /models/load {"model_upload":true,"prediction_data_mode":"live_hybrid","week":"YYYY-MM-DD"}
  POST /session/prepare {"trade_date","expiry"}
  POST /decide       every minute 09:15-15:15 (stores the minute; enters/exits on strategy clocks)

OI comes from Upstox (UPSTOX_ACCESS_TOKEN); OI and volume are not API inputs.

Port: config.API_PORT (default 8089).
"""
from __future__ import annotations

import os
import sys
import threading
import time
from functools import partial
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request

from config import (
    API_PORT,
    EOD_DATA_DAY_OF_WEEK,
    EOD_DATA_HOUR,
    EOD_DATA_MINUTE,
    EOD_PROCESSED_ENABLED,
    EOD_TARGET_WINRATE_ENABLED,
    ENTRY90_MODEL_DIR,
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    SCHEDULER_LOCK_PATH,
    STRATEGY,
    WEEKLY_TRAIN_DAY_OF_WEEK,
    WEEKLY_TRAIN_ENABLED,
    WEEKLY_TRAIN_HOUR,
    WEEKLY_TRAIN_MINUTE,
)
from api_event_log import record_response
from day_cache import CACHE
from feature_cache import (
    status as scored_status,
    warm_path_scores_for_day,
)
from live_tape import LIVE_TAPE
from model_store import STORE
from prediction_data import (
    get_mode as get_prediction_mode,
    hydrate_cache_for_prediction,
    is_live_hybrid,
    set_mode as set_prediction_mode,
    status as prediction_status,
)
from session_state import STATE, OpenStrangle
from strategy_engine import (
    apply_entry_details,
    evaluate_entry,
    evaluate_exit,
    is_decide_5m_bar,
    is_entry_clock,
    wing_pair_strikes,
)
from thr_store import THR

app = Flask(__name__)

FEED_START = STRATEGY["feed_start"]
FEED_END = STRATEGY["feed_end"]
ENTRY_START = STRATEGY["entry_clock_start"]


def _minute_ts(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is not None:
        ts = ts.tz_convert("Asia/Kolkata").tz_localize(None)
    return ts.floor("min")


def _ok(payload: dict[str, Any], *, status: int = 200, t0: float | None = None):
    if t0 is not None:
        payload = {**payload, "latency_ms": round((time.perf_counter() - t0) * 1000, 2)}
    return jsonify(payload), status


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


def _require_models() -> None:
    if not STORE.loaded:
        raise RuntimeError('POST /models/load with {"model_upload": true} first')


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
            "entry90_model_dir": str(ENTRY90_MODEL_DIR),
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
    Load one OOT week (entry90 + entry120 + path) and optional prediction_data_mode.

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
            "week_params": THR.params_for_week(STORE.active_week() or ""),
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
        if is_live_hybrid():
            from upstox_oi import OI

            OI.contracts(str(expiry))
            if reset_entries:
                LIVE_TAPE.clear_state(trade_date)
        _LAST_CLOSED.clear()
        disk = hydrate_cache_for_prediction(CACHE, trade_date, expiry=str(expiry))
        feed_start_ts = pd.Timestamp.combine(trade_date, FEED_START)
        prep = STATE.prepare_day(
            trade_date,
            expiry=str(expiry),
            cache=CACHE,
            reset_entries=reset_entries,
            hydrate_up_to=feed_start_ts,
        )
        path_warm = None
        live_warm = None
        if is_live_hybrid():
            from feature_builder import warm_live_day

            LIVE_TAPE.load_day(trade_date)
            if not reset_entries and STATE.open_trade is None and STATE.entries_today == 0:
                _restore_state(trade_date)
            live_warm = {**warm_live_day(pd.Timestamp(trade_date), pd.Timestamp(expiry)), "oi": OI.status()}
        else:
            # historical path p_path from scored_book
            path_warm = warm_path_scores_for_day(trade_date)
    except Exception as e:
        return _err(str(e), 400, t0)
    if not is_live_hybrid() and not np.isfinite(STATE.spot_0916):
        return _err("spot@09:16 missing after prepare", 400, t0)
    return _ok(
        {
            "ok": True,
            "prepared": prep,
            "feed_start": str(FEED_START),
            "entry_start": str(ENTRY_START),
            "path_scores_warmed": path_warm,
            "live_inputs": live_warm,
            "prediction_data_mode": get_prediction_mode(),
            "disk_hydrate": disk,
            "stored_minutes": LIVE_TAPE.status() if is_live_hybrid() else None,
            "prediction_window": pred_win,
            "thr_applied": THR.thr_for_week(STORE.active_week() or ""),
            "wings_allow": list(THR.wings_for_week(STORE.active_week() or "")),
            **STATE.entries_status(),
            "cache": CACHE.snapshot(),
            "session": STATE.snapshot_status(),
        },
        t0=t0,
    )


@app.get("/session/status")
def session_status():
    return _ok(
        {
            "ok": True,
            "session": STATE.snapshot_status(),
            "cache": CACHE.snapshot(),
            "stored_minutes": LIVE_TAPE.status() if is_live_hybrid() else None,
        }
    )


_DECIDE_LOCK = threading.Lock()
_ENTRY_KEYS = ("pe_strike", "ce_strike", "entry_pe", "entry_ce")
# last closed trade, so a repeated request for it does not reopen it
_LAST_CLOSED: dict[str, Any] = {}


def _num(row: dict[str, Any], key: str) -> float:
    try:
        v = float(row[key])
    except (KeyError, TypeError, ValueError):
        raise ValueError(f"{key} required") from None
    if not np.isfinite(v) or v <= 0:
        raise ValueError(f"{key} must be a positive number")
    return v


def _wing_of(pe_strike: float, ce_strike: float) -> int:
    step = float(STRATEGY["strike_step"])
    return int(round((ce_strike - pe_strike) / (2.0 * step)))


def _parse_wings(body: dict[str, Any]) -> list[dict[str, Any]]:
    raw = body.get("wings")
    if raw is None:
        raw = body.get("candidates")
    if not isinstance(raw, list):
        raise ValueError("wings list required")
    out = []
    for w in raw:
        if not isinstance(w, dict):
            raise ValueError("each wing must be an object")
        pe_k, ce_k = _num(w, "pe_strike"), _num(w, "ce_strike")
        wing_k = int(w["wing_k"]) if w.get("wing_k") is not None else _wing_of(pe_k, ce_k)
        out.append(
            {
                "wing_k": wing_k,
                "pe_strike": pe_k,
                "ce_strike": ce_k,
                "pe_close": _num(w, "pe_close"),
                "ce_close": _num(w, "ce_close"),
            }
        )
    return out


def _entry_out(ot) -> dict[str, float]:
    return {k: float(getattr(ot, k)) for k in _ENTRY_KEYS}


def _same_entry(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return all(abs(float(a[k]) - float(b[k])) < 1e-6 for k in _ENTRY_KEYS)


def _save_state() -> None:
    if not is_live_hybrid():
        return
    LIVE_TAPE.save_state(
        {
            "entries_today": STATE.entries_today,
            "free_at": str(STATE.free_at) if STATE.free_at is not None else None,
            "open_trade": STATE.open_trade_dict(),
            "last_closed": _LAST_CLOSED or None,
        }
    )


def _restore_state(trade_date) -> None:
    saved = LIVE_TAPE.load_state(trade_date)
    _LAST_CLOSED.clear()
    if not saved:
        return
    STATE.entries_today = int(saved.get("entries_today") or 0)
    STATE.free_at = pd.Timestamp(saved["free_at"]) if saved.get("free_at") else None
    if saved.get("open_trade"):
        apply_entry_details(STATE, saved["open_trade"])
    if saved.get("last_closed"):
        _LAST_CLOSED.update(saved["last_closed"])


def _find_entry_ts(entry: dict[str, float], ts: pd.Timestamp, expiry: str) -> pd.Timestamp | None:
    """Recover the entry clock of a trade the service no longer holds."""
    day = ts.normalize()
    start = pd.Timestamp.combine(day.date(), ENTRY_START)
    end = min(ts, pd.Timestamp.combine(day.date(), STRATEGY["entry_clock_end"]))
    clocks = pd.date_range(start, end, freq=f"{int(STRATEGY['entry_clock_step_min'])}min")
    best, best_gap = None, float("inf")
    for t in clocks:
        if is_live_hybrid():
            pe = LIVE_TAPE.option_at(t, expiry, entry["pe_strike"], "PE")
            ce = LIVE_TAPE.option_at(t, expiry, entry["ce_strike"], "CE")
        else:
            pe = _hist_px(t, expiry, entry["pe_strike"], "PE")
            ce = _hist_px(t, expiry, entry["ce_strike"], "CE")
        if not (np.isfinite(pe) and np.isfinite(ce)):
            continue
        gap = abs(pe - entry["entry_pe"]) + abs(ce - entry["entry_ce"])
        if gap <= best_gap:
            best, best_gap = t, gap
    return best


def _hist_px(ts: pd.Timestamp, expiry: str, strike: float, side: str) -> float:
    from option_greeks import lookup_processed_greeks

    g = lookup_processed_greeks(datetime=ts, expiry=expiry, strike=strike, side=side)
    return float(g["option_close_processed"]) if g else float("nan")


def _sync_entry(entry: dict[str, float], ts: pd.Timestamp, expiry: str) -> None:
    ot = STATE.open_trade
    if ot is not None and ot.pe_strike == entry["pe_strike"] and ot.ce_strike == entry["ce_strike"]:
        ot.entry_pe, ot.entry_ce = entry["entry_pe"], entry["entry_ce"]
        return
    entry_ts = _find_entry_ts(entry, ts, expiry)
    if entry_ts is None:
        raise ValueError("entry does not match any trade opened today")
    bar = LIVE_TAPE.bars.get(entry_ts) if is_live_hybrid() else None
    STATE.entries_today = max(STATE.entries_today, 1)
    STATE.open_trade = OpenStrangle(
        wing_k=_wing_of(entry["pe_strike"], entry["ce_strike"]),
        expiry=expiry,
        entry_ts=str(entry_ts),
        entry_spot=float(bar["close"]) if bar else float("nan"),
        entry_i=STATE.entries_today,
        **entry,
    )


def _open_marks(ot, ts: pd.Timestamp, expiry: str, wings: list[dict[str, Any]]) -> tuple[float, float]:
    """Current prices of the entered strikes: from wings, else Upstox (live) or PROCESSED."""
    marks = {}
    for w in wings:
        marks[(w["pe_strike"], "PE")] = w["pe_close"]
        marks[(w["ce_strike"], "CE")] = w["ce_close"]
    legs = [(ot.pe_strike, "PE"), (ot.ce_strike, "CE")]
    missing = [leg for leg in legs if leg not in marks]
    if missing and is_live_hybrid():
        from upstox_oi import OI

        for leg, f in OI.candles(expiry, missing, ts).items():
            if not f.empty:
                marks[leg] = float(f["Option_Close"].iloc[-1])
    elif missing:
        for leg in missing:
            marks[leg] = _hist_px(ts, expiry, *leg)
    pe, ce = (marks.get(leg, float("nan")) for leg in legs)
    if not (np.isfinite(pe) and np.isfinite(ce)):
        raise ValueError(f"no current price for entered strikes PE {ot.pe_strike:g} / CE {ot.ce_strike:g} at {ts}")
    return pe, ce


def _entry_decision(ts: pd.Timestamp, expiry: str, spot: float, wings: list[dict[str, Any]]) -> dict[str, Any]:
    blocked = STATE.entries_today >= int(STRATEGY["max_entries_per_day"]) or (
        STATE.free_at is not None and ts < pd.Timestamp(STATE.free_at)
    )
    if blocked:
        return evaluate_entry(STATE, STORE, THR, now=ts, candidates=[])
    from feature_builder import build_candidate_features

    # Pair wings 0-4 from the leg prices sent this minute.
    marks = {}
    for w in wings:
        marks[(w["pe_strike"], "PE")] = w["pe_close"]
        marks[(w["ce_strike"], "CE")] = w["ce_close"]
    cands = []
    for k in STRATEGY["wing_universe"]:
        pe_k, ce_k = wing_pair_strikes(spot, int(k))
        pe, ce = marks.get((pe_k, "PE")), marks.get((ce_k, "CE"))
        if pe is not None and ce is not None:
            cands.append({"wing_k": int(k), "pe_strike": pe_k, "ce_strike": ce_k, "pe_close": pe, "ce_close": ce})
    if not cands:
        return {"action": "no_entry", "reason": "no_exact_wings"}
    built, meta = build_candidate_features(
        cands, datetime=ts, expiry=expiry, spot_close=spot, live=is_live_hybrid()
    )
    if not built:
        raise ValueError(f"entry features unavailable: {meta.get('note')}")
    for row in built:
        row["expiry"] = expiry
        row["p120"] = float(STORE.predict_entry(row))
        row["p90"] = float(STORE.predict_entry90(row))
    return evaluate_entry(STATE, STORE, THR, now=ts, candidates=built)


def _light(ts: pd.Timestamp, res: dict[str, Any]) -> dict[str, Any]:
    action = res.get("action")
    out: dict[str, Any] = {
        "ok": True,
        "datetime": str(ts),
        "action": action,
        "reason": res.get("exit_reason") or res.get("filter_fail") or res.get("reason"),
    }
    details = res.get("entry_details") or {}
    if action == "enter":
        out["wing_k"] = details.get("wing_k")
        out["entry"] = {k: details.get(k) for k in _ENTRY_KEYS}
        out["p90"], out["p120"], out["thr"] = res.get("p90"), res.get("p120"), res.get("thr_applied")
    elif action == "no_entry" and res.get("picked_wing") is not None:
        out["wing_k"] = res.get("picked_wing")
        out["p90"], out["p120"], out["thr"] = res.get("p90"), res.get("p120"), res.get("thr_applied")
    elif action in ("hold", "exit"):
        if res.get("premium_return_pct") is not None:
            out["return_pct"] = round(float(res["premium_return_pct"]), 4)
        pm = res.get("path_model") or {}
        if pm.get("called") and pm.get("p_path") is not None:
            out["p_path"] = pm["p_path"]
        if pm.get("path_action") == "skipped_missing_score":
            out["warning"] = pm.get("message")
        if action == "hold" and details.get("soft_exit_at"):
            out["exit_at"] = details["soft_exit_at"]
        if action == "exit":
            out["exit_pe"], out["exit_ce"] = res.get("exit_pe"), res.get("exit_ce")
            out["entry"] = {k: details.get(k) for k in _ENTRY_KEYS}
    return out


@app.post("/decide")
def decide_route():
    """
    Call every minute 09:15-15:15. Each call stores the minute for rolling features.

    Input:
      {"datetime", "expiry", "spot_close", "spot_high", "spot_low", "vix_close",
       "wings": [{"wing_k", "pe_strike", "ce_strike", "pe_close", "ce_close"}, ...],
       "entry": {"pe_strike", "ce_strike", "entry_pe", "entry_ce"}}   # only while in a trade

    Send wings 0-10. All are stored; only wings 0-4 are traded. Missing option
    prices (earlier minutes or the entered strikes) are filled from Upstox.

    Entry is checked on 15m clocks 09:45-13:15; exit on 5m bars until 15:15.
    """
    body = request.get_json(force=True, silent=True)
    if not isinstance(body, dict):
        return _err("JSON body required")
    with _DECIDE_LOCK:
        try:
            _require_models()
            if not body.get("datetime"):
                return _err("datetime required")
            ts = _minute_ts(body["datetime"])
            if not (FEED_START <= ts.time() <= FEED_END):
                return _err(f"datetime {ts.strftime('%H:%M')} outside 09:15-15:15")
            STORE.assert_trade_date_in_window(ts.date())
            _require_prepared(ts.date())
            expiry = str(pd.Timestamp(body.get("expiry") or STATE.expiry).date())
            spot = _num(body, "spot_close")
            vix = _num(body, "vix_close") if is_live_hybrid() else body.get("vix_close")
            hi = _num(body, "spot_high") if body.get("spot_high") is not None else spot
            lo = _num(body, "spot_low") if body.get("spot_low") is not None else spot
            wings = _parse_wings(body)
            entry = None
            if body.get("entry"):
                if not isinstance(body["entry"], dict):
                    raise ValueError("entry must be an object")
                entry = {k: _num(body["entry"], k) for k in _ENTRY_KEYS}
        except Exception as e:
            return _err(str(e))

        live = is_live_hybrid()
        if live:
            legs = [(w["pe_strike"], "PE", w["pe_close"]) for w in wings]
            legs += [(w["ce_strike"], "CE", w["ce_close"]) for w in wings]
            LIVE_TAPE.record(ts, expiry, spot_close=spot, spot_high=hi, spot_low=lo, vix_close=vix, legs=legs)
        STATE.push_minute(ts, spot_close=spot, spot_high=hi, spot_low=lo, vix_close=vix)

        try:
            if entry is not None:
                if STATE.open_trade is None and _LAST_CLOSED and _same_entry(_LAST_CLOSED["entry"], entry):
                    return _ok(_LAST_CLOSED["response"])
                _sync_entry(entry, ts, expiry)

            ot = STATE.open_trade
            if ot is not None:
                if entry is None and ts == pd.Timestamp(ot.entry_ts):
                    res = {
                        "action": "enter",
                        "reason": "enter",
                        "entry_details": STATE.open_trade_dict(),
                        "p90": ot.p90,
                        "p120": ot.p120,
                        "thr_applied": ot.thr_applied,
                    }
                elif ts <= pd.Timestamp(ot.entry_ts) or not is_decide_5m_bar(ts):
                    res = {"action": "hold", "reason": "stored", "entry_details": STATE.open_trade_dict()}
                else:
                    pe, ce = _open_marks(ot, ts, expiry, wings)
                    closed_entry = _entry_out(ot)
                    res = evaluate_exit(STATE, STORE, now=ts, pe_close=pe, ce_close=ce, live=live)
                    out = _light(ts, res)
                    if res.get("action") == "exit":
                        _LAST_CLOSED.clear()
                        _LAST_CLOSED.update({"entry": closed_entry, "response": out})
                    if res.get("action") == "exit" or (res.get("path_model") or {}).get("called"):
                        _save_state()
                    return _ok(out)
            elif ts.time() < ENTRY_START:
                res = {"action": "no_entry", "reason": "warmup"}
            elif not is_entry_clock(ts):
                res = {"action": "no_entry", "reason": "stored"}
            else:
                res = _entry_decision(ts, expiry, spot, wings)
                if res.get("action") == "enter":
                    _LAST_CLOSED.clear()
                    _save_state()
        except ValueError as e:
            return _err(str(e))
        except Exception as e:
            return _err(f"decide failed: {e}", 500)
        return _ok(_light(ts, res))


@app.post("/trade/force_flat")
def force_flat():
    STATE.open_trade = None
    _save_state()
    return _ok({"ok": True, "session": STATE.snapshot_status()})


@app.get("/data/source")
def data_source():
    return _ok(
        {
            "ok": True,
            "prediction": prediction_status(),
            "thr": THR.status(),
            "scored_book": scored_status(),
            "stored_minutes": LIVE_TAPE.status(),
            "weekly_train": {
                "enabled": WEEKLY_TRAIN_ENABLED,
                "day_of_week": WEEKLY_TRAIN_DAY_OF_WEEK,
                "hour": WEEKLY_TRAIN_HOUR,
                "minute": WEEKLY_TRAIN_MINUTE,
                "finetune_after_train": True,
            },
            "eod_data": {
                "processed_enabled": EOD_PROCESSED_ENABLED,
                "target_winrate_enabled": EOD_TARGET_WINRATE_ENABLED,
                "day_of_week": EOD_DATA_DAY_OF_WEEK,
                "hour": EOD_DATA_HOUR,
                "minute": EOD_DATA_MINUTE,
                "scheduler": "apscheduler_cron",
            },
            "scheduler": scheduler_status(),
        }
    )


@app.get("/data/daily/status")
def data_daily_status():
    from daily_data_jobs import status as daily_status
    from eod_data_jobs import read_last_status as eod_last_status

    return _ok({"ok": True, "daily_data": daily_status(), "eod_data": eod_last_status(), "scheduler": scheduler_status()})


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
    Trigger weekly train job (train_models_backlog flow: incremental data
    catch-up + train missing weeks for entry y90 / entry y120 / path), then
    fine-tune that week's thr + wing set.
    Body: {"oot_monday":"YYYY-MM-DD","execute_notebook":false}
    oot_monday optional (default: coming prediction week).
    Default dry-run returns the plan + patched notebook only (no writes).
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


@app.post("/finetune/weekly")
def finetune_weekly_run():
    """
    Weekly fine-tune (weekly_finetune_job): book catch-up, week60 thr and wing set
    for the coming OOT Monday. Body: {"oot_monday":"YYYY-MM-DD","force":false}
    """
    t0 = time.perf_counter()
    body = request.get_json(force=True, silent=True) or {}
    from weekly_finetune_job import run_finetune

    force = body.get("force", False)
    if isinstance(force, str):
        force = force.lower() in ("1", "true", "yes")
    result = run_finetune(oot_monday=body.get("oot_monday"), force=bool(force))
    if result.get("ok"):
        result["thr_reload"] = THR.load()
    status = 200 if result.get("ok") else 500
    return _ok(result, status=status, t0=t0)


@app.get("/finetune/weekly/status")
def finetune_weekly_status():
    from weekly_finetune_job import last_run

    week = request.args.get("week") or STORE.active_week()
    return _ok(
        {
            "ok": True,
            "last_run": last_run(),
            "week_params": THR.params_for_week(week) if week else None,
            "thr": THR.status(),
        }
    )


# Optional APScheduler (weekly train + EOD). Soft-fail if package missing.
_scheduler = None
try:
    from apscheduler.schedulers.background import BackgroundScheduler

    _scheduler = BackgroundScheduler(timezone="Asia/Kolkata")
except Exception:
    BackgroundScheduler = None  # type: ignore
    _scheduler = None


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
    from daily_data_jobs import lock_file

    global _scheduler_lock_fh
    SCHEDULER_LOCK_PATH.parent.mkdir(parents=True, exist_ok=True)
    fh = open(SCHEDULER_LOCK_PATH, "a+")
    if not lock_file(fh):
        fh.close()
        return False
    _scheduler_lock_fh = fh
    return True


def start_schedulers() -> None:
    """Register the daily EOD and weekly train + fine-tune cron jobs (Asia/Kolkata)."""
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
    from daily_data_jobs import run_scheduled_weekly, run_step

    if EOD_PROCESSED_ENABLED or EOD_TARGET_WINRATE_ENABLED:
        _add_cron("daily_eod", partial(run_step, "eod"), day_of_week=EOD_DATA_DAY_OF_WEEK,
                  hour=EOD_DATA_HOUR, minute=EOD_DATA_MINUTE, desc="PROCESSED + target + winrate for today")
    else:
        print("Scheduler: EOD PROCESSED/target disabled (EOD_*_ENABLED=False)")
    if WEEKLY_TRAIN_ENABLED:
        _add_cron("weekly_train", run_scheduled_weekly, day_of_week=WEEKLY_TRAIN_DAY_OF_WEEK,
                  hour=WEEKLY_TRAIN_HOUR, minute=WEEKLY_TRAIN_MINUTE,
                  desc="train next Monday's OOT week, then fine-tune thr + wing set")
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
        info = STORE.load_week()
        THR.load()
        print("Preloaded:", info.get("oot_week"), "entry90+entry120+path")
    except Exception as e:
        print("Preload skipped:", e)
    start_schedulers()
    app.run(host="0.0.0.0", port=int(API_PORT), threaded=True)
elif os.path.basename(sys.argv[0] if sys.argv else "") == "gunicorn":
    start_schedulers()
