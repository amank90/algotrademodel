"""Append-only API event log for model load, prepare, feed, decide, entry, exit, and failures.

Each recorded hit stores the request body as input and the JSON response as output.

Files are maintained under data/api_logs/v1/nifty/strangle_sell/:
  events.jsonl  one JSON object per event
  events.log    one readable line per event
Daily copies are also appended: YYYY-MM-DD.jsonl / YYYY-MM-DD.log
Nothing in this module deletes or rewrites earlier lines.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from config import REPO_DIR

API_NAME = "strangle_sell"
LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / API_NAME
_LOCK = threading.Lock()
_IST = ZoneInfo("Asia/Kolkata")

_REENTRY_BLOCK_REASONS = {"max_entries_reached", "in_cooldown_period"}


def _now() -> datetime:
    return datetime.now(_IST)


def _jsonable(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    return str(value)


def log_event(event: str, *, ok: bool, detail: dict[str, Any] | None = None) -> None:
    """Append one event. Failures in logging never raise into the API."""
    try:
        now = _now()
        rec = {
            "ts": now.isoformat(timespec="seconds"),
            "api": API_NAME,
            "event": event,
            "ok": bool(ok),
            **(_jsonable(detail) if detail else {}),
        }
        line = json.dumps(rec, ensure_ascii=False, default=str)
        text = (
            f"{rec['ts']} | {API_NAME} | {event} | "
            f"{'ok' if ok else 'fail'} | {json.dumps(_jsonable(detail or {}), ensure_ascii=False, default=str)}"
        )
        day = now.strftime("%Y-%m-%d")
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            for name in ("events.jsonl", f"{day}.jsonl"):
                with (LOG_DIR / name).open("a", encoding="utf-8") as fh:
                    fh.write(line + "\n")
            for name in ("events.log", f"{day}.log"):
                with (LOG_DIR / name).open("a", encoding="utf-8") as fh:
                    fh.write(text + "\n")
    except Exception:
        pass


def _slim_prepare(payload: dict[str, Any], body: dict[str, Any]) -> dict[str, Any]:
    hyd = payload.get("disk_hydrate") or {}
    return {
        "trade_date": body.get("trade_date"),
        "expiry": body.get("expiry"),
        "reset_entries": bool(body.get("reset_entries")),
        "prediction_data_mode": payload.get("prediction_data_mode"),
        "oot_week": payload.get("oot_week"),
        "morning_source": hyd.get("morning_source") or hyd.get("source"),
        "spot_0916": hyd.get("spot_0916"),
        "entries_today": payload.get("entries_today"),
        "thr_applied": payload.get("thr_applied"),
        "path_scores_warmed": payload.get("path_scores_warmed"),
        "error": payload.get("error"),
        "latency_ms": payload.get("latency_ms"),
    }


def _entry_i(result: dict[str, Any], payload: dict[str, Any]) -> int:
    details = result.get("entry_details") or payload.get("entry_details") or {}
    raw = result.get("entry_i", details.get("entry_i", payload.get("entries_today", 1)))
    try:
        return int(raw)
    except Exception:
        return 1


def record_response(
    *,
    path: str,
    status: int,
    body: dict[str, Any] | None,
    payload: dict[str, Any] | None,
) -> None:
    """Record one important API hit from the request body and JSON response."""
    body = body if isinstance(body, dict) else {}
    payload = payload if isinstance(payload, dict) else {}
    ok = status < 400 and payload.get("ok", True) is not False
    base = {
        "path": path,
        "status": int(status),
        "latency_ms": payload.get("latency_ms"),
        "error": None if ok else (payload.get("error") or payload),
        "input": body,
        "output": payload,
    }

    if path == "/models/load":
        log_event(
            "model_load",
            ok=ok,
            detail={
                **base,
                "prediction_data_mode": payload.get("prediction_data_mode")
                or body.get("prediction_data_mode"),
                "oot_week": payload.get("oot_week"),
                "train_end": payload.get("train_end"),
                "thr_applied": payload.get("thr_applied"),
                "requested_week": body.get("week") or body.get("asof") or body.get("trade_date"),
            },
        )
        return

    if path in ("/session/prepare", "/session/reset"):
        event = "session_reset" if path.endswith("/reset") else "session_prepare"
        log_event(event, ok=ok, detail={**base, **_slim_prepare(payload, body)})
        return

    if path == "/feed/minute":
        log_event(
            "feed" if ok else "feed_failure",
            ok=ok,
            detail={
                **base,
                "datetime": payload.get("datetime") or body.get("datetime"),
                "expiry": body.get("expiry"),
            },
        )
        return

    if path != "/decide":
        return

    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
    action = str(result.get("action") or "")
    reason = result.get("reason")
    details = result.get("entry_details") or payload.get("entry_details") or {}
    detail = {
        **base,
        "datetime": payload.get("datetime") or body.get("datetime"),
        "expiry": body.get("expiry"),
        "mode": payload.get("mode") or body.get("mode"),
        "prediction_data_mode": payload.get("prediction_data_mode"),
        "oot_week": payload.get("oot_week"),
        "feature_source": payload.get("feature_source"),
        "entries_today": payload.get("entries_today"),
        "thr_applied": payload.get("thr_applied") or result.get("thr_applied"),
        "action": action or None,
        "reason": reason,
    }
    if not ok:
        log_event("decide_failure", ok=False, detail=detail)
        return
    if action == "enter":
        entry_i = _entry_i(result, payload)
        log_event(
            "reentry" if entry_i > 1 else "entry",
            ok=True,
            detail={
                **detail,
                "entry_i": entry_i,
                "wing_k": details.get("wing_k"),
                "pe_strike": details.get("pe_strike"),
                "ce_strike": details.get("ce_strike"),
                "p120": result.get("p120", details.get("p120")),
                "entry_pe": details.get("entry_pe"),
                "entry_ce": details.get("entry_ce"),
            },
        )
        return
    if action == "exit":
        log_event(
            "exit",
            ok=True,
            detail={
                **detail,
                "exit_reason": result.get("exit_reason"),
                "premium_return_pct": result.get("premium_return_pct"),
                "exit_pe": result.get("exit_pe"),
                "exit_ce": result.get("exit_ce"),
                "free_at": result.get("free_at"),
                "wing_k": details.get("wing_k"),
                "entry_i": details.get("entry_i"),
            },
        )
        return
    if reason in _REENTRY_BLOCK_REASONS:
        log_event(
            "reentry_blocked",
            ok=True,
            detail={
                **detail,
                "free_at": result.get("free_at"),
                "minutes_remaining": result.get("minutes_remaining"),
                "entries_remaining": result.get("entries_remaining"),
            },
        )
        return
    log_event("decide", ok=True, detail=detail)
