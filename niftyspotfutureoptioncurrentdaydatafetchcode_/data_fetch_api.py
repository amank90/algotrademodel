"""
Flask API that schedules the daily NIFTY / India VIX data fetch and the promote into raw files.

Schedule (Asia/Kolkata, Mon–Fri; every step no-ops on NSE holidays/weekends):
  17:00 fetch_nifty  nifty_current_day_fno_spot_data.py DM372 <today>
  17:15 fetch_vix    indiavix_current_day_spot_data.py DM372 <today>
  17:30 promote      promote_algotrading_daily_to_raw.py --date <today>

Endpoints:
  GET  /health
  GET  /status[?date=YYYY-MM-DD]       scheduler jobs + next runs, the day's step state, last results
  GET  /calendar[?date=YYYY-MM-DD]     NSE trading-day check
  GET  /runs[?limit=20]                latest step runs (runs.jsonl)
  GET  /logs[?lines=50&file=data_fetch|events]
  POST /run/<fetch_nifty|fetch_vix|promote|all>  body {"date": "YYYY-MM-DD", "force": false}
       (always runs in the background → 202; poll /status or /runs; holiday/duplicate guards still apply)

Run:
  python data_fetch_api.py                                   # Flask on :8103
  gunicorn -w 1 -b 0.0.0.0:8103 --timeout 120 data_fetch_api:app   # 1 worker, 1 thread
Schedulers start in either case; the first process to take data_fetch/scheduler.lock owns them.
Needs REDIS_CLIENT_PNL_PASSWORD in the environment for the fetch steps.
Logs: data/api_logs/v1/nifty/data_fetch/ (see data_fetch_jobs.py).
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import threading
import time
from collections import deque
from functools import partial
from typing import Any

from flask import Flask, g, jsonify, request

from data_fetch_config import (
    API_PORT,
    CLIENT_ID,
    DAY_OF_WEEK,
    FETCH_NIFTY_TIME,
    FETCH_VIX_TIME,
    LOG_DIR,
    PROMOTE_TIME,
    SCHEDULER_ENABLED,
    SCHEDULER_LOCK_PATH,
    TIMEZONE,
)
from data_fetch_jobs import (
    STEPS,
    ensure_logging,
    log,
    log_event,
    parse_day,
    run_step,
    status as jobs_status,
    trading_day_status,
)

app = Flask(__name__)
ensure_logging()

try:
    from apscheduler.schedulers.background import BackgroundScheduler

    _scheduler = BackgroundScheduler(timezone=TIMEZONE)
except Exception:
    _scheduler = None

_scheduler_lock_fh = None
_scheduler_note = "not started"
_manual_threads: dict[str, threading.Thread] = {}

SCHEDULE = (
    ("fetch_nifty", FETCH_NIFTY_TIME, "fetch NIFTY spot/futures/options for today"),
    ("fetch_vix", FETCH_VIX_TIME, "fetch India VIX for today"),
    ("promote", PROMOTE_TIME, "promote today's data/algotrading CSVs into raw files"),
)


def _ok(payload: dict[str, Any], status: int = 200):
    return jsonify(payload), status


@app.before_request
def _start_timer():
    g.t0 = time.perf_counter()


@app.after_request
def _log_request(resp):
    if request.path != "/health":
        log_event(
            "api_request",
            ok=resp.status_code < 400,
            detail={
                "method": request.method,
                "path": request.full_path.rstrip("?"),
                "http_status": resp.status_code,
                "latency_ms": round((time.perf_counter() - getattr(g, "t0", time.perf_counter())) * 1000, 1),
                "body": request.get_json(silent=True) if request.method == "POST" else None,
            },
        )
    return resp


@app.errorhandler(ValueError)
def _bad_request(e):
    return _ok({"ok": False, "error": str(e)}, 400)


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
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


def start_scheduler() -> None:
    global _scheduler_note
    if _scheduler is None:
        _scheduler_note = "APScheduler not installed"
    elif _scheduler.running:
        return
    elif not SCHEDULER_ENABLED:
        _scheduler_note = "disabled (SCHEDULER_ENABLED=False)"
    elif not _acquire_scheduler_lock():
        _scheduler_note = f"not started — another process holds {SCHEDULER_LOCK_PATH}"
    else:
        for step, (hh, mm), desc in SCHEDULE:
            _scheduler.add_job(
                partial(run_step, step),
                trigger="cron",
                day_of_week=DAY_OF_WEEK,
                hour=int(hh),
                minute=int(mm),
                id=step,
                name=desc,
                replace_existing=True,
                max_instances=1,
                coalesce=True,
                misfire_grace_time=15 * 60,
            )
            print(f"Scheduler: {step:<12} {DAY_OF_WEEK} {hh:02d}:{mm:02d} {TIMEZONE} — {desc}", flush=True)
        _scheduler.start()
        _scheduler_note = f"running in pid {os.getpid()}"
    log.info("SCHEDULER: %s", _scheduler_note)
    print("Scheduler:", _scheduler_note, flush=True)


def scheduler_status() -> dict[str, Any]:
    out: dict[str, Any] = {
        "running": bool(_scheduler is not None and _scheduler.running),
        "note": _scheduler_note,
        "timezone": TIMEZONE,
        "day_of_week": DAY_OF_WEEK,
        "client_id": CLIENT_ID,
    }
    if out["running"]:
        out["jobs"] = [
            {"id": j.id, "name": j.name, "next_run": None if j.next_run_time is None else j.next_run_time.isoformat()}
            for j in _scheduler.get_jobs()
        ]
    return out


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.get("/health")
def health():
    return _ok({"ok": True, "service": "nifty_data_fetch", "scheduler_running": scheduler_status()["running"]})


@app.get("/status")
def status():
    day = parse_day(request.args.get("date"))
    return _ok(
        {
            "ok": True,
            "scheduler": scheduler_status(),
            "redis_password_set": bool(os.environ.get("REDIS_CLIENT_PNL_PASSWORD")),
            "manual_runs_active": [k for k, t in _manual_threads.items() if t.is_alive()],
            **jobs_status(day),
        }
    )


@app.get("/calendar")
def calendar():
    day = parse_day(request.args.get("date"))
    return _ok({"ok": True, "trade_date": day.isoformat(), **trading_day_status(day)})


@app.get("/runs")
def runs():
    limit = max(1, min(int(request.args.get("limit", 20)), 500))
    path = LOG_DIR / "runs.jsonl"
    rows: list[dict[str, Any]] = []
    if path.is_file():
        with path.open(encoding="utf-8") as fh:
            for line in deque(fh, maxlen=limit):
                try:
                    rows.append(json.loads(line))
                except Exception:
                    continue
    return _ok({"ok": True, "runs": rows})


@app.get("/logs")
def logs():
    lines = max(1, min(int(request.args.get("lines", 50)), 2000))
    name = request.args.get("file", "data_fetch")
    files = {"data_fetch": LOG_DIR / "data_fetch.log", "events": LOG_DIR / "events.log"}
    if name not in files:
        raise ValueError(f"file must be one of {sorted(files)}")
    path = files[name]
    tail: list[str] = []
    if path.is_file():
        with path.open(encoding="utf-8", errors="replace") as fh:
            tail = [ln.rstrip("\n") for ln in deque(fh, maxlen=lines)]
    return _ok({"ok": True, "file": str(path), "lines": tail})


@app.post("/run/<step>")
def run(step: str):
    if step not in (*STEPS, "all"):
        raise ValueError(f"unknown step {step!r}; expected one of {(*STEPS, 'all')}")
    body = request.get_json(force=True, silent=True) or {}
    day = parse_day(body.get("date"))
    force = str(body.get("force", False)).lower() in ("1", "true", "yes")
    steps = STEPS if step == "all" else (step,)

    def _run_all() -> list[dict[str, Any]]:
        return [run_step(s, trade_date=day, force=force) for s in steps]

    # Always in the background: a fetch can outlast gunicorn's sync-worker timeout,
    # which would kill the worker (and the scheduler with it).
    key = f"{step}:{day.isoformat()}"
    if key in _manual_threads and _manual_threads[key].is_alive():
        return _ok({"ok": False, "error": f"manual run {key} already in progress"}, 409)
    t = threading.Thread(target=_run_all, name=f"manual-{key}", daemon=True)
    _manual_threads[key] = t
    t.start()
    return _ok(
        {
            "ok": True,
            "accepted": True,
            "trade_date": day.isoformat(),
            "steps": list(steps),
            "force": force,
            "note": "running in background — poll GET /status?date=… or GET /runs",
        },
        202,
    )


if __name__ == "__main__":
    start_scheduler()
    app.run(host="0.0.0.0", port=API_PORT, threaded=True)
elif os.path.basename(sys.argv[0] if sys.argv else "") == "gunicorn":
    start_scheduler()
