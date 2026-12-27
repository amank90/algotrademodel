"""
Daily NIFTY / India VIX fetch + promote jobs — run by data_fetch_api.py (APScheduler) or CLI.

Steps for one trade date (default: today IST), each run as a subprocess in this folder:
  17:00 fetch_nifty  nifty_current_day_fno_spot_data.py <client> <date>
                     → data/algotrading/nifty_{spot,future,option}_data/<date>.csv
  17:15 fetch_vix    indiavix_current_day_spot_data.py <client> <date>
                     → data/algotrading/indiavix_spot_data/<date>.csv
  17:30 promote      promote_algotrading_daily_to_raw.py --date <date>
                     → NIFTY_OPTION_{year}.parquet, NIFTY_SPOT.csv, INDIA_VIX_1m_* (dates already present skipped)

Every step first checks the NSE calendar (Upstox holiday list + weekday). On a
holiday/weekend the step only logs "SKIP" and runs nothing. A step that already
succeeded for that date is not re-run (unless force=True); per-step file locks block
overlapping runs. promote waits for a still-running fetch.

Logs (append-only) under data/api_logs/v1/nifty/data_fetch/:
  data_fetch.log            readable step lines (START / SKIP / OK / FAILED)
  runs.jsonl                one JSON line per step run
  last_status.json          latest result per step
  state/<date>.json         per-date step status (used for the no-rerun guard)
  output/<date>/<step>.log  full stdout/stderr of each script run
  nse_holidays/<year>.json  cached holiday list
  events.jsonl / events.log one line per step run and per API request

CLI:
  python data_fetch_jobs.py --step all                     # all three steps for today
  python data_fetch_jobs.py --step promote --date 2026-12-24
  python data_fetch_jobs.py --check-calendar --date 2026-12-25
  python data_fetch_jobs.py --status
"""
from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from datetime import date, datetime
from pathlib import Path
from time import perf_counter
from typing import Any, Iterator
from zoneinfo import ZoneInfo

from data_fetch_config import (
    ALGOTRADING_DATA_DIR,
    CLIENT_ID,
    FETCH_DIR,
    LOG_DIR,
    NSE_HOLIDAY_ENDPOINT,
    STEP_TIMEOUT_SEC,
    TIMEZONE,
    WAIT_FOR_FETCH_SEC,
)

IST = ZoneInfo(TIMEZONE)
STATE_DIR = LOG_DIR / "state"
OUTPUT_DIR = LOG_DIR / "output"
LOCK_DIR = LOG_DIR / "locks"
HOLIDAY_CACHE_DIR = LOG_DIR / "nse_holidays"
STATUS_PATH = LOG_DIR / "last_status.json"

STEPS = ("fetch_nifty", "fetch_vix", "promote")
FETCH_OUTPUTS = {
    "fetch_nifty": ("nifty_spot_data", "nifty_future_data", "nifty_option_data"),
    "fetch_vix": ("indiavix_spot_data",),
}
FETCH_SCRIPTS = {
    "fetch_nifty": "nifty_current_day_fno_spot_data.py",
    "fetch_vix": "indiavix_current_day_spot_data.py",
}
WAIT_POLL_SEC = 30

log = logging.getLogger("data_fetch")


class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S")


def ensure_logging(console: bool = False) -> None:
    fmt = _ISTFormatter("%(asctime)s | %(levelname)s | %(message)s")
    if not log.handlers:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log.setLevel(logging.INFO)
        log.propagate = False
        fh = logging.FileHandler(LOG_DIR / "data_fetch.log", encoding="utf-8")
        fh.setFormatter(fmt)
        log.addHandler(fh)
    if console and not any(type(h) is logging.StreamHandler for h in log.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        log.addHandler(sh)


def now_iso() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def _file_lock(name: str, *, blocking: bool, retries: int = 0) -> Iterator[bool]:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with (LOCK_DIR / f"{name}.lock").open("a+") as fh:
        for attempt in range(retries + 1):
            try:
                fcntl.flock(fh, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
                break
            except BlockingIOError:
                if attempt == retries:
                    yield False
                    return
                time.sleep(0.5)
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def log_event(event: str, *, ok: bool, detail: dict[str, Any]) -> None:
    """Append one line to events.jsonl (full detail) and events.log (one-line summary)."""
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        rec = {"ts": now_iso(), "event": event, "ok": ok, **detail}
        with (LOG_DIR / "events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, default=str) + "\n")
        brief = " ".join(
            f"{k}={detail[k]}" for k in ("trade_date", "status", "method", "path", "http_status", "seconds", "latency_ms", "error")
            if detail.get(k) is not None
        )
        with (LOG_DIR / "events.log").open("a", encoding="utf-8") as fh:
            fh.write(f"{rec['ts']} | {event} | ok={ok} | {brief}\n")
    except Exception:
        pass


# ---------------------------------------------------------------------------
# NSE trading calendar
# ---------------------------------------------------------------------------
def _fetch_holidays(year: int) -> list[dict[str, Any]] | None:
    """Upstox holiday list for `year` (endpoint serves the current year); cached per year."""
    cache = HOLIDAY_CACHE_DIR / f"{year}.json"
    cached: list[dict[str, Any]] | None = None
    if cache.is_file():
        try:
            payload = json.loads(cache.read_text(encoding="utf-8"))
            cached = payload.get("data")
            if payload.get("fetched_on") == date.today().isoformat():
                return cached
        except Exception:
            cached = None
    try:
        import requests

        r = requests.get(NSE_HOLIDAY_ENDPOINT, headers={"Accept": "application/json"}, timeout=15)
        r.raise_for_status()
        data = r.json().get("data") or []
        rows = [h for h in data if str(h.get("date", "")).startswith(f"{year}-")]
        if rows:
            _atomic_write_json(cache, {"fetched_on": date.today().isoformat(), "year": year, "data": rows})
            return rows
    except Exception as e:
        log.warning("CALENDAR: holiday endpoint failed (%s) — using cache=%s", e, cache.is_file())
    return cached


def trading_day_status(day: date) -> dict[str, Any]:
    """{'trading_day': bool, 'reason': str, 'source': str} for NSE on `day`."""
    holidays = _fetch_holidays(day.year)
    if holidays is not None:
        for h in holidays:
            if h.get("date") != day.isoformat():
                continue
            desc = h.get("description") or "holiday"
            if "NSE" in (h.get("closed_exchanges") or []):
                return {"trading_day": False, "reason": f"NSE holiday: {desc}", "source": "upstox"}
            if any(e.get("exchange") == "NSE" for e in h.get("open_exchanges") or []):
                return {"trading_day": True, "reason": f"NSE special session: {desc}", "source": "upstox"}
        source = "upstox"
    else:
        source = "weekday_only (holiday list unavailable)"
    if day.weekday() >= 5:
        return {"trading_day": False, "reason": "weekend", "source": source}
    return {"trading_day": True, "reason": "regular weekday", "source": source}


# ---------------------------------------------------------------------------
# Per-date state + run records
# ---------------------------------------------------------------------------
def _state_path(day: date) -> Path:
    return STATE_DIR / f"{day.isoformat()}.json"


def read_day_state(day: date) -> dict[str, Any]:
    try:
        return json.loads(_state_path(day).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"trade_date": day.isoformat(), "steps": {}}
    except Exception as e:
        return {"trade_date": day.isoformat(), "steps": {}, "error": f"unreadable state: {e}"}


def _update_day_state(day: date, step: str, info: dict[str, Any], calendar: dict[str, Any] | None = None) -> None:
    with _file_lock("state", blocking=True):
        state = read_day_state(day)
        state.pop("error", None)
        if calendar is not None:
            state["calendar"] = calendar
        state.setdefault("steps", {})[step] = info
        state["updated_at"] = now_iso()
        _atomic_write_json(_state_path(day), state)


def read_last_status() -> dict[str, Any]:
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "never_run"}
    except Exception as e:
        return {"status": "unknown", "error": f"cannot read {STATUS_PATH}: {e}"}


def _record_step(summary: dict[str, Any]) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, default=str) + "\n")
        with _file_lock("status", blocking=True):
            last = read_last_status()
            if not isinstance(last.get("steps"), dict):
                last = {"steps": {}}
            last["steps"][summary["step"]] = summary
            last["last_trade_date"] = summary["trade_date"]
            last["updated_at"] = now_iso()
            _atomic_write_json(STATUS_PATH, last)
    except Exception:
        log.exception("could not write runs.jsonl / last_status.json")
    log_event(f"data_fetch_{summary['step']}", ok=summary["status"] != "failed", detail=summary)


def running_steps() -> list[str]:
    return [s for s in STEPS if _step_running(s)]


def status(day: date | None = None) -> dict[str, Any]:
    day = day or datetime.now(IST).date()
    return {
        "trade_date": day.isoformat(),
        "day_state": read_day_state(day),
        "running_steps": running_steps(),
        "last_status": read_last_status(),
    }


# ---------------------------------------------------------------------------
# Output checks
# ---------------------------------------------------------------------------
def _csv_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def fetch_outputs(step: str, day: date) -> dict[str, int]:
    return {folder: _csv_rows(ALGOTRADING_DATA_DIR / folder / f"{day.isoformat()}.csv") for folder in FETCH_OUTPUTS[step]}


def raw_has_day(day: date) -> dict[str, bool]:
    """Whether NIFTY_OPTION_{year}.parquet, NIFTY_SPOT.csv and the raw VIX files contain `day`."""
    import pandas as pd

    import promote_algotrading_daily_to_raw as pm

    out = {"options": day in pm.option_dates_present(pm.option_year_path(day.year), {day})}
    if pm.SPOT_PATH.is_file():
        spot = pd.read_csv(pm.SPOT_PATH, usecols=["Date"])
        out["spot"] = bool(spot["Date"].astype(str).str.startswith(day.isoformat()).any())
    else:
        out["spot"] = False
    out["vix"] = day in pm.existing_vix_dates()
    return out


# ---------------------------------------------------------------------------
# Subprocess runner
# ---------------------------------------------------------------------------
def _run_subprocess(step: str, day: date, cmd: list[str]) -> dict[str, Any]:
    out_dir = OUTPUT_DIR / day.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{step}.log"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    t0 = perf_counter()
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {now_iso()} | {' '.join(cmd)} (cwd={FETCH_DIR}) =====\n")
        fh.flush()
        try:
            proc = subprocess.run(
                cmd, cwd=FETCH_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT,
                timeout=STEP_TIMEOUT_SEC[step], check=False,
            )
            rc: int | None = proc.returncode
            timed_out = False
        except subprocess.TimeoutExpired:
            rc, timed_out = None, True
            fh.write(f"\n!!! timeout after {STEP_TIMEOUT_SEC[step]}s\n")
    text = out_path.read_text(encoding="utf-8", errors="replace")
    run_text = text[text.rfind("\n===== "):]
    return {
        "returncode": rc,
        "timed_out": timed_out,
        "script_seconds": round(perf_counter() - t0, 1),
        "output_log": str(out_path),
        "tail": run_text.strip().splitlines()[-15:],
        "market_closed_msg": "market closed" in run_text,
    }


def _step_running(step: str) -> bool:
    with _file_lock(step, blocking=False) as got:
        return not got


def _wait_for_fetch(day: date) -> None:
    deadline = time.monotonic() + WAIT_FOR_FETCH_SEC
    while True:
        running = [s for s in FETCH_SCRIPTS if _step_running(s)]
        if not running:
            return
        if time.monotonic() > deadline:
            log.warning("promote %s: fetch still running after %ss: %s — continuing", day, WAIT_FOR_FETCH_SEC, running)
            return
        log.info("promote %s: waiting for %s to finish", day, running)
        time.sleep(WAIT_POLL_SEC)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def _do_fetch(step: str, day: date) -> tuple[str, dict[str, Any]]:
    if not os.environ.get("REDIS_CLIENT_PNL_PASSWORD"):
        return "failed", {"error": "REDIS_CLIENT_PNL_PASSWORD is not set in the API process environment"}
    res = _run_subprocess(step, day, [sys.executable, FETCH_SCRIPTS[step], CLIENT_ID, day.isoformat()])
    res["output_rows"] = fetch_outputs(step, day)
    if res["market_closed_msg"] and not any(res["output_rows"].values()):
        return "skipped_holiday", {**res, "note": "fetch script reported market closed"}
    missing = [k for k, n in res["output_rows"].items() if n <= 0]
    if res["timed_out"] or res["returncode"] != 0 or missing:
        res["error"] = (
            "timeout" if res["timed_out"]
            else f"exit code {res['returncode']}" if res["returncode"] != 0
            else f"no rows written for {missing} (script exits 0 on errors — see output_log)"
        )
        return "failed", res
    return "success", res


def _do_promote(day: date) -> tuple[str, dict[str, Any]]:
    _wait_for_fetch(day)
    inputs = {**fetch_outputs("fetch_nifty", day), **fetch_outputs("fetch_vix", day)}
    if not any(inputs.values()):
        return "failed", {"inputs": inputs, "error": f"no data/algotrading CSVs for {day} — fetch did not run or failed"}
    res = _run_subprocess("promote", day, [sys.executable, "promote_algotrading_daily_to_raw.py", "--date", day.isoformat()])
    res["inputs"] = inputs
    res["raw_has_day"] = raw_has_day(day)
    missing = [k for k, ok in res["raw_has_day"].items() if not ok]
    if res["timed_out"] or res["returncode"] != 0 or missing:
        res["error"] = (
            "timeout" if res["timed_out"]
            else f"exit code {res['returncode']}" if res["returncode"] != 0
            else f"raw files still missing {day} for {missing}"
        )
        return "failed", res
    return "success", res


def parse_day(trade_date: str | date | None) -> date:
    if trade_date is None:
        return datetime.now(IST).date()
    if isinstance(trade_date, date):
        return trade_date
    return date.fromisoformat(str(trade_date))


def run_step(step: str, *, trade_date: str | date | None = None, force: bool = False) -> dict[str, Any]:
    """Run one step for `trade_date` (default today IST). Never raises."""
    ensure_logging()
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; expected one of {STEPS}")
    day = parse_day(trade_date)
    summary: dict[str, Any] = {"step": step, "trade_date": day.isoformat(), "started_at": now_iso(), "pid": os.getpid()}
    t0 = perf_counter()

    try:
        calendar = trading_day_status(day)
    except Exception as e:
        calendar = {"trading_day": day.weekday() < 5, "reason": f"calendar check error: {e}", "source": "weekday_only"}
    summary["calendar"] = calendar
    if not calendar["trading_day"]:
        summary.update(status="skipped_holiday", finished_at=now_iso(), seconds=0.0)
        log.info("SKIP %s %s — market closed (%s, source=%s); nothing run", step, day, calendar["reason"], calendar["source"])
        _update_day_state(day, step, summary, calendar)
        _record_step(summary)
        return summary

    with _file_lock(step, blocking=False, retries=6) as got:
        if not got:
            summary.update(status="skipped_already_running", finished_at=now_iso(), seconds=0.0)
            log.warning("SKIP %s %s — another run of this step is in progress", step, day)
            _record_step(summary)
            return summary
        prev = read_day_state(day)["steps"].get(step) or {}
        if prev.get("status") == "success" and not force:
            summary.update(status="skipped_already_done", finished_at=now_iso(), seconds=0.0,
                           note=f"already succeeded at {prev.get('finished_at')}")
            log.info("SKIP %s %s — already succeeded at %s (no duplicate run)", step, day, prev.get("finished_at"))
            _record_step(summary)
            return summary

        log.info("=" * 80)
        log.info("START %s %s | pid=%s force=%s calendar=%s", step, day, os.getpid(), force, calendar["reason"])
        _update_day_state(day, step, {**summary, "status": "running"}, calendar)
        try:
            status_, detail = _do_promote(day) if step == "promote" else _do_fetch(step, day)
        except Exception as e:
            status_, detail = "failed", {"error": str(e), "traceback": traceback.format_exc()}
        summary.update(detail)
        summary.update(status=status_, finished_at=now_iso(), seconds=round(perf_counter() - t0, 1))
        _update_day_state(day, step, summary)

    _record_step(summary)
    brief = {k: summary.get(k) for k in ("output_rows", "raw_has_day", "output_log") if summary.get(k) is not None}
    if status_ == "success":
        log.info("OK %s %s | %.1fs | %s", step, day, summary["seconds"], json.dumps(brief, default=str))
    elif status_ == "skipped_holiday":
        log.info("SKIP %s %s — %s", step, day, summary.get("note"))
    else:
        log.error("FAILED %s %s | %.1fs | error=%s | %s", step, day, summary["seconds"], summary.get("error"),
                  json.dumps(brief, default=str))
        for line in summary.get("tail") or []:
            log.error("  | %s", line)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Daily NIFTY/VIX fetch → promote to raw.")
    ap.add_argument("--step", choices=(*STEPS, "all"), default=None)
    ap.add_argument("--date", default=None, help="Trade date YYYY-MM-DD (default: today IST)")
    ap.add_argument("--force", action="store_true", help="Re-run a step that already succeeded for the date")
    ap.add_argument("--check-calendar", action="store_true", help="Print NSE trading-day status for --date; run nothing")
    ap.add_argument("--status", action="store_true", help="Print status + recent log lines; run nothing")
    args = ap.parse_args(argv)
    ensure_logging(console=not (args.status or args.check_calendar))

    if args.check_calendar:
        day = parse_day(args.date)
        print(json.dumps({"trade_date": day.isoformat(), **trading_day_status(day)}, indent=2))
        return 0
    if args.status:
        print(json.dumps(status(parse_day(args.date)), indent=2, default=str))
        main_log = LOG_DIR / "data_fetch.log"
        if main_log.is_file():
            print(f"\n--- last lines of {main_log} ---")
            print("".join(main_log.read_text(encoding="utf-8").splitlines(keepends=True)[-25:]), end="")
        return 0
    if not args.step:
        ap.error("--step is required (or use --status / --check-calendar)")
    steps = STEPS if args.step == "all" else (args.step,)
    results = [run_step(s, trade_date=args.date, force=args.force) for s in steps]
    return 0 if all(r["status"] != "failed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
