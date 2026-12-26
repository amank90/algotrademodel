"""
Daily market-data pipeline — Flask APScheduler cron (Mon–Fri) or CLI.

Steps for one trade date (default: today IST), each run as a subprocess:
  17:00 fetch_nifty  nifty_current_day_fno_spot_data.py  → data/algotrading/nifty_{spot,future,option}_data/<date>.csv
  17:15 fetch_vix    indiavix_current_day_spot_data.py   → data/algotrading/indiavix_spot_data/<date>.csv
  17:30 promote      promote_algotrading_daily_to_raw.py --date <date>
                     → NIFTY_OPTION_{year}.parquet, NIFTY_SPOT.csv, INDIA_VIX_1m_* (skips dates already present)
  18:00 eod          eod_data_jobs.py (PROCESSED append + target for every missing day)

Every step first checks the NSE calendar (Upstox holiday list + weekday). On a
holiday/weekend the step only logs "SKIP" and writes nothing. A step that already
succeeded for that date is not re-run (unless force=True), so a double trigger does
not duplicate anything. promote waits for a still-running fetch; eod waits for a
still-running promote.

Logs (append-only) under data/api_logs/v1/nifty/directional_buy/daily_data/:
  daily_data.log          readable step lines (START / SKIP / OK / FAILED)
  runs.jsonl              one JSON line per step run
  last_status.json        latest result per step
  state/<date>.json       per-date step status (used for the no-rerun guard)
  output/<date>/<step>.log  full stdout/stderr of each subprocess
  nse_holidays/<year>.json  cached holiday list
An event `daily_data_<step>` is also appended to the API events.jsonl / events.log.

CLI:
  python daily_data_jobs.py --step all                 # all four steps for today
  python daily_data_jobs.py --step promote --date 2026-12-24
  python daily_data_jobs.py --check-calendar --date 2026-12-25
  python daily_data_jobs.py --status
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

from config import (
    ALGOTRADING_DATA_DIR,
    DAILY_FETCH_CLIENT_ID,
    DAILY_FETCH_DIR,
    NSE_HOLIDAY_ENDPOINT,
    REPO_DIR,
)

IST = ZoneInfo("Asia/Kolkata")
API_DIR = Path(__file__).resolve().parent
LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "directional_buy" / "daily_data"
STATE_DIR = LOG_DIR / "state"
OUTPUT_DIR = LOG_DIR / "output"
LOCK_DIR = LOG_DIR / "locks"
HOLIDAY_CACHE_DIR = LOG_DIR / "nse_holidays"
STATUS_PATH = LOG_DIR / "last_status.json"

STEPS = ("fetch_nifty", "fetch_vix", "promote", "eod")
FETCH_OUTPUTS = {
    "fetch_nifty": ("nifty_spot_data", "nifty_future_data", "nifty_option_data"),
    "fetch_vix": ("indiavix_spot_data",),
}
FETCH_SCRIPTS = {
    "fetch_nifty": "nifty_current_day_fno_spot_data.py",
    "fetch_vix": "indiavix_current_day_spot_data.py",
}
STEP_TIMEOUT_SEC = {"fetch_nifty": 60 * 60, "fetch_vix": 20 * 60, "promote": 30 * 60, "eod": 90 * 60}
WAIT_FOR_PREVIOUS_SEC = 60 * 60
WAIT_POLL_SEC = 30

log = logging.getLogger("daily_data")


class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S")


def _ensure_logging(console: bool = False) -> None:
    if not log.handlers:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log.setLevel(logging.INFO)
        log.propagate = False
        fh = logging.FileHandler(LOG_DIR / "daily_data.log", encoding="utf-8")
        fh.setFormatter(_ISTFormatter("%(asctime)s | %(levelname)s | %(message)s"))
        log.addHandler(fh)
    if console and not any(isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler) for h in log.handlers):
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(_ISTFormatter("%(asctime)s | %(levelname)s | %(message)s"))
        log.addHandler(sh)


def _now() -> str:
    return datetime.now(IST).isoformat(timespec="seconds")


def _atomic_write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")
    os.replace(tmp, path)


@contextmanager
def _file_lock(name: str, *, blocking: bool) -> Iterator[bool]:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with (LOCK_DIR / f"{name}.lock").open("a+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
            return
        try:
            yield True
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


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
        state["updated_at"] = _now()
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
            last["updated_at"] = _now()
            _atomic_write_json(STATUS_PATH, last)
    except Exception:
        log.exception("could not write runs.jsonl / last_status.json")
    try:
        from api_event_log import log_event

        log_event(f"daily_data_{summary['step']}", ok=summary["status"] != "failed", detail=summary)
    except Exception:
        pass


def status() -> dict[str, Any]:
    today = datetime.now(IST).date()
    return {"today": today.isoformat(), "today_state": read_day_state(today), "last_status": read_last_status()}


# ---------------------------------------------------------------------------
# Output checks
# ---------------------------------------------------------------------------
def _csv_rows(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("rb") as fh:
        return max(sum(1 for _ in fh) - 1, 0)


def _fetch_outputs(step: str, day: date) -> dict[str, int]:
    return {folder: _csv_rows(ALGOTRADING_DATA_DIR / folder / f"{day.isoformat()}.csv") for folder in FETCH_OUTPUTS[step]}


def _promote_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "promote_algotrading_daily_to_raw", DAILY_FETCH_DIR / "promote_algotrading_daily_to_raw.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


def raw_has_day(day: date) -> dict[str, bool]:
    """Whether NIFTY_OPTION_{year}.parquet, NIFTY_SPOT.csv and the raw VIX files contain `day`."""
    import pandas as pd

    pm = _promote_module()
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
def _run_subprocess(step: str, day: date, cmd: list[str], cwd: Path) -> dict[str, Any]:
    out_dir = OUTPUT_DIR / day.isoformat()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{step}.log"
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}
    t0 = perf_counter()
    with out_path.open("a", encoding="utf-8") as fh:
        fh.write(f"\n===== {_now()} | {' '.join(cmd)} (cwd={cwd}) =====\n")
        fh.flush()
        try:
            proc = subprocess.run(
                cmd, cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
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
        "seconds": round(perf_counter() - t0, 1),
        "output_log": str(out_path),
        "tail": run_text.strip().splitlines()[-15:],
        "market_closed_msg": "market closed" in run_text,
    }


def _step_running(step: str) -> bool:
    with _file_lock(step, blocking=False) as got:
        return not got


def _wait_while_running(day: date, steps: tuple[str, ...], waiter: str) -> None:
    deadline = time.monotonic() + WAIT_FOR_PREVIOUS_SEC
    while True:
        running = [s for s in steps if _step_running(s)]
        if not running:
            return
        if time.monotonic() > deadline:
            log.warning("%s %s: still running after %ss: %s — continuing", waiter, day, WAIT_FOR_PREVIOUS_SEC, running)
            return
        log.info("%s %s: waiting for %s to finish", waiter, day, running)
        time.sleep(WAIT_POLL_SEC)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def _do_fetch(step: str, day: date) -> tuple[str, dict[str, Any]]:
    if not os.environ.get("REDIS_CLIENT_PNL_PASSWORD"):
        return "failed", {"error": "REDIS_CLIENT_PNL_PASSWORD is not set in the API process environment"}
    cmd = [sys.executable, FETCH_SCRIPTS[step], DAILY_FETCH_CLIENT_ID, day.isoformat()]
    res = _run_subprocess(step, day, cmd, DAILY_FETCH_DIR)
    res["output_rows"] = _fetch_outputs(step, day)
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
    _wait_while_running(day, ("fetch_nifty", "fetch_vix"), "promote")
    inputs = {**_fetch_outputs("fetch_nifty", day), **_fetch_outputs("fetch_vix", day)}
    if not any(inputs.values()):
        return "failed", {"inputs": inputs, "error": f"no data/algotrading CSVs for {day} — fetch did not run or failed"}
    cmd = [sys.executable, "promote_algotrading_daily_to_raw.py", "--date", day.isoformat()]
    res = _run_subprocess("promote", day, cmd, DAILY_FETCH_DIR)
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


def _do_eod(day: date) -> tuple[str, dict[str, Any]]:
    _wait_while_running(day, ("promote",), "eod")
    raw = raw_has_day(day)
    if not raw["options"]:
        log.warning("eod %s: raw NIFTY_OPTION parquet has no rows for this day — target will only catch up older days", day)
    if not raw["spot"]:
        log.warning("eod %s: NIFTY_SPOT.csv has no rows for this day — PROCESSED for it may be skipped", day)
    res = _run_subprocess("eod", day, [sys.executable, "eod_data_jobs.py"], API_DIR)
    res["raw_has_day"] = raw
    from eod_data_jobs import read_last_status as eod_last_status

    eod = eod_last_status()
    res["eod_summary"] = {
        k: eod.get(k)
        for k in ("status", "processed_appended_rows", "target_days_written", "target_failed_days",
                  "processed_latest", "target_latest", "target_current", "error")
    }
    if res["timed_out"] or res["returncode"] != 0:
        res["error"] = "timeout" if res["timed_out"] else f"eod_data_jobs exit code {res['returncode']}: {eod.get('error')}"
        return "failed", res
    if eod.get("target_latest") != day.isoformat():
        res["warning"] = (
            f"target_latest={eod.get('target_latest')} is not {day} "
            "(expected only if the day had no 09:45–14:00 session or raw was not promoted)"
        )
        if not raw["options"]:
            res["error"] = f"raw options for {day} were never promoted — target not built for this day"
            return "failed", res
    return "success", res


def run_step(step: str, *, trade_date: str | date | None = None, force: bool = False) -> dict[str, Any]:
    """Run one daily step for `trade_date` (default today IST). Never raises."""
    _ensure_logging()
    if step not in STEPS:
        raise ValueError(f"unknown step {step!r}; expected one of {STEPS}")
    day = (
        datetime.now(IST).date() if trade_date is None
        else trade_date if isinstance(trade_date, date)
        else date.fromisoformat(str(trade_date))
    )
    summary: dict[str, Any] = {"step": step, "trade_date": day.isoformat(), "started_at": _now(), "pid": os.getpid()}
    t0 = perf_counter()

    try:
        calendar = trading_day_status(day)
    except Exception as e:
        calendar = {"trading_day": day.weekday() < 5, "reason": f"calendar check error: {e}", "source": "weekday_only"}
    summary["calendar"] = calendar
    if not calendar["trading_day"]:
        summary.update(status="skipped_holiday", finished_at=_now(), seconds=0.0)
        log.info("SKIP %s %s — market closed (%s, source=%s); nothing run", step, day, calendar["reason"], calendar["source"])
        _update_day_state(day, step, summary, calendar)
        _record_step(summary)
        return summary

    with _file_lock(f"{step}", blocking=False) as got:
        if not got:
            summary.update(status="skipped_already_running", finished_at=_now(), seconds=0.0)
            log.warning("SKIP %s %s — another run of this step is in progress", step, day)
            _record_step(summary)
            return summary
        prev = read_day_state(day)["steps"].get(step) or {}
        if prev.get("status") == "success" and not force:
            summary.update(status="skipped_already_done", finished_at=_now(), seconds=0.0,
                           note=f"already succeeded at {prev.get('finished_at')}")
            log.info("SKIP %s %s — already succeeded at %s (no duplicate run)", step, day, prev.get("finished_at"))
            _record_step(summary)
            return summary

        log.info("=" * 80)
        log.info("START %s %s | pid=%s force=%s calendar=%s", step, day, os.getpid(), force, calendar["reason"])
        _update_day_state(day, step, {**summary, "status": "running"}, calendar)
        try:
            if step in FETCH_SCRIPTS:
                status_, detail = _do_fetch(step, day)
            elif step == "promote":
                status_, detail = _do_promote(day)
            else:
                status_, detail = _do_eod(day)
        except Exception as e:
            status_, detail = "failed", {"error": str(e), "traceback": traceback.format_exc()}
        summary.update(detail)
        summary.update(status=status_, finished_at=_now(), seconds=round(perf_counter() - t0, 1))
        _update_day_state(day, step, summary)

    _record_step(summary)
    brief = {k: summary.get(k) for k in ("output_rows", "raw_has_day", "eod_summary", "output_log") if summary.get(k) is not None}
    if status_ == "success":
        log.info("OK %s %s | %.1fs | %s", step, day, summary["seconds"], json.dumps(brief, default=str))
        if summary.get("warning"):
            log.warning("%s %s: %s", step, day, summary["warning"])
    elif status_ == "skipped_holiday":
        log.info("SKIP %s %s — %s", step, day, summary.get("note"))
    else:
        log.error("FAILED %s %s | %.1fs | error=%s | %s", step, day, summary["seconds"], summary.get("error"),
                  json.dumps(brief, default=str))
        for line in summary.get("tail") or []:
            log.error("  | %s", line)
    return summary


def run_all(*, trade_date: str | None = None, force: bool = False) -> list[dict[str, Any]]:
    return [run_step(s, trade_date=trade_date, force=force) for s in STEPS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Daily fetch → promote → PROCESSED/target pipeline.")
    ap.add_argument("--step", choices=(*STEPS, "all"), default=None)
    ap.add_argument("--date", default=None, help="Trade date YYYY-MM-DD (default: today IST)")
    ap.add_argument("--force", action="store_true", help="Re-run a step that already succeeded for the date")
    ap.add_argument("--check-calendar", action="store_true", help="Print NSE trading-day status for --date; run nothing")
    ap.add_argument("--status", action="store_true", help="Print last status + recent log lines; run nothing")
    args = ap.parse_args(argv)
    _ensure_logging(console=not (args.status or args.check_calendar))

    if args.check_calendar:
        day = date.fromisoformat(args.date) if args.date else datetime.now(IST).date()
        print(json.dumps({"trade_date": day.isoformat(), **trading_day_status(day)}, indent=2))
        return 0
    if args.status:
        print(json.dumps(status(), indent=2, default=str))
        main_log = LOG_DIR / "daily_data.log"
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
