"""
Strangle daily 18:30 EOD step — Flask APScheduler cron (Mon–Fri) or CLI.

  18:30 eod   eod_data_jobs.py (PROCESSED append + strangle target + winrate for every missing day), run as a subprocess

The day's raw files are fetched (17:00/17:15) and promoted (17:30) by the separate
data-fetch API (niftyspotfutureoptioncurrentdaydatafetchcode_/data_fetch_api.py);
eod waits if that API's promote is still running, then checks the raw files have the day.

The step first checks the NSE calendar (Upstox holiday list + weekday). On a
holiday/weekend it only logs "SKIP" and writes nothing. If it already succeeded for
that date it is not re-run (unless force=True), so a double trigger does not
duplicate anything.

Logs (append-only) under data/api_logs/v1/nifty/strangle_sell/daily_data/:
  daily_data.log          readable step lines (START / SKIP / OK / FAILED)
  runs.jsonl              one JSON line per step run
  last_status.json        latest result per step
  state/<date>.json       per-date step status (used for the no-rerun guard)
  output/<date>/<step>.log  full stdout/stderr of each subprocess
  nse_holidays/<year>.json  cached holiday list
An event `daily_data_<step>` is also appended to the API events.jsonl / events.log.

CLI:
  python daily_data_jobs.py --step eod                 # today
  python daily_data_jobs.py --step eod --date 2026-12-24
  python daily_data_jobs.py --check-calendar --date 2026-12-25
  python daily_data_jobs.py --status
"""
from __future__ import annotations

import argparse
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
    DATA_FETCH_DIR,
    DATA_FETCH_PROMOTE_LOCK,
    DIRECTIONAL_DAILY_LOCK,
    DIRECTIONAL_WEEKLY_LOCK,
    NSE_HOLIDAY_ENDPOINT,
    REPO_DIR,
)

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None
    import msvcrt

IST = ZoneInfo("Asia/Kolkata")
API_DIR = Path(__file__).resolve().parent
LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "strangle_sell" / "daily_data"
STATE_DIR = LOG_DIR / "state"
OUTPUT_DIR = LOG_DIR / "output"
LOCK_DIR = LOG_DIR / "locks"
HOLIDAY_CACHE_DIR = LOG_DIR / "nse_holidays"
STATUS_PATH = LOG_DIR / "last_status.json"

STEPS = ("eod",)
STEP_TIMEOUT_SEC = {"eod": 90 * 60}
WEEKLY_TIMEOUT_SEC = 12 * 60 * 60
WAIT_FOR_PROMOTE_SEC = 60 * 60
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


def lock_file(fh, *, blocking: bool = False, shared: bool = False) -> bool:
    """Take a lock on an open file; False when another holder has it."""
    if fcntl is not None:
        mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
        try:
            fcntl.flock(fh, mode | (0 if blocking else fcntl.LOCK_NB))
        except BlockingIOError:
            return False
        return True
    while True:
        try:
            fh.seek(0)
            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            return True
        except OSError:
            if not blocking:
                return False
            time.sleep(0.1)


def unlock_file(fh) -> None:
    if fcntl is not None:
        fcntl.flock(fh, fcntl.LOCK_UN)
    else:
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)


@contextmanager
def _file_lock(name: str, *, blocking: bool) -> Iterator[bool]:
    LOCK_DIR.mkdir(parents=True, exist_ok=True)
    with (LOCK_DIR / f"{name}.lock").open("a+") as fh:
        if not lock_file(fh, blocking=blocking):
            yield False
            return
        try:
            yield True
        finally:
            unlock_file(fh)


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
def _promote_module():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "promote_algotrading_daily_to_raw", DATA_FETCH_DIR / "promote_algotrading_daily_to_raw.py"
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


def _lock_held(path: Path) -> bool:
    if not path.is_file():
        return False
    with path.open("a+") as fh:
        if not lock_file(fh, shared=True):
            return True
        unlock_file(fh)
        return False


def _wait_for(path: Path, label: str, timeout_sec: int = WAIT_FOR_PROMOTE_SEC) -> None:
    """Wait while another job holds `path`."""
    deadline = time.monotonic() + timeout_sec
    while _lock_held(path):
        if time.monotonic() > deadline:
            log.warning("%s still running after %ss — continuing", label, timeout_sec)
            return
        log.info("waiting for %s to finish", label)
        time.sleep(WAIT_POLL_SEC)


# ---------------------------------------------------------------------------
# Steps
# ---------------------------------------------------------------------------
def _do_eod(day: date) -> tuple[str, dict[str, Any]]:
    _wait_for(DATA_FETCH_PROMOTE_LOCK, "data-fetch API promote")
    _wait_for(DIRECTIONAL_DAILY_LOCK, "directional API daily EOD", STEP_TIMEOUT_SEC["eod"])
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
            "(expected only if the day had no 09:30–14:30 session or raw was not promoted)"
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
            status_, detail = _do_eod(day)
        except Exception as e:
            status_, detail = "failed", {"error": str(e), "traceback": traceback.format_exc()}
        summary.update(detail)
        summary.update(status=status_, finished_at=_now(), seconds=round(perf_counter() - t0, 1))
        _update_day_state(day, step, summary)

    _record_step(summary)
    brief = {k: summary.get(k) for k in ("raw_has_day", "eod_summary", "output_log") if summary.get(k) is not None}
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


def run_scheduled_weekly() -> dict[str, Any]:
    """Sunday cron: train next Monday's models, then fine-tune its thr + wing set."""
    import weekly_train_job as W
    from thr_store import THR

    _ensure_logging()
    with _file_lock("weekly", blocking=False) as got:
        if not got:
            log.warning("SKIP weekly — another weekly run is in progress")
            return {"ok": False, "error": "weekly run already in progress"}
        _wait_for(DIRECTIONAL_WEEKLY_LOCK, "directional API weekly train", 2 * 60 * 60)
        now = datetime.now(IST)
        out_dir = OUTPUT_DIR / now.date().isoformat()
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "weekly.log"
        log.info("START weekly train + fine-tune | output=%s", out_path)
        W._last_run = {"status": "running", "started_at": _now(), "output_log": str(out_path)}
        rc: int | None = None
        error = None
        try:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(f"\n===== {_now()} | weekly_train_job.py =====\n")
                fh.flush()
                rc = subprocess.run(
                    [sys.executable, "weekly_train_job.py"], cwd=API_DIR,
                    env={**os.environ, "PYTHONUNBUFFERED": "1"},
                    stdout=fh, stderr=subprocess.STDOUT, timeout=WEEKLY_TIMEOUT_SEC, check=False,
                ).returncode
        except Exception as e:
            error = str(e)
        finally:
            W._last_run = {"status": "never_run"}  # read the subprocess's last_run.json
            THR.load()
        res = W.last_run()
        ok = rc == 0 and bool(res.get("ok"))
        summary = {
            "ok": ok,
            "oot_monday": res.get("oot_monday"),
            "status": res.get("status"),
            "thr_applied": (res.get("thr") or {}).get("thr_applied"),
            "wings_allow": (res.get("thr") or {}).get("wings_allow"),
            "error": None if ok else (error or res.get("error") or f"exit code {rc}"),
            "output_log": str(out_path),
        }
        log.log(logging.INFO if ok else logging.ERROR, "%s weekly | %s", "OK" if ok else "FAILED", json.dumps(summary))
        try:
            from api_event_log import log_event

            log_event("weekly_train", ok=ok, detail=summary)
        except Exception:
            pass
        return summary


def run_all(*, trade_date: str | None = None, force: bool = False) -> list[dict[str, Any]]:
    return [run_step(s, trade_date=trade_date, force=force) for s in STEPS]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Strangle daily 18:30 PROCESSED/target step (after the data-fetch API's promote).")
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
