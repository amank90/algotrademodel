"""
Strangle EOD data refresh — run by the 18:30 `daily_eod` cron (daily_data_jobs.py) or CLI.

1) processed: raw NIFTY_OPTION_{latest_year} → append NIFTY_OPTION_PROCESSED_{year}
2) target: label every PROCESSED trade day after the latest labelled day into
   target_variable_strangle_pnl_90_120_hourly_1515_0930_1430, then rebuild
   strangle_wing_winrate_120m.parquet
   (a missed day is caught up on the next run — no gaps, no duplicates)

Logs (append-only) under data/api_logs/v1/nifty/strangle_sell/eod_data/:
  eod_data.log       readable step lines per run (START / PROCESSED / TARGET / SUCCESS|FAILED)
  runs.jsonl         one JSON summary per run
  last_status.json   latest run status (running / success / failed)
A `eod_data_refresh` event is also appended to the API events.jsonl / events.log.

CLI (ignores the EOD_* enable flags):
  python eod_data_jobs.py                     # processed + target catch-up
  python eod_data_jobs.py --trade-date 2026-12-24
  python eod_data_jobs.py --status
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import threading
import traceback
from datetime import datetime
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

from config import (
    EOD_PROCESSED_ENABLED,
    EOD_TARGET_WINRATE_ENABLED,
    REPO_DIR,
)

IST = ZoneInfo("Asia/Kolkata")
LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "strangle_sell" / "eod_data"
STATUS_PATH = LOG_DIR / "last_status.json"

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}

log = logging.getLogger("eod_data")


class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S")


def _ensure_logging(console: bool = False) -> None:
    if log.handlers:
        return
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    log.setLevel(logging.INFO)
    log.propagate = False
    fmt = _ISTFormatter("%(asctime)s | %(levelname)s | %(message)s")
    handlers: list[logging.Handler] = [logging.FileHandler(LOG_DIR / "eod_data.log", encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler(sys.stdout))
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)


def _write_status(status: dict[str, Any]) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, STATUS_PATH)
    except Exception:
        pass


def read_last_status() -> dict[str, Any]:
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "never_run"}
    except Exception as e:
        return {"status": "unknown", "error": f"cannot read {STATUS_PATH}: {e}"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def status() -> dict[str, Any]:
    return {
        "processed_enabled": bool(EOD_PROCESSED_ENABLED),
        "target_enabled": bool(EOD_TARGET_WINRATE_ENABLED),
        "last_run": last_run(),
        "last_status": read_last_status(),
    }


def run_eod_processed(*, year: int | None = None, ignore_flags: bool = False) -> dict[str, Any]:
    """Pipeline 1: incremental PROCESSED update for latest year only."""
    if not (EOD_PROCESSED_ENABLED or ignore_flags):
        return {
            "ok": True,
            "skipped": True,
            "note": "EOD_PROCESSED_ENABLED=False",
        }
    from train_models_backlog import _processed_lib, _raw_ahead

    proc = _processed_lib()
    latest = proc.latest_raw_option_year()
    if year is None and latest is not None and _raw_ahead(proc, int(latest) - 1):
        prev = proc.update_processed_latest_year(year=int(latest) - 1)
        if not prev.get("ok", True):
            return prev
    return proc.update_processed_latest_year(year=year)


def run_eod_target(
    *, trade_date: str | None = None, ignore_flags: bool = False, recheck_latest: bool = False
) -> dict[str, Any]:
    """
    Pipeline 2: update target parquet.

    trade_date given → label that day only.
    Otherwise → label every PROCESSED day after the latest labelled day, so a missed
    run never leaves a gap.
    """
    if not (EOD_TARGET_WINRATE_ENABLED or ignore_flags):
        return {
            "ok": True,
            "skipped": True,
            "note": "EOD_TARGET_WINRATE_ENABLED=False",
        }
    from target_winrate_lib import (
        _latest_processed_day as latest_processed_trade_date,
        catch_up_target_through,
        latest_labelled_trade_date,
        rebuild_wing_winrate_table,
        update_target_for_day,
    )

    if trade_date is not None:
        res = update_target_for_day(trade_date=trade_date)
        if res.get("wrote"):
            res["wing_winrate"] = rebuild_wing_winrate_table()
        return res
    latest_proc = latest_processed_trade_date()
    if latest_proc is None:
        return {"ok": True, "skipped": True, "note": "no PROCESSED trade date found — skipped"}
    latest = latest_labelled_trade_date() if recheck_latest else None
    refill = update_target_for_day(trade_date=latest, refill_existing=True) if latest is not None else {}
    res = catch_up_target_through(latest_proc, rebuild_winrate=False)
    if refill.get("wrote"):
        res["wrote_days"].insert(0, {k: refill.get(k) for k in ("trade_date", "wrote", "mode", "labelled_rows")})
        res["n_wrote"] += 1
    if res.get("n_wrote"):
        res["wing_winrate"] = rebuild_wing_winrate_table()
    return res


def _log_processed(proc: dict[str, Any]) -> None:
    if proc.get("skipped"):
        log.info("PROCESSED: skipped — %s", proc.get("note"))
        return
    lvl = logging.INFO if proc.get("ok", True) else logging.ERROR
    log.log(
        lvl,
        "PROCESSED: ok=%s mode=%s appended_rows=%s raw_max=%s processed_max_before=%s",
        proc.get("ok", True), proc.get("mode"), proc.get("appended_rows"),
        proc.get("raw_max_datetime"), proc.get("processed_max_datetime"),
    )


def _log_target(tgt: dict[str, Any]) -> None:
    wr = tgt.get("wing_winrate")
    if wr:
        log.info("WINRATE: rows=%s max_trade_date=%s", wr.get("rows"), wr.get("max_trade_date"))
    if "wrote_days" in tgt:  # catch-up result
        lvl = logging.INFO if tgt.get("ok", True) else logging.ERROR
        log.log(
            lvl,
            "TARGET: ok=%s wrote_days=%s latest_before=%s latest_after=%s",
            tgt.get("ok", True),
            [d["trade_date"] for d in tgt.get("wrote_days", [])],
            tgt.get("latest_labelled_before"),
            tgt.get("latest_labelled_after") or tgt.get("latest_labelled_before"),
        )
        for d in tgt.get("wrote_days", []):
            log.info("TARGET: %s labelled_rows=%s", d["trade_date"], d.get("labelled_rows"))
        for d in tgt.get("skipped_days", []):
            log.info("TARGET: %s skipped — %s", d["trade_date"], d.get("note"))
        for d in tgt.get("failed_days", []):
            log.error("TARGET: %s FAILED — %s", d["trade_date"], d.get("note"))
        if not tgt.get("wrote_days") and not tgt.get("failed_days"):
            log.info("TARGET: nothing new — %s", tgt.get("note"))
        return
    if tgt.get("skipped"):
        log.info("TARGET: %s skipped — %s", tgt.get("trade_date"), tgt.get("note"))
        return
    lvl = logging.INFO if tgt.get("ok", True) else logging.ERROR
    log.log(
        lvl,
        "TARGET: %s ok=%s mode=%s labelled_rows=%s quarter_rows_after=%s",
        tgt.get("trade_date"), tgt.get("ok", True), tgt.get("mode"),
        tgt.get("labelled_rows"), tgt.get("quarter_rows_after"),
    )


def _check_target_vs_processed() -> dict[str, Any]:
    """Target must reach the latest PROCESSED day (special sessions outside 09:30–14:30 excepted)."""
    from target_winrate_lib import _latest_processed_day as latest_processed_trade_date, latest_labelled_trade_date

    proc = latest_processed_trade_date()
    tgt = latest_labelled_trade_date()
    out = {
        "processed_latest": None if proc is None else str(proc.date()),
        "target_latest": None if tgt is None else str(tgt.date()),
    }
    out["target_current"] = proc is None or (tgt is not None and tgt >= proc)
    if out["target_current"]:
        log.info("CHECK: target is current (target_latest=%s processed_latest=%s)", out["target_latest"], out["processed_latest"])
    else:
        log.warning(
            "CHECK: target_latest=%s is behind processed_latest=%s "
            "(expected only if that day had no 09:30–14:30 session)",
            out["target_latest"], out["processed_latest"],
        )
    return out


def _record_finished_run(result: dict[str, Any]) -> dict[str, Any]:
    steps = {s.get("step"): s.get("result") or {} for s in result.get("steps") or []}
    proc = steps.get("eod_processed") or {}
    tgt = steps.get("eod_target") or {}
    summary = {
        "status": "success" if result.get("ok") else "failed",
        "ok": bool(result.get("ok")),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "seconds": result.get("seconds"),
        "trade_date_arg": result.get("trade_date_arg"),
        "processed_appended_rows": proc.get("appended_rows"),
        "processed_skipped": proc.get("skipped"),
        "target_days_written": (
            [d["trade_date"] for d in tgt.get("wrote_days", [])]
            if "wrote_days" in tgt
            else ([tgt.get("trade_date")] if tgt.get("wrote") else [])
        ),
        "target_failed_days": [d["trade_date"] for d in tgt.get("failed_days", [])],
        **(result.get("check") or {}),
        "error": result.get("error"),
    }
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, default=str) + "\n")
    except Exception:
        pass
    _write_status(summary)
    try:
        from api_event_log import log_event

        log_event("eod_data_refresh", ok=summary["ok"], detail=summary)
    except Exception:
        pass
    return summary


def run_eod_data_refresh(
    *,
    trade_date: str | None = None,
    year: int | None = None,
    ignore_flags: bool = False,
) -> dict[str, Any]:
    """
    Cron / CLI entrypoint: PROCESSED first, then target.

    Both steps no-op when there is nothing new (no file rewrite, no duplicates).
    """
    _ensure_logging()
    if not _job_lock.acquire(blocking=False):
        log.warning("START: skipped — eod data job already running")
        return {"ok": False, "error": "eod data job already running", "last_run": last_run()}

    global _last_run
    t0 = perf_counter()
    started = datetime.now(IST).isoformat()
    _last_run = {"status": "running", "started_at": started}
    _write_status({"status": "running", "ok": None, "started_at": started, "pid": os.getpid()})
    log.info("=" * 80)
    log.info(
        "START eod_data_refresh | pid=%s trade_date=%s year=%s ignore_flags=%s "
        "(EOD_PROCESSED_ENABLED=%s EOD_TARGET_WINRATE_ENABLED=%s)",
        os.getpid(), trade_date, year, ignore_flags, EOD_PROCESSED_ENABLED, EOD_TARGET_WINRATE_ENABLED,
    )
    steps: list[dict[str, Any]] = []
    result: dict[str, Any]
    try:
        ok = True
        proc = run_eod_processed(year=year, ignore_flags=ignore_flags)
        steps.append({"step": "eod_processed", "result": proc})
        _log_processed(proc)
        if not proc.get("ok"):
            ok = False

        # Target only if processed did not hard-fail. Target itself skips days
        # that are already labelled.
        if ok:
            tgt = run_eod_target(
                trade_date=trade_date,
                ignore_flags=ignore_flags,
                recheck_latest=bool(proc.get("appended_rows")),
            )
            steps.append({"step": "eod_target", "result": tgt})
            _log_target(tgt)
            if not tgt.get("ok"):
                ok = False
        else:
            log.error("TARGET: skipped because processed step failed")
            steps.append(
                {
                    "step": "eod_target",
                    "result": {
                        "ok": True,
                        "skipped": True,
                        "wrote": False,
                        "note": "skipped because processed step failed",
                    },
                }
            )

        check = _check_target_vs_processed() if (EOD_TARGET_WINRATE_ENABLED or ignore_flags) else None
        result = {
            "ok": ok,
            "started_at": started,
            "finished_at": datetime.now(IST).isoformat(),
            "flags": {
                "EOD_PROCESSED_ENABLED": EOD_PROCESSED_ENABLED,
                "EOD_TARGET_WINRATE_ENABLED": EOD_TARGET_WINRATE_ENABLED,
            },
            "steps": steps,
            "check": check,
            "note": (
                "Cron: append PROCESSED only if raw has newer minutes; "
                "label every PROCESSED day not already in target. "
                "No latest data → both skip with no write / no duplicacy."
            ),
        }
    except Exception as e:
        log.exception("FAILED eod_data_refresh: unhandled error")
        result = {
            "ok": False,
            "started_at": started,
            "finished_at": datetime.now(IST).isoformat(),
            "steps": steps,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
    finally:
        _job_lock.release()

    result["seconds"] = round(perf_counter() - t0, 1)
    result["trade_date_arg"] = trade_date
    if not result["ok"] and not result.get("error"):
        result["error"] = "processed or target step failed (see steps)"
    summary = _record_finished_run(result)
    if result["ok"]:
        log.info(
            "SUCCESS eod_data_refresh | processed_rows=%s target_days=%s | %.1fs",
            summary["processed_appended_rows"], summary["target_days_written"], result["seconds"],
        )
    else:
        log.error("FAILED eod_data_refresh | error=%s | %.1fs", summary["error"], result["seconds"])
    _last_run = {"status": "ok" if result["ok"] else "error", **result}
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="EOD PROCESSED + strangle target + winrate refresh.")
    ap.add_argument("--trade-date", default=None, help="Label only this day (default: catch up all missing days)")
    ap.add_argument("--year", type=int, default=None, help="PROCESSED year (default: latest raw year)")
    ap.add_argument("--status", action="store_true", help="Print last run status + recent log lines; write nothing")
    args = ap.parse_args(argv)

    if args.status:
        print(json.dumps(read_last_status(), indent=2, default=str))
        main_log = LOG_DIR / "eod_data.log"
        if main_log.is_file():
            print(f"\n--- last lines of {main_log} ---")
            print("".join(main_log.read_text(encoding="utf-8").splitlines(keepends=True)[-25:]), end="")
        return 0

    _ensure_logging(console=True)
    result = run_eod_data_refresh(trade_date=args.trade_date, year=args.year, ignore_flags=True)
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
