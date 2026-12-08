"""
EOD data refresh pipelines — Flask APScheduler cron only (flags default OFF).

1) processed: raw NIFTY_OPTION_{latest_year} → append NIFTY_OPTION_PROCESSED_{year}
2) target: label latest day into target_variable_directional_buy_one_leg_...

Wired from app._start_eod_data_scheduler(); not exposed as HTTP routes.
"""
from __future__ import annotations

import threading
import traceback
from datetime import datetime
from typing import Any

from config import (
    EOD_PROCESSED_ENABLED,
    EOD_TARGET_ENABLED,
)

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def status() -> dict[str, Any]:
    return {
        "processed_enabled": bool(EOD_PROCESSED_ENABLED),
        "target_enabled": bool(EOD_TARGET_ENABLED),
        "last_run": last_run(),
    }


def run_eod_processed(*, year: int | None = None) -> dict[str, Any]:
    """Pipeline 1: incremental PROCESSED update for latest year only."""
    if not EOD_PROCESSED_ENABLED:
        return {
            "ok": True,
            "skipped": True,
            "note": "EOD_PROCESSED_ENABLED=False",
        }
    from processed_options_lib import update_processed_latest_year

    return update_processed_latest_year(year=year)


def run_eod_target(*, trade_date: str | None = None) -> dict[str, Any]:
    """Pipeline 2: update target parquet for latest (or given) trade date."""
    if not EOD_TARGET_ENABLED:
        return {
            "ok": True,
            "skipped": True,
            "note": "EOD_TARGET_ENABLED=False",
        }
    from target_one_leg_lib import update_target_for_day

    return update_target_for_day(trade_date=trade_date)


def run_eod_data_refresh(
    *,
    trade_date: str | None = None,
    year: int | None = None,
) -> dict[str, Any]:
    """
    Cron entrypoint: PROCESSED first, then target.

    Both steps no-op when there is nothing new (no file rewrite, no duplicates).
    """
    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "error": "eod data job already running", "last_run": last_run()}

    global _last_run
    started = datetime.utcnow().isoformat() + "Z"
    _last_run = {"status": "running", "started_at": started}
    steps: list[dict[str, Any]] = []
    try:
        ok = True
        proc = run_eod_processed(year=year)
        steps.append({"step": "eod_processed", "result": proc})
        if not proc.get("ok"):
            ok = False

        # Target only if processed did not hard-fail. Target itself skips when
        # the latest PROCESSED day is already labelled (or no new day).
        if ok:
            tgt = run_eod_target(trade_date=trade_date)
            steps.append({"step": "eod_target", "result": tgt})
            if not tgt.get("ok"):
                ok = False
        else:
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

        result = {
            "ok": ok,
            "started_at": started,
            "finished_at": datetime.utcnow().isoformat() + "Z",
            "flags": {
                "EOD_PROCESSED_ENABLED": EOD_PROCESSED_ENABLED,
                "EOD_TARGET_ENABLED": EOD_TARGET_ENABLED,
            },
            "steps": steps,
            "note": (
                "Cron: append PROCESSED only if raw has newer minutes; "
                "label target only if that TradeDate is not already present. "
                "No latest data → both skip with no write / no duplicacy."
            ),
        }
        _last_run = {"status": "ok" if ok else "error", **result}
        return result
    except Exception as e:
        _last_run = {
            "status": "error",
            "started_at": started,
            "error": str(e),
            "traceback": traceback.format_exc(),
        }
        return {"ok": False, **_last_run}
    finally:
        _job_lock.release()
