"""
EOD data pipelines for strangle API — Flask APScheduler cron only (flags default OFF).

1) target_winrate: label latest PROCESSED day into strangle target + rebuild wing winrate table
2) thr_calibration: week60 calibrated entry probability threshold (shrink/floor)

Wired from app._start_eod_data_scheduler(); not exposed as HTTP routes.
Idempotent: no new data / already labelled or calibrated → skip, no duplicates.
"""
from __future__ import annotations

import threading
import traceback
from datetime import datetime
from typing import Any

from config import EOD_TARGET_WINRATE_ENABLED, EOD_THR_CALIBRATION_ENABLED

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def status() -> dict[str, Any]:
    return {
        "target_winrate_enabled": bool(EOD_TARGET_WINRATE_ENABLED),
        "thr_calibration_enabled": bool(EOD_THR_CALIBRATION_ENABLED),
        "last_run": last_run(),
    }


def run_eod_target_winrate(*, trade_date: str | None = None) -> dict[str, Any]:
    if not EOD_TARGET_WINRATE_ENABLED:
        return {"ok": True, "skipped": True, "note": "EOD_TARGET_WINRATE_ENABLED=False"}
    from target_winrate_lib import rebuild_wing_winrate_table, update_target_for_day

    target = update_target_for_day(trade_date=trade_date)
    # Always refresh winrate table when target step runs (cheap vs target build)
    wr = rebuild_wing_winrate_table()
    return {"ok": bool(target.get("ok")), "target": target, "wing_winrate": wr}


def run_eod_thr_calibration(*, oot_monday: str | None = None) -> dict[str, Any]:
    if not EOD_THR_CALIBRATION_ENABLED:
        return {"ok": True, "skipped": True, "note": "EOD_THR_CALIBRATION_ENABLED=False"}
    from thr_calibration_lib import calibrate_thr_for_monday

    return calibrate_thr_for_monday(oot_monday=oot_monday)


def run_eod_data_refresh(
    *,
    trade_date: str | None = None,
    oot_monday: str | None = None,
) -> dict[str, Any]:
    """Cron entrypoint: target/winrate first, then thr calibration."""
    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "error": "eod data job already running", "last_run": last_run()}

    global _last_run
    started = datetime.utcnow().isoformat() + "Z"
    _last_run = {"status": "running", "started_at": started}
    steps: list[dict[str, Any]] = []
    try:
        ok = True
        tgt = run_eod_target_winrate(trade_date=trade_date)
        steps.append({"step": "eod_target_winrate", "result": tgt})
        if not tgt.get("ok"):
            ok = False

        thr = run_eod_thr_calibration(oot_monday=oot_monday)
        steps.append({"step": "eod_thr_calibration", "result": thr})
        if not thr.get("ok"):
            ok = False

        result = {
            "ok": ok,
            "started_at": started,
            "finished_at": datetime.utcnow().isoformat() + "Z",
            "flags": {
                "EOD_TARGET_WINRATE_ENABLED": EOD_TARGET_WINRATE_ENABLED,
                "EOD_THR_CALIBRATION_ENABLED": EOD_THR_CALIBRATION_ENABLED,
            },
            "steps": steps,
            "note": (
                "Cron after raw/PROCESSED land: update strangle target+winrate, "
                "then week60 calibrated thr. Flags default OFF; skip if nothing new."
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
