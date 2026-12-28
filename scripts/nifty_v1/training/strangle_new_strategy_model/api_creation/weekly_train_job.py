"""
Weekly training orchestrator for the short-strangle 3-model stack
(entry y90 + entry y120 + path y_exit).

Meant to run on Sunday evening: it builds the models for the coming Monday's week
from data up to the Friday just finished.

  0) check that raw option, spot and India VIX data cover every NSE trading day
     of the week just finished (stops otherwise, so no stale model is saved)
  1) train_models_backlog.run_backlog: incremental data catch-up (processed
     minutes newer than PROCESSED max, unlabelled target days, wing winrate and
     only the missing days of the entry/path combine quarters), a check that
     target + combine cover that week, then train every missing OOT week
     (all three models, SKIP_EXISTING, no rolling backtest)
  2) weekly_finetune_job for the same OOT Monday (book catch-up, week60 thr,
     wing set), then reload ThrStore

Usage:
  python weekly_train_job.py              # run for the coming week
  python weekly_train_job.py --dry-run    # show the plan only
"""
from __future__ import annotations

import json
import re
import sys
import threading
import traceback
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from config import (
    ENTRY90_MODEL_DIR,
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    REPO_DIR,
    STRATEGY,
    THR_PARQUET,
)
from thr_store import THR

IST = ZoneInfo("Asia/Kolkata")
RUN_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "strangle_weekly_train_runs"
NSE_HOLIDAY_ENDPOINT = "https://api.upstox.com/v2/market/holidays/"
# a session whose last option minute is earlier than this is treated as partial
MIN_SESSION_END = "15:15"

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    if _last_run.get("status") == "never_run":
        fp = RUN_DIR / "last_run.json"
        if fp.is_file():
            try:
                return json.loads(fp.read_text(encoding="utf-8"))
            except Exception:
                pass
    return dict(_last_run)


def _replace_assign(src: str, name: str, value_expr: str) -> str:
    pat = re.compile(
        rf"^(\s*{re.escape(name)}(?:\s*:\s*[^=]+)?\s*=\s*).*$",
        re.M,
    )
    if not pat.search(src):
        return src
    return pat.sub(rf"\g<1>{value_expr}", src, count=1)


def thr_status_for_week(oot_monday: str) -> dict[str, Any]:
    THR.load()
    thr = THR.thr_for_week(oot_monday)
    known = oot_monday in getattr(THR, "_by_monday", {})
    return {
        "oot_monday": oot_monday,
        "thr_applied": thr,
        "in_parquet": known,
        "formula": THR.status().get("formula"),
        "parquet": str(THR_PARQUET),
        "wings_allow": list(THR.wings_for_week(oot_monday)),
        "note": (
            "thr_raw is fit on prior 60d book clocks (grid max sum_ret), then "
            f"shrink/floor with a={STRATEGY['thr_shrink_a']}. "
            "If week missing from parquet, API uses thr_floor + wings 1-4 until "
            "weekly_finetune_job runs."
        ),
    }


def _today_ist() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(IST).date())


def _nse_holidays(year: int) -> set[str] | None:
    """NSE closed days for `year` (Upstox serves the current year); cached on disk."""
    cache = RUN_DIR / "nse_holidays" / f"{year}.json"
    try:
        import requests

        r = requests.get(NSE_HOLIDAY_ENDPOINT, headers={"Accept": "application/json"}, timeout=15)
        r.raise_for_status()
        rows = [h for h in (r.json().get("data") or []) if str(h.get("date", "")).startswith(f"{year}-")]
        if rows:
            days = sorted(h["date"] for h in rows if "NSE" in (h.get("closed_exchanges") or []))
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(days), encoding="utf-8")
            return set(days)
    except Exception:
        pass
    if cache.is_file():
        return set(json.loads(cache.read_text(encoding="utf-8")))
    return None


def _raw_option_session_ends(start: pd.Timestamp, end: pd.Timestamp) -> dict[pd.Timestamp, pd.Timestamp]:
    import pyarrow.parquet as pq

    ends: dict[pd.Timestamp, pd.Timestamp] = {}
    for y in range(start.year, end.year + 1):
        fp = REPO_DIR / "data" / "raw_data" / "nifty" / f"NIFTY_OPTION_{y}.parquet"
        if not fp.is_file():
            continue
        tbl = pq.read_table(
            fp,
            columns=["Datetime"],
            filters=[("Datetime", ">=", start), ("Datetime", "<", end + pd.Timedelta(days=1))],
        )
        s = pd.to_datetime(tbl.column("Datetime").to_pandas())
        for d, mx in s.groupby(s.dt.normalize()).max().items():
            ends[pd.Timestamp(d)] = pd.Timestamp(mx)
    return ends


def check_raw_week(oot_monday: pd.Timestamp, *, allow_missing: bool = False) -> dict[str, Any]:
    """Raw option, spot and VIX data for the Mon-Fri week before `oot_monday`."""
    start = oot_monday - pd.Timedelta(days=7)
    end = oot_monday - pd.Timedelta(days=3)
    weekdays = list(pd.date_range(start, end, freq="D"))
    holidays: set[str] = set()
    calendar_ok = True
    for y in sorted({d.year for d in weekdays}):
        h = _nse_holidays(y)
        if h is None:
            calendar_ok = False
        else:
            holidays |= h
    ends = _raw_option_session_ends(start, end)
    expected = [d for d in weekdays if d.strftime("%Y-%m-%d") not in holidays]
    missing = [d for d in expected if d not in ends]
    partial = [d for d, mx in ends.items() if mx.strftime("%H:%M") < MIN_SESSION_END]

    spot = pd.read_csv(REPO_DIR / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv", usecols=["Date"], parse_dates=["Date"])
    spot_days = set(spot.loc[spot["Date"] >= start, "Date"].dt.normalize())
    vix_days: set[pd.Timestamp] = set()
    for fp in (REPO_DIR / "data" / "raw_data" / "india_vix").glob("INDIA_VIX*.parquet"):
        v = pd.to_datetime(pd.read_parquet(fp, columns=["Datetime"])["Datetime"])
        vix_days |= set(v.loc[(v >= start) & (v < end + pd.Timedelta(days=1))].dt.normalize())
    no_spot = [d for d in ends if d not in spot_days]
    no_vix = [d for d in ends if d not in vix_days]

    fmt = lambda ds: sorted(str(d.date()) for d in ds)  # noqa: E731
    out: dict[str, Any] = {
        "ok": True,
        "week": f"{start.date()}..{end.date()}",
        "sessions": fmt(ends),
        "holidays": fmt(d for d in weekdays if d.strftime("%Y-%m-%d") in holidays),
        "missing_option_days": fmt(missing),
        "partial_option_days": fmt(partial),
        "missing_spot_days": fmt(no_spot),
        "missing_vix_days": fmt(no_vix),
        "holiday_calendar": "upstox" if calendar_ok else "unavailable",
    }
    problems = []
    if not ends:
        problems.append(f"no raw option data in {out['week']}")
    if missing and calendar_ok and not allow_missing:
        problems.append(f"raw option data missing for {fmt(missing)}")
    if partial and not allow_missing:
        problems.append(f"raw option data incomplete for {fmt(partial)}")
    if no_spot:
        problems.append(f"NIFTY spot missing for {fmt(no_spot)}")
    if no_vix:
        problems.append(f"India VIX missing for {fmt(no_vix)}")
    if problems:
        out["ok"] = False
        out["error"] = "; ".join(problems) + " — load the week's raw data and rerun"
    elif missing:
        out["warning"] = f"training without raw option data for {fmt(missing)}"
    return out


def check_training_week(oot_monday: pd.Timestamp, sessions: list[str]) -> dict[str, Any]:
    """After catch-up: target and both combine files hold the week's sessions."""
    import train_models_backlog as BL

    days = {pd.Timestamp(d) for d in sessions}
    target = BL.target_trade_dates()
    entry: set[pd.Timestamp] = set()
    path: set[pd.Timestamp] = set()
    for y, q in {BL._quarter_of(d) for d in days}:
        entry |= BL._parquet_trade_dates(BL._ENTRY_COMBINE_DIR / BL._ENTRY_COMBINE_PATTERN.format(y=y, q=q))
        path |= BL._parquet_trade_dates(BL._PATH_COMBINE_DIR / BL._PATH_COMBINE_PATTERN.format(y=y, q=q))
    gaps = {
        name: sorted(str(d.date()) for d in days - have)
        for name, have in (("target", target), ("entry_combine", entry), ("path_combine", path))
        if days - have
    }
    out: dict[str, Any] = {"ok": not gaps, "oot_monday": str(oot_monday.date()), "gaps": gaps}
    if gaps:
        out["error"] = "training data incomplete after catch-up: " + "; ".join(
            f"{k} missing {v}" for k, v in gaps.items()
        )
    return out


def run_weekly_train(
    *,
    oot_monday: str | None = None,
    execute_notebook: bool = False,
    asof: str | None = None,
    allow_missing_days: bool = False,
) -> dict[str, Any]:
    """oot_monday=None → Monday after the last completed Friday (Sunday → tomorrow)."""
    # Lazy: train_models_backlog imports _replace_assign from this module.
    from train_models_backlog import monday_of, next_prediction_oot_monday, run_backlog

    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "status": "error", "error": "weekly train already running", "last_run": last_run()}
    global _last_run
    asof_s = str(pd.Timestamp(asof).date() if asof else _today_ist().date())
    target = monday_of(oot_monday) if oot_monday else next_prediction_oot_monday(asof_s)
    mon = str(target.date())
    out: dict[str, Any] = {
        "ok": False,
        "status": "running",
        "started_at": datetime.now(IST).isoformat(timespec="seconds"),
        "asof": asof_s,
        "oot_monday": mon,
        "execute_notebook": bool(execute_notebook),
        "flow": "train_models_backlog.run_backlog",
        "entry90_model_dir": str(ENTRY90_MODEL_DIR),
        "entry_model_dir": str(ENTRY_MODEL_DIR),
        "path_model_dir": str(PATH_MODEL_DIR),
    }
    _last_run = dict(out)
    try:
        raw = check_raw_week(target, allow_missing=allow_missing_days)
        out["raw_check"] = raw
        if not raw["ok"]:
            out["status"] = "error"
            out["error"] = raw["error"]
            return out

        res = run_backlog(
            target_monday=mon,
            asof=asof_s,
            execute=bool(execute_notebook),
            dry_run=not execute_notebook,
            pre_train_check=lambda _plan: check_training_week(target, raw["sessions"]),
        )
        out["backlog"] = res
        planned = (res.get("plan") or {}).get("target_oot_monday")
        if res.get("ok") and planned != mon:
            res = {**res, "ok": False, "error": f"option data only supports {planned}, not {mon}"}
        if execute_notebook and res.get("ok"):
            from weekly_finetune_job import run_finetune

            trained = mon in ((res.get("plan") or {}).get("missing_weeks") or [])
            ft = run_finetune(oot_monday=mon, force=trained)
            out["finetune"] = {k: v for k, v in ft.items() if k != "traceback"}
            if not ft.get("ok"):
                res = {**res, "ok": False, "error": f"finetune: {ft.get('error')}"}
            elif not ft.get("coming_week"):
                res = {**res, "ok": False, "error": f"finetune: no thr / wing set saved for {mon}"}
        out["thr_reload"] = THR.load()
        out["thr"] = thr_status_for_week(mon)
        out["ok"] = bool(res.get("ok"))
        if not out["ok"]:
            out["status"] = "error"
            out["error"] = res.get("error")
        elif res.get("skipped"):
            out["status"] = "up_to_date"
        else:
            out["status"] = "ok" if execute_notebook else "dry_run_ok"
        out["message"] = res.get("message")
    except Exception as e:
        out["ok"] = False
        out["status"] = "error"
        out["error"] = str(e)
        out["traceback"] = traceback.format_exc()[-3000:]
    finally:
        out["finished_at"] = datetime.now(IST).isoformat(timespec="seconds")
        _last_run = dict(out)
        if execute_notebook:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            body = json.dumps(out, indent=2, default=str)
            stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
            (RUN_DIR / f"weekly_{mon}_{stamp}.json").write_text(body, encoding="utf-8")
            (RUN_DIR / "last_run.json").write_text(body, encoding="utf-8")
        _job_lock.release()
    return out


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Weekly strangle 3-model train + fine-tune (run on Sunday)")
    ap.add_argument("--oot-monday", default=None, help="Prediction week Monday (default: coming Monday)")
    ap.add_argument("--asof", default=None, help="As-of date YYYY-MM-DD (default: today, IST)")
    ap.add_argument("--dry-run", action="store_true", help="Check data and show the plan; train nothing")
    ap.add_argument("--execute", action="store_true", help="Accepted for old commands; executing is the default")
    ap.add_argument("--allow-missing-days", action="store_true", help="Train even if some days of raw option data are missing")
    args = ap.parse_args(argv)
    res = run_weekly_train(
        oot_monday=args.oot_monday,
        execute_notebook=not args.dry_run,
        asof=args.asof,
        allow_missing_days=args.allow_missing_days,
    )
    summary = {
        k: res.get(k)
        for k in ("ok", "status", "oot_monday", "message", "error", "raw_check", "thr")
        if res.get(k) is not None
    }
    summary["model_weeks"] = ((res.get("backlog") or {}).get("plan") or {}).get("missing_weeks")
    print(json.dumps(summary, indent=2, default=str))
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
