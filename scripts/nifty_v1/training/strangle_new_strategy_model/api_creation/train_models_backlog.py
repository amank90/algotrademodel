"""
Standalone backlog trainer for short-strangle entry120 + path models (NOT Flask).

Trains only OOT weeks that are missing, through the last Monday whose prior
Friday is covered by available option data. Complete weeks are skipped, so the
2026 span is not rebuilt. Holiday Mondays with no session are left alone.

Before training (and even when models are already current):
  1) append NIFTY_OPTION_PROCESSED only when raw NIFTY_OPTION is ahead, and
     only for minutes newer than the processed max
  2) label processed session days that are missing from the strangle target
  3) rebuild entry/path combine quarters only when those target days are absent
  4) rebuild strangle_wing_winrate_120m.parquet after new target days

Pipeline notebook (same as weekly train / analogous to run_test_pipeline flow):
  `training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`
patched for first missing OOT Monday → last data-supported week, SKIP_EXISTING=True,
writes into API ENTRY + PATH rolling_6m trees.

Usage:
  python train_models_backlog.py --plan-only
  python train_models_backlog.py --dry-run
  python train_models_backlog.py
  python train_models_backlog.py --asof 2026-12-15 --execute

Exit codes:
  0  up to date or train succeeded
  1  train failed / misconfigured
  2  nothing to train but --require-work was set
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    REPO_DIR,
    WEEKLY_PIPELINE_NOTEBOOK,
)
from weekly_train_job import _replace_assign

_MODEL_FILES = ("lgbm_binary_pos.pkl", "features.csv", "summary.json")

_DIRECTIONAL_API = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "directional_one_leg_strangle_eod_pnl"
    / "api_creation"
)
_FEATURE_DIR = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_new_strategy_model"
    / "feature"
)
_NIFTY_FEATURES = REPO_DIR / "data" / "features" / "v1" / "nifty"
_TARGET_DIR = _NIFTY_FEATURES / "target_variable_strangle_pnl_90_120_hourly_1515_0930_1430"
_ENTRY_COMBINE_DIR = _NIFTY_FEATURES / "combine_data_strangle_fwd_0945_1315_lean_5m"
_PATH_COMBINE_DIR = _NIFTY_FEATURES / "combine_data_strangle_path_hourly_0945_1400_lean_5m"


def monday_of(ts: pd.Timestamp | str) -> pd.Timestamp:
    d = pd.Timestamp(ts).normalize()
    return d - pd.Timedelta(days=int(d.weekday()))


def last_completed_friday(asof: str | None = None) -> pd.Timestamp:
    """Most recent Friday on/before asof (Mon–Thu → previous Friday)."""
    d = pd.Timestamp(asof or pd.Timestamp.today()).normalize()
    wd = int(d.weekday())  # Mon=0 .. Sun=6
    return d - pd.Timedelta(days=(wd - 4) % 7)


def next_prediction_oot_monday(asof: str | None = None) -> pd.Timestamp:
    """OOT Monday for next predictions after last completed Friday."""
    fri = last_completed_friday(asof)
    return fri + pd.Timedelta(days=3)


def data_through_for_oot(
    oot_monday: pd.Timestamp,
    *,
    asof: str | None = None,
    available_day: pd.Timestamp | None = None,
) -> pd.Timestamp:
    """
    Last day the notebook may load for this OOT week.

    Never past the OOT Friday, never before the OOT Monday, and never past the
    latest option session that training data can support.
    """
    oot = pd.Timestamp(oot_monday).normalize()
    oot_fri = oot + pd.Timedelta(days=4)
    asof_ts = pd.Timestamp(asof or pd.Timestamp.today()).normalize()
    fri = last_completed_friday(asof_ts)
    through = oot_fri if oot_fri <= asof_ts else fri
    if through < oot:
        through = oot
    if available_day is not None:
        avail = pd.Timestamp(available_day).normalize()
        if avail < through:
            through = avail
        if through < oot:
            through = oot
    return through


def training_data_through(oot_monday: pd.Timestamp | str) -> pd.Timestamp:
    """Friday before the OOT Monday. Rolling train_end uses this day."""
    return pd.Timestamp(oot_monday).normalize() - pd.Timedelta(days=3)


def last_oot_monday_supported_by(available_day: pd.Timestamp | str) -> pd.Timestamp:
    """Last OOT Monday whose train_end Friday is on or before `available_day`."""
    avail = pd.Timestamp(available_day).normalize()
    return monday_of(avail + pd.Timedelta(days=3))


def _ensure_path(path: Path) -> None:
    text = str(path)
    if text not in sys.path:
        sys.path.insert(0, text)


def _processed_lib():
    _ensure_path(_DIRECTIONAL_API)
    import processed_options_lib as proc  # noqa: WPS433

    return proc


def option_data_bounds() -> dict[str, Any]:
    """Raw vs processed max Datetime for the latest option year."""
    proc = _processed_lib()
    year = proc.latest_raw_option_year()
    raw_max = None
    proc_max = None
    raw_path = None
    proc_path = None
    if year is not None:
        raw_path = proc.options_path_for_year(year)
        proc_path = proc.year_output_path(year)
        raw_max = proc._parquet_max_datetime(raw_path)
        proc_max = proc._parquet_max_datetime(proc_path)
    ahead = raw_max is not None and (proc_max is None or raw_max > proc_max)
    latest = raw_max if ahead else proc_max
    if latest is None:
        latest = raw_max or proc_max
    return {
        "year": year,
        "raw_path": None if raw_path is None else str(raw_path),
        "processed_path": None if proc_path is None else str(proc_path),
        "raw_max_datetime": None if raw_max is None else str(raw_max),
        "processed_max_datetime": None if proc_max is None else str(proc_max),
        "raw_ahead_of_processed": bool(ahead),
        "available_session_date": None if latest is None else str(pd.Timestamp(latest).date()),
    }


def _parquet_trade_dates(fp: Path, col: str = "TradeDate") -> set[pd.Timestamp]:
    if not fp.exists():
        return set()
    try:
        series = pd.read_parquet(fp, columns=[col])[col]
    except Exception:
        return set()
    if series.empty:
        return set()
    return {pd.Timestamp(d).normalize() for d in pd.to_datetime(series).dropna().unique()}


def processed_session_dates(*, through: pd.Timestamp | None = None) -> set[pd.Timestamp]:
    """Session days present in processed options, plus raw days if raw is ahead."""
    bounds = option_data_bounds()
    days: set[pd.Timestamp] = set()
    proc_path = bounds.get("processed_path")
    if proc_path:
        fp = Path(proc_path)
        if fp.exists():
            series = pd.read_parquet(fp, columns=["Datetime"])["Datetime"]
            days.update(pd.Timestamp(d).normalize() for d in pd.to_datetime(series).dropna().unique())
    if bounds.get("raw_ahead_of_processed") and bounds.get("raw_path"):
        fp = Path(bounds["raw_path"])
        if fp.exists():
            series = pd.read_parquet(fp, columns=["Datetime"])["Datetime"]
            raw_days = {
                pd.Timestamp(d).normalize() for d in pd.to_datetime(series).dropna().unique()
            }
            proc_max = bounds.get("processed_max_datetime")
            if proc_max:
                cutoff = pd.Timestamp(proc_max).normalize()
                days.update(d for d in raw_days if d >= cutoff)
            else:
                days.update(raw_days)
    if through is not None:
        limit = pd.Timestamp(through).normalize()
        days = {d for d in days if d <= limit}
    return days


def target_trade_dates() -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    if not _TARGET_DIR.is_dir():
        return days
    for fp in sorted(_TARGET_DIR.glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_5m.parquet")):
        days.update(_parquet_trade_dates(fp))
    return days


def _combine_trade_dates(combine_dir: Path, pattern: str) -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    if not combine_dir.is_dir():
        return days
    for fp in sorted(combine_dir.glob(pattern)):
        days.update(_parquet_trade_dates(fp))
    return days


def week_is_complete(
    *,
    entry_dir: Path,
    path_dir: Path,
    monday: pd.Timestamp | str,
) -> bool:
    name = pd.Timestamp(monday).strftime("%Y-%m-%d")
    for root in (entry_dir, path_dir):
        week_dir = root / name
        if not week_dir.is_dir():
            return False
        for fname in _MODEL_FILES:
            if not (week_dir / fname).is_file():
                return False
    return True


def list_complete_weeks(*, entry_dir: Path, path_dir: Path) -> list[pd.Timestamp]:
    weeks: list[pd.Timestamp] = []
    if not entry_dir.is_dir() or not path_dir.is_dir():
        return weeks
    entry_names = {
        p.name
        for p in entry_dir.iterdir()
        if p.is_dir() and len(p.name) == 10 and p.name[4] == "-"
    }
    path_names = {
        p.name
        for p in path_dir.iterdir()
        if p.is_dir() and len(p.name) == 10 and p.name[4] == "-"
    }
    for name in sorted(entry_names & path_names):
        try:
            mon = pd.Timestamp(name).normalize()
        except Exception:
            continue
        if mon.weekday() != 0:
            continue
        if week_is_complete(entry_dir=entry_dir, path_dir=path_dir, monday=mon):
            weeks.append(mon)
    return weeks


def last_trained_monday(*, entry_dir: Path, path_dir: Path) -> pd.Timestamp | None:
    weeks = list_complete_weeks(entry_dir=entry_dir, path_dir=path_dir)
    return weeks[-1] if weeks else None


def missing_oot_mondays(
    *,
    entry_dir: Path,
    path_dir: Path,
    target_oot: pd.Timestamp,
    session_days: set[pd.Timestamp] | None = None,
    from_monday: pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    """Incomplete OOT Mondays through target that have a session on that Monday.

    Complete weeks are omitted, so a 2026 catch-up does not retrain saved weeks.
    Mondays with no option session are omitted: the trainer only emits a week
    when that Monday is a trade date.
    """
    target = monday_of(target_oot)
    complete = list_complete_weeks(entry_dir=entry_dir, path_dir=path_dir)
    if from_monday is not None:
        start = monday_of(from_monday)
    elif complete:
        start = complete[0]
    else:
        start = target
    if start > target:
        return []
    sessions = session_days if session_days is not None else processed_session_dates()
    out: list[pd.Timestamp] = []
    cur = start
    while cur <= target:
        if cur in sessions and not week_is_complete(
            entry_dir=entry_dir, path_dir=path_dir, monday=cur
        ):
            out.append(cur)
        cur = cur + pd.Timedelta(days=7)
    return out


def plan_backlog(
    *,
    entry_dir: Path,
    path_dir: Path,
    asof: str | None = None,
    from_monday: str | None = None,
    target_monday: str | None = None,
) -> dict[str, Any]:
    asof_s = str(pd.Timestamp(asof or pd.Timestamp.today()).date())
    calendar_target = (
        monday_of(target_monday)
        if target_monday
        else next_prediction_oot_monday(asof_s)
    )
    bounds = option_data_bounds()
    available_s = bounds.get("available_session_date")
    available_day = None if not available_s else pd.Timestamp(available_s)
    data_target = (
        last_oot_monday_supported_by(available_day)
        if available_day is not None
        else calendar_target
    )
    target = calendar_target if calendar_target <= data_target else data_target
    last = last_trained_monday(entry_dir=entry_dir, path_dir=path_dir)
    sessions = processed_session_dates(through=available_day)
    missing = missing_oot_mondays(
        entry_dir=entry_dir,
        path_dir=path_dir,
        target_oot=target,
        session_days=sessions,
        from_monday=None if not from_monday else monday_of(from_monday),
    )

    last_fri = last_completed_friday(asof_s)
    data_through = data_through_for_oot(
        target, asof=asof_s, available_day=available_day
    )
    train_through = training_data_through(target)
    oot_first = missing[0] if missing else None
    return {
        "entry_model_dir": str(entry_dir),
        "path_model_dir": str(path_dir),
        "entry_group": entry_dir.name,
        "path_group": path_dir.name,
        "asof": asof_s,
        "last_completed_friday": str(last_fri.date()),
        "last_trained_monday": None if last is None else str(last.date()),
        "calendar_oot_monday": str(calendar_target.date()),
        "available_session_date": available_s,
        "target_oot_monday": str(target.date()),
        "data_through": str(data_through.date()),
        "training_through": str(train_through.date()),
        "missing_weeks": [str(m.date()) for m in missing],
        "n_missing": len(missing),
        "oot_first_monday": None if oot_first is None else str(oot_first.date()),
        "up_to_date": len(missing) == 0,
        "option_bounds": bounds,
        "note": (
            "target_oot_monday is the earlier of the calendar prediction Monday "
            "and the last Monday whose prior Friday is covered by option data. "
            "missing_weeks are incomplete session Mondays only; saved weeks are not rebuilt. "
            "data_through is capped at the latest available option session. "
            "Notebook trains entry y120 + path y_exit with SKIP_EXISTING."
        ),
    }


def _stale_combine_quarters(
    *,
    combine_dir: Path,
    pattern: str,
    through: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Quarters whose combine file is missing a target day on or before `through`."""
    target_days = {d for d in target_trade_dates() if d <= through}
    stale: list[dict[str, Any]] = []
    quarters = sorted({(int(d.year), int((d.month - 1) // 3 + 1)) for d in target_days})
    for year, quarter in quarters:
        want = {d for d in target_days if d.year == year and (d.month - 1) // 3 + 1 == quarter}
        fp = combine_dir / pattern.format(y=year, q=quarter)
        have = _parquet_trade_dates(fp)
        missing = sorted(want - have)
        if missing:
            stale.append(
                {
                    "year": year,
                    "quarter": quarter,
                    "path": str(fp),
                    "n_missing_days": len(missing),
                    "missing_days": [str(d.date()) for d in missing],
                }
            )
    return stale


def _rebuild_combine_quarters(stale_entry: list[dict], stale_path: list[dict]) -> dict[str, Any]:
    """Rebuild only the entry/path combine quarters that are missing target days."""
    _ensure_path(_FEATURE_DIR)
    import combine_lean_0945_1315_5m_lib as fwd  # noqa: WPS433
    import combine_lean_path_hourly_0945_1400_5m_lib as path_lib  # noqa: WPS433

    years = sorted(
        {int(row["year"]) for row in stale_entry + stale_path}
        | {int(row["year"]) - 1 for row in stale_entry + stale_path}
    )
    print("Loading VIX for combine catch-up...")
    vix = fwd.load_vix(REPO_DIR)
    print("Building trend + S/R for combine catch-up...")
    trend = fwd.build_trend_sr(REPO_DIR)
    written: list[str] = []
    if stale_entry:
        print("Loading entry wing winrate...")
        winrate = fwd.build_winrate_table(REPO_DIR, years)
        for row in stale_entry:
            year, quarter = int(row["year"]), int(row["quarter"])
            print(f"Rebuilding entry combine {year} Q{quarter}...")
            df = fwd.build_quarter(
                REPO_DIR, year, quarter, vix=vix, trend=trend, winrate=winrate
            )
            if df is None or df.empty:
                continue
            fp = _ENTRY_COMBINE_DIR / (
                f"NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{year}_Q{quarter}_5m.parquet"
            )
            df.to_parquet(fp, index=False)
            written.append(str(fp))
    if stale_path:
        path_lib._configure_base_feature_window()
        print("Loading path wing winrate...")
        winrate_path = path_lib.build_winrate_table_path(REPO_DIR, years)
        for row in stale_path:
            year, quarter = int(row["year"]), int(row["quarter"])
            print(f"Rebuilding path combine {year} Q{quarter}...")
            df = path_lib.build_quarter(
                REPO_DIR, year, quarter, vix=vix, trend=trend, winrate=winrate_path
            )
            if df is None or df.empty:
                continue
            fp = _PATH_COMBINE_DIR / (
                f"NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{year}_Q{quarter}_5m.parquet"
            )
            df.to_parquet(fp, index=False)
            written.append(str(fp))
    return {"ok": True, "wrote": written, "n_wrote": len(written)}


def refresh_target_and_winrate(
    *,
    through: str | pd.Timestamp,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Catch up processed minutes if raw is ahead, then fill missing target days
    and rebuild only combine quarters that lack those days.
    """
    through_ts = pd.Timestamp(through).normalize()
    bounds = option_data_bounds()
    out: dict[str, Any] = {
        "through": str(through_ts.date()),
        "dry_run": bool(dry_run),
        "processed": {
            **bounds,
            "would_append": bool(bounds.get("raw_ahead_of_processed")),
            "note": (
                "raw is ahead of processed — would append only minutes newer than processed max"
                if bounds.get("raw_ahead_of_processed")
                else "no raw minutes beyond processed — skip processed write"
            ),
        },
    }

    sessions = processed_session_dates(through=through_ts)
    labelled = target_trade_dates()
    pending_target = sorted(d for d in sessions if d not in labelled)
    out["target"] = {
        "pending_trade_dates": [str(d.date()) for d in pending_target],
        "n_pending": len(pending_target),
        "up_to_date": len(pending_target) == 0,
        "note": "label processed session days missing from target; existing days stay unchanged",
    }

    # Combine pending days are target days not yet in combine. On dry-run, also
    # count session days that target catch-up would add.
    projected_target = labelled | set(pending_target)
    entry_have = _combine_trade_dates(
        _ENTRY_COMBINE_DIR, "NIFTY_COMBINED_STRANGLE_FWD_0945_1315_*_5m.parquet"
    )
    path_have = _combine_trade_dates(
        _PATH_COMBINE_DIR, "NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_*_5m.parquet"
    )
    entry_missing = sorted(d for d in projected_target if d <= through_ts and d not in entry_have)
    path_missing = sorted(d for d in projected_target if d <= through_ts and d not in path_have)
    out["combine"] = {
        "entry_missing_days": [str(d.date()) for d in entry_missing],
        "path_missing_days": [str(d.date()) for d in path_missing],
        "n_entry_missing": len(entry_missing),
        "n_path_missing": len(path_missing),
        "up_to_date": len(entry_missing) == 0 and len(path_missing) == 0,
        "note": "rebuild only quarters whose combine file lacks a target day",
    }

    if dry_run:
        out["ok"] = True
        return out

    proc_lib = _processed_lib()
    if bounds.get("raw_ahead_of_processed"):
        proc = proc_lib.update_processed_latest_year()
    else:
        proc = {
            "ok": True,
            "skipped": True,
            "wrote": False,
            "appended_rows": 0,
            "raw_max_datetime": bounds.get("raw_max_datetime"),
            "processed_max_datetime": bounds.get("processed_max_datetime"),
            "note": "no latest raw data beyond PROCESSED — skipped (no write)",
        }
    out["processed"] = proc
    if not proc.get("ok", True):
        out["ok"] = False
        return out

    from target_winrate_lib import rebuild_wing_winrate_table, update_target_for_day

    wrote_days: list[dict[str, Any]] = []
    skipped_days: list[dict[str, Any]] = []
    failed_days: list[dict[str, Any]] = []
    # Recompute after processed append so newly added session days are labelled.
    sessions = processed_session_dates(through=through_ts)
    labelled = target_trade_dates()
    pending_target = sorted(d for d in sessions if d not in labelled)
    for day in pending_target:
        day_res = update_target_for_day(trade_date=day)
        entry = {
            "trade_date": str(day.date()),
            "wrote": bool(day_res.get("wrote")),
            "skipped": bool(day_res.get("skipped")),
            "note": day_res.get("note"),
            "labelled_rows": day_res.get("labelled_rows", 0),
        }
        if not day_res.get("ok", True):
            failed_days.append(entry)
        elif day_res.get("wrote"):
            wrote_days.append(entry)
        else:
            skipped_days.append(entry)
    target_ok = not failed_days
    target_out: dict[str, Any] = {
        "ok": target_ok,
        "n_wrote": len(wrote_days),
        "n_skipped": len(skipped_days),
        "wrote_days": wrote_days,
        "skipped_days": skipped_days,
        "failed_days": failed_days,
        "up_to_date": target_ok and len(wrote_days) == 0 and not pending_target,
    }
    if wrote_days:
        target_out["wing_winrate"] = rebuild_wing_winrate_table()
    elif pending_target:
        target_out["up_to_date"] = target_ok and not failed_days
    out["target"] = target_out
    if not target_ok:
        out["ok"] = False
        return out

    stale_entry = _stale_combine_quarters(
        combine_dir=_ENTRY_COMBINE_DIR,
        pattern="NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        through=through_ts,
    )
    stale_path = _stale_combine_quarters(
        combine_dir=_PATH_COMBINE_DIR,
        pattern="NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{y}_Q{q}_5m.parquet",
        through=through_ts,
    )
    if stale_entry or stale_path:
        comb = _rebuild_combine_quarters(stale_entry, stale_path)
    else:
        comb = {
            "ok": True,
            "skipped": True,
            "n_wrote": 0,
            "note": "entry and path combine already cover target days — no rewrite",
        }
    comb["stale_entry_quarters"] = [
        {"year": r["year"], "quarter": r["quarter"], "n_missing_days": r["n_missing_days"]}
        for r in stale_entry
    ]
    comb["stale_path_quarters"] = [
        {"year": r["year"], "quarter": r["quarter"], "n_missing_days": r["n_missing_days"]}
        for r in stale_path
    ]
    out["combine"] = comb
    out["ok"] = bool(comb.get("ok", True))
    return out


def prepare_backlog_notebook(
    *,
    source_nb: Path,
    dest_nb: Path,
    oot_first_monday: str,
    data_through: str,
) -> dict[str, Any]:
    """Patch rolling entry120+path notebook for backlog catch-up into API model dirs."""
    nb = json.loads(source_nb.read_text(encoding="utf-8"))
    monday = pd.Timestamp(oot_first_monday).normalize()
    through = pd.Timestamp(data_through).normalize()

    replacements = {
        "OOT_FIRST_MONDAY": f'pd.Timestamp("{monday.date()}")  # backlog first missing OOT',
        "DATA_THROUGH": f'pd.Timestamp("{through.date()}")  # through prediction-week Friday',
        "SKIP_EXISTING": "True  # skip already-saved weeks; train missing only",
        "MAX_WEEKS": "None  # backlog: no cap",
        "HOLD_LAST_OOT_WEEK": "False  # include last OOT week as primary",
        "RUN_ROLLING_BACKTEST": "False  # backlog: models only (BT optional later)",
    }

    touched = {k: 0 for k in replacements}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        new_src = src
        for name, expr in replacements.items():
            before = new_src
            new_src = _replace_assign(new_src, name, expr)
            if new_src != before:
                touched[name] += 1
        if new_src != src:
            cell["source"] = [ln + "\n" for ln in new_src.splitlines()]

    dest_nb.parent.mkdir(parents=True, exist_ok=True)
    dest_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    return {
        "patched_notebook": str(dest_nb),
        "oot_first_monday": str(monday.date()),
        "data_through": str(through.date()),
        "assignments_touched": touched,
        "missing_assigns": [k for k, n in touched.items() if n == 0],
        "from_raw_policy": {
            "processed": "append only raw minutes newer than PROCESSED max; skip if raw is not ahead",
            "target_winrate": "label processed days missing from target (skip existing TradeDates)",
            "combine": "rebuild only quarters missing those target days",
            "models": "SKIP_EXISTING=True (entry y120 + path y_exit)",
            "output": (
                "data/models/v1/nifty/"
                "strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m/YYYY-MM-DD/ "
                "+ strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m/YYYY-MM-DD/"
            ),
        },
    }


def run_notebook(
    *,
    patched_nb: Path,
    out_nb: Path,
    timeout_sec: int,
    cwd: Path,
) -> dict[str, Any]:
    cmd: list[str]
    try:
        import papermill  # noqa: F401

        cmd = [sys.executable, "-m", "papermill", str(patched_nb), str(out_nb)]
    except Exception:
        cmd = [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            f"--ExecutePreprocessor.timeout={timeout_sec}",
            f"--output={out_nb.name}",
            f"--output-dir={out_nb.parent}",
            str(patched_nb),
        ]
    result: dict[str, Any] = {"cmd": cmd, "executed": False}
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        result["returncode"] = proc.returncode
        result["executed"] = proc.returncode == 0
        result["stdout_tail"] = (proc.stdout or "")[-4000:]
        result["stderr_tail"] = (proc.stderr or "")[-4000:]
        result["output_notebook"] = str(out_nb)
    except subprocess.TimeoutExpired:
        result["error"] = f"notebook timed out after {timeout_sec}s"
    except FileNotFoundError as e:
        result["error"] = f"executor missing ({e}). Install papermill or jupyter."
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
    return result


def run_backlog(
    *,
    entry_dir: Path | None = None,
    path_dir: Path | None = None,
    notebook: Path | None = None,
    asof: str | None = None,
    from_monday: str | None = None,
    target_monday: str | None = None,
    execute: bool = True,
    dry_run: bool = False,
    timeout_sec: int = 60 * 60 * 24,
    skip_target_catchup: bool = False,
) -> dict[str, Any]:
    entry_dir = Path(entry_dir or ENTRY_MODEL_DIR)
    path_dir = Path(path_dir or PATH_MODEL_DIR)
    notebook = Path(notebook or WEEKLY_PIPELINE_NOTEBOOK)
    plan = plan_backlog(
        entry_dir=entry_dir,
        path_dir=path_dir,
        asof=asof,
        from_monday=from_monday,
        target_monday=target_monday,
    )
    out: dict[str, Any] = {
        "ok": True,
        "dry_run": bool(dry_run) or not execute,
        "started_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "plan": plan,
    }

    if not skip_target_catchup:
        data_refresh = refresh_target_and_winrate(
            through=plan["data_through"],
            dry_run=bool(dry_run) or not execute,
        )
        out["data_refresh"] = data_refresh
        if not data_refresh.get("ok", True) and execute and not dry_run:
            out["ok"] = False
            out["error"] = "processed/target/combine catch-up failed"
            return out

    if plan["up_to_date"]:
        out["skipped"] = True
        tgt = (out.get("data_refresh") or {}).get("target") or {}
        n_wrote = int(tgt.get("n_wrote") or tgt.get("n_pending") or 0)
        if n_wrote:
            out["message"] = (
                f"Models already through {plan['target_oot_monday']}; "
                f"target catch-up wrote/pending {n_wrote} day(s) "
                f"through {plan['data_through']}."
            )
        else:
            out["message"] = (
                f"Models already through {plan['target_oot_monday']} "
                f"(last trained {plan['last_trained_monday']}); "
                f"target also current through {plan['data_through']}."
            )
        return out

    if not notebook.is_file():
        return {
            **out,
            "ok": False,
            "error": f"pipeline notebook missing: {notebook}",
        }

    oot_first = plan["oot_first_monday"]
    data_through = plan["data_through"]
    assert oot_first is not None

    run_dir = (
        REPO_DIR
        / "data"
        / "live_feed"
        / "v1"
        / "nifty"
        / "strangle_backlog_train_runs"
    )
    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    patched = run_dir / f"backlog_{oot_first}_{plan['target_oot_monday']}_{stamp}.input.ipynb"
    executed_nb = run_dir / f"backlog_{oot_first}_{plan['target_oot_monday']}_{stamp}.ipynb"

    patch_info = prepare_backlog_notebook(
        source_nb=notebook,
        dest_nb=patched,
        oot_first_monday=oot_first,
        data_through=data_through,
    )
    out["patch"] = patch_info
    if patch_info.get("missing_assigns"):
        out["warning"] = f"unpatched assigns: {patch_info['missing_assigns']}"

    if dry_run or not execute:
        out["message"] = (
            f"Would train {plan['n_missing']} week(s) "
            f"{plan['missing_weeks'][0]} .. {plan['missing_weeks'][-1]} "
            f"into entry={entry_dir.name} + path={path_dir.name}."
        )
        out["patched_notebook"] = str(patched)
        return out

    nb_result = run_notebook(
        patched_nb=patched,
        out_nb=executed_nb,
        timeout_sec=timeout_sec,
        cwd=REPO_DIR,
    )
    out["notebook_result"] = nb_result
    out["finished_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    after = plan_backlog(
        entry_dir=entry_dir,
        path_dir=path_dir,
        asof=asof,
        from_monday=from_monday,
        target_monday=plan["target_oot_monday"],
    )
    out["plan_after"] = after
    out["ok"] = bool(nb_result.get("executed")) and after.get("up_to_date", False)
    if not nb_result.get("executed"):
        out["error"] = nb_result.get("error") or "notebook did not complete successfully"
    elif not after.get("up_to_date"):
        out["ok"] = False
        out["error"] = (
            f"notebook finished but still missing weeks: {after.get('missing_weeks')}"
        )
    else:
        out["message"] = (
            f"Trained through {plan['target_oot_monday']}; "
            f"API can load weeks under {entry_dir.name} + {path_dir.name}"
        )

    man_fp = run_dir / f"manifest_{oot_first}_{plan['target_oot_monday']}_{stamp}.json"
    man_fp.parent.mkdir(parents=True, exist_ok=True)
    man_fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out["manifest"] = str(man_fp)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Train missing strangle entry120+path OOT weeks through the last week "
            "option data can support (rolling pipeline notebook)."
        )
    )
    ap.add_argument("--entry-dir", type=Path, default=None, help=f"default: {ENTRY_MODEL_DIR}")
    ap.add_argument("--path-dir", type=Path, default=None, help=f"default: {PATH_MODEL_DIR}")
    ap.add_argument(
        "--notebook",
        type=Path,
        default=None,
        help=f"default: {WEEKLY_PIPELINE_NOTEBOOK}",
    )
    ap.add_argument("--asof", default=None, help="As-of date YYYY-MM-DD (default: today)")
    ap.add_argument(
        "--from-monday",
        default=None,
        help="Override first OOT Monday to consider (default: first saved week)",
    )
    ap.add_argument(
        "--target-monday",
        default=None,
        help="Override prediction OOT Monday (default: last week option data can train)",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Print plan + write patched notebook; do not execute",
    )
    ap.add_argument(
        "--execute",
        action="store_true",
        help="Execute notebook (default if neither --dry-run nor --plan-only)",
    )
    ap.add_argument(
        "--plan-only",
        action="store_true",
        help="Only print JSON plan (no patch, no execute)",
    )
    ap.add_argument(
        "--require-work",
        action="store_true",
        help="Exit 2 if already up to date",
    )
    ap.add_argument(
        "--timeout-sec",
        type=int,
        default=60 * 60 * 24,
        help="Notebook timeout seconds (default 24h)",
    )
    ap.add_argument(
        "--skip-target-catchup",
        action="store_true",
        help="Do not refresh processed, target, winrate, or combine before training",
    )
    args = ap.parse_args(argv)

    entry_dir = Path(args.entry_dir or ENTRY_MODEL_DIR)
    path_dir = Path(args.path_dir or PATH_MODEL_DIR)

    if args.plan_only:
        plan = plan_backlog(
            entry_dir=entry_dir,
            path_dir=path_dir,
            asof=args.asof,
            from_monday=args.from_monday,
            target_monday=args.target_monday,
        )
        refresh = refresh_target_and_winrate(
            through=plan["data_through"],
            dry_run=True,
        )
        print(json.dumps({"plan": plan, "data_refresh": refresh}, indent=2, default=str))
        models_idle = plan["up_to_date"]
        target_idle = bool((refresh.get("target") or {}).get("up_to_date", True))
        if models_idle and target_idle and args.require_work:
            return 2
        return 0

    execute = bool(args.execute) or (not args.dry_run)
    if args.dry_run:
        execute = False

    result = run_backlog(
        entry_dir=entry_dir,
        path_dir=path_dir,
        notebook=args.notebook,
        asof=args.asof,
        from_monday=args.from_monday,
        target_monday=args.target_monday,
        execute=execute,
        dry_run=args.dry_run,
        timeout_sec=int(args.timeout_sec),
        skip_target_catchup=bool(args.skip_target_catchup),
    )
    print(json.dumps(result, indent=2, default=str))
    if result.get("skipped") and args.require_work:
        return 2
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
