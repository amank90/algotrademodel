"""
Standalone backlog trainer for the short-strangle 3-model stack (NOT Flask):
entry y90 + entry y120 + path y_exit.

Trains only OOT weeks that are missing, through the prediction week that follows
the latest available option data. The previous week does not need a Friday
session (holidays), and the prediction week itself needs no data yet, so next
week's models can be trained over the weekend. A week is complete only when all
three model folders have it; complete weeks are skipped, and within an
incomplete week the notebook's SKIP_EXISTING skips any model already saved.

Before training (and even when models are already current):
  1) append NIFTY_OPTION_PROCESSED only when raw NIFTY_OPTION is ahead, and
     only for minutes newer than the processed max
  2) label processed session days that are missing from the strangle target, and
     relabel the latest labelled day (replaced only if its labels changed, e.g.
     it was first labelled from a partial day of minutes)
  3) append to the entry/path combine quarters only the target days they lack
     (plus any relabelled day); other rows are left untouched. Only days the
     training window reads are considered: from the first missing OOT Monday
     minus COMBINE_LOOKBACK_MONTHS (= notebook LOAD_START)
  4) rebuild strangle_wing_winrate_120m.parquet after new target days

Pipeline notebook (same as weekly train / analogous to run_test_pipeline flow):
  `training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`
patched for first missing OOT Monday → last data-supported week, SKIP_EXISTING=True,
writes into the ENTRY90 + ENTRY(120) + PATH rolling_6m trees.

Executors (--executor), all train the three models:
  direct     (default) notebook_train_runner.py runs the code cells in-process
  papermill  full notebook via papermill; writes executed .ipynb
  nbconvert  full notebook via jupyter nbconvert

Usage:
  python train_models_backlog.py --plan-only
  python train_models_backlog.py --dry-run
  python train_models_backlog.py
  python train_models_backlog.py --asof 2026-12-15 --execute --executor papermill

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
    ENTRY90_MODEL_DIR,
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
_ENTRY_COMBINE_PATTERN = "NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet"
_PATH_COMBINE_PATTERN = "NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{y}_Q{q}_5m.parquet"
_ENTRY_COMBINE_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
_ENTRY_COMBINE_SORT = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
_PATH_COMBINE_KEYS = ["entry_datetime", "horizon_min", "pe_strike", "ce_strike", "ExpiryDate"]
_PATH_COMBINE_SORT = ["entry_datetime", "horizon_min", "pe_strike", "ce_strike"]
# Notebook LOAD_START = OOT_FIRST_MONDAY - (TRAIN_MONTHS + 1) months, TRAIN_MONTHS = 6.
COMBINE_LOOKBACK_MONTHS = 7
EXECUTORS = ("direct", "papermill", "nbconvert")
_RUNNER = Path(__file__).resolve().parent / "notebook_train_runner.py"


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
    """OOT Monday of the week after the week holding `available_day`.

    Any session in the previous week is enough, so a Friday holiday does not block.
    """
    return monday_of(available_day) + pd.Timedelta(days=7)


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
    # Year rollover: a week can span Dec of last year and Jan of this year.
    year = bounds.get("year")
    if year is not None:
        proc = _processed_lib()
        prev_proc = proc.year_output_path(int(year) - 1)
        prev_raw = proc.options_path_for_year(int(year) - 1)
        cutoff = pd.Timestamp(year=int(year) - 1, month=12, day=1)
        for fp in (prev_proc, prev_raw if _raw_ahead(proc, int(year) - 1) else None):
            if fp is not None and fp.exists():
                series = pd.to_datetime(pd.read_parquet(fp, columns=["Datetime"])["Datetime"])
                series = series.loc[series >= cutoff]
                days.update(pd.Timestamp(d).normalize() for d in series.dt.normalize().unique())
    if through is not None:
        limit = pd.Timestamp(through).normalize()
        days = {d for d in days if d <= limit}
    return days


def _raw_ahead(proc, year: int) -> bool:
    raw_max = proc._parquet_max_datetime(proc.options_path_for_year(year))
    proc_max = proc._parquet_max_datetime(proc.year_output_path(year))
    return raw_max is not None and (proc_max is None or raw_max > proc_max)


def target_trade_dates() -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    if not _TARGET_DIR.is_dir():
        return days
    for fp in sorted(_TARGET_DIR.glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_5m.parquet")):
        days.update(_parquet_trade_dates(fp))
    return days


def week_is_complete(
    *,
    entry90_dir: Path,
    entry_dir: Path,
    path_dir: Path,
    monday: pd.Timestamp | str,
) -> bool:
    name = pd.Timestamp(monday).strftime("%Y-%m-%d")
    for root in (entry90_dir, entry_dir, path_dir):
        week_dir = root / name
        if not week_dir.is_dir():
            return False
        for fname in _MODEL_FILES:
            if not (week_dir / fname).is_file():
                return False
    return True


def _week_names(root: Path) -> set[str]:
    return {
        p.name
        for p in root.iterdir()
        if p.is_dir() and len(p.name) == 10 and p.name[4] == "-"
    }


def list_complete_weeks(
    *, entry90_dir: Path, entry_dir: Path, path_dir: Path
) -> list[pd.Timestamp]:
    weeks: list[pd.Timestamp] = []
    roots = (entry90_dir, entry_dir, path_dir)
    if not all(r.is_dir() for r in roots):
        return weeks
    names = set.intersection(*(_week_names(r) for r in roots))
    for name in sorted(names):
        try:
            mon = pd.Timestamp(name).normalize()
        except Exception:
            continue
        if mon.weekday() != 0:
            continue
        if week_is_complete(
            entry90_dir=entry90_dir, entry_dir=entry_dir, path_dir=path_dir, monday=mon
        ):
            weeks.append(mon)
    return weeks


def last_trained_monday(
    *, entry90_dir: Path, entry_dir: Path, path_dir: Path
) -> pd.Timestamp | None:
    weeks = list_complete_weeks(entry90_dir=entry90_dir, entry_dir=entry_dir, path_dir=path_dir)
    return weeks[-1] if weeks else None


def missing_oot_mondays(
    *,
    entry90_dir: Path,
    entry_dir: Path,
    path_dir: Path,
    target_oot: pd.Timestamp,
    from_monday: pd.Timestamp | None = None,
) -> list[pd.Timestamp]:
    """Incomplete OOT Mondays through target.

    A week is incomplete if any of the three model folders lacks it. The OOT
    Monday needs no option session: it may be in the future or a holiday.
    Default start is the week after the last complete week, plus any earlier
    week that only some of the three models have. Pass from_monday to fill
    older gaps.
    """
    target = monday_of(target_oot)
    complete = list_complete_weeks(entry90_dir=entry90_dir, entry_dir=entry_dir, path_dir=path_dir)
    out: set[pd.Timestamp] = set()
    if from_monday is not None:
        start = monday_of(from_monday)
    elif complete:
        start = complete[-1] + pd.Timedelta(days=7)
        done = set(complete)
        for root in (entry90_dir, entry_dir, path_dir):
            for name in _week_names(root):
                mon = pd.Timestamp(name).normalize()
                if mon.weekday() == 0 and complete[0] <= mon <= target and mon not in done:
                    out.add(mon)
    else:
        start = target
    cur = start
    while cur <= target:
        if not week_is_complete(
            entry90_dir=entry90_dir, entry_dir=entry_dir, path_dir=path_dir, monday=cur
        ):
            out.add(cur)
        cur = cur + pd.Timedelta(days=7)
    return sorted(out)


def plan_backlog(
    *,
    entry90_dir: Path,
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
    last = last_trained_monday(entry90_dir=entry90_dir, entry_dir=entry_dir, path_dir=path_dir)
    missing = missing_oot_mondays(
        entry90_dir=entry90_dir,
        entry_dir=entry_dir,
        path_dir=path_dir,
        target_oot=target,
        from_monday=None if not from_monday else monday_of(from_monday),
    )

    last_fri = last_completed_friday(asof_s)
    data_through = data_through_for_oot(
        target, asof=asof_s, available_day=available_day
    )
    train_through = training_data_through(target)
    oot_first = missing[0] if missing else None
    return {
        "entry90_model_dir": str(entry90_dir),
        "entry_model_dir": str(entry_dir),
        "path_model_dir": str(path_dir),
        "entry90_group": entry90_dir.name,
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
        "data_note": (
            f"latest option session {available_day.date()} is before {train_through.date()} "
            "(holiday or data not loaded yet)"
            if available_day is not None and available_day < train_through
            else None
        ),
        "note": (
            "target_oot_monday is the earlier of the calendar prediction Monday "
            "and the Monday after the week holding the latest option data. "
            "missing_weeks are Mondays where any of entry y90 / entry y120 / path "
            "lacks the week; complete weeks are not rebuilt. "
            "data_through is capped at the latest available option session. "
            "Notebook trains entry y90 + entry y120 + path y_exit with SKIP_EXISTING."
        ),
    }


def _quarter_of(d: pd.Timestamp) -> tuple[int, int]:
    return int(d.year), int((d.month - 1) // 3 + 1)


def combine_since_for(oot_monday: pd.Timestamp | str | None) -> pd.Timestamp | None:
    """First day the rolling notebook loads for this OOT Monday (its LOAD_START)."""
    if oot_monday is None:
        return None
    return (
        pd.Timestamp(oot_monday).normalize() - pd.DateOffset(months=COMBINE_LOOKBACK_MONTHS)
    ).normalize()


def _stale_combine_quarters(
    *,
    combine_dir: Path,
    pattern: str,
    through: pd.Timestamp,
    since: pd.Timestamp | None = None,
    target_days: set[pd.Timestamp] | None = None,
    force_days: set[pd.Timestamp] | None = None,
) -> list[dict[str, Any]]:
    """Per quarter: target days in [since, through] the combine file lacks, plus `force_days`."""
    days = target_days if target_days is not None else target_trade_dates()
    lo = None if since is None else pd.Timestamp(since).normalize()
    want_all = {d for d in days if d <= through and (lo is None or d >= lo)}
    forced = {d for d in (force_days or set()) if d in want_all}
    stale: list[dict[str, Any]] = []
    for year, quarter in sorted({_quarter_of(d) for d in want_all}):
        want = {d for d in want_all if _quarter_of(d) == (year, quarter)}
        fp = combine_dir / pattern.format(y=year, q=quarter)
        have = _parquet_trade_dates(fp)
        missing = sorted((want - have) | (want & forced))
        if missing:
            stale.append(
                {
                    "year": year,
                    "quarter": quarter,
                    "path": str(fp),
                    "file_exists": fp.exists(),
                    "n_missing_days": len(missing),
                    "missing_days": [str(d.date()) for d in missing],
                }
            )
    return stale


def _days_with_prior_session(
    missing: list[pd.Timestamp], quarter_days: set[pd.Timestamp]
) -> list[pd.Timestamp]:
    """Missing days plus the quarter session before the first one.

    prior_eod features look up the previous session's 15:30 print; building that
    session alongside keeps values identical to a full-quarter build even after
    long holiday gaps (the option-tape loader only pads 4 calendar days).
    """
    first = min(missing)
    prior = [d for d in quarter_days if d < first]
    return sorted(set(missing) | ({max(prior)} if prior else set()))


def _write_parquet_atomic(df: pd.DataFrame, fp: Path) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(fp.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(fp)


def _append_quarter_days(
    *,
    label: str,
    build: Any,
    fp: Path,
    keys: list[str],
    sort_cols: list[str],
    missing: list[pd.Timestamp],
    quarter_days: set[pd.Timestamp],
) -> dict[str, Any]:
    """Build features for `missing` days only and merge them into the quarter file."""
    build_days = _days_with_prior_session(missing, quarter_days)
    print(f"{label}: building {len(missing)} day(s) (+{len(build_days) - len(missing)} prior) -> {fp.name}")
    df = build(only_days=build_days)
    res: dict[str, Any] = {"path": str(fp), "n_days": len(missing)}
    if df is None or df.empty:
        res.update(appended_rows=0, note="no feature rows built for these days")
        return res
    df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    new = df.loc[df["TradeDate"].isin(set(missing))]
    if fp.exists():
        old = pd.read_parquet(fp)
        if set(old.columns) != set(new.columns):
            print(f"{label}: column set changed vs {fp.name} — rebuilding whole quarter")
            full = build(only_days=None)
            _write_parquet_atomic(full, fp)
            res.update(mode="full_quarter_rebuild", rows_after=int(len(full)))
            return res
        old_td = pd.to_datetime(old["TradeDate"]).dt.normalize()
        replaced = int(old_td.isin(set(missing)).sum())
        merged = pd.concat([old.loc[~old_td.isin(set(missing))], new[old.columns]], ignore_index=True)
        res.update(mode="append_days", replaced_rows=replaced)
    else:
        merged = new
        res.update(mode="create_quarter")
    merged = merged.drop_duplicates(keys, keep="last").sort_values(sort_cols).reset_index(drop=True)
    _write_parquet_atomic(merged, fp)
    res.update(appended_rows=int(len(new)), rows_after=int(len(merged)))
    print(f"  {label}: +{len(new):,} rows -> {fp.name} ({len(merged):,} rows)")
    return res


def _append_combine_days(stale_entry: list[dict], stale_path: list[dict]) -> dict[str, Any]:
    """Append only missing target days to the entry/path combine quarters."""
    _ensure_path(_FEATURE_DIR)
    import combine_lean_0945_1315_5m_lib as fwd  # noqa: WPS433
    import combine_lean_path_hourly_0945_1400_5m_lib as path_lib  # noqa: WPS433

    all_target = target_trade_dates()
    years = sorted({int(d.year) for d in all_target})
    print("Loading VIX for combine catch-up...")
    vix = fwd.load_vix(REPO_DIR)
    results: list[dict[str, Any]] = []
    catalogs: list[str] = []
    if stale_entry:
        print("Building trend + S/R (entry window)...")
        trend = fwd.build_trend_sr(REPO_DIR)
        print("Loading entry wing winrate...")
        winrate = fwd.build_winrate_table(REPO_DIR, years)
        for row in stale_entry:
            year, quarter = int(row["year"]), int(row["quarter"])
            missing = [pd.Timestamp(d) for d in row["missing_days"]]
            results.append(
                _append_quarter_days(
                    label=f"entry {year} Q{quarter}",
                    build=lambda only_days, y=year, q=quarter: fwd.build_quarter(
                        REPO_DIR, y, q, vix=vix, trend=trend, winrate=winrate, only_days=only_days
                    ),
                    fp=_ENTRY_COMBINE_DIR / _ENTRY_COMBINE_PATTERN.format(y=year, q=quarter),
                    keys=_ENTRY_COMBINE_KEYS,
                    sort_cols=_ENTRY_COMBINE_SORT,
                    missing=missing,
                    quarter_days={d for d in all_target if _quarter_of(d) == (year, quarter)},
                )
            )
        if not (_ENTRY_COMBINE_DIR / "SIGNAL_GROUPS.json").is_file():
            catalogs.append(str(fwd.write_catalog(REPO_DIR)))
    if stale_path:
        window_globals = ("ENTRY_START", "ENTRY_END", "TAPE_END_MIN", "SIGNAL_INTERVAL_MIN")
        saved = {name: getattr(fwd, name) for name in window_globals}
        try:
            # Path features run through 14:15; trend must be built after widening the base window.
            path_lib._configure_base_feature_window()
            print("Building trend + S/R (path window)...")
            trend_path = fwd.build_trend_sr(REPO_DIR)
            print("Loading path wing winrate...")
            winrate_path = path_lib.build_winrate_table_path(REPO_DIR, years)
            for row in stale_path:
                year, quarter = int(row["year"]), int(row["quarter"])
                missing = [pd.Timestamp(d) for d in row["missing_days"]]
                results.append(
                    _append_quarter_days(
                        label=f"path {year} Q{quarter}",
                        build=lambda only_days, y=year, q=quarter: path_lib.build_quarter(
                            REPO_DIR,
                            y,
                            q,
                            vix=vix,
                            trend=trend_path,
                            winrate=winrate_path,
                            only_days=only_days,
                        ),
                        fp=_PATH_COMBINE_DIR / _PATH_COMBINE_PATTERN.format(y=year, q=quarter),
                        keys=_PATH_COMBINE_KEYS,
                        sort_cols=_PATH_COMBINE_SORT,
                        missing=missing,
                        quarter_days={d for d in all_target if _quarter_of(d) == (year, quarter)},
                    )
                )
            if not (_PATH_COMBINE_DIR / "SIGNAL_GROUPS.json").is_file():
                catalogs.append(str(path_lib.write_catalog(REPO_DIR)))
        finally:
            for name, value in saved.items():
                setattr(fwd, name, value)
    return {
        "ok": True,
        "quarters": results,
        "n_wrote": sum(1 for r in results if r.get("rows_after") is not None),
        "catalogs_written": catalogs,
    }


def _combine_window_summary(
    *,
    target_days: set[pd.Timestamp],
    through: pd.Timestamp,
    since: pd.Timestamp | None,
    force_days: set[pd.Timestamp],
) -> dict[str, Any]:
    entry = _stale_combine_quarters(
        combine_dir=_ENTRY_COMBINE_DIR,
        pattern=_ENTRY_COMBINE_PATTERN,
        through=through,
        since=since,
        target_days=target_days,
        force_days=force_days,
    )
    path = _stale_combine_quarters(
        combine_dir=_PATH_COMBINE_DIR,
        pattern=_PATH_COMBINE_PATTERN,
        through=through,
        since=since,
        target_days=target_days,
        force_days=force_days,
    )
    return {"entry": entry, "path": path}


def _quarter_rows(stale: list[dict]) -> list[dict[str, Any]]:
    return [
        {
            "year": r["year"],
            "quarter": r["quarter"],
            "file_exists": r["file_exists"],
            "n_missing_days": r["n_missing_days"],
            "first_missing": r["missing_days"][0],
            "last_missing": r["missing_days"][-1],
        }
        for r in stale
    ]


def plan_combine_since(plan: dict[str, Any]) -> str:
    """Combine window start: LOAD_START of the first week to train (or the next weekly train)."""
    first = plan.get("oot_first_monday") or plan.get("target_oot_monday")
    since = combine_since_for(first)
    return str(since.date())


def refresh_target_and_winrate(
    *,
    through: str | pd.Timestamp,
    dry_run: bool = False,
    combine_since: str | pd.Timestamp | None = None,
) -> dict[str, Any]:
    """
    Catch up processed minutes if raw is ahead, label missing target days,
    relabel the latest labelled day if its labels changed, then append only the
    missing (or relabelled) days in [combine_since, through] to the combine quarters.
    """
    through_ts = pd.Timestamp(through).normalize()
    since_ts = None if combine_since is None else pd.Timestamp(combine_since).normalize()
    bounds = option_data_bounds()
    out: dict[str, Any] = {
        "through": str(through_ts.date()),
        "combine_since": None if since_ts is None else str(since_ts.date()),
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
    recheck = max((d for d in labelled if d <= through_ts and d in sessions), default=None)
    out["target"] = {
        "pending_trade_dates": [str(d.date()) for d in pending_target],
        "n_pending": len(pending_target),
        "recheck_latest_labelled_day": None if recheck is None else str(recheck.date()),
        "up_to_date": len(pending_target) == 0,
        "note": (
            "label processed session days missing from target; relabel the latest "
            "labelled day and replace it only if its labels changed (partial day)"
        ),
    }

    if dry_run:
        # Projected: pending days will be labelled; a relabel cannot be known without running it.
        stale = _combine_window_summary(
            target_days=labelled | set(pending_target),
            through=through_ts,
            since=since_ts,
            force_days=set(),
        )
        n_entry = sum(r["n_missing_days"] for r in stale["entry"])
        n_path = sum(r["n_missing_days"] for r in stale["path"])
        out["combine"] = {
            "entry_quarters": _quarter_rows(stale["entry"]),
            "path_quarters": _quarter_rows(stale["path"]),
            "n_entry_missing_days": n_entry,
            "n_path_missing_days": n_path,
            "up_to_date": n_entry == 0 and n_path == 0,
            "note": (
                "append only the missing days to each quarter file (existing rows untouched); "
                "days before combine_since are not needed by the training window"
            ),
        }
        out["ok"] = True
        return out

    proc_lib = _processed_lib()
    year = bounds.get("year")
    if year is not None and _raw_ahead(proc_lib, int(year) - 1):
        prev = proc_lib.update_processed_latest_year(year=int(year) - 1)
        out["processed_prev_year"] = prev
        if not prev.get("ok", True):
            out["ok"] = False
            return out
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
    recheck = max((d for d in labelled if d <= through_ts and d in sessions), default=None)
    work = ([(recheck, True)] if recheck is not None else []) + [(d, False) for d in pending_target]
    relabelled: set[pd.Timestamp] = set()
    for day, refill in work:
        day_res = update_target_for_day(trade_date=day, refill_existing=refill)
        entry = {
            "trade_date": str(day.date()),
            "wrote": bool(day_res.get("wrote")),
            "skipped": bool(day_res.get("skipped")),
            "mode": day_res.get("mode"),
            "note": day_res.get("note"),
            "labelled_rows": day_res.get("labelled_rows", 0),
        }
        if refill:
            entry["rows_before"] = day_res.get("rows_before")
        if not day_res.get("ok", True):
            failed_days.append(entry)
        elif day_res.get("wrote"):
            wrote_days.append(entry)
            if refill:
                relabelled.add(day)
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
        "relabelled_days": [str(d.date()) for d in sorted(relabelled)],
        "up_to_date": target_ok,
    }
    if wrote_days:
        target_out["wing_winrate"] = rebuild_wing_winrate_table()
    out["target"] = target_out
    if not target_ok:
        out["ok"] = False
        return out

    stale = _combine_window_summary(
        target_days=target_trade_dates(),
        through=through_ts,
        since=since_ts,
        force_days=relabelled,
    )
    if stale["entry"] or stale["path"]:
        comb = _append_combine_days(stale["entry"], stale["path"])
    else:
        comb = {
            "ok": True,
            "skipped": True,
            "n_wrote": 0,
            "note": "entry and path combine already cover target days in the window — no write",
        }
    comb["stale_entry_quarters"] = _quarter_rows(stale["entry"])
    comb["stale_path_quarters"] = _quarter_rows(stale["path"])
    out["combine"] = comb
    out["ok"] = bool(comb.get("ok", True))
    return out


def prepare_backlog_notebook(
    *,
    source_nb: Path,
    dest_nb: Path,
    oot_first_monday: str,
    data_through: str,
    oot_mondays: list[str] | None = None,
) -> dict[str, Any]:
    """Patch rolling entry90+entry120+path notebook for backlog catch-up into API model dirs."""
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
        if oot_mondays and "CFGPATH = " in new_src:
            new_src = (
                new_src.rstrip("\n")
                + "\n\n# backlog: train these OOT Mondays even without data in that week\n"
                + f"BACKLOG_OOT_MONDAYS = {list(oot_mondays)!r}\n"
                + "for _cfg in (CFG90, CFG120, CFGPATH):\n"
                + "    _cfg.oot_mondays = BACKLOG_OOT_MONDAYS\n"
            )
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
            "target_winrate": (
                "label processed days missing from target; relabel latest labelled day "
                "only if its labels changed"
            ),
            "combine": "append only missing/relabelled days within the training load window",
            "models": "SKIP_EXISTING=True (entry y90 + entry y120 + path y_exit)",
            "output": (
                "data/models/v1/nifty/"
                "strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_6m/YYYY-MM-DD/ "
                "+ strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m/YYYY-MM-DD/ "
                "+ strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m/YYYY-MM-DD/"
            ),
        },
    }


def _executor_cmd(
    executor: str,
    *,
    patched_nb: Path,
    out_nb: Path,
    timeout_sec: int,
    cwd: Path,
    entry90_dir: Path,
    entry_dir: Path,
    path_dir: Path,
) -> list[str]:
    if executor == "direct":
        return [
            sys.executable,
            "-u",
            str(_RUNNER),
            "--notebook",
            str(patched_nb),
            "--cwd",
            str(cwd),
            "--include-90m",
            "--expect-entry90-dir",
            str(entry90_dir),
            "--expect-entry-dir",
            str(entry_dir),
            "--expect-path-dir",
            str(path_dir),
        ]
    if executor == "papermill":
        return [
            sys.executable,
            "-m",
            "papermill",
            str(patched_nb),
            str(out_nb),
            "--cwd",
            str(cwd),
            "--log-output",
        ]
    if executor == "nbconvert":
        return [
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
    raise ValueError(f"unknown executor {executor!r}; choose from {EXECUTORS}")


def _tail(fp: Path, n_chars: int = 4000) -> str:
    try:
        with fp.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(0, size - n_chars))
            return fh.read().decode("utf-8", errors="replace")
    except OSError:
        return ""


def run_notebook(
    *,
    patched_nb: Path,
    out_nb: Path,
    timeout_sec: int,
    cwd: Path,
    executor: str = "direct",
    entry90_dir: Path | None = None,
    entry_dir: Path | None = None,
    path_dir: Path | None = None,
) -> dict[str, Any]:
    """Execute the patched notebook; stdout/stderr stream to <out_nb>.log."""
    cmd = _executor_cmd(
        executor,
        patched_nb=patched_nb,
        out_nb=out_nb,
        timeout_sec=timeout_sec,
        cwd=cwd,
        entry90_dir=Path(entry90_dir or ENTRY90_MODEL_DIR),
        entry_dir=Path(entry_dir or ENTRY_MODEL_DIR),
        path_dir=Path(path_dir or PATH_MODEL_DIR),
    )
    log_fp = out_nb.with_suffix(".log")
    result: dict[str, Any] = {
        "executor": executor,
        "cmd": cmd,
        "executed": False,
        "log": str(log_fp),
    }
    try:
        log_fp.parent.mkdir(parents=True, exist_ok=True)
        with log_fp.open("w", encoding="utf-8") as log:
            proc = subprocess.run(
                cmd,
                cwd=str(cwd),
                stdout=log,
                stderr=subprocess.STDOUT,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        result["returncode"] = proc.returncode
        result["executed"] = proc.returncode == 0
        result["log_tail"] = _tail(log_fp)
        if executor != "direct":
            result["output_notebook"] = str(out_nb)
    except subprocess.TimeoutExpired:
        result["log_tail"] = _tail(log_fp)
        result["error"] = f"notebook timed out after {timeout_sec}s"
    except FileNotFoundError as e:
        result["error"] = f"executor missing ({e}). Install papermill or jupyter."
    except Exception as e:
        result["error"] = str(e)
        result["traceback"] = traceback.format_exc()
    return result


def run_backlog(
    *,
    entry90_dir: Path | None = None,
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
    executor: str = "direct",
    combine_since: str | None = None,
    pre_train_check: Any = None,
) -> dict[str, Any]:
    entry90_dir = Path(entry90_dir or ENTRY90_MODEL_DIR)
    entry_dir = Path(entry_dir or ENTRY_MODEL_DIR)
    path_dir = Path(path_dir or PATH_MODEL_DIR)
    notebook = Path(notebook or WEEKLY_PIPELINE_NOTEBOOK)
    plan = plan_backlog(
        entry90_dir=entry90_dir,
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
        "executor": executor,
        "plan": plan,
    }

    if not skip_target_catchup:
        data_refresh = refresh_target_and_winrate(
            through=plan["data_through"],
            dry_run=bool(dry_run) or not execute,
            combine_since=combine_since or plan_combine_since(plan),
        )
        out["data_refresh"] = data_refresh
        if not data_refresh.get("ok", True) and execute and not dry_run:
            out["ok"] = False
            out["error"] = "processed/target/combine catch-up failed"
            return out

    if pre_train_check is not None and execute and not dry_run:
        check = pre_train_check(plan)
        out["pre_train_check"] = check
        if not check.get("ok"):
            out["ok"] = False
            out["error"] = check.get("error") or "pre-train data check failed"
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
        oot_mondays=plan["missing_weeks"],
    )
    out["patch"] = patch_info
    if patch_info.get("missing_assigns"):
        out["warning"] = f"unpatched assigns: {patch_info['missing_assigns']}"

    if dry_run or not execute:
        out["message"] = (
            f"Would train {plan['n_missing']} week(s) "
            f"{plan['missing_weeks'][0]} .. {plan['missing_weeks'][-1]} "
            f"into entry90={entry90_dir.name} + entry={entry_dir.name} + path={path_dir.name}."
        )
        out["patched_notebook"] = str(patched)
        return out

    print(f"Training {plan['n_missing']} week(s) with executor={executor} ...", flush=True)
    nb_result = run_notebook(
        patched_nb=patched,
        out_nb=executed_nb,
        timeout_sec=timeout_sec,
        cwd=REPO_DIR,
        executor=executor,
        entry90_dir=entry90_dir,
        entry_dir=entry_dir,
        path_dir=path_dir,
    )
    out["notebook_result"] = nb_result
    out["finished_at"] = datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")

    after = plan_backlog(
        entry90_dir=entry90_dir,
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
            f"API can load weeks under {entry90_dir.name} + {entry_dir.name} + {path_dir.name}"
        )

    man_fp = run_dir / f"manifest_{oot_first}_{plan['target_oot_monday']}_{stamp}.json"
    man_fp.parent.mkdir(parents=True, exist_ok=True)
    man_fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out["manifest"] = str(man_fp)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Train missing strangle entry90+entry120+path OOT weeks through the last week "
            "option data can support (rolling pipeline notebook)."
        )
    )
    ap.add_argument("--entry90-dir", type=Path, default=None, help=f"default: {ENTRY90_MODEL_DIR}")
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
        help="Override first OOT Monday to consider (default: week after last saved week)",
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
    ap.add_argument(
        "--executor",
        choices=EXECUTORS,
        default="direct",
        help="direct = in-process cell runner (default); papermill / nbconvert = full notebook",
    )
    ap.add_argument(
        "--include-90m",
        action="store_true",
        help="no-op, kept for old invocations: entry y90 is always trained",
    )
    ap.add_argument(
        "--combine-since",
        default=None,
        help=(
            "Earliest day to append into combine (default: first missing OOT Monday "
            f"minus {COMBINE_LOOKBACK_MONTHS} months = notebook LOAD_START)"
        ),
    )
    args = ap.parse_args(argv)

    entry90_dir = Path(args.entry90_dir or ENTRY90_MODEL_DIR)
    entry_dir = Path(args.entry_dir or ENTRY_MODEL_DIR)
    path_dir = Path(args.path_dir or PATH_MODEL_DIR)

    if args.plan_only:
        plan = plan_backlog(
            entry90_dir=entry90_dir,
            entry_dir=entry_dir,
            path_dir=path_dir,
            asof=args.asof,
            from_monday=args.from_monday,
            target_monday=args.target_monday,
        )
        refresh = refresh_target_and_winrate(
            through=plan["data_through"],
            dry_run=True,
            combine_since=args.combine_since or plan_combine_since(plan),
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
        entry90_dir=entry90_dir,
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
        executor=args.executor,
        combine_since=args.combine_since,
    )
    print(json.dumps(result, indent=2, default=str))
    if result.get("skipped") and args.require_work:
        return 2
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
