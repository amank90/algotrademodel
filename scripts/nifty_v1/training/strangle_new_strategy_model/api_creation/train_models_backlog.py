"""
Standalone backlog trainer for short-strangle entry120 + path models (NOT Flask).

Checks ENTRY_MODEL_DIR ∩ PATH_MODEL_DIR for the last fully trained OOT week,
then trains every missing week through the Monday after the last completed Friday
(the prediction week), with DATA_THROUGH capped at available Friday data.

Before training (and even when models are already current):
  1) append missing TradeDates into strangle target parquet (skip if present)
  2) rebuild strangle_wing_winrate_120m.parquet

Pipeline notebook (same as weekly train / analogous to run_test_pipeline flow):
  `training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`
patched for first missing OOT Monday → prediction week, SKIP_EXISTING=True,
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
    oot_monday: pd.Timestamp, *, asof: str | None = None
) -> pd.Timestamp:
    """
    Cap feature/label data at the latest Friday available, but never before the
    target OOT Monday (notebook keeps weeks with monday <= DATA_THROUGH).
    """
    oot = pd.Timestamp(oot_monday).normalize()
    oot_fri = oot + pd.Timedelta(days=4)
    asof_ts = pd.Timestamp(asof or pd.Timestamp.today()).normalize()
    fri = last_completed_friday(asof_ts)
    through = oot_fri if oot_fri <= asof_ts else fri
    if through < oot:
        through = oot
    return through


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
) -> list[pd.Timestamp]:
    target = monday_of(target_oot)
    last = last_trained_monday(entry_dir=entry_dir, path_dir=path_dir)
    if last is None:
        return [target]
    start = last + pd.Timedelta(days=7)
    if start > target:
        return []
    out: list[pd.Timestamp] = []
    cur = start
    while cur <= target:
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
    target = (
        monday_of(target_monday)
        if target_monday
        else next_prediction_oot_monday(asof)
    )
    last = last_trained_monday(entry_dir=entry_dir, path_dir=path_dir)
    if from_monday:
        start = monday_of(from_monday)
        missing = []
        cur = start
        while cur <= target:
            if not week_is_complete(
                entry_dir=entry_dir, path_dir=path_dir, monday=cur
            ):
                missing.append(cur)
            cur = cur + pd.Timedelta(days=7)
    else:
        missing = missing_oot_mondays(
            entry_dir=entry_dir, path_dir=path_dir, target_oot=target
        )

    asof_s = str(pd.Timestamp(asof or pd.Timestamp.today()).date())
    last_fri = last_completed_friday(asof_s)
    data_through = data_through_for_oot(target, asof=asof_s)
    oot_first = missing[0] if missing else None
    return {
        "entry_model_dir": str(entry_dir),
        "path_model_dir": str(path_dir),
        "entry_group": entry_dir.name,
        "path_group": path_dir.name,
        "asof": asof_s,
        "last_completed_friday": str(last_fri.date()),
        "last_trained_monday": None if last is None else str(last.date()),
        "target_oot_monday": str(target.date()),
        "data_through": str(data_through.date()),
        "missing_weeks": [str(m.date()) for m in missing],
        "n_missing": len(missing),
        "oot_first_monday": None if oot_first is None else str(oot_first.date()),
        "up_to_date": len(missing) == 0,
        "note": (
            "target_oot_monday = Monday after last completed Friday (prediction week). "
            "data_through = OOT Friday if closed else last Friday (always >= OOT Monday). "
            "Notebook trains entry y120 + path y_exit with SKIP_EXISTING for missing weeks."
        ),
    }


def refresh_target_and_winrate(
    *,
    through: str | pd.Timestamp,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Catch up strangle target days through `through`, then rebuild wing winrate."""
    through_ts = pd.Timestamp(through).normalize()
    out: dict[str, Any] = {"through": str(through_ts.date()), "dry_run": bool(dry_run)}
    if dry_run:
        from target_winrate_lib import (
            latest_labelled_trade_date,
            processed_trade_dates_between,
        )

        latest_tgt = latest_labelled_trade_date()
        start = (
            (latest_tgt + pd.Timedelta(days=1))
            if latest_tgt is not None
            else through_ts - pd.Timedelta(days=60)
        )
        pending = (
            [
                str(d.date())
                for d in processed_trade_dates_between(start, through_ts)
                if latest_tgt is None or d > latest_tgt
            ]
            if start <= through_ts
            else []
        )
        out["target"] = {
            "latest_labelled_before": (
                None if latest_tgt is None else str(latest_tgt.date())
            ),
            "pending_trade_dates": pending,
            "n_pending": len(pending),
            "up_to_date": len(pending) == 0,
            "note": "dry-run: would label pending days only if not already in target",
        }
        out["ok"] = True
        return out

    from target_winrate_lib import catch_up_target_through

    tgt = catch_up_target_through(through_ts, rebuild_winrate=True)
    out["target"] = tgt
    out["ok"] = bool(tgt.get("ok", True))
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
            "target_winrate": "catch_up before notebook (skip existing TradeDates)",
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
            out["error"] = "target/winrate catch-up failed"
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
            "Train strangle entry120+path OOT weeks from last trained week through "
            "next prediction week (rolling pipeline notebook)."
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
        help="Override first OOT Monday to train (default: week after last complete)",
    )
    ap.add_argument(
        "--target-monday",
        default=None,
        help="Override prediction OOT Monday (default: next calendar week Monday)",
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
        help="Do not refresh strangle target/winrate before training",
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
