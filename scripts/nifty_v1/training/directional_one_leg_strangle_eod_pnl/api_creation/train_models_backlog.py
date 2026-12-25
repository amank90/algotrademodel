"""
Standalone backlog trainer for one-leg buy-next models (NOT a Flask route).

Checks MODEL_DIR (API-serving rolling tree) for the last fully trained OOT week,
then trains every missing week through the Monday after the last completed Friday
(the prediction week), with DATA_THROUGH capped at available Friday data.

Before training (and even when models are already current):
  1) append raw → NIFTY_OPTION_PROCESSED if behind
  2) append only missing target minutes through the Friday before the
     prediction Monday (the last day training labels need)
  3) append only missing combine minutes through that same Friday

Pipeline: same notebook as weekly train
  `pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb`
patched to reuse existing target/combine files, refresh joined cache,
and write models into the API MODEL_DIR. Full-year target/combine rebuilds
are not used on this path.

Usage:
  python train_models_backlog.py --dry-run
  python train_models_backlog.py
  python train_models_backlog.py --asof 2026-12-15 --execute
  python train_models_backlog.py --model-dir ... --notebook ...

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

from config import HORIZONS, MODEL_DIR, REPO_DIR, WEEKLY_PIPELINE_NOTEBOOK
from weekly_train_job import _replace_assign

# Horizons that must exist for a week to count as trained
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
    """
    OOT Monday to train for next predictions, given Friday data on disk.

    After Friday F closes, the prediction week is Monday F+3.
    Example: asof Tue 2026-12-15 → last Friday 2026-12-12 → OOT Monday 2026-12-15.
    """
    fri = last_completed_friday(asof)
    return fri + pd.Timedelta(days=3)


def training_data_through(oot_monday: pd.Timestamp | str) -> pd.Timestamp:
    """Last session day whose labels and features are required to train `oot_monday`.

    Rolling train_end is the Friday before the OOT Monday.
    """
    return pd.Timestamp(oot_monday).normalize() - pd.Timedelta(days=3)


def data_through_for_oot(
    oot_monday: pd.Timestamp, *, asof: str | None = None
) -> pd.Timestamp:
    """
    Cap feature/label data at the latest Friday available, but never before the
    target OOT Monday (notebook keeps weeks with monday <= DATA_THROUGH).
    Prefer OOT week's Friday when that Friday is already in the past.
    """
    oot = pd.Timestamp(oot_monday).normalize()
    oot_fri = oot + pd.Timedelta(days=4)
    asof_ts = pd.Timestamp(asof or pd.Timestamp.today()).normalize()
    fri = last_completed_friday(asof_ts)
    # Prefer OOT Friday if already closed; else last closed Friday; always >= OOT Mon
    through = oot_fri if oot_fri <= asof_ts else fri
    if through < oot:
        through = oot
    return through


def week_is_complete(week_dir: Path, horizons: tuple[str, ...] = HORIZONS) -> bool:
    if not week_dir.is_dir():
        return False
    for h in horizons:
        hd = week_dir / h
        if not hd.is_dir():
            return False
        for name in _MODEL_FILES:
            if not (hd / name).is_file():
                return False
    return True


def list_complete_weeks(model_dir: Path) -> list[pd.Timestamp]:
    weeks: list[pd.Timestamp] = []
    if not model_dir.is_dir():
        return weeks
    for p in model_dir.iterdir():
        if not p.is_dir():
            continue
        if not (len(p.name) == 10 and p.name[4] == "-" and p.name[7] == "-"):
            continue
        try:
            mon = pd.Timestamp(p.name).normalize()
        except Exception:
            continue
        if mon.weekday() != 0:
            continue
        if week_is_complete(p):
            weeks.append(mon)
    return sorted(weeks)


def last_trained_monday(model_dir: Path) -> pd.Timestamp | None:
    weeks = list_complete_weeks(model_dir)
    return weeks[-1] if weeks else None


def missing_oot_mondays(
    *,
    model_dir: Path,
    target_oot: pd.Timestamp,
) -> list[pd.Timestamp]:
    """Mondays strictly after last complete week, through target_oot inclusive."""
    target = monday_of(target_oot)
    last = last_trained_monday(model_dir)
    if last is None:
        # No history: only train the target week (caller can override with --from-monday)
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
    model_dir: Path,
    asof: str | None = None,
    from_monday: str | None = None,
    target_monday: str | None = None,
) -> dict[str, Any]:
    target = (
        monday_of(target_monday)
        if target_monday
        else next_prediction_oot_monday(asof)
    )
    last = last_trained_monday(model_dir)
    if from_monday:
        start = monday_of(from_monday)
        missing = []
        cur = start
        while cur <= target:
            if not week_is_complete(model_dir / cur.strftime("%Y-%m-%d")):
                missing.append(cur)
            cur = cur + pd.Timedelta(days=7)
    else:
        missing = missing_oot_mondays(model_dir=model_dir, target_oot=target)

    asof_s = str(pd.Timestamp(asof or pd.Timestamp.today()).date())
    last_fri = last_completed_friday(asof_s)
    data_through = data_through_for_oot(target, asof=asof_s)
    train_through = training_data_through(target)
    oot_first = missing[0] if missing else None
    return {
        "model_dir": str(model_dir),
        "model_group": model_dir.name,
        "asof": asof_s,
        "last_completed_friday": str(last_fri.date()),
        "last_trained_monday": None if last is None else str(last.date()),
        "target_oot_monday": str(target.date()),
        "data_through": str(data_through.date()),
        "training_through": str(train_through.date()),
        "missing_weeks": [str(m.date()) for m in missing],
        "n_missing": len(missing),
        "oot_first_monday": None if oot_first is None else str(oot_first.date()),
        "up_to_date": len(missing) == 0,
        "note": (
            "target_oot_monday = Monday after last completed Friday (prediction week). "
            "data_through = OOT Friday if closed else last Friday (always >= OOT Monday). "
            "training_through = Friday before the prediction Monday. "
            "Target and combine append only missing minutes through training_through. "
            "Notebook reuses those files and trains missing weeks only."
        ),
    }


def refresh_processed_and_target(
    *,
    through: str | pd.Timestamp,
    dry_run: bool = False,
) -> dict[str, Any]:
    """
    Catch up PROCESSED from raw, then append only missing target and combine
    minutes through `through` (the Friday training labels need).

    Independent of Flask EOD_* flags (standalone backlog path).
    Existing target/combine rows are left unchanged.
    """
    through_ts = pd.Timestamp(through).normalize()
    out: dict[str, Any] = {
        "through": str(through_ts.date()),
        "dry_run": bool(dry_run),
    }
    if dry_run:
        from target_one_leg_lib import (
            latest_labelled_trade_date,
            latest_processed_trade_date,
            processed_trade_dates_between,
        )

        latest_tgt = latest_labelled_trade_date()
        latest_proc = latest_processed_trade_date()
        if latest_tgt is not None and latest_tgt > through_ts:
            pending = []
        else:
            start = latest_tgt if latest_tgt is not None else through_ts - pd.Timedelta(days=60)
            missing = (
                processed_trade_dates_between(start, through_ts)
                if start <= through_ts
                else []
            )
            pending = [str(d.date()) for d in missing if latest_tgt is None or d > latest_tgt]
        out["processed"] = {
            "latest_processed_trade_date": (
                None if latest_proc is None else str(latest_proc.date())
            ),
            "note": "dry-run: would call update_processed_latest_year if raw newer",
        }
        out["target"] = {
            "latest_labelled_before": (
                None if latest_tgt is None else str(latest_tgt.date())
            ),
            "pending_trade_dates": pending,
            "n_pending": len(pending),
            "up_to_date": len(pending) == 0,
            "note": (
                "dry-run: would label pending days/minutes only through training_through"
            ),
        }
        feat_dir = REPO_DIR / "algotrademodel" / "scripts" / "nifty_v1" / "training" / "directional_one_leg_strangle_eod_pnl" / "features"
        if str(feat_dir) not in sys.path:
            sys.path.insert(0, str(feat_dir))
        from combine_one_leg_0945_1400_next_nearest_lib import (
            latest_combine_datetime,
            missing_combine_target_rows,
        )

        latest_comb = latest_combine_datetime(REPO_DIR)
        missing_comb = missing_combine_target_rows(REPO_DIR, through_ts)
        out["combine"] = {
            "latest_combine_before": None if latest_comb is None else str(latest_comb),
            "n_pending_rows": int(len(missing_comb)),
            "up_to_date": bool(missing_comb.empty),
            "note": "dry-run: would append missing combine minutes only through training_through",
        }
        out["ok"] = True
        return out

    from processed_options_lib import update_processed_latest_year
    from target_one_leg_lib import catch_up_target_through

    proc = update_processed_latest_year()
    tgt = catch_up_target_through(through_ts)
    feat_dir = REPO_DIR / "algotrademodel" / "scripts" / "nifty_v1" / "training" / "directional_one_leg_strangle_eod_pnl" / "features"
    if str(feat_dir) not in sys.path:
        sys.path.insert(0, str(feat_dir))
    from combine_one_leg_0945_1400_next_nearest_lib import catch_up_combine_through

    comb = catch_up_combine_through(through_ts, repo=REPO_DIR)
    out["processed"] = proc
    out["target"] = tgt
    out["combine"] = comb
    out["ok"] = (
        bool(proc.get("ok", True))
        and bool(tgt.get("ok", True))
        and bool(comb.get("ok", True))
    )
    return out


def prepare_backlog_notebook(
    *,
    source_nb: Path,
    dest_nb: Path,
    oot_first_monday: str,
    data_through: str,
    model_group: str,
    clear_joined_cache: bool = True,
) -> dict[str, Any]:
    """
    Patch pipeline notebook for backlog catch-up from raw/PROCESSED into model_group.
    """
    nb = json.loads(source_nb.read_text(encoding="utf-8"))
    monday = pd.Timestamp(oot_first_monday).normalize()
    through = pd.Timestamp(data_through).normalize()
    year = int(through.year)
    years_expr = f"[{year - 1}, {year}]  # backlog: lookback years already on disk"

    replacements = {
        "FORCE_REBUILD": "False  # backlog: reuse target; missing minutes appended before train",
        "COMBINE_SKIP_EXISTING": "True  # backlog: reuse combine; missing minutes appended before train",
        "REBUILD_JOINED_CACHE": "True  # backlog: never reuse stale joined feature cache",
        "SKIP_EXISTING": "True  # skip already-saved weeks; train missing only",
        "RESTART_FROM_BEGINNING": "False",
        "INCLUDE_LAST_WEEK_AS_OOT": "True",
        "OOT_FIRST_MONDAY": f'pd.Timestamp("{monday.date()}")  # backlog first missing OOT',
        "DATA_THROUGH": f'pd.Timestamp("{through.date()}")  # through prediction-week Friday',
        "YEARS": years_expr,
        "FEATURE_YEARS": years_expr,
        "MODEL_GROUP": f'"{model_group}"  # API-serving rolling tree',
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

    cache_dir = REPO_DIR / "data" / "models" / "v1" / "nifty" / model_group
    removed_caches: list[str] = []
    if clear_joined_cache:
        for name in (
            "_cache_joined_buy_next_0945_1400_f32.parquet",
            "_cache_joined_buy_next_0945_1400_f32.rebuild.parquet",
        ):
            fp = cache_dir / name
            if fp.is_file():
                fp.unlink()
                removed_caches.append(str(fp))

    return {
        "patched_notebook": str(dest_nb),
        "oot_first_monday": str(monday.date()),
        "data_through": str(through.date()),
        "model_group": model_group,
        "assignments_touched": touched,
        "removed_joined_caches": removed_caches,
        "from_raw_policy": {
            "target": "FORCE_REBUILD=False (missing minutes appended before notebook)",
            "combine": "COMBINE_SKIP_EXISTING=True (missing minutes appended before notebook)",
            "joined_cache": "deleted + REBUILD_JOINED_CACHE=True",
            "models": "SKIP_EXISTING=True (train missing OOT weeks only)",
            "output": f"data/models/v1/nifty/{model_group}/YYYY-MM-DD/{{10m,15m,20m,30m}}/",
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
    model_dir: Path | None = None,
    notebook: Path | None = None,
    asof: str | None = None,
    from_monday: str | None = None,
    target_monday: str | None = None,
    execute: bool = True,
    dry_run: bool = False,
    timeout_sec: int = 60 * 60 * 12,
    skip_target_catchup: bool = False,
) -> dict[str, Any]:
    model_dir = Path(model_dir or MODEL_DIR)
    notebook = Path(notebook or WEEKLY_PIPELINE_NOTEBOOK)
    plan = plan_backlog(
        model_dir=model_dir,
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

    # Always catch up PROCESSED + target through data_through (even if models current)
    if not skip_target_catchup:
        data_refresh = refresh_processed_and_target(
            through=plan["training_through"],
            dry_run=bool(dry_run) or not execute,
        )
        out["data_refresh"] = data_refresh
        if not data_refresh.get("ok", True) and execute and not dry_run:
            out["ok"] = False
            out["error"] = "PROCESSED/target catch-up failed"
            return out

    if plan["up_to_date"]:
        out["skipped"] = True
        tgt = (out.get("data_refresh") or {}).get("target") or {}
        n_wrote = int(tgt.get("n_wrote") or tgt.get("n_pending") or 0)
        if n_wrote:
            out["message"] = (
                f"Models already through {plan['target_oot_monday']}; "
                f"target catch-up wrote/pending {n_wrote} day(s) "
                f"through {plan['training_through']}."
            )
        else:
            out["message"] = (
                f"Models already through {plan['target_oot_monday']} "
                f"(last trained {plan['last_trained_monday']}); "
                f"target also current through {plan['training_through']}."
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
    model_group = plan["model_group"]
    assert oot_first is not None

    run_dir = model_dir / "_backlog_train_runs"
    stamp = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")
    patched = run_dir / f"backlog_{oot_first}_{plan['target_oot_monday']}_{stamp}.input.ipynb"
    executed_nb = run_dir / f"backlog_{oot_first}_{plan['target_oot_monday']}_{stamp}.ipynb"

    patch_info = prepare_backlog_notebook(
        source_nb=notebook,
        dest_nb=patched,
        oot_first_monday=oot_first,
        data_through=data_through,
        model_group=model_group,
        clear_joined_cache=bool(execute) and not dry_run,
    )
    out["patch"] = patch_info

    if dry_run or not execute:
        out["message"] = (
            f"Would train {plan['n_missing']} week(s) "
            f"{plan['missing_weeks'][0]} .. {plan['missing_weeks'][-1]} "
            f"into {model_dir} (missing-minute target/combine catch-up + train)."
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

    # Re-scan what is still missing
    after = plan_backlog(
        model_dir=model_dir,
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
            f"API can load weeks under {model_dir}"
        )

    man_fp = run_dir / f"manifest_{oot_first}_{plan['target_oot_monday']}_{stamp}.json"
    man_fp.parent.mkdir(parents=True, exist_ok=True)
    man_fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    out["manifest"] = str(man_fp)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=(
            "Train one-leg buy-next OOT weeks from last trained week through "
            "next prediction week (from-raw pipeline notebook)."
        )
    )
    ap.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help=f"API model tree (default: {MODEL_DIR})",
    )
    ap.add_argument(
        "--notebook",
        type=Path,
        default=None,
        help=f"Pipeline notebook (default: {WEEKLY_PIPELINE_NOTEBOOK})",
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
        default=60 * 60 * 12,
        help="Notebook timeout seconds (default 12h)",
    )
    ap.add_argument(
        "--skip-target-catchup",
        action="store_true",
        help="Do not refresh PROCESSED/target/combine before training",
    )
    args = ap.parse_args(argv)

    if args.plan_only:
        plan = plan_backlog(
            model_dir=Path(args.model_dir or MODEL_DIR),
            asof=args.asof,
            from_monday=args.from_monday,
            target_monday=args.target_monday,
        )
        refresh = refresh_processed_and_target(
            through=plan["training_through"],
            dry_run=True,
        )
        print(json.dumps({"plan": plan, "data_refresh": refresh}, indent=2, default=str))
        models_idle = plan["up_to_date"]
        target_idle = bool((refresh.get("target") or {}).get("up_to_date", True))
        combine_idle = bool((refresh.get("combine") or {}).get("up_to_date", True))
        if models_idle and target_idle and combine_idle and args.require_work:
            return 2
        return 0

    execute = bool(args.execute) or (not args.dry_run)
    if args.dry_run:
        execute = False

    result = run_backlog(
        model_dir=args.model_dir,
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
