"""
Weekly training orchestrator.

Flow (once per week, after market week closes):
  1) Compact live day-parquet shards -> year/single files
  2) Materialize hybrid training overlay (historical + live by DATA_SOURCE_MODE)
  3) Run pipeline notebook for latest OOT week, **forced from raw**:
       Part A target  <- raw option chain (FORCE_REBUILD)
       Part B combine <- raw spot + latest VIX + fresh target (COMBINE_SKIP_EXISTING=False)
       Part C join    <- rebuild joined cache from fresh target+combine (no stale join)
       Part C train   <- train missing OOT week(s)

While DATA_SOURCE_MODE=historical_only the job still runs against historical raw files
(current behavior). Flip to hybrid/live_only when live parquet has enough history.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DATA_SOURCE_MODE,
    LIVE_CUTOVER_DATE,
    LIVE_PARQUET_DIR,
    REPO_DIR,
    WEEKLY_PIPELINE_NOTEBOOK,
    WEEKLY_TRAIN_MODEL_GROUP,
)
from data_source import materialize_training_overlay, source_status
from live_parquet_store import compact_live_parquets, status as live_parquet_status

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def latest_oot_monday(asof: str | None = None) -> str:
    """Most recent Monday on/before asof (default: today)."""
    d = pd.Timestamp(asof or pd.Timestamp.today().normalize()).normalize()
    monday = d - pd.Timedelta(days=int(d.weekday()))
    # If today is Monday before week completes, prefer previous Monday for OOT train
    if d.weekday() < 4:  # Mon-Thu: previous completed week
        monday = monday - pd.Timedelta(days=7)
    return str(monday.date())


def _replace_assign(src: str, name: str, value_expr: str) -> str:
    """Replace `NAME = ...` or annotated `NAME: T = ...` assignment lines."""
    pat = re.compile(
        rf"^(\s*{re.escape(name)}(?:\s*:\s*[^=]+)?\s*=\s*).*$",
        re.M,
    )
    if not pat.search(src):
        return src
    return pat.sub(rf"\g<1>{value_expr}", src, count=1)


def prepare_from_raw_notebook(
    *,
    source_nb: Path,
    dest_nb: Path,
    oot_monday: str,
) -> dict[str, Any]:
    """
    Write a patched notebook copy that always rebuilds features from raw files.

    Does not rely on papermill parameters tags (source notebook has none).
    """
    nb = json.loads(source_nb.read_text(encoding="utf-8"))
    monday = pd.Timestamp(oot_monday).normalize()
    # Cap through that OOT Friday (+ buffer day); notebook filters weeks by DATA_THROUGH
    data_through = monday + pd.Timedelta(days=6)
    year = int(monday.year)

    # 6m lookback can span prior calendar year — rebuild both from raw
    years_expr = f"[{year - 1}, {year}]  # API weekly: rebuild lookback years from raw"
    replacements = {
        "FORCE_REBUILD": "True  # API weekly: rebuild target from raw options",
        "COMBINE_SKIP_EXISTING": "False  # API weekly: refresh combine with latest VIX/raw",
        "REBUILD_JOINED_CACHE": "True  # API weekly: never reuse stale joined feature cache",
        "SKIP_EXISTING": "True  # skip already-saved model weeks; rebuild features always",
        "RESTART_FROM_BEGINNING": "False  # only train missing OOT weeks after feature rebuild",
        "OOT_FIRST_MONDAY": f'pd.Timestamp("{monday.date()}")  # API weekly OOT Monday',
        "DATA_THROUGH": f'pd.Timestamp("{data_through.date()}")  # through OOT week',
        "YEARS": years_expr,
        "FEATURE_YEARS": years_expr,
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
            # notebook source is list of lines ending with \n
            if new_src.endswith("\n"):
                cell["source"] = [ln + "\n" for ln in new_src.split("\n")[:-1]] + (
                    [new_src.split("\n")[-1]] if False else []
                )
                # simpler: keep as single-string list splitlines keepends
                cell["source"] = [l + "\n" for l in new_src.splitlines()]
                if new_src.endswith("\n") and cell["source"]:
                    pass
                elif not new_src.endswith("\n") and cell["source"]:
                    cell["source"][-1] = cell["source"][-1].rstrip("\n")

    dest_nb.parent.mkdir(parents=True, exist_ok=True)
    dest_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")

    # Drop stale joined cache under the weekly model group so Part C cannot reuse it
    cache_dir = (
        REPO_DIR
        / "data"
        / "models"
        / "v1"
        / "nifty"
        / WEEKLY_TRAIN_MODEL_GROUP
    )
    removed_caches = []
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
        "oot_monday": str(monday.date()),
        "data_through": str(data_through.date()),
        "assignments_touched": touched,
        "removed_joined_caches": removed_caches,
        "from_raw_policy": {
            "target": "FORCE_REBUILD=True (raw option processed files)",
            "combine": "COMBINE_SKIP_EXISTING=False (raw spot + latest india_vix + fresh target)",
            "joined_cache": "deleted + REBUILD_JOINED_CACHE=True",
            "models": "SKIP_EXISTING=True, RESTART_FROM_BEGINNING=False (train missing weeks only)",
        },
    }


def run_weekly_train(
    *,
    oot_monday: str | None = None,
    execute_notebook: bool = True,
    timeout_sec: int = 60 * 60 * 6,
) -> dict[str, Any]:
    """
    End-to-end weekly job. Safe to call from Flask scheduler or POST /train/weekly.
    """
    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "error": "weekly train already running", "last_run": last_run()}

    global _last_run
    started = datetime.utcnow().isoformat() + "Z"
    _last_run = {"status": "running", "started_at": started}
    try:
        monday = oot_monday or latest_oot_monday()
        steps: list[dict[str, Any]] = []

        # 1) compact live shards
        compact = compact_live_parquets()
        steps.append({"step": "compact_live_parquets", "result": compact})

        # 2) materialize hybrid overlay (historical_only: spot/vix overlay only)
        overlay = materialize_training_overlay()
        steps.append({"step": "materialize_training_overlay", "result": overlay})

        # 3) execute pipeline notebook (optional) — always from-raw patched copy
        nb = Path(WEEKLY_PIPELINE_NOTEBOOK)
        nb_result: dict[str, Any] = {
            "notebook": str(nb),
            "executed": False,
            "oot_monday": monday,
            "model_group": WEEKLY_TRAIN_MODEL_GROUP,
            "data_source": source_status(),
        }
        if execute_notebook:
            if not nb.is_file():
                nb_result["error"] = f"notebook missing: {nb}"
            else:
                run_dir = Path(LIVE_PARQUET_DIR) / "train_runs"
                stamp = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
                patched_nb = run_dir / f"weekly_from_raw_{monday}_{stamp}.input.ipynb"
                out_nb = run_dir / f"weekly_from_raw_{monday}_{stamp}.ipynb"
                patch_info = prepare_from_raw_notebook(
                    source_nb=nb, dest_nb=patched_nb, oot_monday=monday
                )
                nb_result["from_raw_patch"] = patch_info

                cmd = None
                try:
                    import papermill  # noqa: F401

                    # Params are also baked into the patched notebook; -p is belt-and-suspenders
                    # if a parameters cell is added later.
                    cmd = [
                        sys.executable,
                        "-m",
                        "papermill",
                        str(patched_nb),
                        str(out_nb),
                    ]
                except Exception:
                    cmd = [
                        sys.executable,
                        "-m",
                        "jupyter",
                        "nbconvert",
                        "--to",
                        "notebook",
                        "--execute",
                        "--ExecutePreprocessor.timeout=" + str(timeout_sec),
                        f"--output={out_nb.name}",
                        f"--output-dir={out_nb.parent}",
                        str(patched_nb),
                    ]
                nb_result["cmd"] = cmd
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(REPO_DIR),
                        capture_output=True,
                        text=True,
                        timeout=timeout_sec,
                        check=False,
                    )
                    nb_result["executed"] = proc.returncode == 0
                    nb_result["returncode"] = proc.returncode
                    nb_result["stdout_tail"] = (proc.stdout or "")[-4000:]
                    nb_result["stderr_tail"] = (proc.stderr or "")[-4000:]
                    nb_result["output_notebook"] = str(out_nb)
                except FileNotFoundError as e:
                    nb_result["error"] = (
                        f"executor missing ({e}). Install papermill or jupyter. "
                        "Compact + overlay still completed."
                    )
                except subprocess.TimeoutExpired:
                    nb_result["error"] = f"notebook timed out after {timeout_sec}s"

        steps.append({"step": "run_pipeline_notebook", "result": nb_result})

        # manifest for audit
        manifest = {
            "started_at": started,
            "finished_at": datetime.utcnow().isoformat() + "Z",
            "oot_monday": monday,
            "data_source_mode": DATA_SOURCE_MODE,
            "live_cutover_date": LIVE_CUTOVER_DATE,
            "live_parquet": live_parquet_status(),
            "steps": steps,
        }
        man_fp = Path(LIVE_PARQUET_DIR) / "train_runs" / f"manifest_{monday}.json"
        man_fp.parent.mkdir(parents=True, exist_ok=True)
        man_fp.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

        result = {
            "ok": bool(nb_result.get("executed") or not execute_notebook),
            "oot_monday": monday,
            "manifest": str(man_fp),
            "data_source": source_status(),
            "steps": steps,
            "note": (
                "Weekly train patches the pipeline notebook to rebuild target+combine from raw "
                "option/spot/VIX and forces joined-cache rebuild before training."
            ),
        }
        if execute_notebook and not nb_result.get("executed"):
            result["ok"] = False
            result["error"] = nb_result.get("error") or "notebook did not complete successfully"
        _last_run = {"status": "ok" if result["ok"] else "error", **result}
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
