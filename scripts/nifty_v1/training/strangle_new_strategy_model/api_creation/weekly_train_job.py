"""
Weekly training orchestrator for short-strangle entry120 + path models.

Flow (once per week after the market week closes):
  1) Patch rolling-train notebook for latest OOT Monday
  2) Execute notebook (entry y120 + path y_exit groups)
  3) Reload ThrStore from thr parquet (thr fine-tune is separate walk-forward
     fit — see validate_thr_pipeline / docs; live thr refresh needs scored
     entries + path exits for prior 60d)

Default: execute_notebook=False dry-run (prepare patched nb only).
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
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    REPO_DIR,
    STRATEGY,
    THR_PARQUET,
    WEEKLY_PIPELINE_NOTEBOOK,
)
from thr_store import THR

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def latest_oot_monday(asof: str | None = None) -> str:
    d = pd.Timestamp(asof or pd.Timestamp.today().normalize()).normalize()
    monday = d - pd.Timedelta(days=int(d.weekday()))
    if d.weekday() < 4:  # Mon–Thu: prefer previous completed week
        monday = monday - pd.Timedelta(days=7)
    return str(monday.date())


def _replace_assign(src: str, name: str, value_expr: str) -> str:
    pat = re.compile(
        rf"^(\s*{re.escape(name)}(?:\s*:\s*[^=]+)?\s*=\s*).*$",
        re.M,
    )
    if not pat.search(src):
        return src
    return pat.sub(rf"\g<1>{value_expr}", src, count=1)


def prepare_patched_notebook(
    *,
    source_nb: Path,
    dest_nb: Path,
    oot_monday: str,
) -> dict[str, Any]:
    """Bake OOT Monday / DATA_THROUGH into a notebook copy (no papermill params)."""
    nb = json.loads(source_nb.read_text(encoding="utf-8"))
    monday = pd.Timestamp(oot_monday).normalize()
    data_through = monday + pd.Timedelta(days=6)
    replacements = {
        "OOT_FIRST_MONDAY": f'pd.Timestamp("{monday.date()}")  # API weekly OOT Monday',
        "DATA_THROUGH": f'pd.Timestamp("{data_through.date()}")  # through OOT week',
        "SKIP_EXISTING": "True  # skip saved weeks; train missing OOT",
        "MAX_WEEKS": "None  # API weekly: no cap",
    }
    applied: dict[str, bool] = {}
    for cell in nb.get("cells", []):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source") or [])
        new = src
        for name, expr in replacements.items():
            before = new
            new = _replace_assign(new, name, expr)
            if new != before:
                applied[name] = True
        if new != src:
            cell["source"] = [new]
    dest_nb.parent.mkdir(parents=True, exist_ok=True)
    dest_nb.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    return {
        "dest": str(dest_nb),
        "oot_monday": str(monday.date()),
        "data_through": str(data_through.date()),
        "replaced": applied,
        "missing_assigns": [k for k in replacements if k not in applied],
    }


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
        "note": (
            "thr_raw is fit on prior 60d candidate trades (grid max sum_ret), then "
            f"shrink/floor with a={STRATEGY['thr_shrink_a']}. "
            "If week missing from parquet, API uses thr_floor until thr artifacts refresh."
        ),
    }


def run_weekly_train(
    *,
    oot_monday: str | None = None,
    execute_notebook: bool = False,
) -> dict[str, Any]:
    with _job_lock:
        started = datetime.now().isoformat(timespec="seconds")
        mon = oot_monday or latest_oot_monday()
        out: dict[str, Any] = {
            "ok": False,
            "status": "running",
            "started_at": started,
            "oot_monday": mon,
            "execute_notebook": bool(execute_notebook),
            "entry_model_dir": str(ENTRY_MODEL_DIR),
            "path_model_dir": str(PATH_MODEL_DIR),
            "thr": thr_status_for_week(mon),
        }
        global _last_run
        _last_run = dict(out)
        try:
            dest = (
                REPO_DIR
                / "data"
                / "live_feed"
                / "v1"
                / "nifty"
                / "strangle_weekly_train_runs"
                / f"train_patched_{mon}.ipynb"
            )
            prep = prepare_patched_notebook(
                source_nb=Path(WEEKLY_PIPELINE_NOTEBOOK),
                dest_nb=dest,
                oot_monday=mon,
            )
            out["notebook_prepare"] = prep
            if prep.get("missing_assigns"):
                out["warning"] = f"unpatched assigns: {prep['missing_assigns']}"

            nb_result: dict[str, Any] = {"executed": False, "skipped": True}
            if execute_notebook:
                cmd = [
                    sys.executable,
                    "-m",
                    "jupyter",
                    "nbconvert",
                    "--to",
                    "notebook",
                    "--execute",
                    "--ExecutePreprocessor.timeout=86400",
                    str(dest),
                    "--output",
                    dest.name.replace(".ipynb", "_executed.ipynb"),
                    "--output-dir",
                    str(dest.parent),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, cwd=str(REPO_DIR))
                nb_result = {
                    "executed": proc.returncode == 0,
                    "skipped": False,
                    "returncode": proc.returncode,
                    "stdout_tail": (proc.stdout or "")[-2000:],
                    "stderr_tail": (proc.stderr or "")[-2000:],
                }
                if proc.returncode != 0:
                    raise RuntimeError(f"notebook execute failed rc={proc.returncode}")

            # reload thr after train (artifacts may be refreshed externally)
            thr_info = THR.load()
            out["thr_reload"] = thr_info
            out["thr"] = thr_status_for_week(mon)
            out["notebook_result"] = nb_result
            out["ok"] = True
            out["status"] = "ok" if execute_notebook else "dry_run_ok"
            out["finished_at"] = datetime.now().isoformat(timespec="seconds")
            _last_run = dict(out)
            return out
        except Exception as e:
            out["ok"] = False
            out["status"] = "error"
            out["error"] = str(e)
            out["traceback"] = traceback.format_exc()[-3000:]
            out["finished_at"] = datetime.now().isoformat(timespec="seconds")
            _last_run = dict(out)
            return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--oot-monday", default=None)
    ap.add_argument("--execute", action="store_true")
    args = ap.parse_args()
    print(
        json.dumps(
            run_weekly_train(oot_monday=args.oot_monday, execute_notebook=args.execute),
            indent=2,
            default=str,
        )
    )
