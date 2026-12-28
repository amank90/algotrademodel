"""Validate strangle weekly train wiring: entry120 + path models vs serving dirs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    ENTRY_MODEL_DIR,
    PATH_MODEL_DIR,
    WEEKLY_PIPELINE_NOTEBOOK,
    WEEKLY_TRAIN_ENTRY_GROUP,
    WEEKLY_TRAIN_PATH_GROUP,
)
from validate_thr_pipeline import validate_thr_pipeline


def _read_features(fp: Path) -> list[str]:
    raw = pd.read_csv(fp)
    return raw[raw.columns[0]].astype(str).tolist()


def _week_dirs(root: Path) -> list[str]:
    if not root.is_dir():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and p.name[:4].isdigit())


def _layout_check(week_dir: Path, *, expect_n_feats: int | None = None) -> dict[str, Any]:
    need = [
        "lgbm_binary_pos.pkl",
        "features.csv",
        "summary.json",
        "chosen_threshold.json",
    ]
    missing = [n for n in need if not (week_dir / n).is_file()]
    feats = _read_features(week_dir / "features.csv") if (week_dir / "features.csv").is_file() else []
    return {
        "path": str(week_dir),
        "missing_files": missing,
        "n_feats": len(feats),
        "feat_ok": expect_n_feats is None or len(feats) == int(expect_n_feats),
        "layout_ok": not missing,
    }


def validate_train_pipeline(*, sample_week: str | None = None) -> dict[str, Any]:
    entry_weeks = _week_dirs(ENTRY_MODEL_DIR)
    path_weeks = _week_dirs(PATH_MODEL_DIR)
    common = sorted(set(entry_weeks) & set(path_weeks))
    week = sample_week or (common[-1] if common else None)

    checks: list[dict[str, Any]] = []
    checks.append(
        {
            "id": "notebook_exists",
            "ok": Path(WEEKLY_PIPELINE_NOTEBOOK).is_file(),
            "path": str(WEEKLY_PIPELINE_NOTEBOOK),
        }
    )
    checks.append(
        {
            "id": "entry_model_dir",
            "ok": ENTRY_MODEL_DIR.is_dir() and len(entry_weeks) > 0,
            "path": str(ENTRY_MODEL_DIR),
            "group": WEEKLY_TRAIN_ENTRY_GROUP,
            "n_weeks": len(entry_weeks),
            "tail": entry_weeks[-5:],
        }
    )
    checks.append(
        {
            "id": "path_model_dir",
            "ok": PATH_MODEL_DIR.is_dir() and len(path_weeks) > 0,
            "path": str(PATH_MODEL_DIR),
            "group": WEEKLY_TRAIN_PATH_GROUP,
            "n_weeks": len(path_weeks),
            "tail": path_weeks[-5:],
        }
    )
    checks.append(
        {
            "id": "serving_groups_match_config",
            "ok": ENTRY_MODEL_DIR.name == WEEKLY_TRAIN_ENTRY_GROUP
            and PATH_MODEL_DIR.name == WEEKLY_TRAIN_PATH_GROUP,
            "entry": ENTRY_MODEL_DIR.name,
            "path": PATH_MODEL_DIR.name,
            "note": "API /models/load reads these dirs; weekly notebook writes the same groups.",
        }
    )
    checks.append(
        {
            "id": "common_oot_weeks",
            "ok": len(common) > 0,
            "n_common": len(common),
            "n_entry_only": len(set(entry_weeks) - set(path_weeks)),
            "n_path_only": len(set(path_weeks) - set(entry_weeks)),
            "tail": common[-5:],
        }
    )

    entry_layout = path_layout = None
    if week:
        entry_layout = _layout_check(ENTRY_MODEL_DIR / week, expect_n_feats=114)
        path_layout = _layout_check(PATH_MODEL_DIR / week, expect_n_feats=237)
    checks.append(
        {
            "id": "sample_week_entry_layout",
            "ok": bool(week) and bool(entry_layout and entry_layout["layout_ok"] and entry_layout["feat_ok"]),
            "sample_week": week,
            "detail": entry_layout,
        }
    )
    checks.append(
        {
            "id": "sample_week_path_layout",
            "ok": bool(week) and bool(path_layout and path_layout["layout_ok"] and path_layout["feat_ok"]),
            "sample_week": week,
            "detail": path_layout,
        }
    )

    # notebook has no papermill parameters tag (same gap as one-leg) — weekly job must patch assigns
    nb_text = (
        Path(WEEKLY_PIPELINE_NOTEBOOK).read_text(encoding="utf-8")
        if Path(WEEKLY_PIPELINE_NOTEBOOK).is_file()
        else ""
    )
    has_params = '"parameters"' in nb_text or "'parameters'" in nb_text
    has_oot = "OOT_FIRST_MONDAY" in nb_text
    has_skip = "SKIP_EXISTING" in nb_text
    checks.append(
        {
            "id": "notebook_patch_points",
            "ok": has_oot and has_skip,
            "has_papermill_parameters_tag": has_params,
            "has_OOT_FIRST_MONDAY": has_oot,
            "has_SKIP_EXISTING": has_skip,
            "note": (
                "No parameters cell → papermill -p will not override knobs. "
                "weekly_train_job → train_models_backlog patches OOT_FIRST_MONDAY / DATA_THROUGH / "
                "SKIP_EXISTING / RUN_ROLLING_BACKTEST into a copy."
            ),
        }
    )

    # thr fine-tune is part of the weekly serving stack
    thr = validate_thr_pipeline(sample_weeks=5)
    checks.append(
        {
            "id": "thr_pipeline_nested",
            "ok": bool(thr.get("ok")),
            "n_pass": thr.get("n_pass"),
            "n_fail": thr.get("n_fail"),
            "summary": thr.get("summary"),
            "failed": [c for c in thr.get("checks", []) if not c.get("ok")],
        }
    )

    # optional summary.json presence for sample week
    if week:
        e_sum = ENTRY_MODEL_DIR / week / "summary.json"
        p_sum = PATH_MODEL_DIR / week / "summary.json"
        e_meta = json.loads(e_sum.read_text(encoding="utf-8")) if e_sum.is_file() else {}
        p_meta = json.loads(p_sum.read_text(encoding="utf-8")) if p_sum.is_file() else {}
        checks.append(
            {
                "id": "sample_week_summaries",
                "ok": e_sum.is_file() and p_sum.is_file(),
                "sample_week": week,
                "entry_keys": sorted(e_meta.keys())[:12],
                "path_keys": sorted(p_meta.keys())[:12],
            }
        )

    ok = all(bool(c.get("ok")) for c in checks)
    return {
        "ok": ok,
        "n_pass": sum(1 for c in checks if c.get("ok")),
        "n_fail": sum(1 for c in checks if not c.get("ok")),
        "sample_week": week,
        "checks": checks,
        "thr": thr,
    }


if __name__ == "__main__":
    print(json.dumps(validate_train_pipeline(), indent=2, default=str))
