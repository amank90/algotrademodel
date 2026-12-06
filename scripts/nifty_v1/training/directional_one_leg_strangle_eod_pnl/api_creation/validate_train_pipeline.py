"""Validate API weekly-train wiring against pipeline notebook outputs."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    FEATURE_COLS,
    MODEL_DIR,
    REPO_DIR,
    WEEKLY_PIPELINE_NOTEBOOK,
    WEEKLY_TRAIN_MODEL_GROUP,
)


def _pipeline_model_dir() -> Path:
    return REPO_DIR / "data" / "models" / "v1" / "nifty" / WEEKLY_TRAIN_MODEL_GROUP


def _read_features(fp: Path) -> list[str]:
    raw = pd.read_csv(fp)
    return raw[raw.columns[0]].astype(str).tolist()


def validate_train_pipeline(*, sample_week: str | None = None) -> dict[str, Any]:
    pipe_dir = _pipeline_model_dir()
    weeks = (
        sorted([p.name for p in pipe_dir.iterdir() if p.is_dir() and p.name[:4].isdigit()])
        if pipe_dir.is_dir()
        else []
    )
    week = sample_week or (weeks[-1] if weeks else None)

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
            "id": "pipeline_model_dir_exists",
            "ok": pipe_dir.is_dir(),
            "path": str(pipe_dir),
            "n_weeks": len(weeks),
            "weeks_tail": weeks[-5:],
        }
    )
    checks.append(
        {
            "id": "weekly_group_matches_dir",
            "ok": pipe_dir.name == WEEKLY_TRAIN_MODEL_GROUP,
            "WEEKLY_TRAIN_MODEL_GROUP": WEEKLY_TRAIN_MODEL_GROUP,
        }
    )
    checks.append(
        {
            "id": "serving_MODEL_DIR_vs_pipeline_output",
            "ok": Path(MODEL_DIR).name == WEEKLY_TRAIN_MODEL_GROUP,
            "serving_MODEL_DIR": str(MODEL_DIR),
            "pipeline_output": str(pipe_dir),
            "note": (
                "API /models/load reads MODEL_DIR. Weekly pipeline writes WEEKLY_TRAIN_MODEL_GROUP. "
                "If these differ, trained weeks are not auto-served until MODEL_DIR points at pipeline output "
                "or models are promoted/copied."
            ),
        }
    )

    feat_ok = True
    feat_detail = []
    layout_ok = True
    if week:
        for h in ("10m", "15m", "20m", "30m"):
            hd = pipe_dir / week / h
            need = ["lgbm_binary_pos.pkl", "features.csv", "summary.json", "chosen_threshold.json"]
            missing = [n for n in need if not (hd / n).is_file()]
            if missing:
                layout_ok = False
            feats = _read_features(hd / "features.csv") if (hd / "features.csv").is_file() else []
            miss_cols = [c for c in FEATURE_COLS if c not in feats]
            extra = [c for c in feats if c not in FEATURE_COLS]
            if miss_cols:
                feat_ok = False
            feat_detail.append(
                {
                    "horizon": h,
                    "missing_files": missing,
                    "n_feats": len(feats),
                    "missing_FEATURE_COLS": miss_cols,
                    "extra_count": len(extra),
                }
            )
    checks.append({"id": "week_layout", "ok": layout_ok and bool(week), "sample_week": week, "detail": feat_detail})
    checks.append({"id": "feature_cols_match_api", "ok": feat_ok and bool(week), "sample_week": week})

    # papermill parameterization gap
    nb_text = Path(WEEKLY_PIPELINE_NOTEBOOK).read_text(encoding="utf-8") if Path(WEEKLY_PIPELINE_NOTEBOOK).is_file() else ""
    has_params_tag = "\"parameters\"" in nb_text or "'parameters'" in nb_text
    checks.append(
        {
            "id": "notebook_papermill_parameters",
            "ok": has_params_tag,
            "note": (
                "Without a parameters-tagged cell, papermill -p flags will not override "
                "hardcoded OOT_FIRST_MONDAY / MODEL_GROUP / SKIP_EXISTING in the notebook."
            ),
        }
    )

    # overlap week compare if both trees have it (prefer shared week, else sample)
    prod = Path(MODEL_DIR)
    prod_weeks = (
        set(p.name for p in prod.iterdir() if p.is_dir() and p.name[:4].isdigit())
        if prod.is_dir()
        else set()
    )
    shared = sorted(set(weeks) & prod_weeks)
    overlap_week = shared[-1] if shared else None
    overlap = None
    if overlap_week:
        overlap = {"week": overlap_week, "horizons": []}
        for h in ("10m", "15m", "20m", "30m"):
            ts = pipe_dir / overlap_week / h / "summary.json"
            ps = prod / overlap_week / h / "summary.json"
            if ts.is_file() and ps.is_file():
                t = json.loads(ts.read_text(encoding="utf-8"))
                p = json.loads(ps.read_text(encoding="utf-8"))
                keys = (
                    "n_oot_rows",
                    "oot_winrate_at_chosen",
                    "chosen_threshold",
                    "n_train_rows",
                    "oot_trades_at_chosen",
                )
                overlap["horizons"].append(
                    {
                        "horizon": h,
                        "identical_summary": t == p,
                        "pipeline": {k: t.get(k) for k in keys},
                        "serving": {k: p.get(k) for k in keys},
                    }
                )
        checks.append(
            {
                "id": "overlap_week_summaries_identical",
                "ok": bool(overlap["horizons"])
                and all(x.get("identical_summary") for x in overlap["horizons"]),
                "week": overlap_week,
                "note": (
                    "Same calendar week in pipeline test tree vs serving MODEL_DIR. "
                    "Different OOT row counts / winrates mean different train windows or data cuts — "
                    "expected until both trees are trained from the same job."
                ),
            }
        )

    hard_ids = {
        "notebook_exists",
        "pipeline_model_dir_exists",
        "weekly_group_matches_dir",
        "week_layout",
        "feature_cols_match_api",
    }
    ok = all(c.get("ok") for c in checks if c["id"] in hard_ids)
    return {
        "ok": ok,
        "checks": checks,
        "overlap_summary_compare": overlap,
        "recommendation": (
            "Pipeline artifacts under WEEKLY_TRAIN_MODEL_GROUP are loadable by layout/features. "
            "Point MODEL_DIR at that group (or copy/promote new week folders into the serving tree) "
            "before /models/load can use newly trained weeks. Add a papermill parameters tag to the notebook "
            "so OOT_FIRST_MONDAY / MODEL_GROUP overrides apply."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(validate_train_pipeline(), indent=2, default=str))
