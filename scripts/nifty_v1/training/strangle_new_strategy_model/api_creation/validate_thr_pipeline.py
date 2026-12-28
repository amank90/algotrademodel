"""Validate leak-safe week60 thr fine-tune artifacts vs locked formula + API ThrStore."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    BEST_PARAMS_JSON,
    BT_OUT_DIR,
    STRATEGY,
    THR_PARQUET,
    THR_RAW_PARQUET,
    thr_applied_from_raw,
)
from thr_store import ThrStore


def validate_thr_pipeline(*, sample_weeks: int = 8) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    checks.append(
        {
            "id": "thr_applied_parquet_exists",
            "ok": THR_PARQUET.is_file(),
            "path": str(THR_PARQUET),
        }
    )
    checks.append(
        {
            "id": "thr_raw_parquet_exists",
            "ok": THR_RAW_PARQUET.is_file(),
            "path": str(THR_RAW_PARQUET),
        }
    )

    formula = (
        f"clip({STRATEGY['thr_base']}+{STRATEGY['thr_shrink_a']}*(raw-"
        f"{STRATEGY['thr_base']}), floor={STRATEGY['thr_floor']}, hi={STRATEGY['thr_hi']})"
    )
    checks.append(
        {
            "id": "locked_thr_knobs",
            "ok": (
                STRATEGY["thr_mode"] == "week_lb60d_shrink_floor"
                and float(STRATEGY["thr_base"]) == 0.72
                and float(STRATEGY["thr_shrink_a"]) == 0.70
                and float(STRATEGY["thr_floor"]) == 0.75
                and int(STRATEGY["thr_lookback_days"]) == 60
            ),
            "mode": STRATEGY["thr_mode"],
            "lookback_days": STRATEGY["thr_lookback_days"],
            "formula": formula,
            "how": (
                "Each OOT Monday: thr_raw = argmax sum_ret over thr grid on prior 60 calendar days "
                "(TradeDate in [mon-60d, mon)); no same-week peek. "
                "Then thr_applied = clip(base + a*(raw-base), floor, hi). "
                "API serves thr_applied flat for the week (all wings)."
            ),
        }
    )

    formula_ok = False
    n_mondays = 0
    max_abs_err = None
    sample: list[dict[str, Any]] = []
    if THR_PARQUET.is_file():
        app = pd.read_parquet(THR_PARQUET)
        app["oot_monday"] = pd.to_datetime(app["oot_monday"]).dt.strftime("%Y-%m-%d")
        g = (
            app.groupby("oot_monday", sort=True)
            .agg(
                thr_raw=("thr_raw_week60", "first"),
                thr_applied=("thr_applied", "first"),
            )
            .reset_index()
        )
        n_mondays = len(g)
        calc = g["thr_raw"].map(thr_applied_from_raw)
        err = (calc - g["thr_applied"]).abs()
        max_abs_err = float(err.max()) if len(err) else None
        formula_ok = max_abs_err is not None and max_abs_err < 1e-9
        # prefer non-floor samples for display
        interesting = g.loc[g["thr_applied"] > float(STRATEGY["thr_floor"]) + 1e-6]
        take = interesting if len(interesting) else g
        for _, row in take.tail(sample_weeks).iterrows():
            sample.append(
                {
                    "oot_monday": row["oot_monday"],
                    "thr_raw": float(row["thr_raw"]),
                    "thr_applied": float(row["thr_applied"]),
                    "recomputed": float(thr_applied_from_raw(row["thr_raw"])),
                }
            )

        if THR_RAW_PARQUET.is_file():
            raw = pd.read_parquet(THR_RAW_PARQUET)
            raw["oot_monday"] = pd.to_datetime(raw["oot_monday"]).dt.strftime("%Y-%m-%d")
            raw_col = "thr_raw" if "thr_raw" in raw.columns else "thr_raw_week60"
            rg = raw.groupby("oot_monday")[raw_col].first()
            merged = g.set_index("oot_monday").join(rg.rename("raw_file"), how="inner")
            raw_match = float((merged["thr_raw"] - merged["raw_file"]).abs().max()) if len(merged) else None
            checks.append(
                {
                    "id": "raw_parquet_matches_applied_file",
                    "ok": raw_match is not None and raw_match < 1e-9,
                    "max_abs_diff": raw_match,
                    "n_overlap_weeks": int(len(merged)),
                }
            )

    checks.append(
        {
            "id": "shrink_floor_formula_matches_parquet",
            "ok": formula_ok,
            "n_mondays": n_mondays,
            "max_abs_err": max_abs_err,
            "sample_weeks": sample,
        }
    )

    store = ThrStore()
    load_info = store.load()
    api_ok = True
    api_diffs: list[dict[str, Any]] = []
    if THR_PARQUET.is_file() and load_info.get("ok"):
        app = pd.read_parquet(THR_PARQUET)
        app["oot_monday"] = pd.to_datetime(app["oot_monday"]).dt.strftime("%Y-%m-%d")
        g = app.groupby("oot_monday")["thr_applied"].first()
        for mon in list(g.index)[-sample_weeks:]:
            api_v = store.thr_for_week(mon)
            exp = float(g.loc[mon])
            if abs(api_v - exp) > 1e-9:
                api_ok = False
                api_diffs.append({"oot_monday": mon, "api": api_v, "parquet": exp})
    checks.append(
        {
            "id": "api_thr_store_matches_parquet",
            "ok": bool(load_info.get("ok")) and api_ok,
            "load": load_info,
            "diffs": api_diffs,
        }
    )

    bp_ok = False
    bp_detail: dict[str, Any] = {}
    if BEST_PARAMS_JSON.is_file():
        bp = json.loads(BEST_PARAMS_JSON.read_text(encoding="utf-8"))
        bp_detail = {
            "tag": bp.get("tag"),
            "thr_mode": bp.get("thr_mode"),
            "thr_shrink_a": bp.get("thr_shrink_a"),
            "thr_lookback_days": bp.get("thr_lookback_days") or bp.get("lookback_days"),
        }
        bp_ok = (
            bp.get("tag") == STRATEGY.get("tag")
            or (
                float(bp.get("thr_shrink_a", -1)) == float(STRATEGY["thr_shrink_a"])
                and str(bp.get("thr_mode", "")).startswith("week_lb60")
            )
        )
    checks.append(
        {
            "id": "best_params_json_aligns",
            "ok": BEST_PARAMS_JSON.is_file() and bp_ok,
            "path": str(BEST_PARAMS_JSON),
            "detail": bp_detail,
        }
    )

    # distribution sanity (lock doc: mostly floor)
    dist_ok = False
    dist: dict[str, Any] = {}
    if THR_PARQUET.is_file():
        app = pd.read_parquet(THR_PARQUET)
        v = app.groupby(pd.to_datetime(app["oot_monday"]).dt.strftime("%Y-%m-%d"))[
            "thr_applied"
        ].first()
        dist = {
            "mean": float(v.mean()),
            "median": float(v.median()),
            "min": float(v.min()),
            "max": float(v.max()),
            "pct_at_floor": float((v <= float(STRATEGY["thr_floor"]) + 1e-9).mean()),
            "n_distinct": int(v.nunique()),
        }
        dist_ok = (
            abs(dist["median"] - 0.75) < 1e-6
            and dist["min"] >= float(STRATEGY["thr_floor"]) - 1e-9
            and dist["max"] <= float(STRATEGY["thr_hi"]) + 1e-9
        )
    checks.append({"id": "thr_distribution_sane", "ok": dist_ok, "stats": dist})

    checks.append(
        {
            "id": "bt_out_dir",
            "ok": BT_OUT_DIR.is_dir(),
            "path": str(BT_OUT_DIR),
        }
    )

    ok = all(bool(c.get("ok")) for c in checks)
    return {
        "ok": ok,
        "n_pass": sum(1 for c in checks if c.get("ok")),
        "n_fail": sum(1 for c in checks if not c.get("ok")),
        "checks": checks,
        "summary": {
            "formula": formula,
            "lookback_days": STRATEGY["thr_lookback_days"],
            "n_mondays": n_mondays,
            "api_serves": "thr_applied from thr_week_lb60d_a070_floor075.parquet per OOT Monday",
        },
    }


if __name__ == "__main__":
    print(json.dumps(validate_thr_pipeline(), indent=2, default=str))
