"""Train first-entry + recovery rolling OOT models for Aug24–Nov2026 test window.

Executes the corresponding cell blocks from
pipeline_sell_strangle_target_combine_rolling_aug24_nov2026.ipynb
in a shared namespace (shared calendar already ran in that notebook).
"""
from __future__ import annotations

import json
import traceback
from pathlib import Path

import pandas as pd

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
PIPE = (
    REPO
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_eod_pnl_maxloss_recovery"
    / "test_sell_strangle"
    / "pipeline_sell_strangle_target_combine_rolling_aug24_nov2026.ipynb"
)

# Shared calendar + first-entry train cells, then recovery train cells.
# Cell indices from pipeline notebook structure.
FIRST_CELLS = [1, 3, 15, 17, 19, 21, 23]  # imports/calendar helpers + first train stack
# Actually cell 1/3 may be target/calendar — need cells that define REPO_DIR, OOT_FIRST_MONDAY
# Safer: run markdown-skipped code cells that set up shared state then first then recovery.

SHARED_SETUP = [2]  # imports + REPO_DIR / OOT_FIRST_MONDAY / FEATURE_YEARS
FIRST_STACK = [15, 17, 19, 21, 23]
RECOVERY_STACK = [29, 31, 33, 35, 37]


def run_cells(ns: dict, indices: list[int], nb: dict, label: str) -> None:
    print(f"\n######## {label} cells {indices}", flush=True)
    for i in indices:
        cell = nb["cells"][i]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        print(f"-- exec cell {i} ({len(src)} chars)", flush=True)
        try:
            exec(compile(src, f"pipeline_cell_{i}", "exec"), ns, ns)
        except Exception:
            print(f"FAIL cell {i}", flush=True)
            traceback.print_exc()
            raise


def main() -> None:
    nb = json.loads(PIPE.read_text(encoding="utf-8"))
    ns: dict = {"__name__": "__main__"}
    # Minimal bootstrap so Path/pd available before first cells if needed
    ns["Path"] = Path
    ns["pd"] = pd

    run_cells(ns, SHARED_SETUP, nb, "shared setup")
    # Ensure OOT window flags exist
    print("OOT_FIRST_MONDAY", ns.get("OOT_FIRST_MONDAY"), "DATA_THROUGH", ns.get("DATA_THROUGH"))
    run_cells(ns, FIRST_STACK, nb, "first-entry train")
    run_cells(ns, RECOVERY_STACK, nb, "recovery train")

    # Summarize models on disk
    for key in ("MODEL_DIR",):
        pass
    nifty = REPO / "data" / "models" / "v1" / "nifty"
    for name in (
        "strangle_eod_binary_lean_0945_1015_15m_rolling_test_aug24_nov2026",
        "strangle_eod_binary_lean_1000_1400_recovery_rolling_test_aug24_nov2026",
    ):
        d = nifty / name
        weeks = sorted(
            p.name for p in d.iterdir() if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists()
        ) if d.exists() else []
        print(f"{name}: {len(weeks)} weeks", weeks[:1], "…", weeks[-1:] if weeks else None)


if __name__ == "__main__":
    main()
