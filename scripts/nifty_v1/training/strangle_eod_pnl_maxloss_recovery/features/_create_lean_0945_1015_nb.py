"""Create lean 09:45-10:15 combine features notebook."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name("combine_features_strangle_eod_explainable_0945_1015_lean.ipynb")


def md(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in lines]}


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines],
    }


cells = [
    md(
        """
# Strangle EOD — lean explainable features (09:45–10:15)

Companion to `features/combine_features_strangle_eod_explainable_0930_1030.ipynb`, but:

- **Window:** 09:45 → 10:15 (post-entry / early recovery path)
- **Wings:** 0-10 (inclusive)
- **Lean X:** only features that mattered in `explore_early_window_vs_eod_sign_stress_months`
- **Win-rate:** `wing_winrate_3d` and `wing_winrate_7d` (**no** yesterday / 1d-only)
- **Skipped:** IV−RV and RV5/RV15 expansion (weak in pooled lifts)

## Feature groups
1. Structure / clock  
2. Levels: VIX, pair IV, |Δ| sum, PE/CE vega & gamma (+ 15m chg)  
3. Overnight gaps (prior EOD 15:15 → 09:45): VIX, spot %, PE/CE vega, pair IV, |Δ|  
4. Path since 09:45 (for recovery): VIX / spot / IV / greeks / credit  
5. Wing hit-rate 3d & 7d  

Outputs: `data/features/v1/nifty/combine_data_strangle_eod_explainable_0945_1015_lean/`

Uses existing pair/spot/VIX feature stores (does **not** force full upstream rebuild).
"""
    ),
    code(
        """
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

HERE = Path.cwd().resolve()
FEAT_DIR = HERE if HERE.name == "features" else HERE / "features"
# notebook may be opened from repo root / training folder
if not (FEAT_DIR / "combine_lean_0945_1015_lib.py").exists():
    candidates = [
        HERE
        / "algotrademodel"
        / "scripts"
        / "nifty_v1"
        / "training"
        / "strangle_eod_pnl_maxloss_recovery"
        / "features",
        HERE.parent / "features",
        HERE / "features",
    ]
    for c in candidates:
        if (c / "combine_lean_0945_1015_lib.py").exists():
            FEAT_DIR = c
            break

sys.path.insert(0, str(FEAT_DIR))
import importlib
import combine_lean_0945_1015_lib as lean

lean = importlib.reload(lean)  # pick up lib edits without kernel restart

print("Lib:", FEAT_DIR / "combine_lean_0945_1015_lib.py")
print("Model features:", len(lean.MODEL_FEATURE_COLS))
display(pd.DataFrame([{"group": k, "n": len(v), "cols": ", ".join(v)} for k, v in lean.SIGNAL_GROUPS.items()]))
"""
    ),
    md("## Config"),
    code(
        """
REPO = lean.find_repo_dir()
OUT_DIR = lean.out_dir(REPO)

# None = all years that have pair feature files
YEARS: list[int] | None = None
# Smoke test example: YEARS = [2026]
WINGS = list(lean.FOCUS_WINGS)

print("Repo:", REPO)
print("Out:", OUT_DIR)
print("Window:", lean.ENTRY_START, "->", lean.ENTRY_END)
print("Wings:", WINGS)
print("Years:", YEARS or "(auto)")
"""
    ),
    md("## Feature catalog (lean)"),
    code(
        """
cat = pd.DataFrame(
    [{"feature": f, **lean.FEATURE_EXPLAINABILITY.get(f, {})} for f in lean.MODEL_FEATURE_COLS]
)
display(cat)
cat.to_csv(OUT_DIR / "FEATURE_CATALOG.csv", index=False)
print("saved", OUT_DIR / "FEATURE_CATALOG.csv")
"""
    ),
    md(
        """
## Build all quarters

Reads:
- `option_features_strangle_pair_1m`
- `NIFTY_SPOT_FEATURES` + raw India VIX 1m
- option processed (overnight greek/IV snaps)
- `target_variable_strangle_pnl_eod_maxloss` (winrate 3d/7d)
"""
    ),
    code(
        """
OUT = lean.run_all(repo=REPO, years=YEARS, wings=WINGS)
print("Done. Outputs under:", OUT)
print("Parquets:", len(list(OUT.glob("NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_1m.parquet"))))
"""
    ),
    md("## Sanity check (one quarter)"),
    code(
        """
files = sorted(OUT_DIR.glob("NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_1m.parquet"))
assert files, "no output files — run build cell"
sample = pd.read_parquet(files[-1])
display(Markdown(f"### Sample `{files[-1].name}`"))
print("rows", len(sample), "cols", len(sample.columns))
print("wings", sorted(sample["wing_k"].unique()))
print("time", sample["Datetime"].dt.time.min(), "->", sample["Datetime"].dt.time.max())
missing = [c for c in lean.MODEL_FEATURE_COLS if c not in sample.columns]
print("missing model cols", missing)
display(sample.head(3))
display(sample[lean.MODEL_FEATURE_COLS].describe().T.round(4).head(20))
"""
    ),
    md(
        """
## Notes

- Default entry remains **09:45**; this file supports **09:45–10:15** scoring for size/recovery, not a blanket late entry.
- Overnight PE vega / spot / VIX were the strongest continuous separators in stress-month explore.
- Prefer **15m greek changes** already in pair features over brittle 5m PE-gamma-up flags.
- Re-run after new option/pair quarters are built.
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT)
