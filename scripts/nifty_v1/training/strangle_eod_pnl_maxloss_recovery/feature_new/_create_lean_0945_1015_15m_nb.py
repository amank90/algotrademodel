"""Create lean 09:45-10:15 combine with rolling 15m (not fixed 09:45) horizon."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name(
    "combine_features_strangle_eod_explainable_0945_1015_lean_15m.ipynb"
)
LIB_NAME = "combine_lean_0945_1015_15m_lib.py"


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
# Strangle EOD — lean explainable features (09:45–10:15, **15m** horizon)

Fork of `features/combine_features_strangle_eod_explainable_0945_1015_lean.ipynb`.

**Only change vs original lean:** replace fixed **09:45 vs current** deltas with rolling **15m vs current**.

| Item | Value |
|------|--------|
| Window | 09:45 → 10:15 |
| Wings | 0–10 |
| Horizons | **5m**, **15m**, **09:16**, **prior EOD** |
| Win-rate | `wing_winrate_3d`, `wing_winrate_7d` |

Outputs: `data/features/v1/nifty/combine_data_strangle_eod_explainable_0945_1015_lean_15m/`
"""
    ),
    code(
        f"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)

HERE = Path.cwd().resolve()
FEAT_DIR = HERE if HERE.name == "feature_new" else HERE / "feature_new"
LIB_NAME = "{LIB_NAME}"
if not (FEAT_DIR / LIB_NAME).exists():
    candidates = [
        HERE
        / "algotrademodel"
        / "scripts"
        / "nifty_v1"
        / "training"
        / "strangle_eod_pnl_maxloss_recovery"
        / "feature_new",
        HERE.parent / "feature_new",
        HERE / "feature_new",
    ]
    for c in candidates:
        if (c / LIB_NAME).exists():
            FEAT_DIR = c
            break

sys.path.insert(0, str(FEAT_DIR))
import importlib
import combine_lean_0945_1015_15m_lib as lean

lean = importlib.reload(lean)

print("Lib:", FEAT_DIR / LIB_NAME)
print("Model features:", len(lean.MODEL_FEATURE_COLS))
print("Horizons:", [t for t, _ in lean.HORIZONS])
display(pd.DataFrame([{{"group": k, "n": len(v), "cols": ", ".join(v)}} for k, v in lean.SIGNAL_GROUPS.items()]))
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
    md("## Feature catalog (lean 15m)"),
    code(
        """
cat = pd.DataFrame(
    [{"feature": f, **lean.FEATURE_EXPLAINABILITY.get(f, {})} for f in lean.MODEL_FEATURE_COLS]
)
display(cat)
OUT_DIR.mkdir(parents=True, exist_ok=True)
cat.to_csv(OUT_DIR / "FEATURE_CATALOG.csv", index=False)
print("saved", OUT_DIR / "FEATURE_CATALOG.csv")
print("d_*_15m count:", sum(1 for c in lean.MODEL_FEATURE_COLS if c.endswith("_15m")))
print("d_*_0945 count (expect 0):", sum(1 for c in lean.MODEL_FEATURE_COLS if c.endswith("_0945")))
"""
    ),
    md(
        """
## Build all quarters

Reads:
- `option_features_strangle_pair_1m`
- `NIFTY_SPOT_FEATURES` + raw India VIX 1m
- option processed (09:16 / 5m / 15m / prior-EOD snaps)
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
assert not any(c.endswith("_0945") for c in sample.columns if c.startswith("d_"))
assert any(c.endswith("_15m") for c in lean.MODEL_FEATURE_COLS if c.startswith("d_"))
display(sample.head(3))
display(sample[lean.MODEL_FEATURE_COLS].describe().T.round(4).head(20))
"""
    ),
    md(
        """
## Notes

- Same 09:45–10:15 emit window as the original lean combine.
- **15m** is rolling (`t` vs `t-15m`); at 09:45 that uses 09:30 tape.
- Original lean’s fixed `*_0945` deltas are **not** built here.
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
