"""Create lean recovery combine features notebook (10:00–14:00)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name(
    "combine_features_strangle_eod_explainable_1000_1400_lean.ipynb"
)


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
# Strangle EOD — lean recovery features (10:00–14:00)

Companion to the 09:45–10:15 lean entry combine, adapted for the **recovery** monitor window.

**Strike locking (important):** features are built on the **entry strikes**, not on “current wing_k vs spot” at `t`.

Entry is a **5m grid 09:45 → 10:15** (09:45, 09:50, …, 10:15). For each entry timestamp, freeze that
bar’s `wing_k` / `pe_strike` / `ce_strike` / `entry_spot`, then MTM those same strikes on recovery bars
with `Datetime >= entry_datetime` inside 10:00–14:00.

Example: enter at 09:50, wing 3 → PE 24200 / CE 24500. At 11:00 those strikes are still used even if
spot moved so they would look like wing 2 or 4. `d_*_entry` is vs **that** 09:50 snapshot.

- **Trade entry freeze:** every 5m in 09:45–10:15
- **Monitor window:** 10:00 → 14:00 (5-minute emit; only after entry)
- **Wings:** 0–10 at **entry**; nearest + next-nearest expiry only
- **Deltas (same locked strikes):**
  1. **5m vs current** — `t` vs `t-5m`
  2. **15m vs current** — `t` vs `t-15m`
  3. **1h vs current** — `t` vs `t-1h`; if missing, fall back to **09:16**
  4. **Since entry** — `t` vs `entry_datetime`
  5. **09:16 vs current** — early open
  6. **Prior EOD vs current** — prior day 15:15 → `t`
- **Spot path:** `d_spot_pct_{5m,15m,1h,entry,0916,prior_eod}` plus levels `Spot_Close`, `entry_spot`
- **Win-rate:** `wing_winrate_3d` / `wing_winrate_7d` on **entry** `wing_k`
- **No** underwater/MTM target in this combine — join at training time

Outputs: `data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery/`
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
FEAT_DIR = HERE if HERE.name == "feature_recovery" else HERE / "feature_recovery"
LIB_NAME = "combine_lean_1000_1400_lib.py"
if not (FEAT_DIR / LIB_NAME).exists():
    candidates = [
        HERE
        / "algotrademodel"
        / "scripts"
        / "nifty_v1"
        / "training"
        / "strangle_eod_pnl_maxloss_recovery"
        / "feature_recovery",
        HERE.parent / "feature_recovery",
        HERE / "feature_recovery",
    ]
    for c in candidates:
        if (c / LIB_NAME).exists():
            FEAT_DIR = c
            break

sys.path.insert(0, str(FEAT_DIR))
import importlib
import combine_lean_1000_1400_lib as lean

lean = importlib.reload(lean)  # pick up lib edits without kernel restart

print("Lib:", FEAT_DIR / LIB_NAME)
print("Model features:", len(lean.MODEL_FEATURE_COLS))
print("Horizons:", [t for t, _ in lean.HORIZONS])
print("Emit step (min):", lean.OUTPUT_STEP_MIN)
print("Entry grid:", lean.TRADE_ENTRY_START, "->", lean.TRADE_ENTRY_END, lean.entry_grid_times())
print("Monitor:", lean.MONITOR_START, "->", lean.MONITOR_END)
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
print("Entry grid:", lean.TRADE_ENTRY_START, "->", lean.TRADE_ENTRY_END, lean.entry_grid_times())
print("Monitor:", lean.MONITOR_START, "->", lean.MONITOR_END)
print("Emit every", lean.OUTPUT_STEP_MIN, "minutes (t >= entry_datetime)")
print("Wings:", WINGS)
print("Years:", YEARS or "(auto)")
"""
    ),
    md("## Feature catalog (lean recovery)"),
    code(
        """
cat = pd.DataFrame(
    [{"feature": f, **lean.FEATURE_EXPLAINABILITY.get(f, {})} for f in lean.MODEL_FEATURE_COLS]
)
display(cat)
OUT_DIR.mkdir(parents=True, exist_ok=True)
cat.to_csv(OUT_DIR / "FEATURE_CATALOG.csv", index=False)
print("saved", OUT_DIR / "FEATURE_CATALOG.csv")
"""
    ),
    md(
        """
## Build all quarters

Reads:
- `option_features_strangle_pair_1m` (**09:45–10:15 5m grid** → freeze entry strikes / wing_k per entry time)
- option processed (locked-strike levels + 5m/15m/1h/entry/09:16/prior-EOD)
- `NIFTY_SPOT_FEATURES` + raw India VIX 1m
- `target_variable_strangle_pnl_eod_maxloss` (winrate 3d/7d on entry wing)

Writes `*_5m.parquet` (5m emit grid for sample control).
"""
    ),
    code(
        """
OUT = lean.run_all(repo=REPO, years=YEARS, wings=WINGS)
print("Done. Outputs under:", OUT)
print("Parquets:", len(list(OUT.glob("NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_5m.parquet"))))
"""
    ),
    md("## Sanity check (one quarter)"),
    code(
        """
files = sorted(OUT_DIR.glob("NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_5m.parquet"))
assert files, "no output files — run build cell"
sample = pd.read_parquet(files[-1])
display(Markdown(f"### Sample `{files[-1].name}`"))
print("rows", len(sample), "cols", len(sample.columns))
print("wings", sorted(sample["wing_k"].unique()))
print("time", sample["Datetime"].dt.time.min(), "->", sample["Datetime"].dt.time.max())
mins = sample["Datetime"].dt.minute
print("emit minutes unique (expect multiples of 5):", sorted(mins.unique().tolist())[:12], "...")
missing = [c for c in lean.MODEL_FEATURE_COLS if c not in sample.columns]
print("missing model cols", missing)
# Strikes should be stable within (TradeDate, entry_datetime, wing_k, ExpiryDate) across recovery
stab = (
    sample.groupby(["TradeDate", "entry_datetime", "wing_k", "ExpiryDate"])[["pe_strike", "ce_strike"]]
    .nunique()
    .max()
)
print("max unique pe/ce strikes per entry contract (expect 1,1):", tuple(stab.tolist()))
print("entry times:", sorted(sample["entry_datetime"].dt.time.unique()))
print("has entry_spot:", "entry_spot" in sample.columns, "| d_spot_pct_entry:", "d_spot_pct_entry" in sample.columns)
delta_cols = [c for c in lean.MODEL_FEATURE_COLS if c.startswith("d_")]
print("delta cols:", len(delta_cols))
display(sample.head(3))
display(sample[lean.MODEL_FEATURE_COLS].describe().T.round(4).head(20))
"""
    ),
    md(
        """
## Notes

- **Do not** re-select wing strikes from spot at recovery `t` — that was the old bug.
- Entry freezes on the **09:45–10:15 5m grid**; each `entry_datetime` keeps its own strikes / `wing_k`.
- Recovery monitor is **10:00–14:00**, only bars with `Datetime >= entry_datetime`.
- Prefer **5m / 15m / 1h / since-entry / 09:16 / prior EOD** deltas; 1h uses 09:16 if `t-1h` missing.
- Spot path is first-class: `entry_spot`, `Spot_Close`, and `d_spot_pct_*` on every horizon.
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
