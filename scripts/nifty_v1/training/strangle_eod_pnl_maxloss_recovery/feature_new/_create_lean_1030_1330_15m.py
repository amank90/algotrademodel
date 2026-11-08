"""Create lean 10:30-13:30 combine lib + notebook (fork of 0945-1015 lean 15m)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC_LIB = HERE / "combine_lean_0945_1015_15m_lib.py"
DST_LIB = HERE / "combine_lean_1030_1330_15m_lib.py"
DST_NB = HERE / "combine_features_strangle_eod_explainable_1030_1330_lean_15m.ipynb"
LIB_NAME = DST_LIB.name
LIB_MOD = DST_LIB.stem


def build_lib() -> None:
    text = SRC_LIB.read_text(encoding="utf-8")
    replacements = [
        (
            "Lean combine helpers for strangle EOD features in 09:45–10:15.\n"
            "\n"
            "Same as features/combine_lean_0945_1015_lib, except the fixed 09:45\n"
            "horizon is replaced by a rolling 15m lookback:\n"
            "\n"
            "At each bar t (e.g. 10:00), levels + multi-horizon deltas:\n"
            "  - t vs t-5m   (e.g. 09:55 -> 10:00)\n"
            "  - t vs t-15m  (e.g. 09:45 -> 10:00)\n"
            "  - t vs 09:16  (early open)\n"
            "  - t vs prior EOD 15:15 (overnight)\n"
            "\n"
            "Universe: wings 0..10, nearest expiry + next-nearest expiry only.\n"
            "Win-rate: wing_winrate_3d / 7d (no yesterday-only).\n",
            "Lean combine helpers for strangle EOD features in 10:30–13:30.\n"
            "\n"
            "Fork of combine_lean_0945_1015_15m_lib with emit window 10:30–13:30.\n"
            "Rolling 15m lookback (not a fixed morning anchor):\n"
            "\n"
            "At each bar t (e.g. 12:00), levels + multi-horizon deltas:\n"
            "  - t vs t-5m   (e.g. 11:55 -> 12:00)\n"
            "  - t vs t-15m  (e.g. 11:45 -> 12:00)\n"
            "  - t vs 09:16  (early open)\n"
            "  - t vs prior EOD 15:15 (overnight)\n"
            "\n"
            "Universe: wings 0..10, nearest expiry + next-nearest expiry only.\n"
            "Win-rate: wing_winrate_3d / 7d (no yesterday-only).\n",
        ),
        (
            "ENTRY_START = dt_time(9, 45)\nENTRY_END = dt_time(10, 15)",
            "ENTRY_START = dt_time(10, 30)\nENTRY_END = dt_time(13, 30)",
        ),
        (
            "combine_data_strangle_eod_explainable_0945_1015_lean_15m",
            "combine_data_strangle_eod_explainable_1030_1330_lean_15m",
        ),
        (
            "at prior EOD + 09:16..10:15 (for lookbacks).",
            "at prior EOD + 09:16 and 10:15..13:30 (for lookbacks).",
        ),
        (
            "    # Timestamps to materialize per trade day: 09:16 and every minute 09:30..10:15\n"
            "    # (09:30 needed for 15m lookback at 09:45; 09:40 also covers 5m)\n"
            '    session_times = [ANCHOR_0916] + [\n'
            '        t.time()\n'
            '        for t in pd.date_range("1990-01-01 09:30:00", "1990-01-01 10:15:00", freq="1min")\n'
            "    ]\n",
            "    # Timestamps to materialize per trade day: 09:16 and every minute 10:15..13:30\n"
            "    # (10:15 needed for 15m lookback at 10:30; 10:25 covers 5m)\n"
            '    session_times = [ANCHOR_0916] + [\n'
            '        t.time()\n'
            '        for t in pd.date_range("1990-01-01 10:15:00", "1990-01-01 13:30:00", freq="1min")\n'
            "    ]\n",
        ),
        (
            '"why": "Value at t minus value at t-15m (e.g. 09:45 vs 10:00)"',
            '"why": "Value at t minus value at t-15m (e.g. 11:45 vs 12:00)"',
        ),
        (
            '"why": "Value at t minus value at t-5m (e.g. 09:55 vs 10:00)"',
            '"why": "Value at t minus value at t-5m (e.g. 11:55 vs 12:00)"',
        ),
        (
            '("5m", "t_minus_5m"),       # e.g. 09:55 vs 10:00\n'
            '    ("15m", "t_minus_15m"),     # e.g. 09:45 vs 10:00 (rolling)',
            '("5m", "t_minus_5m"),       # e.g. 11:55 vs 12:00\n'
            '    ("15m", "t_minus_15m"),     # e.g. 11:45 vs 12:00 (rolling)',
        ),
        (
            '"5m": "t vs t-5m (e.g. 09:55 vs 10:00)"',
            '"5m": "t vs t-5m (e.g. 11:55 vs 12:00)"',
        ),
        (
            '"15m": "t vs t-15m (e.g. 09:45 vs 10:00)"',
            '"15m": "t vs t-15m (e.g. 11:45 vs 12:00)"',
        ),
        (
            '"Fork of 0945_1015_lean with rolling 15m instead of fixed 09:45 anchor"',
            '"Fork of 0945_1015_lean_15m with emit window 10:30–13:30"',
        ),
    ]
    for old, new in replacements:
        if old not in text:
            raise SystemExit(f"pattern not found:\n{old[:120]!r}")
        text = text.replace(old, new)
    DST_LIB.write_text(text, encoding="utf-8")
    print("wrote", DST_LIB)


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


def build_nb() -> None:
    cells = [
        md(
            """
# Strangle EOD — lean explainable features (10:30–13:30, **15m** horizon)

Fork of `combine_features_strangle_eod_explainable_0945_1015_lean_15m.ipynb`.

**Only change vs morning lean 15m:** emit window **10:30 → 13:30** (same horizons / wings / win-rate).

| Item | Value |
|------|--------|
| Window | 10:30 → 13:30 |
| Wings | 0–10 |
| Horizons | **5m**, **15m**, **09:16**, **prior EOD** |
| Win-rate | `wing_winrate_3d`, `wing_winrate_7d` |

Outputs: `data/features/v1/nifty/combine_data_strangle_eod_explainable_1030_1330_lean_15m/`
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
import {LIB_MOD} as lean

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
assert sample["Datetime"].dt.time.min() >= lean.ENTRY_START
assert sample["Datetime"].dt.time.max() <= lean.ENTRY_END
assert not any(c.endswith("_0945") for c in sample.columns if c.startswith("d_"))
assert any(c.endswith("_15m") for c in lean.MODEL_FEATURE_COLS if c.startswith("d_"))
display(sample.head(3))
display(sample[lean.MODEL_FEATURE_COLS].describe().T.round(4).head(20))
"""
        ),
        md(
            """
## Notes

- Emit window is **10:30–13:30** (vs morning lean 09:45–10:15).
- **15m** is rolling (`t` vs `t-15m`); at 10:30 that uses 10:15 tape.
- Same feature set / horizons as `0945_1015_lean_15m`.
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
    DST_NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("wrote", DST_NB)


if __name__ == "__main__":
    build_lib()
    build_nb()
    # quick import check
    import importlib.util

    spec = importlib.util.spec_from_file_location(LIB_MOD, DST_LIB)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    assert str(mod.ENTRY_START) == "10:30:00"
    assert str(mod.ENTRY_END) == "13:30:00"
    assert "1030_1330" in str(mod.out_dir(mod.find_repo_dir()))
    print("import ok | features", len(mod.MODEL_FEATURE_COLS))
