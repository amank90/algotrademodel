"""Build test_buy_next end-to-end notebook:

1) next-nearest buy target (same as target_variable_nifty_directional_buy_one_leg_next_nearest_0945_1400_1m)
2) combine features (same as combine_features_one_leg_eod_0945_1400_next_nearest)
3) rolling weekly train with OOT weeks 2026-08-24 → first week of Nov 2026
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
OUT = ROOT / (
    "pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb"
)
TARGET_SRC = (
    PARENT
    / "target"
    / "target_variable_nifty_directional_buy_one_leg_next_nearest_0945_1400_1m.ipynb"
)
ROLLING_SRC = (
    PARENT
    / "training_buy_next"
    / "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb"
)


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(src),
    }


def _lines(src: str) -> list[str]:
    lines = src.split("\n")
    if lines and lines[-1] == "":
        return [ln + "\n" for ln in lines[:-1]]
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])


def clear(cell: dict) -> dict:
    out = dict(cell)
    if out.get("cell_type") == "code":
        out["outputs"] = []
        out["execution_count"] = None
    out["metadata"] = {}
    return out


def adapt_source(src: str, *, remap: list[tuple[str, str]]) -> str:
    for a, b in remap:
        src = src.replace(a, b)
    return src


cells: list[dict] = []

cells.append(
    md(
        """# Test buy next-nearest — target + combine + rolling OOT (Aug 24 → early Nov 2026)

End-to-end test book under `test_buy_next`. Same logic as:

- `target/target_variable_nifty_directional_buy_one_leg_next_nearest_0945_1400_1m`
- `features/combine_features_one_leg_eod_0945_1400_next_nearest`
- `training_buy_next/train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot`

| Item | Rule |
|------|------|
| First OOT week | **2026-08-24 → 2026-08-28** (week of 24 Aug) |
| Last OOT week | **2026-11-02 → 2026-11-06** (first Mon–Fri week of November) |
| Train window | Friday before OOT Monday − **6 months** |
| Horizons | 10m / 15m / 20m / 30m |
| Universe | next-nearest expiry · CE+PE · bars 09:45–14:00 |
| Label | `y=1` if premium return % > **2.0** (same as W1 / rolling) |

### Run order (this notebook)

1. **Part A — Target** → writes/updates `target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400`
2. **Part B — Combine** → writes/updates `combine_data_one_leg_directional_eod_0945_1400_next_nearest`
3. **Part C — Rolling train** → models under `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026/{YYYY-MM-DD}/{horizon}/`

`SKIP_EXISTING` / `FORCE_REBUILD` knobs are in each part. Actual last OOT week follows available option/combine dates, capped at `DATA_THROUGH`.

**Note:** if `NIFTY_OPTION_PROCESSED_2026` is not yet extended through early November, Part A/B only label available days and Part C trains only OOT weeks present in combine (still starting 2026-08-24).
"""
    )
)

cells.append(md("## Shared test calendar"))

cells.append(
    code(
        """from __future__ import annotations

import gc
import json
import pickle
import sys
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from IPython.display import Markdown, display


def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"

# OOT test window
OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")  # week of 24 Aug 2026
DATA_THROUGH = pd.Timestamp("2026-11-07")  # include first week of Nov (Mon 2026-11-02)
TRAIN_MONTHS = 6
INCLUDE_LAST_WEEK_AS_OOT = True

# Target / combine years needed for 6m lookback before first OOT + Nov window
FEATURE_YEARS = [2025, 2026]

print("Repo:", REPO_DIR)
print(
    f"Test OOT: {OOT_FIRST_MONDAY.date()} -> through {DATA_THROUGH.date()} | "
    f"train lookback={TRAIN_MONTHS}m | feature years={FEATURE_YEARS}"
)
# Expected OOT Mondays (calendar); Part C keeps only weeks with bars in combine
_expected = pd.date_range(OOT_FIRST_MONDAY, DATA_THROUGH, freq="7D")
print("Expected OOT Mondays:", [d.date() for d in _expected])
"""
    )
)

# ---------------------------------------------------------------------------
# Part A — Target (clone helpers + run from source notebook)
# ---------------------------------------------------------------------------
tgt_nb = json.loads(TARGET_SRC.read_text(encoding="utf-8"))

cells.append(md("## Part A — Target (next-nearest buy · 09:45–14:00)"))

# target imports already covered; take config cell (2) and helpers (4) and run (6)
tgt_remap = [
    (
        'YEARS: list[int] | None = [2021, 2022, 2023, 2024, 2025, 2026]',
        "YEARS: list[int] | None = [2026]  # extend/rebuild current year for Aug→Nov test window",
    ),
    (
        "FORCE_REBUILD = True",
        "FORCE_REBUILD = True  # rebuild 2026 quarters (needed to pick up new option days through Nov)",
    ),
    (
        'print("Repo:", REPO_DIR)\n'
        'print("Out:", OUT_DIR)\n',
        'print("Repo:", REPO_DIR)\n'
        'print("Out:", OUT_DIR)\n'
        'print("Test YEARS=", YEARS, "FORCE_REBUILD=", FORCE_REBUILD)\n',
    ),
]

# Config cell: skip find_repo (already done); adapt YEARS / FORCE
cfg_src = "".join(tgt_nb["cells"][2]["source"])
# Remove find_repo / REPO_DIR / NIFTY_DIR redefinitions — keep OUT_DIR onward
marker = 'OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"'
if marker not in cfg_src:
    raise RuntimeError("target config marker missing")
cfg_tail = cfg_src[cfg_src.index(marker) :]
cfg_tail = adapt_source(cfg_tail, remap=tgt_remap)
cells.append(
    code(
        "# --- target config (writes into the standard next-nearest target dir) ---\n" + cfg_tail
    )
)

helpers_src = "".join(tgt_nb["cells"][4]["source"])
cells.append(md("### Target helpers"))
cells.append(code(helpers_src))

run_src = "".join(tgt_nb["cells"][6]["source"])
cells.append(md("### Run target years / quarters"))
cells.append(code(run_src))

# ---------------------------------------------------------------------------
# Part B — Combine
# ---------------------------------------------------------------------------
cells.append(md("## Part B — Combine features (next-nearest · 09:45–14:00)"))

cells.append(
    code(
        """FEAT_DIR = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "directional_one_leg_strangle_eod_pnl"
    / "features"
)
LIB_NAME = "combine_one_leg_0945_1400_next_nearest_lib.py"
if not (FEAT_DIR / LIB_NAME).exists():
    raise FileNotFoundError(FEAT_DIR / LIB_NAME)
sys.path.insert(0, str(FEAT_DIR))

import importlib
import combine_one_leg_0945_1400_next_nearest_lib as one_leg

one_leg = importlib.reload(one_leg)

COMBINE_SKIP_EXISTING = False  # False: refresh FEATURE_YEARS (needed after target rebuild)
print("Lib:", FEAT_DIR / LIB_NAME)
print("Model features:", len(one_leg.MODEL_FEATURE_COLS))
print("Window:", one_leg.ENTRY_START, "->", one_leg.ENTRY_END)
print("Target:", one_leg.target_dir(REPO_DIR))
print("Out:", one_leg.out_dir(REPO_DIR))
print("Years:", FEATURE_YEARS, "| skip_existing=", COMBINE_SKIP_EXISTING)
"""
    )
)

cells.append(
    code(
        """COMBINE_OUT = one_leg.run_all(
    REPO_DIR,
    years=list(FEATURE_YEARS),
    skip_existing=bool(COMBINE_SKIP_EXISTING),
)
print("Combine out:", COMBINE_OUT)
# quick coverage check
fps = sorted(COMBINE_OUT.glob("NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_*_1m.parquet"))
print("files:", len(fps))
if fps:
    last = pd.read_parquet(fps[-1], columns=["Datetime"], engine="pyarrow")
    print(
        "last file", fps[-1].name,
        "->", pd.to_datetime(last["Datetime"]).max(),
    )
"""
    )
)

# ---------------------------------------------------------------------------
# Part C — Rolling (adapt existing rolling notebook cells)
# ---------------------------------------------------------------------------
cells.append(
    md(
        """## Part C — Rolling weekly train (OOT Aug 24 → early Nov 2026)

One model per `(OOT Monday × horizon)` under the **test** model group. Resume with `SKIP_EXISTING=True`.
"""
    )
)

roll_nb = json.loads(ROLLING_SRC.read_text(encoding="utf-8"))
roll_remap = [
    (
        "# One-leg **BUY next-nearest** — rolling weekly binary (09:45–14:00) · horizons `10m / 15m / 20m / 30m`",
        "# Part C continued — rolling weekly binary (test OOT window)",
    ),
    (
        "Walk-forward weekly OOT from the **first week of July 2021** through the **last week available through Aug 2026**.",
        "Walk-forward weekly OOT from **2026-08-24** through the **first week of November 2026** (cap `DATA_THROUGH`).",
    ),
    (
        "| First OOT week | First Monday on/after 2021-07-01 → **2021-07-05 … 2021-07-09** |",
        "| First OOT week | **2026-08-24 … 2026-08-28** |",
    ),
    (
        "| Last OOT week | Last Mon–Fri week present in combine/target (cap `DATA_THROUGH`, ~Aug 2026) |",
        "| Last OOT week | Last Mon–Fri week present in combine/target (cap `DATA_THROUGH` = **2026-11-07**, first Nov week) |",
    ),
    (
        "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling",
        "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026",
    ),
    (
        'OOT_FIRST_MONDAY = pd.Timestamp("2021-07-05")  # first Mon on/after 2021-07-01',
        'OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")  # test: week of 24 Aug 2026',
    ),
    (
        'DATA_THROUGH = pd.Timestamp("2026-08-31")  # cap; actual last day from data',
        'DATA_THROUGH = pd.Timestamp("2026-11-07")  # cap through first week of Nov 2026',
    ),
    (
        'LOAD_START = pd.Timestamp("2021-01-01")',
        'LOAD_START = pd.Timestamp("2025-07-01")  # covers 6m before 2026-08-24 with buffer',
    ),
]

# Skip rolling notebook's early import/config if already defined — use cells from markdown title through end,
# but replace the config cell carefully.
# Rolling cells: 0 md, 1 imports, 2 md Config, 3 config, 4 md load, 5 load, ...
# We'll append from cell 2 onward with remaps, but rewrite config to reuse shared OOT constants.

for i, cell in enumerate(roll_nb["cells"]):
    if i < 2:
        # skip title + imports (already have imports/shared calendar)
        continue
    src = "".join(cell.get("source", []))
    src = adapt_source(src, remap=roll_remap)
    # make config cell reuse shared OOT_FIRST_MONDAY / DATA_THROUGH if present
    if i == 3:
        # ensure MODEL_GROUP test name and OOT dates stick; also avoid redefining REPO_DIR path incorrectly
        src = src.replace(
            "REPO_DIR = find_repo_dir(Path.cwd())\n"
            'NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"\n',
            "# reuse REPO_DIR / NIFTY_DIR / OOT_FIRST_MONDAY / DATA_THROUGH from shared calendar\n",
        )
        # Remove duplicate OOT assignments if shared already set — keep local assign for clarity
        if "OOT_FIRST_MONDAY = pd.Timestamp(\"2026-08-24\")" not in src:
            raise RuntimeError("rolling config OOT remap failed")
    if cell["cell_type"] == "markdown":
        cells.append(md(src))
    else:
        cells.append(code(src))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    compile("".join(c["source"]), f"cell_{i}", "exec")

ROOT.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
full = "\n".join("".join(c.get("source", [])) for c in cells)
assert "2026-08-24" in full
assert "2026-11-07" in full
assert "rolling_test_aug24_nov2026" in full
assert "combine_one_leg_0945_1400_next_nearest_lib" in full
assert "NEXT_NEAREST" in full or "next_nearest" in full
print("wrote", OUT)
print("cells", len(cells))
