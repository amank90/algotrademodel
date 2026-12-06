"""Build test_sell_strangle end-to-end notebook:

Part A: target_variable_nifty_strangle_pnl_eod_maxloss_0945_1400_1m (2026 rebuild)
Part B: three combines (first 0945-1015, recovery 1000-1400, second 1030-1330)
Part C: three rolling trainers for OOT 2026-08-24 → first week of Nov 2026
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARENT = ROOT.parent
OUT = ROOT / "pipeline_sell_strangle_target_combine_rolling_aug24_nov2026.ipynb"

TARGET_SRC = (
    PARENT.parent.parent
    / "target_variable"
    / "target_variable_nifty_strangle_pnl_eod_maxloss_0945_1400_1m.ipynb"
)
# path: scripts/nifty_v1/target_variable/...
TARGET_SRC = (
    PARENT.parents[1]  # nifty_v1
    / "target_variable"
    / "target_variable_nifty_strangle_pnl_eod_maxloss_0945_1400_1m.ipynb"
)

ROLLING = {
    "first_entry": PARENT
    / "training_new"
    / "train_strangle_eod_binary_lean_0945_1015_15m_rolling_oot.ipynb",
    "recovery": PARENT
    / "training_recovery"
    / "train_strangle_eod_binary_lean_1000_1400_recovery_rolling_oot.ipynb",
    "second_entry": PARENT
    / "training_second_entry"
    / "train_strangle_eod_binary_lean_1030_1330_15m_rolling_oot.ipynb",
}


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


def adapt(src: str, remaps: list[tuple[str, str]]) -> str:
    for a, b in remaps:
        src = src.replace(a, b)
    return src


cells: list[dict] = []

cells.append(
    md(
        """# Test sell strangle — target + 3 combines + 3 rolling models (Aug 24 → early Nov 2026)

One notebook for **first entry / recovery / second entry**.

| Piece | Source |
|-------|--------|
| Target | `target_variable_nifty_strangle_pnl_eod_maxloss_0945_1400_1m` → `target_variable_strangle_pnl_eod_maxloss_0945_1400` |
| First entry features | `combine_features_strangle_eod_explainable_0945_1015_lean_15m` |
| Recovery features | `combine_features_strangle_eod_explainable_1000_1400_lean` |
| Second entry features | `combine_features_strangle_eod_explainable_1030_1330_lean_15m` |
| First entry train | like `train_strangle_eod_binary_lean_0945_1015_15m_rolling_oot` |
| Recovery train | like `train_strangle_eod_binary_lean_1000_1400_recovery_rolling_oot` |
| Second entry train | like `train_strangle_eod_binary_lean_1030_1330_15m_rolling_oot` |

| Item | Rule |
|------|------|
| First OOT week | **2026-08-24 → 2026-08-28** |
| Last OOT week | **2026-11-02 → 2026-11-06** (first Mon–Fri week of November) |
| Options | `NIFTY_OPTION_PROCESSED_{year}.parquet` |
| VIX | all `data/raw_data/india_vix/INDIA_VIX*.parquet` (newest mtime wins overlaps) |

### Run order

1. **Part A — Target** (rebuild 2026)
2. **Part B — Combines** (2025–2026 for all three windows)
3. **Part C — Rolling** (three model groups under `*_test_aug24_nov2026`)

**Check:** first-entry + recovery combine libs now also take winrate labels from **`target_variable_strangle_pnl_eod_maxloss_0945_1400`** (same as second entry). Training labels in this test book all join that target.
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
VIX_DIR = REPO_DIR / "data" / "raw_data" / "india_vix"

OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")
DATA_THROUGH = pd.Timestamp("2026-11-07")
FEATURE_YEARS = [2025, 2026]
TARGET_YEARS = [2026]

print("Repo:", REPO_DIR)
print(f"Test OOT: {OOT_FIRST_MONDAY.date()} -> {DATA_THROUGH.date()}")
print("Expected OOT Mondays:", [d.date() for d in pd.date_range(OOT_FIRST_MONDAY, DATA_THROUGH, freq="7D")])
print("Option processed present:", sorted(p.name for p in NIFTY_DIR.glob("NIFTY_OPTION_PROCESSED_*.parquet")))
print("VIX raw present:", sorted(p.name for p in VIX_DIR.glob("INDIA_VIX*")) if VIX_DIR.is_dir() else [])
"""
    )
)

# ---------------------------------------------------------------------------
# Part A — Target
# ---------------------------------------------------------------------------
if not TARGET_SRC.exists():
    raise FileNotFoundError(TARGET_SRC)
tgt_nb = json.loads(TARGET_SRC.read_text(encoding="utf-8"))
cells.append(md("## Part A — Target (`0945_1400` maxloss)"))

# config cell is usually index 2
cfg = "".join(tgt_nb["cells"][2]["source"])
# drop find_repo / REPO / NIFTY redefs if present; keep from OUT_DIR
marker = 'OUT_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss_0945_1400"'
if marker not in cfg:
    raise RuntimeError("target OUT_DIR marker missing")
# Include CALENDAR_COMBINE_DIR if it sits just above OUT_DIR in the source config.
cal_marker = 'CALENDAR_COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_1m"'
start = cfg.index(cal_marker) if cal_marker in cfg and cfg.index(cal_marker) < cfg.index(marker) else cfg.index(marker)
cfg_tail = cfg[start:]
if cal_marker not in cfg_tail:
    cfg_tail = (
        'CALENDAR_COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_1m"\n' + cfg_tail
    )
cfg_tail = adapt(
    cfg_tail,
    [
        (
            "YEARS",
            "YEARS",  # noop placeholder; actual YEARS set below if present
        )
    ],
)
# common patterns for years / force
for old, new in [
    (
        "YEARS: list[int] | None = [2021, 2022, 2023, 2024, 2025, 2026]",
        "YEARS: list[int] | None = list(TARGET_YEARS)",
    ),
    (
        "YEARS = [2021, 2022, 2023, 2024, 2025, 2026]",
        "YEARS = list(TARGET_YEARS)",
    ),
    ("FORCE_REBUILD = False", "FORCE_REBUILD = True"),
    ("FORCE_REBUILD = True", "FORCE_REBUILD = True"),
    # Match training-time 0945_1400 target window (not 10:30-13:30)
    ("ENTRY_START = dt_time(10, 30)", "ENTRY_START = dt_time(9, 45)"),
    ("ENTRY_END = dt_time(13, 30)", "ENTRY_END = dt_time(14, 0)"),
    ("ENTRY_START = dt_time(9, 45)", "ENTRY_START = dt_time(9, 45)"),
    ("ENTRY_END = dt_time(14, 0)", "ENTRY_END = dt_time(14, 0)"),
]:
    if old in cfg_tail:
        cfg_tail = cfg_tail.replace(old, new)
# If YEARS not in config (quarters driven by combine list), inject
if "YEARS" not in cfg_tail and "TARGET_YEARS" not in cfg_tail:
    cfg_tail = "YEARS = list(TARGET_YEARS)\nFORCE_REBUILD = True\n" + cfg_tail

cells.append(code("# --- target config ---\n" + cfg_tail))

# helpers + run cells: find by markdown headers
helper_idx = run_idx = None
for i, c in enumerate(tgt_nb["cells"]):
    src = "".join(c.get("source", []))
    if c["cell_type"] == "markdown" and "Helpers" in src:
        helper_idx = i + 1
    if c["cell_type"] == "markdown" and "Run all" in src:
        run_idx = i + 1
if helper_idx is None or run_idx is None:
    # fallback known indices
    helper_idx, run_idx = 4, 6

cells.append(md("### Target helpers"))
cells.append(code("".join(tgt_nb["cells"][helper_idx]["source"])))
cells.append(md("### Run target"))
run_src = "".join(tgt_nb["cells"][run_idx]["source"])
# if run uses list_combine_quarters only, leave as-is; else ok
cells.append(code(run_src))

# ---------------------------------------------------------------------------
# Part B — Combines
# ---------------------------------------------------------------------------
cells.append(md("## Part B — Combine features (first / recovery / second)"))
cells.append(
    code(
        """BASE = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_eod_pnl_maxloss_recovery"
)
sys.path.insert(0, str(BASE / "feature_new"))
sys.path.insert(0, str(BASE / "feature_recovery"))

import importlib
import combine_lean_0945_1015_15m_lib as first_lib
import combine_lean_1000_1400_lib as recovery_lib
import combine_lean_1030_1330_15m_lib as second_lib

first_lib = importlib.reload(first_lib)
recovery_lib = importlib.reload(recovery_lib)
second_lib = importlib.reload(second_lib)

print("First target_eod_dir:", first_lib.target_eod_dir(REPO_DIR))
print("Recovery target_eod_dir:", recovery_lib.target_eod_dir(REPO_DIR))
print("Second target_eod_dir:", second_lib.target_eod_dir(REPO_DIR))
assert "0945_1400" in str(first_lib.target_eod_dir(REPO_DIR))
assert "0945_1400" in str(recovery_lib.target_eod_dir(REPO_DIR))
assert "0945_1400" in str(second_lib.target_eod_dir(REPO_DIR))

# smoke: VIX discovery includes latest file
_sv = first_lib.load_spot_vix(REPO_DIR)
print("spot+vix rows", len(_sv), "max", _sv["Datetime"].max())
del _sv
gc.collect()
"""
    )
)

cells.append(
    code(
        """print("\\n=== FIRST ENTRY combine 09:45-10:15 ===")
FIRST_OUT = first_lib.run_all(repo=REPO_DIR, years=list(FEATURE_YEARS))
print("First out:", FIRST_OUT)

print("\\n=== RECOVERY combine 10:00-14:00 ===")
RECOVERY_OUT = recovery_lib.run_all(repo=REPO_DIR, years=list(FEATURE_YEARS))
print("Recovery out:", RECOVERY_OUT)

print("\\n=== SECOND ENTRY combine 10:30-13:30 ===")
SECOND_OUT = second_lib.run_all(repo=REPO_DIR, years=list(FEATURE_YEARS))
print("Second out:", SECOND_OUT)
"""
    )
)

# ---------------------------------------------------------------------------
# Part C — three rolling sections
# ---------------------------------------------------------------------------
MODEL_REMAPS = {
    "first_entry": {
        "title": "### Part C1 — First entry rolling (09:45–10:15)",
        "remaps": [
            (
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss"',
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss_0945_1400"',
            ),
            (
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
            ),
            (
                'MODEL_GROUP = "strangle_eod_binary_lean_0945_1015_15m_rolling"',
                'MODEL_GROUP = "strangle_eod_binary_lean_0945_1015_15m_rolling_test_aug24_nov2026"',
            ),
            (
                'OOT_FIRST_MONDAY = pd.Timestamp("2021-07-05")  # first Monday on/after 2021-07-01 (Q3)',
                'OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")  # test window start',
            ),
            (
                'DATA_THROUGH = pd.Timestamp("2026-09-30")      # Q3 2026 cap; actual last day comes from data',
                'DATA_THROUGH = pd.Timestamp("2026-11-07")  # through first week of Nov 2026',
            ),
            (
                'raw = load_joined(pd.Timestamp("2021-01-01"), DATA_THROUGH)',
                'raw = load_joined(pd.Timestamp("2025-07-01"), DATA_THROUGH)',
            ),
        ],
    },
    "recovery": {
        "title": "### Part C2 — Recovery rolling (10:00–14:00)",
        "remaps": [
            (
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss"',
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss_0945_1400"',
            ),
            (
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{TARGET_INTERVAL_MIN}m.parquet"',
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{year}_Q{quarter}_{TARGET_INTERVAL_MIN}m.parquet"',
            ),
            (
                'MODEL_GROUP = "strangle_eod_binary_lean_1000_1400_recovery_rolling"',
                'MODEL_GROUP = "strangle_eod_binary_lean_1000_1400_recovery_rolling_test_aug24_nov2026"',
            ),
            (
                'OOT_FIRST_MONDAY = pd.Timestamp("2021-07-05")  # first Monday on/after 2021-07-01 (Q3)',
                'OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")  # test window start',
            ),
            (
                'DATA_THROUGH = pd.Timestamp("2026-09-30")      # Q3 2026 cap; actual last day comes from data',
                'DATA_THROUGH = pd.Timestamp("2026-11-07")  # through first week of Nov 2026',
            ),
            (
                'trade_days = collect_trade_days(pd.Timestamp("2021-01-01"), DATA_THROUGH)',
                'trade_days = collect_trade_days(pd.Timestamp("2025-07-01"), DATA_THROUGH)',
            ),
        ],
    },
    "second_entry": {
        "title": "### Part C3 — Second entry rolling (10:30–13:30)",
        "remaps": [
            (
                'MODEL_GROUP = "strangle_eod_binary_lean_1030_1330_15m_rolling"',
                'MODEL_GROUP = "strangle_eod_binary_lean_1030_1330_15m_rolling_test_aug24_nov2026"',
            ),
            (
                'OOT_FIRST_MONDAY = pd.Timestamp("2021-07-05")  # first Monday on/after 2021-07-01 (Q3)',
                'OOT_FIRST_MONDAY = pd.Timestamp("2026-08-24")  # test window start',
            ),
            (
                'DATA_THROUGH = pd.Timestamp("2026-09-30")      # Q3 2026 cap; actual last day comes from data',
                'DATA_THROUGH = pd.Timestamp("2026-11-07")  # through first week of Nov 2026',
            ),
            (
                'raw = load_joined(pd.Timestamp("2021-01-01"), DATA_THROUGH)',
                'raw = load_joined(pd.Timestamp("2025-07-01"), DATA_THROUGH)',
            ),
        ],
    },
}

cells.append(
    md(
        """## Part C — Rolling weekly train (3 models)

OOT weeks **2026-08-24 → first week of Nov 2026**. Each section mirrors its production rolling notebook with a **test** model group and `TARGET_DIR = target_variable_strangle_pnl_eod_maxloss_0945_1400`.
"""
    )
)

for key, meta in MODEL_REMAPS.items():
    src_nb = json.loads(ROLLING[key].read_text(encoding="utf-8"))
    cells.append(md(meta["title"]))
    # skip original title+imports (0,1); keep from Config onward
    for i, cell in enumerate(src_nb["cells"]):
        if i < 2:
            continue
        src = "".join(cell.get("source", []))
        src = adapt(src, meta["remaps"])
        # reuse shared REPO_DIR if config redefines it
        src = src.replace(
            "REPO_DIR = find_repo_dir(Path.cwd())\n"
            'NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"\n',
            "# reuse REPO_DIR / NIFTY_DIR from shared calendar\n",
        )
        if cell["cell_type"] == "markdown":
            cells.append(md(src))
        else:
            cells.append(code(src))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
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
assert "0945_1015_15m_rolling_test_aug24_nov2026" in full
assert "1000_1400_recovery_rolling_test_aug24_nov2026" in full
assert "1030_1330_15m_rolling_test_aug24_nov2026" in full
assert "combine_lean_0945_1015_15m_lib" in full
assert "combine_lean_1000_1400_lib" in full
assert "combine_lean_1030_1330_15m_lib" in full
print("wrote", OUT)
print("cells", len(cells))
print("TARGET_SRC exists", TARGET_SRC.exists())
