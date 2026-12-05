"""June–July 2026 test_pipeline (balanced AND-gate + 60d pre-June thr weeks).

Saved under strangle_new_strategy_model/; still reuses buy-next jun/jul notebook
+ shared combine/target feature dirs from directional_one_leg_strangle_eod_pnl.

Variants (env TEST_PIPELINE_VARIANT or run_all --variant):
  aligned  — ALIGN_TO_MAIN_CACHE=True (features+returns overlay; rebuild y_pos_*)
  noalign  — scratch join only (keeps the ~637 duplicate-OHLC drifts); separate model group
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
STRANGLE_ROOT = HERE.parent
# Buy-next notebooks / feature libs live next to this package.
BUY_NEXT_ROOT = STRANGLE_ROOT.parent / "directional_one_leg_strangle_eod_pnl"
TEST_BUY_NEXT = BUY_NEXT_ROOT / "test_buy_next"
FEATURES_DIR = BUY_NEXT_ROOT / "features"
JUN_JUL_PIPELINE_NB = (
    TEST_BUY_NEXT / "pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
)


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or HERE).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir()
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"

# ---------------------------------------------------------------------------
# Calendar
# First week of June 2026 = Mon 2026-06-01.
# 60 calendar days before ≈ 2026-04-02 → first OOT Monday on/after = 2026-04-06.
# ---------------------------------------------------------------------------
OOT_FIRST_MONDAY = pd.Timestamp("2026-04-06")
STRATEGY_START = pd.Timestamp("2026-06-01")
DATA_THROUGH = pd.Timestamp("2026-07-31")
TRAIN_MONTHS = 6
LOAD_START = pd.Timestamp("2025-09-01")
FEATURE_YEARS = [2025, 2026]
TARGET_YEARS = [2026]

THR_TUNE_START = OOT_FIRST_MONDAY
THR_TUNE_END = pd.Timestamp("2026-05-29")

# ---------------------------------------------------------------------------
# Variant: aligned (MAIN overlay) vs noalign (scratch, keep ~637 diffs)
# ---------------------------------------------------------------------------
VARIANT = os.environ.get("TEST_PIPELINE_VARIANT", "aligned").strip().lower()
if VARIANT not in {"aligned", "noalign"}:
    raise ValueError(f"TEST_PIPELINE_VARIANT must be aligned|noalign, got {VARIANT!r}")

MAIN_MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
MAIN_MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / MAIN_MODEL_GROUP
MAIN_JOINED_CACHE = MAIN_MODEL_DIR / "_cache_joined_buy_next_0945_1400_f32.parquet"

if VARIANT == "noalign":
    MODEL_GROUP = (
        "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_"
        "strangle_test_pipeline_jun_jul2026_noalign"
    )
    JOINED_CACHE_NAME = (
        "_cache_joined_buy_next_0945_1400_strangle_test_pipeline_jun_jul2026_noalign_f32.parquet"
    )
    OUT_TAG = "strangle_test_pipeline_jun_jul2026_noalign"
    ALIGN_TO_MAIN_CACHE = False
    REBUILD_JOINED_CACHE = True  # must rebuild; do not reuse ALIGN'd cache
else:
    MODEL_GROUP = (
        "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_"
        "strangle_test_pipeline_jun_jul2026"
    )
    JOINED_CACHE_NAME = (
        "_cache_joined_buy_next_0945_1400_strangle_test_pipeline_jun_jul2026_f32.parquet"
    )
    OUT_TAG = "strangle_test_pipeline_jun_jul2026"
    ALIGN_TO_MAIN_CACHE = True
    REBUILD_JOINED_CACHE = False

MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / MODEL_GROUP

TARGET_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
COMBINE_DIR = NIFTY_DIR / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"

OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_{OUT_TAG}"
)
PARITY_DIR = OUT_DIR / "parity"
BT_DIR = OUT_DIR / "balanced_mdd12"
THR_DIR = OUT_DIR / "thr_tune_60d"

FORCE_REBUILD_TARGET = False
COMBINE_SKIP_EXISTING = True
SKIP_EXISTING_MODELS = True
RESTART_FROM_BEGINNING = False

BALANCED = {
    "thr": {"10m": 0.65, "15m": 0.65, "20m": 0.65, "30m": 0.75},
    "force_dsp": 0.20,
    "max_entries": 2,
    "cooldown": 30,
    "tp": 5.0,
    "rev": 0.05,
}

HORIZONS = ["10m", "15m", "20m", "30m"]
ALIGN_KEY = ["Datetime", "side", "wing_k"]


def expected_oot_mondays() -> list[pd.Timestamp]:
    return list(pd.date_range(OOT_FIRST_MONDAY, DATA_THROUGH, freq="7D"))


def strategy_oot_mondays() -> list[pd.Timestamp]:
    return [m for m in expected_oot_mondays() if m >= STRATEGY_START]


def thr_tune_oot_mondays() -> list[pd.Timestamp]:
    return [m for m in expected_oot_mondays() if THR_TUNE_START <= m <= THR_TUNE_END]
