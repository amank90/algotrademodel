"""Full primary rebuild for rec075 notebook OUT_DIR (all RUN_YEARS)."""
from datetime import time as dt_time
from pathlib import Path
from types import SimpleNamespace
import sys

BD = Path(__file__).resolve().parent
sys.path.insert(0, str(BD))
REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
NIFTY = REPO / "data" / "features" / "v1" / "nifty"
OUT = REPO / "data" / "backtests" / "v1" / "nifty" / "strangle_reentry_1030_1330_rec075_hs085_m060_hardsl"

cfg = SimpleNamespace(
    REPO_DIR=REPO,
    NIFTY_DIR=NIFTY,
    RAW_OPTION_DIR=REPO / "data" / "raw_data" / "nifty",
    ENTRY_COMBINE=NIFTY / "combine_data_strangle_eod_explainable_0945_1015_lean_15m",
    RECOVERY_COMBINE=NIFTY / "combine_data_strangle_eod_explainable_1000_1400_lean_recovery",
    PRIMARY_TARGET_DIR=NIFTY / "target_variable_strangle_pnl_eod_maxloss",
    ENTRY_MODEL_DIR=REPO / "data" / "models" / "v1" / "nifty" / "strangle_eod_binary_lean_0945_1015_15m_rolling",
    RECOVERY_MODEL_DIR=REPO / "data" / "models" / "v1" / "nifty" / "strangle_eod_binary_lean_1000_1400_recovery_rolling",
    OUT_DIR=OUT,
    ENTRY_PROB_THR=0.50,
    ENTRY_CLOCK_START="09:46",
    ENTRY_CLOCK_END="10:16",
    EXIT_PROB_THR=0.20,
    EXIT_USE_LAG1=True,
    EXIT_CONFIRM_BARS=2,
    PRIMARY_HARD_STOP_SWITCH_T=dt_time(10, 0),
    PRIMARY_STOP_LOSS_BEFORE=-0.7,
    PRIMARY_STOP_LOSS_AFTER=-0.8,
    HARD_STOP_START_T=dt_time(9, 45),
    PRICE_LAG_MIN=1,
    RUN_YEARS=[2022, 2023, 2024, 2025, 2026],
    LOOKUP_LEG_PRICES=True,
    NEAREST_ONLY=True,
    ENTRY_INTERVAL_MIN=1,
    RECOVERY_INTERVAL_MIN=2,
    TARGET_INTERVAL_MIN=1,
    LOT_SIZE=65,
    CAPITAL_BASE=225_000.0,
    SLIP_ENTRY=0.5 / 100.0,
    SLIP_EXIT=0.5 / 100.0,
    MONITOR_START_T=dt_time(10, 45),
    MONITOR_END_T=dt_time(14, 45),
    SESSION_EOD_T=dt_time(15, 15),
    TREND_ER_MIN=0.40,
    TREND_M_MIN=0.50,
    TREND_M_SKIP=0.60,
    EXIT_TREND_ER_MIN=0.10,
    EXIT_TREND_M_MIN=1.00,
    EXIT_TREND_CONFIRM=3,
    EXIT_TREND_START_T=dt_time(13, 0),
    PRED_COL="pred_p_pos",
)

from build_primary_book_for_reentry import build_and_save_primary

out = OUT / "primary_trades_all.csv"
print("FULL primary rebuild ->", out)
tr = build_and_save_primary(cfg, out, quiet=False)
taken = tr[tr["return_pct"].notna()]
print("DONE rows", len(tr), "taken", len(taken))
print(taken["exit_reason"].value_counts().to_string())
print("sum_ret", taken["return_pct"].sum())
