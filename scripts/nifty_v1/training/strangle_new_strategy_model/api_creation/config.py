"""Locked week60 + 5m-SL short-strangle API config (from backtest_strangle_month_adaptive_5m_sl)."""
from __future__ import annotations

from datetime import time as dt_time
from pathlib import Path


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path(__file__).resolve()).resolve()
    while True:
        if (p / "data" / "models").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir()
MODEL_ROOT = REPO_DIR / "data" / "models" / "v1" / "nifty"

# Entry 120m + path hold models (weekly OOT Monday folders)
ENTRY_MODEL_DIR = MODEL_ROOT / "strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m"
PATH_MODEL_DIR = MODEL_ROOT / "strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m"

BT_OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
)
THR_PARQUET = BT_OUT_DIR / "thr_week_lb60d_a070_floor075.parquet"
SCORED_BOOK_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
    / "scored_book_trend"
)

# Entry features built from NIFTY_OPTION_PROCESSED_* (combine_lean offline).
# /decide loads these instead of scored-book p120 shortcuts.
COMBINE_ENTRY_DIR = (
    REPO_DIR
    / "data"
    / "features"
    / "v1"
    / "nifty"
    / "combine_data_strangle_fwd_0945_1315_lean_5m"
)
PROCESSED_OPTION_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"

MINUTE_FEED_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "strangle_adaptive_5m_sl_minute"
LIVE_PARQUET_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "parquet_strangle_adaptive"

# Training data-source (future weekly train); prediction is separate
DATA_SOURCE_MODE = "historical_only"
LIVE_CUTOVER_DATE = None
WRITE_LIVE_PARQUET_ON_FEED = True

# Prediction: historical replay vs live same-day hybrid
PREDICTION_DATA_MODE = "historical"  # or "live_hybrid" via /models/load

# Weekly train cron (APScheduler). Default OFF. Also: POST /train/weekly.
WEEKLY_TRAIN_ENABLED = False
WEEKLY_TRAIN_DAY_OF_WEEK = "sun"  # after week close
WEEKLY_TRAIN_HOUR = 18
WEEKLY_TRAIN_MINUTE = 0

# ---------------------------------------------------------------------------
# EOD data pipelines (Flask APScheduler cron). Default OFF.
# ---------------------------------------------------------------------------
# After raw options (+ PROCESSED) for the day are updated:
# 1) Target/winrate — label latest day into target_variable_strangle_pnl_90_120_...
#    and rebuild strangle_wing_winrate_120m.parquet (return_120m>0, leak-safe).
# 2) Thr calibration — week60 calibrated entry probability threshold
#    (thr_raw grid on prior 60d scored candidates → shrink/floor → thr parquet).
# Cron: EOD_DATA_* (default Mon–Fri 18:30 Asia/Kolkata). Starts if either flag True.
EOD_TARGET_WINRATE_ENABLED = False
EOD_THR_CALIBRATION_ENABLED = False
EOD_DATA_DAY_OF_WEEK = "mon-fri"
EOD_DATA_HOUR = 18
EOD_DATA_MINUTE = 30

# Rolling train notebook (entry120 + path y_exit in one nb)
WEEKLY_PIPELINE_NOTEBOOK = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_new_strategy_model"
    / "training"
    / "train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb"
)
WEEKLY_TRAIN_ENTRY_GROUP = ENTRY_MODEL_DIR.name
WEEKLY_TRAIN_PATH_GROUP = PATH_MODEL_DIR.name
THR_RAW_PARQUET = BT_OUT_DIR / "thr_raw_week_lb60d.parquet"
BEST_PARAMS_JSON = BT_OUT_DIR / "best_params.json"

# Locked strategy (best_params.json / notebook)
STRATEGY = {
    "tag": "b072_a070_lb60_w1234_sr5",
    "thr_mode": "week_lb60d_shrink_floor",
    "thr_base": 0.72,
    "thr_shrink_a": 0.70,
    "thr_floor": 0.75,
    "thr_hi": 0.90,
    "thr_lookback_days": 60,
    "thr_path": 0.45,
    "sl_5m": -4.0,
    "max_entries_per_day": 2,
    "reentry_cooldown_min": 15,
    "wings_allow": (1, 2, 3, 4),
    "prefer_lower_wing": True,
    "max_sr_mins_15": 5.0,
    "block_sess_break": True,
    "block_roll15_break": True,
    "path_horizons_min": (180, 240, 300, 360),
    "path_pred_lead_min": 60,  # first path pred = entry + 120m for 180m exit
    # Entry: 15m clocks 09:45–13:15 (locked BT). Exit/SL/path: 5m bars 09:45–15:15.
    "entry_clock_start": dt_time(9, 45),
    "entry_clock_end": dt_time(13, 15),
    "entry_clock_step_min": 15,  # new entries only on :00/:15/:30/:45
    "decide_bar_min": 5,  # exit/SL/path decide only on 5m marks (entry uses 15m)
    "feed_start": dt_time(9, 45),
    "feed_end": dt_time(15, 15),
    "eod_exit": dt_time(15, 15),
    "slip_entry": 0.5 / 100.0,
    "slip_exit": 0.5 / 100.0,
    "lot_size": 65,
    "capital": 225_000.0,
    "strike_step": 50.0,
}

# Thr formula fallback when parquet missing for a week
def thr_applied_from_raw(thr_raw: float) -> float:
    s = STRATEGY
    x = float(s["thr_base"]) + float(s["thr_shrink_a"]) * (float(thr_raw) - float(s["thr_base"]))
    return float(min(max(x, float(s["thr_floor"])), float(s["thr_hi"])))


API_PORT = 8089
