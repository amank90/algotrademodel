"""3-model short-strangle API config (from backtest_strangle_3model_dyn_wing0_5m_sl)."""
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

# Entry 90m + entry 120m + path hold models (weekly OOT Monday folders)
ENTRY90_MODEL_DIR = MODEL_ROOT / "strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_6m"
ENTRY_MODEL_DIR = MODEL_ROOT / "strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m"
PATH_MODEL_DIR = MODEL_ROOT / "strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m"

_NIFTY_BT = REPO_DIR / "data" / "backtests" / "v1" / "nifty"
# Locked backtest (trade sheet / best_params) the API mirrors
BT_OUT_DIR = _NIFTY_BT / "strangle_fwd_path_3model_dyn_wing0_rolling_6m_5m_sl"
# Backtest inputs that seed the weekly fine-tune book on its first run
BT_BOOK_DIR = _NIFTY_BT / "strangle_fwd_path_3model_explicit_rolling_6m_5m_sl"

# Weekly fine-tune (weekly_finetune_job.py): scored book + per-week thr / wing set
FINETUNE_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "strangle_3model_dyn_wing0_weekly"
WEEKLY_PARAMS_PARQUET = FINETUNE_DIR / "weekly_params.parquet"
THR_PARQUET = WEEKLY_PARAMS_PARQUET
SCORED_BOOK_DIR = FINETUNE_DIR
# one row per 15m clock: wing with max min(p90, p120) over wings 0-4
SCORED_ENTRIES_PARQUET = FINETUNE_DIR / "book_entries.parquet"
# path steps for book rows with wing 0-4
SCORED_PATH_STEPS_PARQUET = FINETUNE_DIR / "book_path_steps.parquet"
FINETUNE_MTM_PKL = FINETUNE_DIR / "mtm_5m_by_contract.pkl"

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

# Prediction: live_hybrid (same-day /decide minutes + Upstox OI) or historical replay
PREDICTION_DATA_MODE = "live_hybrid"  # or "historical" via /models/load

# ---------------------------------------------------------------------------
# Schedule (Asia/Kolkata), 30m after the directional API's jobs (18:00 / Sun 18:30):
#   Mon–Fri 18:30 PROCESSED + target + winrate for that day (daily_data_jobs.py →
#                 eod_data_jobs.py; no-op on NSE holidays)
#   Sun     19:00 weekly train for next Monday's OOT week, then weekly fine-tune
#                 (thr + wing set) (weekly_train_job.py → weekly_finetune_job.py)
# Schedulers start under `python app.py` and gunicorn (one process holds the lock).
# Raw data is fetched and promoted (17:30) by the separate data-fetch API.
# ---------------------------------------------------------------------------
DATA_FETCH_DIR = REPO_DIR / "algotrademodel" / "niftyspotfutureoptioncurrentdaydatafetchcode_"
DATA_FETCH_PROMOTE_LOCK = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "data_fetch" / "locks" / "promote.lock"
NSE_HOLIDAY_ENDPOINT = "https://api.upstox.com/v2/market/holidays/"
SCHEDULER_LOCK_PATH = LIVE_PARQUET_DIR / "scheduler.lock"
# Directional API jobs share PROCESSED; strangle jobs wait while these are held.
DIRECTIONAL_DAILY_LOCK = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "directional_buy" / "daily_data" / "locks" / "eod.lock"
DIRECTIONAL_WEEKLY_LOCK = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "parquet" / "train_runs" / "weekly_train.lock"

# Weekly train + fine-tune cron (APScheduler). Also: POST /train/weekly.
WEEKLY_TRAIN_ENABLED = True
WEEKLY_TRAIN_DAY_OF_WEEK = "sun"  # after week close; trains next Monday's OOT week
WEEKLY_TRAIN_HOUR = 19
WEEKLY_TRAIN_MINUTE = 0

# EOD data pipeline (Flask APScheduler cron): append PROCESSED if raw is ahead,
# label every unlabelled day into target_variable_strangle_pnl_90_120_... and
# rebuild strangle_wing_winrate_120m.parquet.
EOD_PROCESSED_ENABLED = True
EOD_TARGET_WINRATE_ENABLED = True
EOD_DATA_DAY_OF_WEEK = "mon-fri"
EOD_DATA_HOUR = 18
EOD_DATA_MINUTE = 30

# Rolling train notebook (entry90 + entry120 + path y_exit in one nb)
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
THR_RAW_PARQUET = WEEKLY_PARAMS_PARQUET  # thr_raw_week60 column
BEST_PARAMS_JSON = BT_OUT_DIR / "best_params.json"

# Locked strategy (best_params.json / notebook)
STRATEGY = {
    "tag": "3model_prepick04_min_dyn_w0_lb60_delta0_w1234_sr5",
    # Entry: score wings 0-4 with p90 + p120, keep the wing with max
    # min(p90, p120); it must be in the week's wing set and have p120 >= thr.
    "wing_pick": "max_min_p90_p120",
    "wing_universe": (0, 1, 2, 3, 4),
    # Wings /decide expects each minute; 5-10 are only stored for rolling features.
    "input_wings": tuple(range(0, 11)),
    "wings_allow": (1, 2, 3, 4),  # default week wing set
    "wings_dynamic": (0, 1, 2, 3, 4),  # weeks where wing 0 beat 1-4 over the lookback
    "wing0_lookback_days": 60,
    "wing0_min_delta": 0.0,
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
    # Feed is stored from 09:15 so 09:45 entries have 15m/30m rolling inputs.
    "feed_start": dt_time(9, 15),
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
