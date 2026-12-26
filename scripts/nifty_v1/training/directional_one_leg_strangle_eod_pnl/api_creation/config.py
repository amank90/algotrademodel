"""Locked strategy + model paths for the live AND-gate buy-next API."""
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

# Per-minute live feed archive (JSONL, one file per trade date)
MINUTE_FEED_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "one_leg_andgate_minute"

# Live 1m parquet (spot one file / vix one file / options year-level after compact)
LIVE_PARQUET_DIR = REPO_DIR / "data" / "live_feed" / "v1" / "nifty" / "parquet"

# ---------------------------------------------------------------------------
# Training data-source switch (historical raw vs live parquet vs hybrid)
# ---------------------------------------------------------------------------
# historical_only: pipeline uses existing raw_data + NIFTY_OPTION_PROCESSED_* only
# hybrid:           dates < LIVE_CUTOVER_DATE from historical; >= from live parquet
# live_only:        training windows read live parquet only (after full cutover)
DATA_SOURCE_MODE = "historical_only"  # flip to "hybrid" or "live_only" when live is ready
# First calendar date where live saved parquet is preferred over historical files.
# None => if mode is hybrid/live_only, use whatever live files contain.
LIVE_CUTOVER_DATE = None  # e.g. "2026-12-01"

# ---------------------------------------------------------------------------
# Prediction data-source switch (same-day /decide vs historical replay testing)
# ---------------------------------------------------------------------------
# historical:  prepare/decide use canonical raw files (+ optional joined_cache for replay)
# live_hybrid: same-day bars from live feed parquet/JSONL; priors/prior days from historical.
#              /decide always builds features on-the-fly from live rings (no joined cache).
# Runtime override: POST /models/load {"prediction_data_mode":"live_hybrid"}
# (does not change training DATA_SOURCE_MODE)
PREDICTION_DATA_MODE = "historical"  # flip to "live_hybrid" for production same-day scoring

# Also write day-level + compactable parquet on every /feed/minute (recommended True)
WRITE_LIVE_PARQUET_ON_FEED = True

# ---------------------------------------------------------------------------
# Daily schedule (Asia/Kolkata), Mon–Fri; every daily step no-ops on NSE holidays:
#   17:00 fetch NIFTY spot/futures/options  (nifty_current_day_fno_spot_data.py)
#   17:15 fetch India VIX                   (indiavix_current_day_spot_data.py)
#   17:30 promote data/algotrading → raw    (promote_algotrading_daily_to_raw.py)
#   18:00 PROCESSED + target for that day   (eod_data_jobs.py)
# Sunday 18:30 weekly train for next Monday's OOT week (weekly_train_job.py)
# Schedulers start under `python app.py` and gunicorn (one process holds the lock).
# ---------------------------------------------------------------------------
DAILY_DATA_PIPELINE_ENABLED = True
DAILY_DATA_DAY_OF_WEEK = "mon-fri"
DAILY_FETCH_NIFTY_TIME = (17, 0)
DAILY_FETCH_VIX_TIME = (17, 15)
DAILY_PROMOTE_TIME = (17, 30)
DAILY_FETCH_CLIENT_ID = "DM372"  # XTS account whose tokens are in Redis (needs REDIS_CLIENT_PNL_PASSWORD)
DAILY_FETCH_DIR = REPO_DIR / "algotrademodel" / "niftyspotfutureoptioncurrentdaydatafetchcode_"
ALGOTRADING_DATA_DIR = REPO_DIR / "data" / "algotrading"
NSE_HOLIDAY_ENDPOINT = "https://api.upstox.com/v2/market/holidays/"
SCHEDULER_LOCK_PATH = LIVE_PARQUET_DIR / "scheduler.lock"

# Weekly training (Flask APScheduler)
WEEKLY_TRAIN_ENABLED = True
WEEKLY_TRAIN_DAY_OF_WEEK = "sun"  # after week close; trains next Monday's OOT week
WEEKLY_TRAIN_HOUR = 18
WEEKLY_TRAIN_MINUTE = 30
# Notebook whose Part C config + train helpers the weekly job executes (parity source)
WEEKLY_PIPELINE_NOTEBOOK = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "directional_one_leg_strangle_eod_pnl"
    / "test_buy_next"
    / "pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb"
)
# Must match MODEL_GROUP inside pipeline_buy_next_nearest_..._aug24_nov2026.ipynb
WEEKLY_TRAIN_MODEL_GROUP = (
    "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026"
)

# ---------------------------------------------------------------------------
# EOD data pipelines (raw day landed → PROCESSED → target).
# ---------------------------------------------------------------------------
# 1) Check latest-year raw NIFTY_OPTION_{year}.parquet for new rows and append
#    into NIFTY_OPTION_PROCESSED_{year}.parquet (same BS path as process notebook).
# 2) Label every PROCESSED day not yet in
#    target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400
# Run via Flask APScheduler cron after the 17:30 promote (no HTTP trigger).
EOD_PROCESSED_ENABLED = True
EOD_TARGET_ENABLED = True
EOD_DATA_DAY_OF_WEEK = "mon-fri"  # APScheduler cron day_of_week
EOD_DATA_HOUR = 18  # Asia/Kolkata — after 17:30 promote of the day's raw files
EOD_DATA_MINUTE = 0

# Single rolling model tree (no "group"). One OOT-week folder loaded at a time.
MODEL_DIR = MODEL_ROOT / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"

HORIZONS = ("10m", "15m", "20m", "30m")

# Locked tuned AND-gate knobs (notebook backtest_…_tuned_dsp005_tp6_rev005_max2_cd15)
STRATEGY = {
    "thr_by_h": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
    "force_dsp0916": 0.05,
    "rank_mode": "mean_enabled",
    "hold_minutes": 15,
    "take_profit_pct": 6.0,
    "rev_spot_pct": 0.05,
    "max_entries_per_day": 2,
    "reentry_cooldown_min": 15,
    "entry_clock_start": dt_time(9, 45),  # same as BT ENTRY_START (09:45–14:00)
    "entry_clock_end": dt_time(14, 0),
    "feed_start": dt_time(9, 45),  # API accepts timestamps from here…
    "feed_end": dt_time(14, 0),  # …through 14:00 (inclusive)
    "slip_entry": 0.5 / 100.0,
    "slip_exit": 0.5 / 100.0,
    "pos_threshold": 2.0,
    "lot_size": 65,
    "strike_step": 50.0,
}

# Features used by trained boosters (is_nearest / is_next_nearest dropped as constants)
FEATURE_COLS = [
    "wing_k",
    "tte_days",
    "day_of_week",
    "is_expiry_day",
    "is_call",
    "vix_close",
    "iv",
    "abs_delta",
    "vega",
    "gamma",
    "vega_chg_15m",
    "gamma_chg_15m",
    "credit_pct_spot",
    "path_eff",
    "move_vs_r5",
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll30_high",
    "broke_roll30_low",
    "range_loc",
    "break_up_thrust",
    "break_dn_thrust",
    "break_up_age_min",
    "break_dn_age_min",
    "false_break_up_15m",
    "false_break_dn_15m",
    "broke_vwap",
    "dist_vwap_pct",
    "mins_above_resist_15",
    "mins_below_support_15",
    "extension_from_break_pct",
    "break_aligned_with_side",
    "d_vix_5m",
    "d_vix_15m",
    "d_vix_30m",
    "d_vix_0916",
    "d_vix_prior_eod",
    "d_spot_pct_5m",
    "d_spot_pct_15m",
    "d_spot_pct_30m",
    "d_spot_pct_0916",
    "d_spot_pct_prior_eod",
    "d_iv_5m",
    "d_iv_15m",
    "d_iv_30m",
    "d_iv_0916",
    "d_iv_prior_eod",
    "d_abs_delta_5m",
    "d_abs_delta_15m",
    "d_abs_delta_30m",
    "d_abs_delta_0916",
    "d_abs_delta_prior_eod",
    "d_vega_5m",
    "d_vega_15m",
    "d_vega_30m",
    "d_vega_0916",
    "d_vega_prior_eod",
    "d_gamma_5m",
    "d_gamma_15m",
    "d_gamma_30m",
    "d_gamma_0916",
    "d_gamma_prior_eod",
    "d_credit_pct_5m",
    "d_credit_pct_15m",
    "d_credit_pct_30m",
    "d_credit_pct_0916",
    "d_credit_pct_prior_eod",
    "wing_winrate_3d",
    "wing_winrate_7d",
]

CATEGORICAL_FEATURES = ["day_of_week"]

# ---- Feature tiers (for live speed) ----
# Prepared once at /session/prepare (day + expiry + priors + 09:16 anchors).
PRECOMPUTED_FEATURE_KEYS = (
    "tte_days",
    "day_of_week",
    "is_expiry_day",
    "wing_winrate_3d",
    "wing_winrate_7d",
    # anchors / priors kept on session (not all are model cols directly)
    "spot_0915",
    "spot_0916",
    "vix_0916",
    "prior_eod_spot",
    "prior_eod_vix",
    "prior_day_range",
    "r5_norm",
)

# Built/updated on every new minute bar (spot/VIX/wings).
ON_THE_FLY_FEATURE_KEYS = tuple(
    c for c in FEATURE_COLS if c not in ("tte_days", "day_of_week", "is_expiry_day", "wing_winrate_3d", "wing_winrate_7d")
)
