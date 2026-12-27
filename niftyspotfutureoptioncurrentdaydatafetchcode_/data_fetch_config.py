"""Settings for the daily data-fetch scheduler API (data_fetch_api.py)."""
from __future__ import annotations

from pathlib import Path

import constants

FETCH_DIR = Path(__file__).resolve().parent
REPO_DIR = FETCH_DIR.parents[1]
ALGOTRADING_DATA_DIR = REPO_DIR / "data" / "algotrading"
LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "data_fetch"

TIMEZONE = "Asia/Kolkata"
API_PORT = 8103

# Schedule (Asia/Kolkata). Every step no-ops on NSE holidays / weekends.
SCHEDULER_ENABLED = True
DAY_OF_WEEK = "mon-fri"
FETCH_NIFTY_TIME = (17, 0)   # nifty_current_day_fno_spot_data.py
FETCH_VIX_TIME = (17, 15)    # indiavix_current_day_spot_data.py
PROMOTE_TIME = (17, 30)      # promote_algotrading_daily_to_raw.py --date <today>

CLIENT_ID = "DM372"  # XTS account whose tokens are in Redis (needs REDIS_CLIENT_PNL_PASSWORD)
NSE_HOLIDAY_ENDPOINT = constants.MARKET_HOLIDAY_ENDPOINT
SCHEDULER_LOCK_PATH = LOG_DIR / "scheduler.lock"

STEP_TIMEOUT_SEC = {"fetch_nifty": 60 * 60, "fetch_vix": 20 * 60, "promote": 30 * 60}
WAIT_FOR_FETCH_SEC = 60 * 60  # promote waits this long for a still-running fetch
