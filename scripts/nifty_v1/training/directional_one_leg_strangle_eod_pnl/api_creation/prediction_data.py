"""
Prediction-time data switch (separate from weekly-train DATA_SOURCE_MODE).

Modes
-----
historical  — replay / Postman testing against canonical raw files
              (NIFTY_SPOT, INDIA_VIX, option processed). Optional joined_cache OK.
live_hybrid — same-day live prediction:
              * priors / prior EOD / winrates ← historical (and any compact live past days)
              * trade_date morning + intraday ← minutes stored by /decide from 09:15
              * features ← always on-the-fly from STATE (never joined training cache)

Set mode via POST /models/load {"prediction_data_mode": "historical"|"live_hybrid"}.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from config import PREDICTION_DATA_MODE, REPO_DIR
from day_cache import DayCache
from market_data import (
    build_prior_eod_wings,
    build_wing_winrates,
    compute_priors,
    hydrate_cache_from_disk,
)

_VALID = ("historical", "live_hybrid")
_mode: str = str(PREDICTION_DATA_MODE).lower().strip()


def get_mode() -> str:
    return _mode if _mode in _VALID else "historical"


def set_mode(mode: str) -> str:
    global _mode
    m = str(mode).lower().strip()
    if m not in _VALID:
        raise ValueError(f"PREDICTION_DATA_MODE must be one of {_VALID}, got {mode!r}")
    _mode = m
    return _mode


def is_live_hybrid() -> bool:
    return get_mode() == "live_hybrid"


def allow_joined_features(*, body_flag: bool = False) -> bool:
    """Joined cache disabled as serve path — features are always built on the fly.

    Set env ALLOW_JOINED_FEATURES_OVERRIDE=1 to allow historical
    `use_joined_features` for parity debugging only.
    """
    import os

    if is_live_hybrid():
        return False
    if os.environ.get("ALLOW_JOINED_FEATURES_OVERRIDE", "").strip() in ("1", "true", "yes"):
        return bool(body_flag)
    return False


def status() -> dict[str, Any]:
    return {
        "prediction_data_mode": get_mode(),
        "config_default": str(PREDICTION_DATA_MODE),
        "modes": {
            "historical": (
                "Prepare/decide use canonical raw; /decide always builds entry "
                "features on the fly."
            ),
            "live_hybrid": (
                "Same-day spot/VIX/options from the minutes /decide stores from 09:15; "
                "priors from historical."
            ),
        },
        "note": "Training still uses DATA_SOURCE_MODE separately.",
    }


def hydrate_cache_for_prediction(
    cache: DayCache,
    trade_date: date,
    *,
    expiry: str | None = None,
    overwrite_priors: bool = True,
    overwrite_bars: bool = True,
) -> dict[str, Any]:
    """
    Fill DayCache for /session/prepare according to PREDICTION_DATA_MODE.
    live_hybrid loads priors only; same-day bars arrive through /decide.
    """
    if not expiry:
        raise ValueError("expiry required to hydrate prior_eod_wings")

    mode = get_mode()
    if mode == "historical":
        info = hydrate_cache_from_disk(
            cache,
            trade_date,
            expiry=expiry,
            overwrite_priors=overwrite_priors,
            overwrite_bars=overwrite_bars,
        )
        info["prediction_data_mode"] = mode
        return info

    # ---- live_hybrid ----
    cache.set_day(trade_date, expiry=expiry)
    # Priors still from historical (plus any compact live already merged into raw later)
    priors = compute_priors(trade_date, repo=REPO_DIR)
    wing_notes: dict[str, Any] = {}
    try:
        wr = build_wing_winrates(trade_date, repo=REPO_DIR)
        priors["wing_winrates"] = wr
        wing_notes["n_wing_winrates"] = len(wr)
    except Exception as e:
        wing_notes["wing_winrates_error"] = str(e)
        wr = []
    try:
        pew = build_prior_eod_wings(
            trade_date,
            str(expiry),
            repo=REPO_DIR,
            prior_eod_spot=float(priors["prior_eod_spot"]),
            prior_eod_vix=float(priors["prior_eod_vix"])
            if np.isfinite(priors["prior_eod_vix"])
            else None,
        )
        priors["prior_eod_wings"] = pew
        wing_notes["n_prior_eod_wings"] = len(pew)
    except Exception as e:
        wing_notes["prior_eod_wings_error"] = str(e)
        pew = []

    wrote_priors = False
    if overwrite_priors or not np.isfinite(cache.prior_eod_spot):
        # set_priors ignores empty lists, so drop the previous day's first.
        cache.wing_winrates = []
        cache.prior_eod_wings = []
        cache.set_priors(priors)
        wrote_priors = True
    else:
        if not cache.wing_winrates and wr:
            cache.set_priors({"wing_winrates": wr})
        if not cache.prior_eod_wings and pew:
            cache.set_priors({"prior_eod_wings": pew})

    cache.bars.clear()
    return {
        "source": "live_hybrid",
        "prediction_data_mode": mode,
        "trade_date": str(trade_date),
        "expiry": str(expiry),
        "wrote_priors": wrote_priors,
        "priors": {
            "prior_eod_spot": float(cache.prior_eod_spot) if np.isfinite(cache.prior_eod_spot) else None,
            "prior_eod_vix": float(cache.prior_eod_vix) if np.isfinite(cache.prior_eod_vix) else None,
            "prior_day_range": float(cache.prior_day_range) if np.isfinite(cache.prior_day_range) else None,
            "r5_norm": float(cache.r5_norm) if np.isfinite(cache.r5_norm) else None,
        },
        **wing_notes,
    }
