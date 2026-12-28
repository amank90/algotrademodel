"""Prediction mode switch: historical vs live_hybrid (set via /models/load)."""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np

from config import PREDICTION_DATA_MODE
from day_cache import DayCache
from market_data import hydrate_cache_from_disk

_VALID = ("historical", "live_hybrid")
_mode = str(PREDICTION_DATA_MODE).lower().strip()


def get_mode() -> str:
    return _mode if _mode in _VALID else "historical"


def set_mode(mode: str) -> str:
    global _mode
    m = str(mode).lower().strip()
    if m not in _VALID:
        raise ValueError(f"prediction_data_mode must be one of {_VALID}")
    _mode = m
    return _mode


def is_live_hybrid() -> bool:
    return get_mode() == "live_hybrid"


def status() -> dict[str, Any]:
    return {
        "prediction_data_mode": get_mode(),
        "config_default": str(PREDICTION_DATA_MODE),
        "modes": {
            "historical": (
                "Prepare from canonical raw; entry features built on the fly from "
                "PROCESSED + spot/VIX (predict_entry). Path p_path may use scored book."
            ),
            "live_hybrid": (
                "Priors from historical; same-day minutes from /decide (from 09:15); "
                "OI from Upstox; entry and path features built on the fly."
            ),
        },
    }


def hydrate_cache_for_prediction(
    cache: DayCache,
    trade_date: date,
    *,
    expiry: str | None = None,
) -> dict[str, Any]:
    if get_mode() == "historical":
        info = hydrate_cache_from_disk(cache, trade_date, expiry=expiry)
        info["prediction_data_mode"] = get_mode()
        return info

    # live_hybrid: same-day bars come only from /decide (restored after a restart)
    cache.set_day(trade_date, expiry=expiry)
    from live_tape import LIVE_TAPE
    from market_data import compute_priors, load_spot, load_vix

    load_spot(force=True)
    load_vix(force=True)
    priors = compute_priors(trade_date)
    cache.set_priors(priors)
    LIVE_TAPE.load_day(trade_date)
    bars = [
        {
            "datetime": str(ts),
            "spot_close": b["close"],
            "spot_high": b["high"],
            "spot_low": b["low"],
            "vix_close": b["vix"] if np.isfinite(b["vix"]) else None,
        }
        for ts, b in sorted(LIVE_TAPE.bars.items())
    ]
    n = cache.upsert_bars(bars)
    a = cache.anchors_0915_0916()
    return {
        "source": "live_hybrid",
        "prediction_data_mode": get_mode(),
        "morning_source": "stored_decide_minutes" if bars else "decide_from_0915",
        "n_morning_bars": n,
        "priors": priors,
        "spot_0915": a["spot_0915"] if np.isfinite(a["spot_0915"]) else None,
        "spot_0916": a["spot_0916"] if np.isfinite(a["spot_0916"]) else None,
    }
