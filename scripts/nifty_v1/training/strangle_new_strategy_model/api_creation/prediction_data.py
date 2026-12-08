"""Prediction mode switch: historical vs live_hybrid (set via /models/load)."""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import LIVE_PARQUET_DIR, PREDICTION_DATA_MODE, WRITE_LIVE_PARQUET_ON_FEED
from day_cache import DayCache
from market_data import hydrate_cache_from_disk, morning_bars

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
        "write_live_parquet_on_feed": bool(WRITE_LIVE_PARQUET_ON_FEED),
        "live_parquet_dir": str(LIVE_PARQUET_DIR),
        "modes": {
            "historical": (
                "Prepare from canonical raw; entry features built on the fly from "
                "PROCESSED + spot/VIX (predict_entry). Path p_path may use scored book."
            ),
            "live_hybrid": (
                "Priors from historical; same-day bars from /feed/minute; "
                "entry features built on the fly."
            ),
        },
    }


def _live_day_paths(trade_date: date) -> dict[str, Path]:
    root = Path(LIVE_PARQUET_DIR)
    d = trade_date.isoformat()
    return {
        "spot": root / "spot" / "days" / f"{d}.parquet",
        "vix": root / "vix" / "days" / f"{d}.parquet",
    }


def live_day_status(trade_date: date) -> dict[str, Any]:
    out = {"trade_date": str(trade_date), "files": {}}
    for k, fp in _live_day_paths(trade_date).items():
        info: dict[str, Any] = {"path": str(fp), "exists": fp.is_file()}
        if fp.is_file():
            try:
                df = pd.read_parquet(fp)
                info["n_rows"] = int(len(df))
            except Exception as e:
                info["read_error"] = str(e)
        out["files"][k] = info
    return out


def _bars_from_live_day(trade_date: date) -> list[dict[str, Any]]:
    paths = _live_day_paths(trade_date)
    if not paths["spot"].is_file():
        return []
    spot = pd.read_parquet(paths["spot"])
    if spot.empty or "Date" not in spot.columns:
        return []
    spot = spot.copy()
    spot["Datetime"] = pd.to_datetime(spot["Date"]).dt.floor("min")
    vix_map: dict[pd.Timestamp, float] = {}
    if paths["vix"].is_file():
        vix = pd.read_parquet(paths["vix"])
        if not vix.empty and "Datetime" in vix.columns:
            vix = vix.copy()
            vix["Datetime"] = pd.to_datetime(vix["Datetime"]).dt.floor("min")
            close_col = "Close" if "Close" in vix.columns else "vix_close"
            if close_col in vix.columns:
                for _, r in vix.iterrows():
                    vix_map[pd.Timestamp(r["Datetime"])] = float(r[close_col])
    bars = []
    for _, r in spot.sort_values("Datetime").iterrows():
        ts = pd.Timestamp(r["Datetime"])
        vx = vix_map.get(ts, np.nan)
        bars.append(
            {
                "datetime": str(ts),
                "spot_close": float(r["Close"]),
                "spot_high": float(r["High"]) if pd.notna(r.get("High")) else float(r["Close"]),
                "spot_low": float(r["Low"]) if pd.notna(r.get("Low")) else float(r["Close"]),
                "vix_close": float(vx) if pd.notna(vx) else None,
            }
        )
    return bars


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

    # live_hybrid: try live day morning first, fall back to historical
    cache.set_day(trade_date, expiry=expiry)
    from market_data import compute_priors

    priors = compute_priors(trade_date)
    cache.set_priors(priors)
    live_bars = _bars_from_live_day(trade_date)
    morning_source = "live_day_parquet"
    morning = [
        b
        for b in live_bars
        if 9 * 60 + 15
        <= pd.Timestamp(b["datetime"]).hour * 60 + pd.Timestamp(b["datetime"]).minute
        <= 9 * 60 + 44
    ]
    mins = {pd.Timestamp(b["datetime"]).time() for b in morning}
    from datetime import time as dt_time

    if dt_time(9, 15) not in mins or dt_time(9, 16) not in mins:
        try:
            hist = morning_bars(trade_date)
            by = {pd.Timestamp(b["datetime"]): b for b in hist}
            for b in morning:
                by[pd.Timestamp(b["datetime"])] = b
            morning = [by[k] for k in sorted(by)]
            morning_source = "live_day_plus_historical_morning"
        except Exception:
            if not morning:
                raise
    n = cache.upsert_bars(morning)
    if live_bars:
        cache.upsert_bars(live_bars)
    a = cache.anchors_0915_0916()
    return {
        "source": "live_hybrid",
        "prediction_data_mode": get_mode(),
        "morning_source": morning_source,
        "n_morning_bars": n,
        "live_day": live_day_status(trade_date),
        "priors": priors,
        "spot_0915": a["spot_0915"] if np.isfinite(a["spot_0915"]) else None,
        "spot_0916": a["spot_0916"] if np.isfinite(a["spot_0916"]) else None,
    }
