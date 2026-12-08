"""
Prediction-time data switch (separate from weekly-train DATA_SOURCE_MODE).

Modes
-----
historical  — replay / Postman testing against canonical raw files
              (NIFTY_SPOT, INDIA_VIX, option processed). Optional joined_cache OK.
live_hybrid — same-day live prediction:
              * priors / prior EOD / winrates ← historical (and any compact live past days)
              * trade_date morning + intraday ← live day parquet (from /feed/minute)
              * features ← always on-the-fly from STATE (never joined training cache)

Set mode via POST /models/load {"prediction_data_mode": "historical"|"live_hybrid"}.
A later external cron can promote day live shards into canonical raw; until then
live day files under LIVE_PARQUET_DIR are the same-day source of truth.
"""
from __future__ import annotations

from datetime import date, time as dt_time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    LIVE_PARQUET_DIR,
    PREDICTION_DATA_MODE,
    REPO_DIR,
    WRITE_LIVE_PARQUET_ON_FEED,
)
from day_cache import DayCache
from market_data import (
    MORNING_END,
    MORNING_START,
    build_prior_eod_wings,
    build_wing_winrates,
    compute_priors,
    hydrate_cache_from_disk,
    morning_bars,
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
    root = Path(LIVE_PARQUET_DIR)
    return {
        "prediction_data_mode": get_mode(),
        "config_default": str(PREDICTION_DATA_MODE),
        "write_live_parquet_on_feed": bool(WRITE_LIVE_PARQUET_ON_FEED),
        "live_parquet_dir": str(root),
        "modes": {
            "historical": (
                "Prepare/decide use canonical raw; /decide always builds entry "
                "features on the fly (joined cache not used unless "
                "ALLOW_JOINED_FEATURES_OVERRIDE=1)."
            ),
            "live_hybrid": (
                "Same-day spot/VIX/options from live day parquet (/feed/minute); "
                "priors from historical. /decide builds live features only."
            ),
        },
        "note": (
            "Training still uses DATA_SOURCE_MODE separately. "
            "Day promotion into canonical raw is an external cron (not this API)."
        ),
    }


def _live_day_paths(trade_date: date) -> dict[str, Path]:
    root = Path(LIVE_PARQUET_DIR)
    d = trade_date.isoformat()
    return {
        "spot": root / "spot" / "days" / f"{d}.parquet",
        "vix": root / "vix" / "days" / f"{d}.parquet",
        "options": root / "options" / str(trade_date.year) / "days" / f"{d}.parquet",
    }


def live_day_status(trade_date: date) -> dict[str, Any]:
    paths = _live_day_paths(trade_date)
    out: dict[str, Any] = {"trade_date": str(trade_date), "files": {}}
    for k, fp in paths.items():
        info: dict[str, Any] = {"path": str(fp), "exists": fp.is_file()}
        if fp.is_file():
            try:
                df = pd.read_parquet(fp)
                ts_col = "Date" if "Date" in df.columns else "Datetime"
                if ts_col in df.columns:
                    ts = pd.to_datetime(df[ts_col])
                    info["n_rows"] = int(len(df))
                    info["min_ts"] = str(ts.min())
                    info["max_ts"] = str(ts.max())
                else:
                    info["n_rows"] = int(len(df))
            except Exception as e:
                info["read_error"] = str(e)
        out["files"][k] = info
    return out


def _bars_from_live_day(
    trade_date: date,
    *,
    until_minute: int | None = None,
) -> list[dict[str, Any]]:
    """Build cache upsert bars from live day spot (+ vix) parquet."""
    paths = _live_day_paths(trade_date)
    if not paths["spot"].is_file():
        return []
    spot = pd.read_parquet(paths["spot"])
    if spot.empty or "Date" not in spot.columns:
        return []
    spot = spot.copy()
    spot["Datetime"] = pd.to_datetime(spot["Date"]).dt.floor("min")
    spot["minute"] = spot["Datetime"].dt.hour * 60 + spot["Datetime"].dt.minute
    if until_minute is not None:
        spot = spot.loc[spot["minute"] <= int(until_minute)]

    vix_map: dict[pd.Timestamp, float] = {}
    if paths["vix"].is_file():
        vix = pd.read_parquet(paths["vix"])
        if not vix.empty and "Datetime" in vix.columns:
            vix = vix.copy()
            vix["Datetime"] = pd.to_datetime(vix["Datetime"]).dt.floor("min")
            close_col = "Close" if "Close" in vix.columns else (
                "vix_close" if "vix_close" in vix.columns else None
            )
            if close_col is not None:
                for _, r in vix.iterrows():
                    vix_map[pd.Timestamp(r["Datetime"])] = float(r[close_col])

    bars: list[dict[str, Any]] = []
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


def morning_bars_for_prediction(
    trade_date: date,
    *,
    until_minute: int = MORNING_END,
) -> tuple[list[dict[str, Any]], str]:
    """
    Morning bars for prepare.
    live_hybrid: prefer live day parquet, fall back to historical raw.
    historical: historical raw only.
    """
    if is_live_hybrid():
        live_bars = [
            b
            for b in _bars_from_live_day(trade_date, until_minute=until_minute)
            if MORNING_START
            <= (pd.Timestamp(b["datetime"]).hour * 60 + pd.Timestamp(b["datetime"]).minute)
            <= until_minute
        ]
        mins = {pd.Timestamp(b["datetime"]).time() for b in live_bars}
        if dt_time(9, 15) in mins and dt_time(9, 16) in mins:
            return live_bars, "live_day_parquet"
        # partial live morning — try fill from historical, then merge
        try:
            hist = morning_bars(trade_date, until_minute=until_minute)
        except Exception:
            hist = []
        by_ts = {pd.Timestamp(b["datetime"]): b for b in hist}
        for b in live_bars:
            by_ts[pd.Timestamp(b["datetime"])] = b  # live wins on overlap
        merged = [by_ts[k] for k in sorted(by_ts)]
        mins2 = {pd.Timestamp(b["datetime"]).time() for b in merged}
        if dt_time(9, 15) in mins2 and dt_time(9, 16) in mins2:
            return merged, "live_day_plus_historical_morning"
        if live_bars and not hist:
            raise ValueError(
                f"live_hybrid: spot@09:15/09:16 missing in live day parquet for {trade_date}. "
                "POST /feed/minute for morning bars (or keep historical NIFTY_SPOT for that day)."
            )
        # fall through to historical if merge still incomplete
    bars = morning_bars(trade_date, until_minute=until_minute)
    return bars, "historical_raw"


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
    In live_hybrid also upserts any live bars already saved for the trade date
    (so a mid-day restart can rebuild rings from day parquet).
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
        cache.set_priors(priors)
        wrote_priors = True
    else:
        if not cache.wing_winrates and wr:
            cache.set_priors({"wing_winrates": wr})
        if not cache.prior_eod_wings and pew:
            cache.set_priors({"prior_eod_wings": pew})

    morning, morning_source = morning_bars_for_prediction(trade_date)
    n_morning = 0
    n = 0
    missing_0916 = not np.isfinite(cache.spot_at(dt_time(9, 16)))
    if overwrite_bars or missing_0916:
        n_morning = len(morning)
        n = cache.upsert_bars(morning)

    # Also load any later live bars already on disk for this day (intraday restart)
    live_all = _bars_from_live_day(trade_date, until_minute=None)
    n_live_day = 0
    if live_all:
        # skip pure morning duplicates already upserted; upsert is idempotent by ts
        n_live_day = cache.upsert_bars(live_all)

    a = cache.anchors_0915_0916()
    return {
        "source": "live_hybrid",
        "prediction_data_mode": mode,
        "trade_date": str(trade_date),
        "expiry": str(expiry),
        "morning_source": morning_source,
        "wrote_priors": wrote_priors,
        "n_bars_upserted": n,
        "n_morning_bars": n_morning,
        "n_live_day_bars_upserted": n_live_day,
        "live_day": live_day_status(trade_date),
        "priors": {
            "prior_eod_spot": float(cache.prior_eod_spot) if np.isfinite(cache.prior_eod_spot) else None,
            "prior_eod_vix": float(cache.prior_eod_vix) if np.isfinite(cache.prior_eod_vix) else None,
            "prior_day_range": float(cache.prior_day_range) if np.isfinite(cache.prior_day_range) else None,
            "r5_norm": float(cache.r5_norm) if np.isfinite(cache.r5_norm) else None,
        },
        "spot_0915": a["spot_0915"],
        "spot_0916": a["spot_0916"],
        "vix_0916": a["vix_0916"],
        **wing_notes,
    }
