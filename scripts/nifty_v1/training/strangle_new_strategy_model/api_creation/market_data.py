"""Hydrate morning spot/VIX priors from historical raw (same pattern as one-leg API)."""
from __future__ import annotations

from datetime import date, time as dt_time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import REPO_DIR
from day_cache import DayCache

EOD_MIN = 15 * 60 + 15
MORNING_START = 9 * 60 + 15
MORNING_END = 9 * 60 + 44

_SPOT: pd.DataFrame | None = None
_VIX: pd.DataFrame | None = None


def load_spot(repo: Path | None = None, *, force: bool = False) -> pd.DataFrame:
    global _SPOT
    if _SPOT is not None and not force:
        return _SPOT
    fp = (repo or REPO_DIR) / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
    if not fp.is_file():
        raise FileNotFoundError(fp)
    s = pd.read_csv(fp, parse_dates=["Date"]).rename(columns={"Date": "Datetime"})
    s["Datetime"] = pd.to_datetime(s["Datetime"])
    s["day"] = s["Datetime"].dt.normalize()
    s["minute"] = s["Datetime"].dt.hour * 60 + s["Datetime"].dt.minute
    for c in ("Open", "High", "Low", "Close"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    _SPOT = s
    return _SPOT


def load_vix(repo: Path | None = None, *, force: bool = False) -> pd.DataFrame:
    global _VIX
    if _VIX is not None and not force:
        return _VIX
    root = repo or REPO_DIR
    frames = []
    vdir = root / "data" / "raw_data" / "india_vix"
    for fp in sorted(vdir.glob("INDIA_VIX_1m_*.parquet")) + sorted(vdir.glob("INDIA_VIX_1m_*.csv")):
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
        if not dt_col or not close_col:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"])
        frames.append(tmp)
    if not frames:
        raise FileNotFoundError("India VIX not found")
    vix = (
        pd.concat(frames, ignore_index=True)
        .dropna()
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    vix["day"] = vix["Datetime"].dt.normalize()
    vix["minute"] = vix["Datetime"].dt.hour * 60 + vix["Datetime"].dt.minute
    _VIX = vix
    return _VIX


def compute_priors(trade_date: date, *, repo: Path | None = None) -> dict[str, Any]:
    spot = load_spot(repo)
    vix = load_vix(repo)
    td = pd.Timestamp(trade_date).normalize()
    days = [pd.Timestamp(d) for d in sorted(spot["day"].unique())]
    before = [d for d in days if d < td]
    if not before:
        raise ValueError(f"no prior session before {trade_date}")
    eod = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    hi = spot.groupby("day")["High"].max()
    lo = spot.groupby("day")["Low"].min()
    # Walk back over half-days / holidays missing 15:15 (e.g. 2024-11-01)
    prior = None
    for d in reversed(before):
        if d in eod.index:
            prior = d
            break
    if prior is None:
        raise ValueError(f"no prior session with 15:15 EOD before {trade_date}")
    prior_eod_spot = float(eod.loc[prior])
    prior_day_range = float(hi.loc[prior] - lo.loc[prior])
    ve = vix.loc[(vix["day"] == prior) & (vix["minute"] == EOD_MIN), "vix_close"]
    prior_eod_vix = float(ve.iloc[-1]) if len(ve) else float("nan")
    return {
        "prior_eod_spot": prior_eod_spot,
        "prior_eod_vix": prior_eod_vix,
        "prior_day_range": prior_day_range,
        "r5_norm": float("nan"),
        "prior_session": str(prior.date()),
    }


def morning_bars(trade_date: date, *, repo: Path | None = None) -> list[dict[str, Any]]:
    spot = load_spot(repo)
    vix = load_vix(repo)
    td = pd.Timestamp(trade_date).normalize()
    day_spot = spot.loc[spot["day"] == td].sort_values("Datetime")
    if day_spot.empty:
        raise ValueError(f"no NIFTY_SPOT for {trade_date}")
    day_vix = (
        vix.loc[vix["day"] == td, ["Datetime", "vix_close"]]
        .assign(Datetime=lambda x: x["Datetime"].dt.floor("min"))
        .drop_duplicates("Datetime", keep="last")
        .set_index("Datetime")["vix_close"]
    )
    bars = []
    for _, r in day_spot.loc[day_spot["minute"].between(MORNING_START, MORNING_END)].iterrows():
        ts = pd.Timestamp(r["Datetime"]).floor("min")
        vx = day_vix.get(ts, np.nan)
        bars.append(
            {
                "datetime": str(ts),
                "spot_close": float(r["Close"]),
                "spot_high": float(r["High"]),
                "spot_low": float(r["Low"]),
                "vix_close": float(vx) if pd.notna(vx) else None,
            }
        )
    mins = {pd.Timestamp(b["datetime"]).time() for b in bars}
    if dt_time(9, 15) not in mins or dt_time(9, 16) not in mins:
        raise ValueError(f"spot@09:15/09:16 missing for {trade_date}")
    return bars


def hydrate_cache_from_disk(
    cache: DayCache,
    trade_date: date,
    *,
    expiry: str | None = None,
    overwrite_priors: bool = True,
    overwrite_bars: bool = True,
) -> dict[str, Any]:
    cache.set_day(trade_date, expiry=expiry)
    priors = compute_priors(trade_date)
    if overwrite_priors or not np.isfinite(cache.prior_eod_spot):
        cache.set_priors(priors)
    n = 0
    if overwrite_bars or not np.isfinite(cache.spot_at(dt_time(9, 16))):
        bars = morning_bars(trade_date)
        n = cache.upsert_bars(bars)
    a = cache.anchors_0915_0916()
    return {
        "source": "disk",
        "trade_date": str(trade_date),
        "expiry": expiry,
        "n_morning_bars": n,
        "priors": priors,
        "spot_0915": a["spot_0915"] if np.isfinite(a["spot_0915"]) else None,
        "spot_0916": a["spot_0916"] if np.isfinite(a["spot_0916"]) else None,
    }
