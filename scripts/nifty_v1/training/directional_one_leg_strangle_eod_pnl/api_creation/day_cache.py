"""
In-memory day cache for historical bars (09:15… before live, priors, etc.).

Host / upstream feeder writes history here. Live /decide only sends realtime
bars from 09:45; anchors like spot@09:16 are read from this cache.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time as dt_time
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class CacheBar:
    ts: pd.Timestamp
    spot_close: float
    spot_high: float
    spot_low: float
    vix_close: float = np.nan
    wings: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class DayCache:
    trade_date: date | None = None
    bars: dict[pd.Timestamp, CacheBar] = field(default_factory=dict)
    # day-level priors maintained in cache (not sent on every decide)
    prior_eod_spot: float = np.nan
    prior_eod_vix: float = np.nan
    prior_day_range: float = np.nan
    r5_norm: float = np.nan
    prior_eod_wings: list[dict[str, Any]] = field(default_factory=list)
    wing_winrates: list[dict[str, Any]] = field(default_factory=list)
    expiry: str | None = None

    def clear(self) -> None:
        self.__dict__.update(DayCache().__dict__)

    def set_day(self, trade_date: date, *, expiry: str | None = None) -> None:
        if self.trade_date != trade_date:
            # keep priors if same process rolls day explicitly via clear+set
            self.bars.clear()
            self.trade_date = trade_date
        if expiry:
            self.expiry = str(expiry)

    def set_priors(self, priors: dict[str, Any] | None) -> None:
        if not priors:
            return
        if priors.get("prior_eod_spot") is not None:
            self.prior_eod_spot = float(priors["prior_eod_spot"])
        if priors.get("prior_eod_vix") is not None:
            self.prior_eod_vix = float(priors["prior_eod_vix"])
        if priors.get("prior_day_range") is not None:
            self.prior_day_range = float(priors["prior_day_range"])
        if priors.get("r5_norm") is not None:
            self.r5_norm = float(priors["r5_norm"])
        if priors.get("prior_eod_wings"):
            self.prior_eod_wings = list(priors["prior_eod_wings"])
        if priors.get("wing_winrates"):
            self.wing_winrates = list(priors["wing_winrates"])
        if priors.get("expiry"):
            self.expiry = str(priors["expiry"])

    def upsert_bars(self, bars: list[dict[str, Any]]) -> int:
        n = 0
        for b in bars:
            raw = b.get("datetime") or b.get("timestamp") or b.get("time")
            if raw is None:
                continue
            ts = pd.Timestamp(raw).floor("min")
            spot = b.get("spot_close")
            if spot is None:
                continue
            px = float(spot)
            hi = float(b["spot_high"]) if b.get("spot_high") is not None else px
            lo = float(b["spot_low"]) if b.get("spot_low") is not None else px
            vix = float(b["vix_close"]) if b.get("vix_close") is not None else np.nan
            self.bars[ts] = CacheBar(
                ts=ts,
                spot_close=px,
                spot_high=hi,
                spot_low=lo,
                vix_close=vix,
                wings=list(b.get("wings") or []),
            )
            n += 1
        return n

    def _at(self, hhmm: dt_time) -> CacheBar | None:
        if self.trade_date is None:
            return None
        for ts, bar in self.bars.items():
            if ts.date() == self.trade_date and ts.time() == hhmm:
                return bar
        return None

    def spot_at(self, hhmm: dt_time) -> float:
        bar = self._at(hhmm)
        return float(bar.spot_close) if bar is not None else float("nan")

    def vix_at(self, hhmm: dt_time) -> float:
        bar = self._at(hhmm)
        if bar is None or not np.isfinite(bar.vix_close):
            return float("nan")
        return float(bar.vix_close)

    def anchors_0915_0916(self) -> dict[str, float]:
        """Pull open anchors from cache — used for d_spot_pct_0916 / path_eff / d_vix_0916."""
        return {
            "spot_0915": self.spot_at(dt_time(9, 15)),
            "spot_0916": self.spot_at(dt_time(9, 16)),
            "vix_0916": self.vix_at(dt_time(9, 16)),
        }

    def bars_before(self, ts: pd.Timestamp, *, include_equal: bool = False) -> list[CacheBar]:
        ts = pd.Timestamp(ts).floor("min")
        out = []
        for t in sorted(self.bars):
            if t.date() != (self.trade_date or ts.date()):
                continue
            if t < ts or (include_equal and t == ts):
                out.append(self.bars[t])
        return out

    def snapshot(self) -> dict[str, Any]:
        a = self.anchors_0915_0916()
        return {
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "expiry": self.expiry,
            "n_bars": len(self.bars),
            "first_ts": str(min(self.bars)) if self.bars else None,
            "last_ts": str(max(self.bars)) if self.bars else None,
            "spot_0915": a["spot_0915"],
            "spot_0916": a["spot_0916"],
            "vix_0916": a["vix_0916"],
            "has_prior_eod_spot": bool(np.isfinite(self.prior_eod_spot)),
            "n_wing_winrates": len(self.wing_winrates),
            "n_prior_eod_wings": len(self.prior_eod_wings),
        }


CACHE = DayCache()
