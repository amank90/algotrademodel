"""RAM day cache: morning bars + priors for prepare."""
from __future__ import annotations

from datetime import date, time as dt_time
from typing import Any

import numpy as np
import pandas as pd


class DayCache:
    def __init__(self) -> None:
        self.trade_date: date | None = None
        self.expiry: str | None = None
        self._bars: dict[pd.Timestamp, dict[str, Any]] = {}
        self.prior_eod_spot = float("nan")
        self.prior_eod_vix = float("nan")
        self.prior_day_range = float("nan")
        self.r5_norm = float("nan")

    def set_day(self, trade_date: date, *, expiry: str | None = None) -> None:
        if self.trade_date != trade_date:
            self._bars.clear()
        self.trade_date = trade_date
        if expiry is not None:
            self.expiry = str(expiry)

    def set_priors(self, priors: dict[str, Any]) -> None:
        for k in ("prior_eod_spot", "prior_eod_vix", "prior_day_range", "r5_norm"):
            if k in priors and priors[k] is not None:
                setattr(self, k, float(priors[k]))

    def upsert_bars(self, bars: list[dict[str, Any]]) -> int:
        n = 0
        for b in bars or []:
            ts = pd.Timestamp(b["datetime"]).floor("min")
            self._bars[ts] = {
                "datetime": str(ts),
                "spot_close": float(b["spot_close"]),
                "spot_high": float(b.get("spot_high", b["spot_close"])),
                "spot_low": float(b.get("spot_low", b["spot_close"])),
                "vix_close": (
                    float(b["vix_close"])
                    if b.get("vix_close") is not None and np.isfinite(float(b["vix_close"]))
                    else None
                ),
            }
            n += 1
        return n

    def spot_at(self, t: dt_time) -> float:
        if self.trade_date is None:
            return float("nan")
        ts = pd.Timestamp.combine(self.trade_date, t)
        b = self._bars.get(pd.Timestamp(ts))
        if not b:
            return float("nan")
        return float(b["spot_close"])

    def anchors_0915_0916(self) -> dict[str, Any]:
        return {
            "spot_0915": self.spot_at(dt_time(9, 15)),
            "spot_0916": self.spot_at(dt_time(9, 16)),
            "vix_0916": None,
        }

    def bars_upto(self, until: pd.Timestamp) -> list[dict[str, Any]]:
        until = pd.Timestamp(until)
        return [self._bars[k] for k in sorted(self._bars) if k <= until]

    def snapshot(self) -> dict[str, Any]:
        keys = sorted(self._bars)
        a = self.anchors_0915_0916()
        return {
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "expiry": self.expiry,
            "n_bars": len(self._bars),
            "first_ts": str(keys[0]) if keys else None,
            "last_ts": str(keys[-1]) if keys else None,
            "spot_0915": a["spot_0915"] if np.isfinite(a["spot_0915"]) else None,
            "spot_0916": a["spot_0916"] if np.isfinite(a["spot_0916"]) else None,
            "has_prior_eod_spot": bool(np.isfinite(self.prior_eod_spot)),
        }


CACHE = DayCache()
