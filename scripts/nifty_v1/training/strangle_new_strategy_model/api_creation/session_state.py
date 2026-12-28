"""Intraday session: open short-strangle, entries budget, path soft-exit flag."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time as dt_time
from typing import Any

import numpy as np
import pandas as pd

from config import STRATEGY
from day_cache import DayCache


@dataclass
class OpenStrangle:
    side: str = "SHORT_STRANGLE"
    wing_k: int = 0
    pe_strike: float = 0.0
    ce_strike: float = 0.0
    expiry: str = ""
    entry_ts: str = ""
    entry_pe: float = 0.0
    entry_ce: float = 0.0
    entry_spot: float = 0.0
    entry_i: int = 0
    p120: float = 0.0
    thr_applied: float = 0.0
    p90: float | None = None
    score_min: float | None = None
    soft_exit_at: str | None = None  # path exit datetime when p_path failed
    soft_exit_reason: str | None = None
    last_p_path: float | None = None
    last_path_horizon_min: int | None = None
    last_path_pred_ts: str | None = None
    last_path_action: str | None = None  # hold | latch_exit | exit


@dataclass
class SessionState:
    prepared: bool = False
    trade_date: date | None = None
    expiry: str | None = None
    entries_today: int = 0
    free_at: pd.Timestamp | None = None
    open_trade: OpenStrangle | None = None
    spot_0916: float = float("nan")
    # rolling rings for live features (spot/vix/option marks)
    spot_ring: list[tuple[pd.Timestamp, float, float, float]] = field(default_factory=list)
    vix_ring: list[tuple[pd.Timestamp, float]] = field(default_factory=list)
    # last pair marks for SL
    last_pe_close: float = float("nan")
    last_ce_close: float = float("nan")
    last_spot: float = float("nan")

    def reset_day(self) -> None:
        self.entries_today = 0
        self.free_at = None
        self.open_trade = None
        self.spot_ring.clear()
        self.vix_ring.clear()
        self.last_pe_close = float("nan")
        self.last_ce_close = float("nan")

    def prepare_day(
        self,
        trade_date: date,
        *,
        expiry: str,
        cache: DayCache,
        reset_entries: bool = False,
        hydrate_up_to: pd.Timestamp | None = None,
    ) -> dict[str, Any]:
        same = self.prepared and self.trade_date == trade_date
        preserved = False
        if not same or reset_entries:
            if same and not reset_entries:
                preserved = True
            else:
                self.reset_day()
        self.trade_date = trade_date
        self.expiry = str(expiry)
        self.prepared = True
        self.spot_0916 = float(cache.spot_at(dt_time(9, 16)))
        # seed rings from cache bars
        if hydrate_up_to is not None:
            for b in cache.bars_upto(hydrate_up_to):
                ts = pd.Timestamp(b["datetime"])
                self.spot_ring.append(
                    (ts, float(b["spot_close"]), float(b.get("spot_high", b["spot_close"])), float(b.get("spot_low", b["spot_close"])))
                )
                if b.get("vix_close") is not None and np.isfinite(float(b["vix_close"])):
                    self.vix_ring.append((ts, float(b["vix_close"])))
        return {
            "trade_date": str(trade_date),
            "expiry": str(expiry),
            "spot_0916": self.spot_0916 if np.isfinite(self.spot_0916) else None,
            "entries_preserved": preserved and not reset_entries,
            "entries_today": self.entries_today,
        }

    def push_minute(
        self,
        ts: pd.Timestamp,
        *,
        spot_close: float,
        spot_high: float | None = None,
        spot_low: float | None = None,
        vix_close: float | None = None,
        pe_close: float | None = None,
        ce_close: float | None = None,
    ) -> None:
        ts = pd.Timestamp(ts).floor("min")
        hi = float(spot_high) if spot_high is not None else float(spot_close)
        lo = float(spot_low) if spot_low is not None else float(spot_close)
        self.spot_ring.append((ts, float(spot_close), hi, lo))
        self.last_spot = float(spot_close)
        if ts.time() == dt_time(9, 16) and np.isfinite(float(spot_close)):
            self.spot_0916 = float(spot_close)
        if vix_close is not None and np.isfinite(float(vix_close)):
            self.vix_ring.append((ts, float(vix_close)))
        if pe_close is not None and np.isfinite(float(pe_close)):
            self.last_pe_close = float(pe_close)
        if ce_close is not None and np.isfinite(float(ce_close)):
            self.last_ce_close = float(ce_close)
        # keep ~1 day of minutes
        if len(self.spot_ring) > 400:
            self.spot_ring = self.spot_ring[-400:]
            self.vix_ring = self.vix_ring[-400:]

    def latest_spot(self) -> float:
        return float(self.last_spot) if np.isfinite(self.last_spot) else float("nan")

    def entries_status(self) -> dict[str, Any]:
        mx = int(STRATEGY["max_entries_per_day"])
        return {
            "entries_today": int(self.entries_today),
            "max_entries_per_day": mx,
            "entries_remaining": max(0, mx - int(self.entries_today)),
            "free_at": str(self.free_at) if self.free_at is not None else None,
            "open_trade": self.open_trade_dict(),
        }

    def open_trade_dict(self) -> dict[str, Any] | None:
        t = self.open_trade
        if t is None:
            return None
        return {
            "side": t.side,
            "wing_k": t.wing_k,
            "pe_strike": t.pe_strike,
            "ce_strike": t.ce_strike,
            "expiry": t.expiry,
            "entry_ts": t.entry_ts,
            "entry_pe": t.entry_pe,
            "entry_ce": t.entry_ce,
            "entry_spot": t.entry_spot,
            "entry_i": t.entry_i,
            "p120": t.p120,
            "p90": t.p90,
            "score_min": t.score_min,
            "thr_applied": t.thr_applied,
            "soft_exit_at": t.soft_exit_at,
            "soft_exit_reason": t.soft_exit_reason,
            "last_p_path": t.last_p_path,
            "last_path_horizon_min": t.last_path_horizon_min,
            "last_path_pred_ts": t.last_path_pred_ts,
            "last_path_action": t.last_path_action,
            "entry_credit": float(t.entry_pe) + float(t.entry_ce),
        }

    def snapshot_status(self) -> dict[str, Any]:
        return {
            "prepared": self.prepared,
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "expiry": self.expiry,
            **self.entries_status(),
            "n_spot_bars": len(self.spot_ring),
            "spot_0916": self.spot_0916 if np.isfinite(self.spot_0916) else None,
        }


STATE = SessionState()
