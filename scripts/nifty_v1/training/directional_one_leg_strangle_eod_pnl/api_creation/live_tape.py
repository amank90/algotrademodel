"""Temporary same-day 1m store (09:15-14:15) filled by /decide for rolling features.

Minutes live in memory and are mirrored to a small per-day file so a service
restart can pick the day back up. Only the last few days are kept.
"""
from __future__ import annotations

import json
import threading
from bisect import bisect_right
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import MINUTE_FEED_DIR

STORE_DIR = Path(MINUTE_FEED_DIR) / "decide"
KEEP_DAYS = 10


def _num(v: Any) -> float:
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def _day_file(trade_date: date) -> Path:
    return Path(STORE_DIR) / f"{trade_date.isoformat()}.jsonl"


def _state_file(trade_date: date) -> Path:
    return Path(STORE_DIR) / f"{trade_date.isoformat()}.state.json"


class LiveTape:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.trade_date: date | None = None
        self.bars: dict[pd.Timestamp, dict[str, float]] = {}
        # (expiry, strike, side) -> {ts: option close}
        self.options: dict[tuple[pd.Timestamp, float, str], dict[pd.Timestamp, float]] = {}
        self._times: dict[tuple[pd.Timestamp, float, str], list[pd.Timestamp]] = {}

    def _put(self, ts: pd.Timestamp, exp: pd.Timestamp, strike: float, side: str, px: float) -> None:
        key = (exp, float(strike), str(side).upper())
        series = self.options.setdefault(key, {})
        if ts not in series:
            times = self._times.setdefault(key, [])
            times.insert(bisect_right(times, ts), ts)
        series[ts] = float(px)

    def load_day(self, trade_date: date) -> None:
        with self._lock:
            if self.trade_date == trade_date:
                return
            self.trade_date = trade_date
            self.bars = {}
            self.options = {}
            self._times = {}
            fp = _day_file(trade_date)
            if fp.is_file():
                with fp.open(encoding="utf-8") as fh:
                    for line in fh:
                        try:
                            rec = json.loads(line)
                        except ValueError:
                            continue
                        ts = pd.Timestamp(rec["ts"])
                        exp = pd.Timestamp(rec["expiry"])
                        self.bars[ts] = {k: _num(rec.get(k)) for k in ("close", "high", "low", "vix")}
                        for k, s, px in rec.get("legs", []):
                            self._put(ts, exp, k, s, px)
            self._prune(trade_date)

    def _prune(self, trade_date: date) -> None:
        root = Path(STORE_DIR)
        if not root.is_dir():
            return
        cutoff = pd.Timestamp(trade_date) - pd.Timedelta(days=KEEP_DAYS)
        for fp in root.iterdir():
            try:
                d = pd.Timestamp(fp.name[:10])
            except ValueError:
                continue
            if d < cutoff:
                fp.unlink(missing_ok=True)

    def clear_state(self, trade_date: date) -> None:
        with self._lock:
            _state_file(trade_date).unlink(missing_ok=True)

    def record(
        self,
        ts: pd.Timestamp,
        expiry: str | pd.Timestamp,
        *,
        spot_close: float,
        spot_high: float,
        spot_low: float,
        vix_close: float,
        legs: list[tuple[float, str, float]],
    ) -> None:
        ts = pd.Timestamp(ts).floor("min")
        exp = pd.Timestamp(expiry).normalize()
        with self._lock:
            self.load_day(ts.date())
            bar = {
                "close": float(spot_close),
                "high": float(spot_high),
                "low": float(spot_low),
                "vix": _num(vix_close),
            }
            self.bars[ts] = bar
            kept = []
            for strike, side, px in legs:
                px = _num(px)
                if not (np.isfinite(px) and px > 0):
                    continue
                self._put(ts, exp, strike, side, px)
                kept.append([float(strike), str(side).upper(), px])
            fp = _day_file(ts.date())
            fp.parent.mkdir(parents=True, exist_ok=True)
            rec = {"ts": str(ts), "expiry": str(exp.date()), **bar, "legs": kept}
            with fp.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec) + "\n")

    def save_state(self, state: dict[str, Any]) -> None:
        with self._lock:
            if self.trade_date is None:
                return
            fp = _state_file(self.trade_date)
            fp.parent.mkdir(parents=True, exist_ok=True)
            tmp = fp.with_suffix(".tmp")
            tmp.write_text(json.dumps(state, default=str), encoding="utf-8")
            tmp.replace(fp)

    def load_state(self, trade_date: date) -> dict[str, Any]:
        fp = _state_file(trade_date)
        if not fp.is_file():
            return {}
        try:
            return json.loads(fp.read_text(encoding="utf-8"))
        except ValueError:
            return {}

    def bars_until(self, upto: pd.Timestamp | None = None) -> list[tuple[pd.Timestamp, dict[str, float]]]:
        with self._lock:
            return [(ts, self.bars[ts]) for ts in sorted(self.bars) if upto is None or ts <= upto]

    def option_at(self, ts: pd.Timestamp, expiry, strike: float, side: str) -> float:
        key = (pd.Timestamp(expiry).normalize(), float(strike), str(side).upper())
        with self._lock:
            return self.options.get(key, {}).get(pd.Timestamp(ts).floor("min"), float("nan"))

    def option_asof(self, ts: pd.Timestamp, expiry, strike: float, side: str) -> tuple[pd.Timestamp, float] | None:
        """Latest stored price of this strike at or before ts."""
        key = (pd.Timestamp(expiry).normalize(), float(strike), str(side).upper())
        with self._lock:
            times = self._times.get(key)
            if not times:
                return None
            i = bisect_right(times, pd.Timestamp(ts))
            if i == 0:
                return None
            t = times[i - 1]
            return t, self.options[key][t]

    def status(self) -> dict[str, Any]:
        with self._lock:
            keys = sorted(self.bars)
            return {
                "trade_date": str(self.trade_date) if self.trade_date else None,
                "n_minutes": len(keys),
                "first_minute": str(keys[0]) if keys else None,
                "last_minute": str(keys[-1]) if keys else None,
            }


LIVE_TAPE = LiveTape()
