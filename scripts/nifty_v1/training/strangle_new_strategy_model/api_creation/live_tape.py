"""Temporary same-day 1m store (09:15-15:15) filled by /decide for rolling features.

Minutes live in memory and are mirrored to a small per-day file so a service
restart can pick the day back up. Only the last few days are kept.
"""
from __future__ import annotations

import json
import threading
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


def stored_days() -> list[pd.Timestamp]:
    root = Path(STORE_DIR)
    if not root.is_dir():
        return []
    return sorted(pd.Timestamp(fp.stem) for fp in root.glob("*.jsonl"))


def read_bars(trade_date) -> pd.DataFrame:
    """Stored spot/VIX bars of one day: Date, High, Low, Close, vix_close."""
    tape = LiveTape()
    tape.load_day(pd.Timestamp(trade_date).date(), prune=False)
    rows = [(ts, b["high"], b["low"], b["close"], b["vix"]) for ts, b in sorted(tape.bars.items())]
    return pd.DataFrame(rows, columns=["Date", "High", "Low", "Close", "vix_close"])


class LiveTape:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self.trade_date: date | None = None
        self.bars: dict[pd.Timestamp, dict[str, float]] = {}
        # (ts, expiry, strike, side) -> option close
        self.options: dict[tuple[pd.Timestamp, pd.Timestamp, float, str], float] = {}

    def load_day(self, trade_date: date, *, prune: bool = True) -> None:
        with self._lock:
            if self.trade_date == trade_date:
                return
            self.trade_date = trade_date
            self.bars = {}
            self.options = {}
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
                            self.options[(ts, exp, float(k), s)] = float(px)
            if prune:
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
        spot_close: Any = None,
        spot_high: Any = None,
        spot_low: Any = None,
        vix_close: Any = None,
        legs: list[tuple[float, str, float]] | None = None,
    ) -> None:
        ts = pd.Timestamp(ts).floor("min")
        exp = pd.Timestamp(expiry).normalize()
        with self._lock:
            self.load_day(ts.date())
            old = self.bars.get(ts, {})
            close = _num(spot_close)
            if not np.isfinite(close):
                close = old.get("close", float("nan"))
            if not np.isfinite(close):
                return
            high, low, vix = _num(spot_high), _num(spot_low), _num(vix_close)
            bar = {
                "close": close,
                "high": high if np.isfinite(high) else old.get("high", close),
                "low": low if np.isfinite(low) else old.get("low", close),
                "vix": vix if np.isfinite(vix) else old.get("vix", float("nan")),
            }
            self.bars[ts] = bar
            kept = []
            for strike, side, px in legs or []:
                px = _num(px)
                if not (np.isfinite(px) and px > 0):
                    continue
                side = str(side).upper()
                self.options[(ts, exp, float(strike), side)] = px
                kept.append([float(strike), side, px])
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

    def spot_frame(self, upto: pd.Timestamp) -> pd.DataFrame:
        with self._lock:
            rows = [(ts, b["high"], b["low"], b["close"]) for ts, b in sorted(self.bars.items()) if ts <= upto]
        return pd.DataFrame(rows, columns=["Date", "High", "Low", "Close"])

    def vix_frame(self, upto: pd.Timestamp) -> pd.DataFrame:
        with self._lock:
            rows = [(ts, b["vix"]) for ts, b in sorted(self.bars.items()) if ts <= upto and np.isfinite(b["vix"])]
        df = pd.DataFrame(rows, columns=["Datetime", "vix_close"])
        df["Datetime"] = pd.to_datetime(df["Datetime"]).astype("datetime64[ns]")
        return df

    def option_frame(self, expiry: pd.Timestamp, legs: set[tuple[float, str]], upto: pd.Timestamp) -> pd.DataFrame:
        exp = pd.Timestamp(expiry).normalize()
        with self._lock:
            rows = [
                (ts, exp, k, s, px, self.bars[ts]["close"])
                for (ts, e, k, s), px in self.options.items()
                if e == exp and ts <= upto and (k, s) in legs and ts in self.bars
            ]
        df = pd.DataFrame(rows, columns=["Datetime", "ExpiryDate", "StrikePrice", "Option_Type", "Option_Close", "Spot_Close"])
        df["Datetime"] = pd.to_datetime(df["Datetime"]).astype("datetime64[ns]")
        return df

    def option_at(self, ts: pd.Timestamp, expiry, strike: float, side: str) -> float:
        key = (pd.Timestamp(ts).floor("min"), pd.Timestamp(expiry).normalize(), float(strike), side)
        with self._lock:
            return self.options.get(key, float("nan"))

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
