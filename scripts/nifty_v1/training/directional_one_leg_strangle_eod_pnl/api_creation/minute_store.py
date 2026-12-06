"""
Per-minute market feed store: spot + VIX + expiry + timestamp + option wings.

Persists to JSONL under MINUTE_FEED_DIR and keeps an in-RAM index for the active day.
Also mirrors bars into DayCache so /decide can reuse the same ticks.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from config import MINUTE_FEED_DIR, WRITE_LIVE_PARQUET_ON_FEED
from day_cache import DayCache


@dataclass
class MinuteRecord:
    datetime: str
    trade_date: str
    expiry: str
    spot_close: float
    spot_high: float
    spot_low: float
    vix_close: float
    wings: list[dict[str, Any]] = field(default_factory=list)
    n_wings: int = 0
    received_at: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "datetime": self.datetime,
            "trade_date": self.trade_date,
            "expiry": self.expiry,
            "spot_close": self.spot_close,
            "spot_high": self.spot_high,
            "spot_low": self.spot_low,
            "vix_close": self.vix_close,
            "n_wings": self.n_wings,
            "wings": self.wings,
            "received_at": self.received_at,
        }


class MinuteStore:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root or MINUTE_FEED_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self.trade_date: date | None = None
        self.by_ts: dict[pd.Timestamp, MinuteRecord] = {}
        self.last: MinuteRecord | None = None

    def _path(self, trade_date: date) -> Path:
        return self.root / f"{trade_date.isoformat()}.jsonl"

    def clear_day(self, trade_date: date | None = None) -> None:
        with self._lock:
            if trade_date is None or self.trade_date == trade_date:
                self.by_ts.clear()
                self.last = None
                self.trade_date = trade_date

    def store(
        self,
        *,
        datetime: str | pd.Timestamp,
        expiry: str,
        spot_close: float,
        vix_close: float,
        wings: list[dict[str, Any]],
        spot_high: float | None = None,
        spot_low: float | None = None,
        cache: DayCache | None = None,
    ) -> dict[str, Any]:
        ts = pd.Timestamp(datetime).floor("min")
        trade_date = ts.date()
        px = float(spot_close)
        hi = float(spot_high) if spot_high is not None else px
        lo = float(spot_low) if spot_low is not None else px
        vix = float(vix_close)
        wings_norm = list(wings or [])
        rec = MinuteRecord(
            datetime=str(ts),
            trade_date=str(trade_date),
            expiry=str(expiry),
            spot_close=px,
            spot_high=hi,
            spot_low=lo,
            vix_close=vix,
            wings=wings_norm,
            n_wings=len(wings_norm),
            received_at=str(pd.Timestamp.utcnow()),
        )
        payload = rec.to_dict()

        with self._lock:
            if self.trade_date != trade_date:
                self.by_ts.clear()
                self.trade_date = trade_date
            self.by_ts[ts] = rec
            self.last = rec
            fp = self._path(trade_date)
            fp.parent.mkdir(parents=True, exist_ok=True)
            with fp.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, default=str) + "\n")

        if cache is not None:
            cache.set_day(trade_date, expiry=str(expiry))
            cache.upsert_bars(
                [
                    {
                        "datetime": str(ts),
                        "spot_close": px,
                        "spot_high": hi,
                        "spot_low": lo,
                        "vix_close": vix,
                        "wings": wings_norm,
                    }
                ]
            )

        parquet_info: dict[str, Any] | None = None
        if WRITE_LIVE_PARQUET_ON_FEED:
            try:
                from live_parquet_store import append_minute

                parquet_info = append_minute(
                    datetime=ts,
                    expiry=str(expiry),
                    spot_close=px,
                    vix_close=vix,
                    wings=wings_norm,
                    spot_high=hi,
                    spot_low=lo,
                )
            except Exception as e:
                parquet_info = {"ok": False, "error": str(e)}

        return {
            "ok": True,
            "stored": True,
            "datetime": str(ts),
            "trade_date": str(trade_date),
            "expiry": str(expiry),
            "n_wings": len(wings_norm),
            "path": str(self._path(trade_date)),
            "n_minutes_in_memory": len(self.by_ts),
            "live_parquet": parquet_info,
        }

    def status(self) -> dict[str, Any]:
        with self._lock:
            out = {
                "trade_date": str(self.trade_date) if self.trade_date else None,
                "n_minutes_in_memory": len(self.by_ts),
                "first_ts": str(min(self.by_ts)) if self.by_ts else None,
                "last_ts": str(max(self.by_ts)) if self.by_ts else None,
                "last": self.last.to_dict() if self.last else None,
                "store_dir": str(self.root),
                "day_file": str(self._path(self.trade_date)) if self.trade_date else None,
            }
        try:
            from live_parquet_store import status as live_parquet_status

            out["live_parquet"] = live_parquet_status()
        except Exception as e:
            out["live_parquet"] = {"error": str(e)}
        return out

    def get(self, datetime: str | pd.Timestamp) -> dict[str, Any] | None:
        ts = pd.Timestamp(datetime).floor("min")
        with self._lock:
            rec = self.by_ts.get(ts)
            return rec.to_dict() if rec else None


MINUTE_STORE = MinuteStore()
