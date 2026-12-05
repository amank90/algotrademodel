"""JSONL per-minute archive for strangle API."""
from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from config import MINUTE_FEED_DIR


class MinuteStore:
    def __init__(self) -> None:
        self.store_dir = Path(MINUTE_FEED_DIR)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.trade_date: date | None = None
        self.by_ts: dict[str, dict[str, Any]] = {}

    def _path(self, trade_date: date) -> Path:
        return self.store_dir / f"{trade_date.isoformat()}.jsonl"

    def append(self, payload: dict[str, Any]) -> dict[str, Any]:
        ts = pd.Timestamp(payload["datetime"]).floor("min")
        td = ts.date()
        if self.trade_date != td:
            self.trade_date = td
            self.by_ts = {}
        key = str(ts)
        self.by_ts[key] = payload
        fp = self._path(td)
        with fp.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
        return {
            "ok": True,
            "datetime": key,
            "trade_date": str(td),
            "path": str(fp),
            "n_minutes_in_memory": len(self.by_ts),
        }

    def get(self, datetime: str) -> dict[str, Any] | None:
        return self.by_ts.get(str(pd.Timestamp(datetime).floor("min")))

    def status(self) -> dict[str, Any]:
        return {
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "n_minutes_in_memory": len(self.by_ts),
            "store_dir": str(self.store_dir),
            "day_file": str(self._path(self.trade_date)) if self.trade_date else None,
        }


MINUTE_STORE = MinuteStore()
