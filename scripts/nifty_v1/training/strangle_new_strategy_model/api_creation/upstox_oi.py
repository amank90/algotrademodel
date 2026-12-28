"""Minute-level option OI from Upstox (via algotrademodel/check_oi.py).

The candle close is kept only as a fallback for option prices /decide did not receive.

Token: UPSTOX_ACCESS_TOKEN in the service environment, else the first .env found
in api_creation/, the repo root, or algotrademodel/fetch_data_script/.
"""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from config import REPO_DIR

_ALGO_DIR = REPO_DIR / "algotrademodel"
if str(_ALGO_DIR) not in sys.path:
    sys.path.append(str(_ALGO_DIR))

import check_oi  # noqa: E402

ENV_FILES = (Path(__file__).resolve().parent / ".env", REPO_DIR / ".env")
UpstoxError = check_oi.UpstoxError


def _today_ist() -> pd.Timestamp:
    return pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None).normalize()


class UpstoxOI:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contracts: dict[str, dict[tuple[float, str], str]] = {}
        # (day, expiry, strike, side) -> (fetched_for, frame)
        self._candles: dict[tuple, tuple[pd.Timestamp, pd.DataFrame]] = {}

    def token(self) -> str:
        token = check_oi.find_token(ENV_FILES)
        if not token:
            raise UpstoxError(
                f"{check_oi.TOKEN_VAR} is not set. Set it as an environment variable "
                f"or in {check_oi.ENV_FILE}"
            )
        return token

    def contracts(self, expiry: str | pd.Timestamp) -> dict[tuple[float, str], str]:
        exp = str(pd.Timestamp(expiry).date())
        with self._lock:
            hit = self._contracts.get(exp)
        if hit:
            return hit
        found = check_oi.option_contracts(self.token(), exp)
        if not found:
            raise UpstoxError(f"Upstox returned no Nifty option contracts for expiry {exp}")
        with self._lock:
            self._contracts[exp] = found
        return found

    def _fetch(self, token: str, key: str, day: pd.Timestamp) -> pd.DataFrame:
        rows = check_oi.day_candles(token, key, day.date(), _today_ist().date())
        recs = [
            (pd.Timestamp(r[0][:19]), float(r[4]), float(r[6]))
            for r in rows
            if len(r) >= 7 and r[6] is not None
        ]
        return pd.DataFrame(recs, columns=["Datetime", "Option_Close", "OpenInterest"])

    def candles(
        self,
        expiry: str | pd.Timestamp,
        legs: Iterable[tuple[float, str]],
        upto: pd.Timestamp,
    ) -> dict[tuple[float, str], pd.DataFrame]:
        """Per-leg minute OI (and close, used only to fill missing prices) up to ``upto``."""
        upto = pd.Timestamp(upto).floor("min")
        day = upto.normalize()
        exp = str(pd.Timestamp(expiry).date())
        legs = sorted({(float(k), str(s).upper()) for k, s in legs})
        keys = self.contracts(exp)
        missing = [leg for leg in legs if leg not in keys]
        if missing:
            raise UpstoxError(f"Upstox has no contract for {missing} expiry {exp}")

        todo = []
        with self._lock:
            for leg in legs:
                hit = self._candles.get((day, exp, *leg))
                if hit is None or hit[0] < upto:
                    todo.append(leg)
        if todo:
            token = self.token()
            with ThreadPoolExecutor(max_workers=min(5, len(todo))) as pool:
                frames = list(pool.map(lambda leg: self._fetch(token, keys[leg], day), todo))
            empty = [leg for leg, f in zip(todo, frames) if f.empty]
            if empty:
                raise UpstoxError(f"Upstox returned no OI candles for {empty} on {day.date()}")
            covered = upto if day == _today_ist() else day + pd.Timedelta(days=1)
            with self._lock:
                for leg, f in zip(todo, frames):
                    self._candles[(day, exp, *leg)] = (covered, f)
                for k in [k for k in self._candles if k[0] < day - pd.Timedelta(days=10)]:
                    del self._candles[k]

        out = {}
        with self._lock:
            for leg in legs:
                f = self._candles[(day, exp, *leg)][1]
                out[leg] = f.loc[f["Datetime"] <= upto].reset_index(drop=True)
        return out

    def status(self) -> dict[str, Any]:
        return {
            "source": "upstox",
            "token_var": check_oi.TOKEN_VAR,
            "token_set": bool(check_oi.find_token(ENV_FILES)),
            "expiries_loaded": sorted(self._contracts),
        }


OI = UpstoxOI()
