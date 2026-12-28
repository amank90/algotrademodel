"""Fallback option prices from Upstox (via algotrademodel/check_oi.py).

Used only for option prices /decide did not receive: the entered strike, and
earlier minutes of a strike needed for rolling features.

Token: UPSTOX_ACCESS_TOKEN in the service environment, else the first .env found
in api_creation/, the repo root, or algotrademodel/fetch_data_script/.
"""
from __future__ import annotations

import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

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


class UpstoxPrice:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._contracts: dict[str, dict[tuple[float, str], str]] = {}
        # (day, expiry, strike, side) -> (fetched_for, [(ts, close)])
        self._candles: dict[tuple, tuple[pd.Timestamp, list[tuple[pd.Timestamp, float]]]] = {}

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

    def series(
        self,
        expiry: str | pd.Timestamp,
        need: dict[tuple[float, str], pd.Timestamp],
        now: pd.Timestamp | None = None,
    ) -> dict[tuple[float, str], list[tuple[pd.Timestamp, float]]]:
        """Day candles per leg, fetched at least through each leg's needed minute."""
        if not need:
            return {}
        exp = str(pd.Timestamp(expiry).date())
        need = {(float(k), str(s).upper()): pd.Timestamp(t).floor("min") for (k, s), t in need.items()}
        day = next(iter(need.values())).normalize()
        todo = []
        with self._lock:
            for leg, upto in need.items():
                hit = self._candles.get((day, exp, *leg))
                if hit is None or hit[0] < upto:
                    todo.append(leg)
        if todo:
            keys = self.contracts(exp)
            token = self.token()
            today = _today_ist()

            def fetch(leg):
                inst = keys.get(leg)
                if inst is None:
                    return []
                rows = check_oi.day_candles(token, inst, day.date(), today.date())
                return [(pd.Timestamp(r[0][:19]), float(r[4])) for r in rows if len(r) >= 5 and r[4] is not None]

            with ThreadPoolExecutor(max_workers=min(5, len(todo))) as pool:
                got = list(pool.map(fetch, todo))
            with self._lock:
                self._candles = {k: v for k, v in self._candles.items() if abs((k[0] - day).days) <= 10}
                for leg, rows in zip(todo, got):
                    covered = max(need[leg], pd.Timestamp(now or need[leg])) if day == today else day + pd.Timedelta(days=1)
                    self._candles[(day, exp, *leg)] = (covered, rows)
        with self._lock:
            return {leg: self._candles[(day, exp, *leg)][1] for leg in need}

    def price(self, expiry: str | pd.Timestamp, strike: float, side: str, upto: pd.Timestamp) -> float:
        """Latest 1m close of the contract at or before ``upto``."""
        upto = pd.Timestamp(upto).floor("min")
        leg = (float(strike), str(side).upper())
        rows = self.series(expiry, {leg: upto})[leg]
        if not rows:
            raise UpstoxError(f"Upstox returned no candles for {leg[1]} {leg[0]:g} on {upto.date()}")
        px = float("nan")
        for ts, close in rows:
            if ts > upto:
                break
            px = close
        return px

    def status(self) -> dict[str, Any]:
        return {
            "source": "upstox",
            "token_var": check_oi.TOKEN_VAR,
            "token_set": bool(check_oi.find_token(ENV_FILES)),
        }


PRICE = UpstoxPrice()
