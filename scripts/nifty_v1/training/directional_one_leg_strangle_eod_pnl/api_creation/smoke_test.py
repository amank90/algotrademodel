"""Smoke: no group — latest or explicit OOT week only."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from day_cache import CACHE
from feature_builder import build_candidate_features, wing_strike
from model_store import STORE
from session_state import STATE
from strategy_engine import decide


def _pp(title, obj):
    print("\n" + "=" * 64)
    print(title)
    print("=" * 64)
    print(json.dumps(obj, indent=2, default=str))


def _wings(spot: float) -> list[dict]:
    out = []
    for side in ("CE", "PE"):
        for k in range(0, 11):
            strike = wing_strike(spot, side, k)
            m = abs(spot - strike) / max(spot, 1.0)
            prem = max(5.0, 120.0 * np.exp(-8.0 * m))
            out.append(
                {
                    "side": side,
                    "wing_k": k,
                    "strike": float(strike),
                    "option_close": float(prem),
                    "iv": 0.12 + 0.01 * k,
                    "abs_delta": max(0.05, 0.50 - 0.04 * k),
                    "vega": 5.0 - 0.2 * k,
                    "gamma": 0.0015 - 0.00005 * k,
                    "oi": 100000 - 5000 * k,
                    "volume": 500 + 10 * k,
                }
            )
    return out


def main() -> None:
    CACHE.clear()

    t0 = time.perf_counter()
    latest = STORE.load_week()
    _pp(
        "1) POST /models/load  → latest OOT week",
        {
            "input": {"model_upload": True},
            "output": {
                "model_upload": True,
                **{
                    k: latest[k]
                    for k in (
                        "train_end",
                        "oot_start",
                        "oot_week",
                        "trained_through_week",
                        "n_boosters",
                        "resolve",
                    )
                },
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        },
    )

    # Oct 2026 week 2 is not on disk yet → expect clear error (no silent Aug fallback)
    t0 = time.perf_counter()
    try:
        STORE.load_week(year=2026, month="Oct", week_of_month=2)
        oct_out: dict = {"unexpected": "should have failed"}
    except Exception as e:
        oct_out = {"ok": False, "error": str(e), "ms": round((time.perf_counter() - t0) * 1000, 1)}
    _pp(
        "2) POST /models/load  Oct 2026 week 2 (missing on disk)",
        {"input": {"model_upload": True, "year": 2026, "month": "Oct", "week": 2}, "output": oct_out},
    )

    # explicit week that exists: last Monday Aug 2026
    t0 = time.perf_counter()
    oot = STORE.load_week(year=2026, month="Aug", week_of_month=4)
    _pp(
        "2b) POST /models/load  Aug 2026 week 4 = OOT (exists)",
        {
            "input": {"model_upload": True, "year": 2026, "month": "Aug", "week": 4},
            "output": {
                "model_upload": True,
                **{
                    k: oot[k]
                    for k in (
                        "train_end",
                        "oot_start",
                        "oot_week",
                        "trained_through_week",
                        "n_boosters",
                        "resolve",
                    )
                },
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            },
        },
    )

    trade_date = "2026-10-15"
    expiry = "2026-10-21"
    CACHE.set_day(pd.Timestamp(trade_date).date(), expiry=expiry)
    CACHE.set_priors(
        {
            "prior_eod_spot": 23950.0,
            "prior_eod_vix": 12.8,
            "prior_day_range": 180.0,
            "r5_norm": 0.008,
        }
    )
    CACHE.upsert_bars(
        [
            {"datetime": f"{trade_date} 09:15:00", "spot_close": 24080.0, "vix_close": 12.65},
            {"datetime": f"{trade_date} 09:16:00", "spot_close": 24085.0, "vix_close": 12.60},
        ]
    )
    STATE.prepare_day(
        pd.Timestamp(trade_date).date(),
        expiry=expiry,
        cache=CACHE,
        hydrate_up_to=pd.Timestamp(f"{trade_date} 09:45:00"),
    )

    spot = 24100.0
    now = pd.Timestamp(f"{trade_date} 09:50:00")
    STATE.update_spot_vix(now, spot_close=spot, spot_high=spot + 3, spot_low=spot - 3, vix_close=12.5)
    STATE.update_wings(now, _wings(spot))
    from session_state import OpenTrade
    from strategy_engine import evaluate_exit, entry_details_from_trade

    rows = build_candidate_features(STATE, now, expiry=expiry)
    t1 = time.perf_counter()
    result = decide(STATE, STORE, now=now, feature_rows=rows, spot_close=spot, mode="entry")
    _pp(
        "3) POST /decide mode=entry (models must be loaded)",
        {
            "input": {
                "mode": "entry",
                "datetime": str(now),
                "expiry": expiry,
                "spot_close": spot,
                "vix_close": 12.5,
            },
            "output": {
                "oot_week": STORE.active_week(),
                "train_end": STORE.meta.get("train_end"),
                "oot_start": STORE.meta.get("oot_start"),
                "latency_ms": round((time.perf_counter() - t1) * 1000, 2),
                "result": result,
            },
        },
    )

    # simulate an enter so we can demo exit + entry_details round-trip
    STATE.open_trade = OpenTrade(
        side="CE",
        wing_k=1,
        strike=24150.0,
        expiry=expiry,
        entry_ts=now,
        entry_premium=118.38,
        entry_spot=float(spot),
        entry_i=1,
    )
    STATE.n_entries_today = 1
    ed = entry_details_from_trade(STATE.open_trade)
    exit_ts = now + pd.Timedelta(minutes=3)
    mark = 130.0  # ~+TP
    t2 = time.perf_counter()
    exit_res = evaluate_exit(STATE, now=exit_ts, option_close=mark, spot_close=float(spot) + 10)
    _pp(
        "4) POST /decide mode=exit (must pass entry_details)",
        {
            "input": {
                "mode": "exit",
                "datetime": str(exit_ts),
                "expiry": expiry,
                "spot_close": float(spot) + 10,
                "mark_option_close": mark,
                "entry_details": ed,
            },
            "output": {
                "latency_ms": round((time.perf_counter() - t2) * 1000, 2),
                "result": exit_res,
                "entry_details": exit_res.get("entry_details"),
            },
        },
    )

    # exit without entry_details should fail at API layer — show expected error shape
    _pp(
        "5) exit without entry_details → rejected",
        {
            "input": {"mode": "exit", "datetime": str(exit_ts), "expiry": expiry, "spot_close": spot},
            "output": {
                "ok": False,
                "error": "exit requires entry_details from a prior enter response",
            },
        },
    )
    print("\nOK")


if __name__ == "__main__":
    main()
