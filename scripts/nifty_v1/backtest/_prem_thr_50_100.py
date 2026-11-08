"""Compare MIN premium thresholds 50 vs 100."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import baseline_940_w7_sim as core

features_dir = REPO / "data" / "features" / "v1" / "nifty"
dates = pd.bdate_range("2024-01-01", "2024-01-05")
rows = []
for d in dates:
    day = core.load_option_day(features_dir, d)
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    exp = core.select_active_near_expiry(day, d)
    if exp is None:
        continue
    for ts in sorted(day["Datetime"].unique()):
        t = pd.Timestamp(ts)
        if t.time() < core.ENTRY_TIME or t.time() > core.ENTRY_LAST_CHANCE:
            continue
        mdf = day[day["Datetime"] == ts]
        for k in range(4, 13):
            p = core._pick_strangle_legs(mdf, -k, k, exp)
            if p is None:
                continue
            pe, ce, _ = p
            pe_p, ce_p = float(pe["Option_Close"]), float(ce["Option_Close"])
            comb = pe_p + ce_p
            rows.append(dict(k=k, pe=pe_p, ce=ce_p, comb=comb, min_leg=min(pe_p, ce_p)))

df = pd.DataFrame(rows)
print("Jan 2024 w1 — threshold pass rates (symmetric wings k=4..12)")
print("\nA) MIN per LEG (both PE and CE must be >= X):")
for thr in [8, 10, 50, 100]:
    ok = (df.pe >= thr) & (df.ce >= thr)
    wings = sorted(df.loc[ok, "k"].unique()) if ok.any() else []
    print(f"   leg >= {thr:3d}: {100*ok.mean():5.1f}% pass | wings {wings}")

print("\nB) MIN combined per UNIT (PE+CE >= X)  ->  MIN_ENTRY_CREDIT = X * 25:")
for thr in [30, 50, 75, 100]:
    ok = df.comb >= thr
    wings = sorted(df.loc[ok, "k"].unique()) if ok.any() else []
    print(f"   comb >= {thr:3d}/unit (credit/lot >= {thr*25:4d}): {100*ok.mean():5.1f}% pass | wings {wings}")

print("\nMedian by wing k (unit):")
print(df.groupby("k").agg(pe=("pe", "median"), ce=("ce", "median"), comb=("comb", "median")).round(1).to_string())
