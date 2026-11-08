"""Typical wing premiums during Jan 2024 w1 entry window."""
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
    try:
        day = core.load_option_day(features_dir, d)
    except Exception:
        continue
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    exp = core.select_active_near_expiry(day, d)
    if exp is None:
        continue
    exp = pd.Timestamp(exp).normalize()
    for ts in sorted(day["Datetime"].unique()):
        t = pd.Timestamp(ts)
        if t.time() < core.ENTRY_TIME or t.time() > core.ENTRY_LAST_CHANCE:
            continue
        mdf = day[day["Datetime"] == ts]
        for k in range(4, 13):
            picked = core._pick_strangle_legs(mdf, -k, k, exp)
            if picked is None:
                continue
            pe, ce, _ = picked
            pe_p, ce_p = float(pe["Option_Close"]), float(ce["Option_Close"])
            credit = (pe_p + ce_p) * 25
            rows.append(
                dict(
                    date=d.date(),
                    minute=t.time(),
                    k=k,
                    pe=pe_p,
                    ce=ce_p,
                    credit=credit,
                    min_leg=min(pe_p, ce_p),
                )
            )

df = pd.DataFrame(rows)
print("Jan 2024 w1 — symmetric wing premiums (nearest expiry, 09:40–13:00)")
print(
    df.groupby("k")
    .agg(
        pe_med=("pe", "median"),
        ce_med=("ce", "median"),
        credit_med=("credit", "median"),
        min_leg_med=("min_leg", "median"),
        n=("k", "count"),
    )
    .round(2)
    .to_string()
)

print("\nYour two trades (asymmetric):")
for d, ts_s, kpe, kce in [
    ("2024-01-02", "10:02:00", 8, 7),
    ("2024-01-05", "10:29:00", 6, 11),
]:
    day = core.load_option_day(features_dir, pd.Timestamp(d))
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    exp = core.select_active_near_expiry(day, pd.Timestamp(d))
    mdf = day[day["Datetime"] == pd.Timestamp(f"{d} {ts_s}")]
    picked = core._pick_strangle_legs(mdf, -kpe, kce, exp)
    pe, ce, _ = picked
    pe_p, ce_p = float(pe["Option_Close"]), float(ce["Option_Close"])
    cred = (pe_p + ce_p) * 25
    print(
        f"  {d} PE-{kpe}/CE+{kce}: PE={pe_p:.2f} CE={ce_p:.2f} "
        f"credit/lot={cred:.0f} min_leg={min(pe_p, ce_p):.2f}"
    )

print("\nRupees to hit 8% SL (combined premium rise per lot):")
for cred in [400, 500, 600, 800, 1000, 1200]:
    print(f"  credit ₹{cred:4d}/lot → ₹{0.08 * cred:.0f}/lot = ₹{0.08 * cred / 25:.2f}/unit (both legs)")

print("\n% move for ₹1 rise on one leg (illustrates thin-leg sensitivity):")
for px in [4, 8, 10, 15, 20, 30]:
    print(f"  leg ₹{px:2d} → ₹1 move = {100/px:5.1f}%")
