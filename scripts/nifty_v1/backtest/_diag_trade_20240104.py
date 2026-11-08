"""Diagnose 2024-01-04 rank1 next-expiry strangle trade premium path."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import baseline_940_w7_sim as core

features_dir = REPO / "data" / "features" / "v1" / "nifty"
entry_ts = pd.Timestamp("2024-01-04 11:00:00")
exit_ts = pd.Timestamp("2024-01-04 13:10:00")
k = 8
expiry = pd.Timestamp("2024-01-11")
num_lots = 22

day = core.load_option_day(features_dir, pd.Timestamp("2024-01-04"))
day = core._normalize_option_df(day)
day["_exp_norm"] = day["ExpiryDate"].dt.normalize()

mdf = day[day["Datetime"] == entry_ts].copy()
pe_row, ce_row, exp = core._pick_strangle_legs(mdf, -k, k, expiry)
print(f"PE {pe_row['StrikePrice']:.0f} / CE {ce_row['StrikePrice']:.0f}  expiry {exp.date()}")

legs = core._legs_from_rows(pe_row, ce_row)
sim_items, credit = core._sim_pack(legs, num_lots=num_lots)
print(f"Credit (sim): {credit:,.2f}  lots={num_lots}")
print("Entry (after slip):")
for key, px in sim_items:
    print(f"  {key}: {px:.4f}")

entry_wing_iv = max(float(pe_row["IV"]), float(ce_row["IV"]))
print(f"Entry wing_iv (max leg IV): {entry_wing_iv:.6f}")

minutes = sorted(
    m for m in day["Datetime"].unique() if entry_ts <= pd.Timestamp(m) <= exit_ts
)
rows = []
for minute in minutes:
    sub = day[(day["Datetime"] == minute) & (day["_exp_norm"] == expiry.normalize())]
    pe = sub[(sub["Option_Type"] == "PE") & (sub["StrikePrice"] == pe_row["StrikePrice"])]
    ce = sub[(sub["Option_Type"] == "CE") & (sub["StrikePrice"] == ce_row["StrikePrice"])]
    if pe.empty or ce.empty:
        continue
    pe_mid, ce_mid = float(pe.iloc[0]["Option_Close"]), float(ce.iloc[0]["Option_Close"])
    pe_exit, ce_exit = core._exit_px_live(pe_mid), core._exit_px_live(ce_mid)
    spot = float(pe.iloc[0]["Spot_Close"])
    scale = core._position_scale(num_lots)
    gross = sum(
        (entry_px - (pe_exit if typ == "PE" else ce_exit)) * scale
        for (typ, strike, exp_key), entry_px in sim_items
    )
    prem_pct = 100.0 * gross / credit
    wiv = max(float(pe.iloc[0]["IV"]), float(ce.iloc[0]["IV"]))
    hold_m = (pd.Timestamp(minute) - entry_ts).total_seconds() / 60.0
    rows.append(
        dict(
            minute=minute,
            hold_m=hold_m,
            spot=spot,
            pe_mid=pe_mid,
            ce_mid=ce_mid,
            pe_chg_pct=100 * (pe_mid / float(pe_row["Option_Close"]) - 1),
            ce_chg_pct=100 * (ce_mid / float(ce_row["Option_Close"]) - 1),
            wing_iv=wiv,
            iv_ratio=wiv / entry_wing_iv if entry_wing_iv > 0 else np.nan,
            gross_pnl=gross,
            prem_pct=prem_pct,
        )
    )

df = pd.DataFrame(rows)
print(f"\nTraced {len(df)} bars  {df['minute'].iloc[0]} -> {df['minute'].iloc[-1]}")
print(f"Entry prem%: {df.iloc[0]['prem_pct']:.2f}%")
print(f"Min prem%:   {df['prem_pct'].min():.2f}% at {df.loc[df['prem_pct'].idxmin(), 'minute']}")
print(f"Max prem%:   {df['prem_pct'].max():.2f}% at {df.loc[df['prem_pct'].idxmax(), 'minute']}")
print(f"Exit prem%:  {df.iloc[-1]['prem_pct']:.2f}%")
print(f"Spot entry/exit: {df.iloc[0]['spot']:.2f} -> {df.iloc[-1]['spot']:.2f}")

print("\nWorst 8 minutes:")
print(
    df.nsmallest(8, "prem_pct")[
        ["minute", "hold_m", "spot", "pe_mid", "ce_mid", "pe_chg_pct", "ce_chg_pct", "prem_pct", "iv_ratio"]
    ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
)

print("\nEvery 15 minutes:")
print(
    df.iloc[::15][
        ["minute", "hold_m", "spot", "pe_mid", "ce_mid", "prem_pct", "iv_ratio"]
    ].to_string(index=False, float_format=lambda x: f"{x:.2f}")
)

last = df.iloc[-1]
entry_turnover = sum(px * core._position_scale(num_lots) for _, px in sim_items)
exit_turnover = (core._exit_px_live(last["pe_mid"]) + core._exit_px_live(last["ce_mid"])) * core._position_scale(
    num_lots
)
var, fixed = core._live_charges_rupees(entry_turnover, exit_turnover)
print(f"\nGross at exit: {last['gross_pnl']:,.2f}  charges: {var + fixed:,.2f}  net: {last['gross_pnl'] - var - fixed:,.2f}")
print(f"PE premium entry mid -> exit mid: {float(pe_row['Option_Close']):.2f} -> {last['pe_mid']:.2f}")
print(f"CE premium entry mid -> exit mid: {float(ce_row['Option_Close']):.2f} -> {last['ce_mid']:.2f}")

pe_iv0 = float(pe_row["IV"])
ce_iv0 = float(ce_row["IV"])
pe_iv1 = float(
    day[
        (day["Datetime"] == exit_ts)
        & (day["_exp_norm"] == expiry.normalize())
        & (day["Option_Type"] == "PE")
        & (day["StrikePrice"] == pe_row["StrikePrice"])
    ].iloc[0]["IV"]
)
ce_iv1 = float(
    day[
        (day["Datetime"] == exit_ts)
        & (day["_exp_norm"] == expiry.normalize())
        & (day["Option_Type"] == "CE")
        & (day["StrikePrice"] == ce_row["StrikePrice"])
    ].iloc[0]["IV"]
)
print("\n=== Individual leg IV expansion (tape IV exit / entry) ===")
print(f"PE IV: {pe_iv0:.6f} -> {pe_iv1:.6f}  ratio={pe_iv1 / pe_iv0:.6f}  ({100 * (pe_iv1 / pe_iv0 - 1):+.2f}%)")
print(f"CE IV: {ce_iv0:.6f} -> {ce_iv1:.6f}  ratio={ce_iv1 / ce_iv0:.6f}  ({100 * (ce_iv1 / ce_iv0 - 1):+.2f}%)")
print(
    f"Wing IV (max leg): {max(pe_iv0, ce_iv0):.6f} -> {max(pe_iv1, ce_iv1):.6f}  "
    f"ratio={max(pe_iv1, ce_iv1) / max(pe_iv0, ce_iv0):.6f}"
)

iv_rows = []
for minute in minutes:
    sub = day[(day["Datetime"] == minute) & (day["_exp_norm"] == expiry.normalize())]
    pe = sub[(sub["Option_Type"] == "PE") & (sub["StrikePrice"] == pe_row["StrikePrice"])]
    ce = sub[(sub["Option_Type"] == "CE") & (sub["StrikePrice"] == ce_row["StrikePrice"])]
    if pe.empty or ce.empty:
        continue
    piv, civ = float(pe.iloc[0]["IV"]), float(ce.iloc[0]["IV"])
    iv_rows.append(
        dict(
            minute=minute,
            pe_ivx=piv / pe_iv0,
            ce_ivx=civ / ce_iv0,
            wing_ivx=max(piv, civ) / max(pe_iv0, ce_iv0),
        )
    )
ivdf = pd.DataFrame(iv_rows)
print("\nPE / CE IV expansion peaks during hold:")
print(f"  PE peak: {ivdf['pe_ivx'].max():.4f} at {ivdf.loc[ivdf['pe_ivx'].idxmax(), 'minute']}")
print(f"  CE peak: {ivdf['ce_ivx'].max():.4f} at {ivdf.loc[ivdf['ce_ivx'].idxmax(), 'minute']}")
print("\nEvery 15 min — PE_ivx / CE_ivx / wing_ivx:")
merged = df.merge(ivdf, on="minute", how="inner")
print(
    merged.iloc[::15][["minute", "pe_ivx", "ce_ivx", "wing_ivx"]].to_string(
        index=False, float_format=lambda x: f"{x:.4f}"
    )
)
