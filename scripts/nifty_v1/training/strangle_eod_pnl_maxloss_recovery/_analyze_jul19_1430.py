"""MTM path 14:00 -> 15:15 for Jul 19 trade using option tape (no recovery features past 14:00)."""
from pathlib import Path
from datetime import time as dt_time
import pandas as pd
import numpy as np

repo = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
day = pd.Timestamp("2024-07-19")
pe, ce = 24650.0, 24850.0
exp = pd.Timestamp("2024-07-25")
entry_dt = pd.Timestamp("2024-07-19 09:45:00")

# entry credit from recovery feature row
feat = pd.read_parquet(
    repo
    / "data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
    / "NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2024_Q3_5m.parquet",
    columns=[
        "Datetime",
        "entry_datetime",
        "pe_strike",
        "ce_strike",
        "ExpiryDate",
        "pair_credit",
        "pair_credit_pct_spot",
        "d_pair_credit_pct_entry",
        "entry_spot",
    ],
)
feat["Datetime"] = pd.to_datetime(feat["Datetime"])
feat["entry_datetime"] = pd.to_datetime(feat["entry_datetime"])
feat["ExpiryDate"] = pd.to_datetime(feat["ExpiryDate"]).dt.normalize()
row0 = feat[
    (feat["entry_datetime"] == entry_dt)
    & (feat["pe_strike"] == pe)
    & (feat["ce_strike"] == ce)
    & (feat["ExpiryDate"] == exp)
    & (feat["Datetime"] == pd.Timestamp("2024-07-19 10:00"))
].iloc[0]
entry_credit = (row0["pair_credit_pct_spot"] - row0["d_pair_credit_pct_entry"]) * row0["entry_spot"]

opt = pd.read_parquet(
    repo / "data/features/v1/nifty/NIFTY_OPTION_PROCESSED_2024.parquet",
    columns=["Datetime", "CE_PE", "ExpiryDate", "StrikePrice", "Option_Close"],
    filters=[
        ("Datetime", ">=", day),
        ("Datetime", "<", day + pd.Timedelta(days=1)),
    ],
)
opt["Datetime"] = pd.to_datetime(opt["Datetime"])
opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"]).dt.normalize()
opt["StrikePrice"] = pd.to_numeric(opt["StrikePrice"], errors="coerce")
opt["Option_Close"] = pd.to_numeric(opt["Option_Close"], errors="coerce")

pe_leg = opt[
    (opt["CE_PE"].astype(str).str.upper().str.startswith("P"))
    & (opt["StrikePrice"] == pe)
    & (opt["ExpiryDate"] == exp)
][["Datetime", "Option_Close"]].rename(columns={"Option_Close": "pe"})
ce_leg = opt[
    (opt["CE_PE"].astype(str).str.upper().str.startswith("C"))
    & (opt["StrikePrice"] == ce)
    & (opt["ExpiryDate"] == exp)
][["Datetime", "Option_Close"]].rename(columns={"Option_Close": "ce"})
px = pe_leg.merge(ce_leg, on="Datetime", how="inner").sort_values("Datetime")
px["credit"] = px["pe"] + px["ce"]
LOT, CAP = 65, 225_000.0
px["mtm"] = (entry_credit * 0.995 - px["credit"] * 1.005) * LOT / CAP * 100
px["t"] = px["Datetime"].dt.time

# 5m samples from 14:00 to 15:15
want = [
    dt_time(14, 0),
    dt_time(14, 5),
    dt_time(14, 10),
    dt_time(14, 15),
    dt_time(14, 20),
    dt_time(14, 25),
    dt_time(14, 30),
    dt_time(14, 45),
    dt_time(15, 0),
    dt_time(15, 15),
]
sub = px[px["t"].isin(want)][["Datetime", "credit", "mtm"]].copy()
sub["t"] = sub["Datetime"].dt.strftime("%H:%M")
lines = [f"entry_credit≈{entry_credit:.2f}", sub.to_string(index=False)]
r14 = float(px.loc[px["t"] == dt_time(14, 0), "mtm"].iloc[0]) if (px["t"] == dt_time(14, 0)).any() else np.nan
r1430 = float(px.loc[px["t"] == dt_time(14, 30), "mtm"].iloc[0]) if (px["t"] == dt_time(14, 30)).any() else np.nan
# last <= 15:15
eod_rows = px[px["t"] <= dt_time(15, 15)]
reod = float(eod_rows.iloc[-1]["mtm"])
lines.append(f"MTM@14:00={r14:+.4f}")
lines.append(f"MTM@14:30={r1430:+.4f}")
lines.append(f"MTM@EOD(~15:15)={reod:+.4f}")
lines.append(f"extra loss 14:00->14:30={r1430 - r14:+.4f}")
lines.append(f"extra loss 14:30->EOD={reod - r1430:+.4f}")
lines.append(f"extra loss 14:00->EOD={reod - r14:+.4f}")
Path("_jul19_1430.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
