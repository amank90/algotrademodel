from pathlib import Path
import pandas as pd
import numpy as np

repo = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
run = (
    repo
    / "data/models/v1/nifty/strangle_eod_binary_lean_1000_1400_recovery_jul2024_w3_oot"
    / "20260926_220212"
)
scored = pd.read_csv(run / "oot_w1_scored.csv")
scored["Datetime"] = pd.to_datetime(scored["Datetime"])
scored["entry_datetime"] = pd.to_datetime(scored["entry_datetime"])
scored["ExpiryDate"] = pd.to_datetime(scored["ExpiryDate"]).dt.normalize()

path = scored[
    (scored["Datetime"].dt.normalize() == "2024-07-19")
    & (scored["entry_datetime"] == "2024-07-19 09:45")
    & (scored["pe_strike"] == 24650)
    & (scored["ce_strike"] == 24850)
    & (scored["ExpiryDate"] == "2024-07-25")
].sort_values("Datetime").copy()

p = path["pred_p_pos"].to_numpy()
path["t"] = path["Datetime"].dt.strftime("%H:%M")

feat = pd.read_parquet(
    repo
    / "data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
    / "NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2024_Q3_5m.parquet"
)
feat["Datetime"] = pd.to_datetime(feat["Datetime"])
feat["entry_datetime"] = pd.to_datetime(feat["entry_datetime"])
feat["ExpiryDate"] = pd.to_datetime(feat["ExpiryDate"]).dt.normalize()
f = feat[
    (feat["Datetime"].dt.normalize() == "2024-07-19")
    & (feat["entry_datetime"] == "2024-07-19 09:45")
    & (feat["pe_strike"] == 24650)
    & (feat["ce_strike"] == 24850)
    & (feat["ExpiryDate"] == "2024-07-25")
].sort_values("Datetime").copy()

LOT, CAP = 65, 225000.0
entry_credit = (
    (f["pair_credit_pct_spot"] - f["d_pair_credit_pct_entry"]) * f["entry_spot"]
).iloc[0]
f["mtm_ret"] = (
    (entry_credit * 0.995 - f["pair_credit"] * 1.005) * LOT / CAP * 100
)
m = f.merge(path[["Datetime", "pred_p_pos"]], on="Datetime", how="inner")
m["t"] = m["Datetime"].dt.strftime("%H:%M")

lines = []
lines.append(f"path bars={len(path)} unique times={path['t'].nunique()} exp={path['ExpiryDate'].iloc[0].date()}")
lines.append(
    f"pred min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} "
    f"n<0.5={(p<0.5).sum()} n<0.3={(p<0.3).sum()}"
)
lines.append("")
lines.append("time series (every 15m + early bars):")
show_t = set(["10:00", "10:05", "10:10", "10:15", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"])
print_df = m[m["t"].isin(show_t)][["t", "pred_p_pos", "mtm_ret", "pair_credit"]]
lines.append(print_df.to_string(index=False))

# thr=0.5 stop
for thr in [0.50, 0.45, 0.40, 0.35, 0.30]:
    stopped = None
    for i in range(1, len(path)):
        if float(path.iloc[i - 1]["pred_p_pos"]) < thr:
            fill = path.iloc[i]
            mt = float(m.loc[m["Datetime"] == fill["Datetime"], "mtm_ret"].iloc[0])
            stopped = (fill["t"], float(path.iloc[i - 1]["pred_p_pos"]), mt)
            break
    lines.append(f"thr={thr:.2f} first stop: {stopped}")

r14 = float(m.loc[m["t"] == "14:00", "mtm_ret"].iloc[0])
eod = float(path["eod_return_pct"].iloc[0])
lines.append(f"MTM@14:00={r14:+.4f} EOD={eod:+.4f} post-14:00 move={eod - r14:+.4f}")
lines.append(
    f"Note: label y_pos=1 iff eod_return>0.2; this path y_pos={int(path['y_pos'].iloc[0])} "
    f"but model never assigned P<0.30"
)

Path("_jul19_path_analysis2.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
