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
scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()

path = scored[
    (scored["TradeDate"] == "2024-07-19")
    & (scored["entry_datetime"] == "2024-07-19 09:45")
    & (scored["pe_strike"] == 24650)
    & (scored["ce_strike"] == 24850)
].sort_values("Datetime").copy()

p = path["pred_p_pos"].to_numpy()
lag1 = p[:-1]
lines = []
lines.append("=== pred_p_pos path stats ===")
lines.append(
    f"n={len(p)} min={p.min():.4f} p10={np.percentile(p,10):.4f} "
    f"median={np.median(p):.4f} mean={p.mean():.4f} max={p.max():.4f}"
)
lines.append(f"lag1 signal min={lag1.min():.4f}  (exit thr 0.30 / 0.50)")
lines.append(f"bars with pred<0.50: {(p<0.50).sum()} / {len(p)}")
lines.append(f"bars with pred<0.30: {(p<0.30).sum()} / {len(p)}")
lines.append(f"lag1 bars <0.50: {(lag1<0.50).sum()} / {len(lag1)}")
lines.append(f"lag1 bars <0.30: {(lag1<0.30).sum()} / {len(lag1)}")
lines.append("")

path["t"] = path["Datetime"].dt.strftime("%H:%M")
lines.append(path.iloc[::6][["t", "pred_p_pos", "eod_return_pct", "y_pos"]].to_string(index=False))

feat = pd.read_parquet(
    repo
    / "data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
    / "NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2024_Q3_5m.parquet"
)
feat["Datetime"] = pd.to_datetime(feat["Datetime"])
feat["entry_datetime"] = pd.to_datetime(feat["entry_datetime"])
feat["TradeDate"] = pd.to_datetime(feat["TradeDate"]).dt.normalize()
f = feat[
    (feat["TradeDate"] == "2024-07-19")
    & (feat["entry_datetime"] == "2024-07-19 09:45")
    & (feat["pe_strike"] == 24650)
    & (feat["ce_strike"] == 24850)
].sort_values("Datetime").copy()

LOT, CAP = 65, 225000.0


def mtm(r):
    entry_credit = (r["pair_credit_pct_spot"] - r["d_pair_credit_pct_entry"]) * r["entry_spot"]
    points = entry_credit * 0.995 - r["pair_credit"] * 1.005
    return points * LOT / CAP * 100


f["mtm_ret"] = f.apply(mtm, axis=1)
f["t"] = f["Datetime"].dt.strftime("%H:%M")
m = f.merge(path[["Datetime", "pred_p_pos"]], on="Datetime", how="left")

lines.append("")
lines.append("=== MTM vs pred (selected times) ===")
sel = m[m["t"].isin(["10:00", "10:30", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"])]
lines.append(sel[["t", "pred_p_pos", "mtm_ret", "pair_credit"]].to_string(index=False))
lines.append("")
r14 = float(m.loc[m["t"] == "14:00", "mtm_ret"].iloc[0])
eod = float(path["eod_return_pct"].iloc[0])
imin = m["mtm_ret"].idxmin()
imax = m["mtm_ret"].idxmax()
lines.append(f"MTM at 14:00={r14:+.4f} | eod_return={eod:+.4f} | gap(EOD-14:00)={eod-r14:+.4f}")
lines.append(f"Worst MTM 10-14: {m.loc[imin,'mtm_ret']:+.4f} at {m.loc[imin,'t']}")
lines.append(f"Best MTM 10-14: {m.loc[imax,'mtm_ret']:+.4f} at {m.loc[imax,'t']}")
# when would thr 0.55 / 0.60 have stopped
for thr in [0.55, 0.60, 0.65, 0.70]:
    hit = None
    for i in range(1, len(p)):
        if p[i - 1] < thr:
            hit = path.iloc[i]["t"]
            break
    lines.append(f"first lag1 stop if thr={thr:.2f}: {hit}")

out = Path("_jul19_path_analysis.txt")
out.write_text("\n".join(lines), encoding="utf-8")
print(out.read_text(encoding="utf-8"))
