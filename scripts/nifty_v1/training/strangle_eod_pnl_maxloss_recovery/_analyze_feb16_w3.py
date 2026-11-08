from pathlib import Path
import pandas as pd
import numpy as np
import json
import lightgbm as lgb
import pickle

repo = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
run = (
    repo
    / "data/models/v1/nifty/strangle_eod_binary_lean_1000_1400_recovery_neg01_feb2026_w3_oot"
    / "20260926_235833"
)

scored = pd.read_csv(run / "oot_w1_scored.csv")
scored["Datetime"] = pd.to_datetime(scored["Datetime"])
scored["entry_datetime"] = pd.to_datetime(scored["entry_datetime"])
scored["ExpiryDate"] = pd.to_datetime(scored["ExpiryDate"]).dt.normalize()

path = scored[
    (scored["Datetime"].dt.normalize() == "2026-02-16")
    & (scored["entry_datetime"] == "2026-02-16 09:45")
    & (scored["pe_strike"] == 25400)
    & (scored["ce_strike"] == 25500)
    & (scored["ExpiryDate"] == "2026-02-17")
].sort_values("Datetime")

lines = []
lines.append(f"scored path bars (mtm-filtered OOT): {len(path)}")
if len(path):
    p = path["pred_p_pos"].to_numpy()
    lines.append(
        f"pred min={p.min():.4f} max={p.max():.4f} mean={p.mean():.4f} "
        f"n>=0.60={(p>=0.60).sum()} n>=0.85={(p>=0.85).sum()}"
    )
    path = path.copy()
    path["t"] = path["Datetime"].dt.strftime("%H:%M")
    show = path.iloc[:: max(1, len(path)//12)][["t", "pred_p_pos", "eod_return_pct", "y_pos"]]
    lines.append(show.to_string(index=False))
    lines.append("first/last:")
    lines.append(path.iloc[[0, -1]][["t", "pred_p_pos"]].to_string(index=False))

# Full feature path + MTM + rescore with model if needed
feat = pd.read_parquet(
    repo
    / "data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
    / "NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2026_Q1_5m.parquet"
)
feat["Datetime"] = pd.to_datetime(feat["Datetime"])
feat["entry_datetime"] = pd.to_datetime(feat["entry_datetime"])
feat["ExpiryDate"] = pd.to_datetime(feat["ExpiryDate"]).dt.normalize()
f = feat[
    (feat["Datetime"].dt.normalize() == "2026-02-16")
    & (feat["entry_datetime"] == "2026-02-16 09:45")
    & (feat["pe_strike"] == 25400)
    & (feat["ce_strike"] == 25500)
    & (feat["ExpiryDate"] == "2026-02-17")
].sort_values("Datetime").copy()

LOT, CAP = 65, 225000.0
ec = (f["pair_credit_pct_spot"] - f["d_pair_credit_pct_entry"]) * f["entry_spot"]
f["mtm"] = (ec.iloc[0] * 0.995 - f["pair_credit"] * 1.005) * LOT / CAP * 100
f["mins"] = (15 * 60 + 15) - (f["Datetime"].dt.hour * 60 + f["Datetime"].dt.minute)
f["t"] = f["Datetime"].dt.strftime("%H:%M")

lines.append("")
lines.append(f"full feature path bars: {len(f)}")
lines.append(
    f"mtm min={f['mtm'].min():+.4f} max={f['mtm'].max():+.4f} "
    f"n_mtm<0={(f['mtm']<0).sum()}/{len(f)}"
)

# merge preds from scored
m = f.merge(path[["Datetime", "pred_p_pos"]], on="Datetime", how="left")
sel = m[m["t"].isin(["10:00", "10:15", "10:30", "11:00", "12:00", "13:00", "14:00"])]
lines.append("time / mtm / pred (scored only where mtm<0 in train filter universe):")
lines.append(sel[["t", "mtm", "pred_p_pos", "mins"]].to_string(index=False))

# Rescore FULL path with saved model
feats = pd.read_csv(run / "features.csv")["feature"].tolist()
with open(run / "lgbm_binary_neg01.pkl", "rb") as fh:
    bundle = pickle.load(fh)
model = bundle["model"] if isinstance(bundle, dict) else bundle
feats = bundle.get("features", feats) if isinstance(bundle, dict) else feats
best_iter = bundle.get("best_iteration") if isinstance(bundle, dict) else getattr(model, "best_iteration", None)
lines.append(f"neg_threshold={bundle.get('neg_threshold') if isinstance(bundle, dict) else None}")
lines.append(f"require_mtm={bundle.get('require_negative_mtm_to_cut') if isinstance(bundle, dict) else None}")
lines.append(f"best_iteration={best_iter} n_features={len(feats)}")

# add minutes_to_eod
f["minutes_to_eod"] = f["mins"].astype(float)
# need target join for completeness - not needed for predict
X = f.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
# categorical day_of_week if present
if "day_of_week" in X.columns:
    X["day_of_week"] = pd.to_numeric(X["day_of_week"], errors="coerce")
pred_full = model.predict(X.to_numpy(dtype=float), num_iteration=best_iter)
f["pred_full"] = pred_full
lines.append("")
lines.append("FULL-path rescore (incl. green bars):")
lines.append(
    f"pred min={pred_full.min():.4f} max={pred_full.max():.4f} mean={pred_full.mean():.4f} "
    f"n>=0.60={(pred_full>=0.60).sum()} n>=0.85={(pred_full>=0.85).sum()}"
)
sel2 = f[f["t"].isin(["10:00", "10:15", "10:30", "10:45", "11:00", "11:30", "12:00", "12:30", "13:00", "13:30", "14:00"])]
lines.append(sel2[["t", "mtm", "pred_full", "minutes_to_eod"]].to_string(index=False))

# when would schedule have stopped
for thr_early, thr_late in [(0.85, 0.60)]:
    stopped = None
    for _, row in f.iterrows():
        t = row["Datetime"].time()
        thr = thr_early if (t.hour, t.minute) <= (10, 30) else thr_late
        if row["pred_full"] >= thr and row["mtm"] < 0 and (t.hour, t.minute) < (14, 0):
            stopped = (row["t"], row["pred_full"], row["mtm"], thr)
            break
    lines.append(f"first cut early={thr_early}/late={thr_late} + mtm<0: {stopped}")

# meta
lines.append("")
if isinstance(bundle, dict):
    lines.append(f"neg_threshold={bundle.get('neg_threshold')} require_mtm={bundle.get('require_negative_mtm_to_cut')}")

# overall OOT pred distribution for y=1 vs y=0
lines.append("")
lines.append("OOT scored pred by label:")
lines.append(
    scored.groupby("y_pos")["pred_p_pos"].agg(["count", "mean", "min", "max"]).to_string()
)

Path("_feb16_path.txt").write_text("\n".join(lines), encoding="utf-8")
print(Path("_feb16_path.txt").read_text(encoding="utf-8"))
