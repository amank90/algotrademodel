"""Q90 model OOT coverage pre/post June 2024 — is the model broken or the strategy layer?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
MODEL_ROOT = REPO / "data" / "models" / "v1" / "nifty" / "vol_rv_q90_rolling_6m_weekly"
CUTOFF = pd.Timestamp("2024-06-01")
TARGET_COVERAGE = 0.90  # Q90: fraction of actual RV <= pred_q90


def load_oot_metrics() -> pd.DataFrame:
    rows = []
    for metrics_path in sorted(MODEL_ROOT.glob("end_*/lgbm_q90_metrics.csv")):
        folder = metrics_path.parent.name
        m = pd.read_csv(metrics_path)
        oot = m.loc[m["split"].str.contains("_oot_", na=False)]
        if oot.empty:
            continue
        row = oot.iloc[0].to_dict()
        row["model_folder"] = folder
        # parse oot_monday from folder name end_YYYYMMDD_oot_YYYYMMDD
        parts = folder.split("_oot_")
        row["oot_monday"] = pd.Timestamp(parts[1]) if len(parts) == 2 else pd.NaT
        rows.append(row)
    return pd.DataFrame(rows)


def load_entry_hour_coverage() -> pd.DataFrame:
    """Hour-9 OOT coverage from coverage_by_hour CSVs."""
    rows = []
    for cov_path in sorted(MODEL_ROOT.glob("end_*/lgbm_q90_coverage_by_hour.csv")):
        folder = cov_path.parent.name
        cov = pd.read_csv(cov_path)
        oot = cov.loc[cov["split"].str.startswith("lgbm_q90_oot"), ["split", "bucket", "hour", "rows", "coverage", "y_mean", "pred_mean"]]
        h9 = oot.loc[(oot["bucket"] == "hour") & (oot["hour"] == 9)]
        overall = oot.loc[oot["bucket"] == "all"]
        parts = folder.split("_oot_")
        oot_mon = pd.Timestamp(parts[1]) if len(parts) == 2 else pd.NaT
        base = {"model_folder": folder, "oot_monday": oot_mon}
        if not overall.empty:
            r = overall.iloc[0]
            rows.append({**base, "scope": "oot_all", "coverage": r["coverage"], "rows": r["rows"],
                         "y_mean": r["y_mean"], "pred_mean": r["pred_mean"]})
        if not h9.empty:
            r = h9.iloc[0]
            rows.append({**base, "scope": "oot_h9", "coverage": r["coverage"], "rows": r["rows"],
                         "y_mean": r["y_mean"], "pred_mean": r["pred_mean"]})
    return pd.DataFrame(rows)


def main():
    oot = load_oot_metrics()
    oot = oot.dropna(subset=["oot_monday"]).sort_values("oot_monday")
    oot["period"] = np.where(oot["oot_monday"] >= CUTOFF, "post_jun2024", "pre_jun2024")

    print(f"OOT weeks with Q90 metrics: {len(oot)}")
    print(f"  pre-Jun: {(oot['period']=='pre_jun2024').sum()}  post-Jun: {(oot['period']=='post_jun2024').sum()}")
    print()
    print("Q90 OOT coverage = P(actual_RV <= pred_q90). Target ~0.90.")
    print("  <0.90 => model UNDER-predicts RV (actual exceeds Q90 too often) — bad for short vol")
    print("  >0.90 => model OVER-predicts RV (too conservative)")
    print()

    for p in ["pre_jun2024", "post_jun2024", "ALL"]:
        sub = oot if p == "ALL" else oot.loc[oot["period"] == p]
        if sub.empty:
            continue
        cov = sub["coverage"]
        print(f"--- {p} (n={len(sub)} weeks) ---")
        print(f"  coverage: mean={cov.mean():.3f}  median={cov.median():.3f}  std={cov.std():.3f}")
        print(f"  coverage in [0.85,0.95]: {(cov.between(0.85,0.95)).mean()*100:.0f}% of weeks")
        print(f"  under-predict weeks (cov<0.85): {(cov<0.85).sum()} ({(cov<0.85).mean()*100:.0f}%)")
        print(f"  over-predict weeks (cov>0.95): {(cov>0.95).sum()} ({(cov>0.95).mean()*100:.0f}%)")
        print(f"  pred_mean={sub['pred_mean'].mean():.6f}  y_mean={sub['y_mean'].mean():.6f}  pred/y={sub['pred_mean'].mean()/sub['y_mean'].mean():.3f}")
        print(f"  RMSE mean={sub['rmse'].mean():.6f}  pinball mean={sub['pinball'].mean():.6f}")
        print()

    print("Monthly median OOT coverage:")
    oot["month"] = oot["oot_monday"].dt.to_period("M").astype(str)
    for m, g in oot.groupby("month"):
        flag = " <<<" if m >= "2024-06" and g["coverage"].median() < 0.85 else ""
        print(f"  {m}: median_cov={g['coverage'].median():.3f} mean_cov={g['coverage'].mean():.3f} weeks={len(g)}{flag}")

    print("\nWorst under-prediction weeks (coverage < 0.50):")
    bad = oot.loc[oot["coverage"] < 0.50].sort_values("coverage")
    for _, r in bad.head(10).iterrows():
        print(f"  {r['oot_monday'].date()} cov={r['coverage']:.3f} y={r['y_mean']:.5f} pred={r['pred_mean']:.5f} {r.get('oot_label','')}")

    print("\nWorst over-prediction weeks (coverage > 0.98):")
    over = oot.loc[oot["coverage"] > 0.98].sort_values("coverage", ascending=False)
    for _, r in over.head(10).iterrows():
        print(f"  {r['oot_monday'].date()} cov={r['coverage']:.3f} y={r['y_mean']:.5f} pred={r['pred_mean']:.5f}")

    # Hour 9 entry window
    h9 = load_entry_hour_coverage()
    if not h9.empty:
        h9 = h9.loc[h9["scope"] == "oot_h9"].dropna(subset=["oot_monday"])
        h9["period"] = np.where(h9["oot_monday"] >= CUTOFF, "post_jun2024", "pre_jun2024")
        print("\n=== HOUR 9 (entry window) OOT coverage ===")
        for p in ["pre_jun2024", "post_jun2024"]:
            sub = h9.loc[h9["period"] == p]
            if sub.empty:
                continue
            print(f"  {p}: mean={sub['coverage'].mean():.3f} median={sub['coverage'].median():.3f} weeks={len(sub)}")
            print(f"         under-predict (cov<0.85): {(sub['coverage']<0.85).mean()*100:.0f}% of weeks")

    # Compare with traded-day breach rate from trades
    trades_root = MODEL_ROOT / "strangle_rolling_weekly"
    paths = []
    for f in sorted(trades_root.iterdir()):
        if f.is_dir():
            csvs = sorted(f.glob("strangle_trades_*.csv"))
            if csvs:
                paths.append(csvs[-1])
    if paths:
        tdf = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        tdf["trade_date"] = pd.to_datetime(tdf["trade_date"])
        dyn = tdf.loc[(tdf["traded"] == True) & (tdf["strategy"] == "rv_dynamic_median_min4")].copy()
        dyn["breach"] = dyn["actual_rv"] > dyn["pred_q90_rv"]
        dyn["period"] = np.where(dyn["trade_date"] >= CUTOFF, "post", "pre")
        print("\n=== ON TRADED DAYS ONLY (dynamic min4) ===")
        print("  breach = actual_RV > pred_q90 (model too low — spot moved more than Q90 forecast)")
        for p in ["pre", "post"]:
            s = dyn.loc[dyn["period"] == p]
            if len(s):
                print(f"  {p}-Jun: breach rate={s['breach'].mean()*100:.1f}%  (n={len(s)} trades)")
                print(f"         when breach=True: win rate={100*(s.loc[s.breach,'net_pnl_rupees']>0).mean():.1f}%")
                print(f"         when breach=False: win rate={100*(s.loc[~s.breach,'net_pnl_rupees']>0).mean():.1f}%")


if __name__ == "__main__":
    main()
