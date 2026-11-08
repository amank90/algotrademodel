"""Compare w10-w15 vs tighter wings pre/post June from saved CSVs + sample sim."""
from __future__ import annotations

import glob
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
POST = pd.Timestamp("2024-06-01")

# --- Part 1: wide-wing grid run (101830) Jan-May + first Jun week ---
wide_paths = glob.glob(str(
    REPO / "data/models/v1/nifty/vol_rv_q90_rolling_6m_weekly/strangle_rolling_weekly/*/strangle_trades_20260704_101830.csv"
))
print(f"Wide-wing CSV weeks: {len(wide_paths)}")
if wide_paths:
    df = pd.concat([pd.read_csv(p) for p in wide_paths], ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df["oot_monday"] = pd.to_datetime(df.get("oot_monday"), errors="coerce")
    sess = df.groupby(["strategy"]).agg(
        session_days=("trade_date", "nunique"),
        traded=("traded", lambda s: int(s.sum())),
    )
    t = df[df.traded == True].copy()
    t["post"] = t.trade_date >= POST
    t["wing"] = t.strategy.str.extract(r"w(\d+)", expand=False).astype(float)

    def wing_stats(sub, label):
        if sub.empty:
            return
        sess_n = df.loc[df.strategy.isin(sub.strategy.unique()), "trade_date"].nunique()
        n = len(sub)
        print(
            f"  {label:20s} n={n:3d} rate={100*n/max(sess_n,1):5.1f}% "
            f"wr={100*(sub.net_pnl_rupees>0).mean():5.1f}% pnl={sub.net_pnl_rupees.sum():+10,.0f} "
            f"avg_ratio={sub.rv_iv_ratio_ann.mean():.3f} avg_lots={sub.num_lots.mean():.1f}"
        )

    print("\n=== WIDE WING GRID (101830 run) by wing — ALL weeks in that run ===")
    for w in sorted(t.wing.dropna().unique()):
        wing_stats(t[t.wing == w], f"w{int(w)}")

    print("\n--- Pre-Jun 2024 ---")
    pre = t[~t.post]
    for w in [4, 5, 6, 7, 10, 11, 12, 15]:
        wing_stats(pre[pre.wing == w], f"w{w}")

    print("\n--- Post-Jun 2024 (only weeks in this run — mostly Jun 3-7 week) ---")
    post = t[t.post]
    for w in [4, 5, 6, 7, 10, 11, 12, 15]:
        wing_stats(post[post.wing == w], f"w{w}")

    print("\n--- Ratio buckets post-Jun wide vs tight ---")
    post = post.copy()
    post["rb"] = pd.cut(post.rv_iv_ratio_ann, [0, 0.35, 0.45, 0.55], labels=["<0.35", "0.35-0.45", "0.45-0.55"])
    for grp, wings in [("tight w4-7", [4, 5, 6, 7]), ("wide w10-15", [10, 11, 12, 15])]:
        s = post[post.wing.isin(wings)]
        if len(s):
            print(f"  {grp}: n={len(s)} wr={100*(s.net_pnl_rupees>0).mean():.1f}% pnl={s.net_pnl_rupees.sum():+,.0f} avg_ratio={s.rv_iv_ratio_ann.mean():.3f}")

# --- Part 2: post-June min3 era w3-w7 from latest CSVs ---
root = REPO / "data/models/v1/nifty/vol_rv_q90_rolling_6m_weekly/strangle_rolling_weekly"
paths = [sorted(f.glob("strangle_trades_*.csv"))[-1] for f in sorted(root.iterdir()) if f.is_dir() and list(f.glob("strangle_trades_*.csv"))]
df2 = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df2["trade_date"] = pd.to_datetime(df2["trade_date"])
t2 = df2[(df2.traded == True) & (df2.trade_date >= POST) & (df2.strategy.str.contains("fixed_w"))].copy()
t2["wing"] = t2.strategy.str.extract(r"w(\d+)").astype(float)

print("\n=== POST-JUN full rolling backtest (latest CSV per week) — NO w10+ saved ===")
print(f"Wings present: {sorted(t2.wing.unique())}")
for w in sorted(t2.wing.unique()):
    s = t2[t2.wing == w]
    print(f"  w{int(w):2d}: n={len(s)} wr={100*(s.net_pnl_rupees>0).mean():.1f}% pnl={s.net_pnl_rupees.sum():+,.0f} avg_ratio={s.rv_iv_ratio_ann.mean():.3f}")

# --- Part 3: quick sim post-Jun sample ---
if "--sim" in sys.argv:
    print("\n=== Running live sim w5/w7/w10/w12/w15 on 4 post-Jun weeks ===")
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import rv_strangle_sim as rv
    from _simulate_wing_ratio_cascade import score_week

    FEATURES = REPO / "data/features/v1/nifty"
    MODEL_ROOT = REPO / "data/models/v1/nifty/vol_rv_q90_rolling_6m_weekly"
    index = pd.read_csv(MODEL_ROOT / "rolling_weekly_model_index.csv", parse_dates=["oot_monday", "oot_friday"])
    sample = index.loc[index.oot_monday >= POST].head(4)

    for _, row in sample.iterrows():
        scored = score_week(Path(row.model_dir), row.oot_monday, row.oot_friday)
        print(f"\n  {row.model_folder}:")
        for k in [5, 6, 7, 10, 12, 15]:
            tdf = rv.run_rv_strangle_backtest(
                FEATURES, scored, wing_k=k, dynamic_wing=False, label=f"w{k}",
                min_wing_k=3, ratio_max=0.55, initial_capital=100_000,
            )
            done = tdf[tdf.traded == True]
            wr = 100 * (done.net_pnl_rupees > 0).mean() if len(done) else 0
            pnl = done.net_pnl_rupees.sum() if len(done) else 0
            ratio = done.rv_iv_ratio_ann.mean() if len(done) else float("nan")
            print(f"    w{k:2d}: traded={len(done)}/{len(tdf)} wr={wr:.0f}% pnl={pnl:+,.0f} avg_ratio={ratio:.3f}")
