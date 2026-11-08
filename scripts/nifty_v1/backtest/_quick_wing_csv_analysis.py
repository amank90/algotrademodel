"""Quick CSV cross-wing analysis from existing backtest outputs."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path("data/models/v1/nifty/vol_rv_q90_rolling_6m_weekly/strangle_rolling_weekly")
paths = [sorted(f.glob("strangle_trades_*.csv"))[-1] for f in sorted(root.iterdir()) if f.is_dir() and list(f.glob("strangle_trades_*.csv"))]
df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df["trade_date"] = pd.to_datetime(df["trade_date"])
post = pd.Timestamp("2024-06-01")

t = df[df.traded == True].copy()
t["post"] = t.trade_date >= post

print("=== POST-JUN: fixed wing min4 (same ratio 0.55 implicit) ===")
for s in ["rv_fixed_w4_min4", "rv_fixed_w5_min4", "rv_fixed_w6_min4"]:
    sub = t[(t.strategy == s) & t.post]
    if len(sub) == 0:
        continue
    print(f"{s}: trade_rate n={len(sub)} wr={100*(sub.net_pnl_rupees>0).mean():.1f}% pnl={sub.net_pnl_rupees.sum():+,.0f} avg_ratio={sub.rv_iv_ratio_ann.mean():.3f}")

print("\n=== POST-JUN: fixed wing min3 (Nov2024+ mostly) ===")
for s in ["rv_fixed_w5_min3", "rv_fixed_w6_min3", "rv_fixed_w7_min3"]:
    sub = t[(t.strategy == s) & t.post]
    if len(sub) == 0:
        continue
    print(f"{s}: n={len(sub)} wr={100*(sub.net_pnl_rupees>0).mean():.1f}% pnl={sub.net_pnl_rupees.sum():+,.0f} avg_ratio={sub.rv_iv_ratio_ann.mean():.3f}")

print("\n=== Ratio bucket x wing (post-Jun, all min4 fixed) ===")
sub = t[t.post & t.strategy.str.contains("fixed_w") & t.strategy.str.contains("min4")]
sub = sub.copy()
sub["wing"] = sub.strategy.str.extract(r"w(\d+)")[0]
sub["rb"] = pd.cut(sub.rv_iv_ratio_ann, [0, 0.45, 0.50, 0.55], labels=["<45", "45-50", "50-55"])
g = sub.groupby(["wing", "rb"], observed=True).agg(n=("net_pnl_rupees", "count"), wr=("net_pnl_rupees", lambda s: 100*(s>0).mean()), pnl=("net_pnl_rupees", "sum"))
print(g.to_string())

print("\n=== Same-day: w5 no-trade but w6 traded? (min4 era Jun-Nov2024) ===")
era = t[(t.trade_date < "2024-11-20") & t.strategy.str.contains("min4")]
days = era.trade_date.unique()
rows = []
for d in days:
    w5 = era[(era.trade_date == d) & (era.strategy == "rv_fixed_w5_min4")]
    w6 = era[(era.trade_date == d) & (era.strategy == "rv_fixed_w6_min4")]
    dyn = era[(era.trade_date == d) & (era.strategy == "rv_dynamic_median_min4")]
    rows.append({
        "date": d,
        "w5": bool(len(w5)),
        "w6": bool(len(w6)),
        "dyn": bool(len(dyn)),
        "w5_pnl": w5.net_pnl_rupees.iloc[0] if len(w5) else np.nan,
        "w6_pnl": w6.net_pnl_rupees.iloc[0] if len(w6) else np.nan,
    })
x = pd.DataFrame(rows)
x["post"] = x.date >= post
for p, lab in [(False, "pre"), (True, "post")]:
    s = x[x.post == p]
    no56 = s[(~s.w5) & (~s.w6)]
    w6_only = s[(~s.w5) & s.w6]
    w5_only = s[s.w5 & (~s.w6)]
    both = s[s.w5 & s.w6]
    print(f"{lab}-Jun session-days={len(s)} no_w5_no_w6={len(no56)} w6_only={len(w6_only)} w5_only={len(w5_only)} both={len(both)}")
    if len(w6_only):
        print(f"  w6_only wr={100*(w6_only.w6_pnl>0).mean():.0f}% pnl={w6_only.w6_pnl.sum():+,.0f}")
