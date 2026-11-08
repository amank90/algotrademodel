"""Proxy cascade analysis from existing min4 backtest CSVs (no option reload)."""
from pathlib import Path
import pandas as pd
import numpy as np

root = Path("data/models/v1/nifty/vol_rv_q90_rolling_6m_weekly/strangle_rolling_weekly")
paths = [sorted(f.glob("strangle_trades_*.csv"))[-1] for f in sorted(root.iterdir()) if f.is_dir() and list(f.glob("strangle_trades_*.csv"))]
df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
df["trade_date"] = pd.to_datetime(df["trade_date"])
POST = pd.Timestamp("2024-06-01")
ERA_END = pd.Timestamp("2024-11-20")

# min4 comparable era
t = df[(df.traded == True) & (df.trade_date >= POST) & (df.trade_date < ERA_END) & (df.strategy.str.endswith("min4"))].copy()

def stats(trades, label):
    n_sess = trades["trade_date"].nunique() if "session" not in trades.columns else len(trades)
    if "traded" in trades.columns:
        done = trades[trades.traded == True]
        n_sess = len(trades)
    else:
        done = trades
    n = len(done)
    if n == 0:
        print(f"{label}: no trades")
        return
    wr = 100 * (done.net_pnl_rupees > 0).mean()
    pnl = done.net_pnl_rupees.sum()
    print(f"{label}: days={n_sess} traded={n} rate={100*n/n_sess:.1f}% wr={wr:.1f}% pnl={pnl:+,.0f} avg_ratio={done.rv_iv_ratio_ann.mean():.3f} avg_wing={done.wing_k.mean():.1f}")

# session days from dynamic (has no-trade rows in full df)
sess = df[(df.strategy == "rv_dynamic_median_min4") & (df.trade_date >= POST) & (df.trade_date < ERA_END)]
session_days = sess.trade_date.dt.normalize().unique()
print(f"Post-Jun min4 era: {len(session_days)} session days\n")

dyn = t[t.strategy == "rv_dynamic_median_min4"]
w4 = t[t.strategy == "rv_fixed_w4_min4"].set_index("trade_date")
w5 = t[t.strategy == "rv_fixed_w5_min4"].set_index("trade_date")
w6 = t[t.strategy == "rv_fixed_w6_min4"].set_index("trade_date")

print("=== Single policies (Jun-Nov 2024) ===")
stats(dyn, "baseline median w4-6 r55")
stats(dyn[dyn.rv_iv_ratio_ann <= 0.48], "baseline filtered ratio<=0.48")
stats(dyn[dyn.rv_iv_ratio_ann <= 0.50], "baseline filtered ratio<=0.50")
stats(t[t.strategy == "rv_fixed_w6_min4"], "fixed w6 r55")
stats(t[(t.strategy == "rv_fixed_w6_min4") & (t.rv_iv_ratio_ann <= 0.48)], "fixed w6 ratio<=0.48")

# Proxy cascade rows
cascade_rows = []
for d in session_days:
    d = pd.Timestamp(d)
    # phase 1: dynamic with ratio <= 0.48
    p1 = dyn[(dyn.trade_date == d) & (dyn.rv_iv_ratio_ann <= 0.48)]
    if len(p1):
        r = p1.iloc[0].to_dict()
        r["phase"] = "p1"
        cascade_rows.append(r)
        continue
    # phase 2: w6 any (already passed 0.55 in backtest)
    if d in w6.index:
        r = w6.loc[d].to_dict() if isinstance(w6.loc[d], pd.Series) else w6.loc[d].iloc[0].to_dict()
        r["phase"] = "p2_w6"
        cascade_rows.append(r)
        continue
    # phase 2b: w4 if lower ratio only
    if d in w4.index:
        row = w4.loc[d]
        if isinstance(row, pd.DataFrame):
            row = row.iloc[0]
        if row.rv_iv_ratio_ann <= 0.50:
            r = row.to_dict()
            r["phase"] = "p2_w4"
            cascade_rows.append(r)

cas = pd.DataFrame(cascade_rows)
print("\n=== PROXY CASCADE: P1 dynamic ratio<=0.48, else P2 w6 (else w4 ratio<=0.50) ===")
if len(cas):
    n = len(cas)
    wr = 100 * (cas.net_pnl_rupees > 0).mean()
    pnl = cas.net_pnl_rupees.sum()
    print(f"days={len(session_days)} traded={n} rate={100*n/len(session_days):.1f}% wr={wr:.1f}% pnl={pnl:+,.0f}")
    for ph in cas.phase.unique():
        s = cas[cas.phase == ph]
        print(f"  {ph}: n={len(s)} wr={100*(s.net_pnl_rupees>0).mean():.1f}% pnl={s.net_pnl_rupees.sum():+,.0f}")

# Compare: would w7 help? use min3 w7 on same dates where available (Nov only)
print("\n=== Nov 2024+ min3 era: w7 vs cascade potential ===")
t3 = df[(df.traded == True) & (df.trade_date >= pd.Timestamp("2024-11-25"))].copy()
for s in ["rv_dynamic_widest_min3", "rv_fixed_w7_min3"]:
    sub = t3[t3.strategy == s]
    if len(sub):
        stats(sub, s)

# Ratio x wing heatmap post-Jun min4
print("\n=== Win rate: wing x ratio (post-Jun min4 fixed) ===")
sub = t[t.strategy.str.contains("fixed_w")].copy()
sub["wing"] = sub.strategy.str.extract(r"w(\d+)")[0]
sub["rb"] = pd.cut(sub.rv_iv_ratio_ann, [0, 0.45, 0.50, 0.55], labels=["<0.45", "0.45-0.50", "0.50-0.55"])
pivot = sub.pivot_table(index="wing", columns="rb", values="net_pnl_rupees", aggfunc=lambda s: 100*(s>0).mean(), observed=True)
print(pivot.round(0).to_string())

print("\n=== Trade rate if ratio cap lowered (dynamic min4 post-Jun) ===")
for thr in [0.55, 0.50, 0.48, 0.45]:
    sub = dyn[dyn.rv_iv_ratio_ann <= thr]
    rate = 100 * len(sub) / len(session_days)
    wr = 100 * (sub.net_pnl_rupees > 0).mean() if len(sub) else 0
    print(f"  ratio<={thr}: traded={len(sub)} rate={rate:.1f}% wr={wr:.1f}% pnl={sub.net_pnl_rupees.sum():+,.0f}")
