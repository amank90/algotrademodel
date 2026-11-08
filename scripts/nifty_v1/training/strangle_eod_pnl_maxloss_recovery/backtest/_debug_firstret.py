import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

BT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\data\backtests\v1\nifty"
    r"\strangle_entry_recovery_rolling_trend_er_m_pm_exit"
)
OUT = BT / "reentry_explore_1030_1330"
M = 225000.0 / (65 * 100.0)

base_tr = pd.read_csv(BT / "trades_all.csv")
taken = base_tr[base_tr.return_pct.notna()].copy()
taken["TradeDate"] = pd.to_datetime(taken.TradeDate).dt.normalize()
base_rets = taken["return_pct"].astype(float).to_numpy()
base_sum = float(base_rets.sum())
base_2026 = float(
    taken.assign(y=taken.TradeDate.dt.year).groupby("y").return_pct.sum().get(2026, 0)
)

c = pd.read_csv(OUT / "reentry_candidates_raw.csv")
c["TradeDate"] = pd.to_datetime(c.TradeDate).dt.normalize()
c["year"] = c.TradeDate.dt.year
for col in ["pred", "eod_return_pct", "first_return_pct"]:
    c[col] = pd.to_numeric(c[col], errors="coerce")

print("first_return describe recovery best_wing:")
pool = c[(c["mode"] == "best_wing") & (c["exit_reason"] == "stop_pred")]
print(pool["first_return_pct"].describe())
print("unique days", pool.TradeDate.nunique())

ok = pool[pool["pred"] >= 0.45]
hit = ok.loc[ok.groupby("TradeDate")["pred"].idxmax()]
print("daybest thr0.45", len(hit))
print("first_return on daybest:", hit["first_return_pct"].describe())
print("n first<=-0.12", (hit["first_return_pct"] <= -0.12).sum())
print("n first<=-0.012", (hit["first_return_pct"] <= -0.012).sum())
print("n first<=-12", (hit["first_return_pct"] <= -12).sum())
print("sample first", hit["first_return_pct"].sort_values().head(10).tolist())

# reload dense row and reproduce exactly
dense = pd.read_csv(OUT / "additive_ppt_dense_firstret.csv")
row = dense[(dense.ppt >= 5.5) & (dense.ppt <= 6)].iloc[0]
print("\ndense winning row:", row.to_dict())

# maybe first_max was stored wrong?
print("first_max dtype/value", row["first_max"], type(row["first_max"]))

fr = float(row["first_max"])
thr = float(row["thr"])
topk = int(row["topk"]) if pd.notna(row["topk"]) else None
print("reproducing thr", thr, "fr", fr, "topk", topk)

ok = pool[pool["pred"] >= thr]
hit = ok.loc[ok.groupby("TradeDate")["pred"].idxmax()]
print("after daybest", len(hit))
hit2 = hit[hit["first_return_pct"] <= fr]
print("after first filter", len(hit2), "min/max first", hit2.first_return_pct.min() if len(hit2) else None, hit2.first_return_pct.max() if len(hit2) else None)
if topk:
    hit2 = hit2.sort_values("pred", ascending=False).head(topk)
print("after topk", len(hit2))
if len(hit2):
    re = hit2.eod_return_pct.to_numpy()
    book = np.concatenate([base_rets, re])
    y26 = base_2026 + float(hit2.loc[hit2.year == 2026, "eod_return_pct"].sum())
    print(
        "ppt",
        (book * M).mean(),
        "sum",
        book.sum(),
        "y26",
        y26,
        "re_ppt",
        (re * M).mean(),
    )
    hit2[
        [
            "TradeDate",
            "exit_dt",
            "first_return_pct",
            "signal_dt",
            "wing_k",
            "pred",
            "eod_return_pct",
        ]
    ].sort_values("TradeDate").to_csv(OUT / "recommended_additive_ppt_hits.csv", index=False)
