"""Dense first-return / top-k sweep for additive PPT band."""
from __future__ import annotations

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
c["signal_dt"] = pd.to_datetime(c.signal_dt)
c["year"] = c.TradeDate.dt.year
for col in ["pred", "eod_return_pct", "first_return_pct"]:
    c[col] = pd.to_numeric(c[col], errors="coerce")


def score(h: pd.DataFrame) -> dict:
    re = h["eod_return_pct"].to_numpy()
    years = h["year"].to_numpy()
    book = np.concatenate([base_rets, re])
    y26 = base_2026 + float(re[years == 2026].sum())
    return {
        "n": int(len(h)),
        "ppt": float((book * M).mean()),
        "sm": float(book.sum()),
        "y26": y26,
        "score": float(book.sum()) + y26,
        "dsum": float(book.sum()) - base_sum,
        "d26": y26 - base_2026,
        "re_ppt": float((re * M).mean()),
        "re_wr": float((re > 0).mean()),
    }


def day_best(pool: pd.DataFrame, thr: float) -> pd.DataFrame:
    ok = pool.loc[pool["pred"] >= thr]
    if ok.empty:
        return ok
    return ok.loc[ok.groupby("TradeDate", sort=False)["pred"].idxmax()]


rows = []
for uni, reasons in [("recovery", ["stop_pred"]), ("both_hs_rec", ["stop_loss", "stop_pred"])]:
    p0 = c[(c["mode"] == "best_wing") & (c["exit_reason"].isin(reasons))]
    print(uni, "pool", len(p0), "days", p0.TradeDate.nunique())
    for thr in np.round(np.arange(0.45, 0.91, 0.01), 2):
        hit = day_best(p0, float(thr))
        if hit.empty:
            continue
        fr_list = [None, -0.02, -0.05, -0.08, -0.10, -0.12, -0.15, -0.20, -0.30, -0.50, -0.70, -0.80]
        for fr in fr_list:
            h = hit if fr is None else hit.loc[hit["first_return_pct"] <= fr]
            if h.empty:
                continue
            hs = h.sort_values("pred", ascending=False)
            ks = [None] + list(range(8, 71))
            for k in ks:
                if k is not None and len(hs) < k:
                    continue
                hh = hs if k is None else hs.head(k)
                s = score(hh)
                rows.append(
                    {
                        "universe": uni,
                        "thr": float(thr),
                        "first_max": np.nan if fr is None else fr,
                        "topk": np.nan if k is None else k,
                        **s,
                    }
                )

df = pd.DataFrame(rows)
print("rows", len(df))
if df.empty:
    raise SystemExit("no rows")
df.to_csv(OUT / "additive_ppt_dense_firstret.csv", index=False)
print("max_ppt", df["ppt"].max())

band = df[(df["ppt"] >= 5.5) & (df["ppt"] <= 6.0)].sort_values("score", ascending=False)
print("in band", len(band))
cols = [
    "universe",
    "thr",
    "first_max",
    "topk",
    "n",
    "ppt",
    "sm",
    "y26",
    "score",
    "dsum",
    "d26",
    "re_ppt",
    "re_wr",
]
if len(band):
    print(band[cols].head(20).to_string(index=False))
    dual = band[(band.dsum > 0) & (band.d26 >= -0.01)]
    print("dual in band", len(dual))
    if len(dual):
        print(dual[cols].head(10).to_string(index=False))
else:
    dual = df[(df.dsum > 0) & (df.d26 >= -0.01)].sort_values("ppt", ascending=False)
    print("best dual-lift by ppt:")
    print(dual[cols].head(15).to_string(index=False))
    soft = df[(df.dsum > 0) & (df.d26 >= -0.5)].sort_values("ppt", ascending=False)
    print("soft 2026>=-0.5 top ppt:")
    print(soft[cols].head(10).to_string(index=False))
    near = soft.assign(dist=(soft.ppt - 5.75).abs()).sort_values("dist")
    print("nearest 5.75 among soft:")
    print(near[cols].head(8).to_string(index=False))
