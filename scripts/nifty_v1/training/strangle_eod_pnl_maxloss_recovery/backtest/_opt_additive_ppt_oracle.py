"""Oracle + extra-filter feasibility for additive PPT 5.5-6."""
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
LOT, CAP = 65, 225000.0
M = CAP / (LOT * 100.0)

base_tr = pd.read_csv(BT / "trades_all.csv")
taken = base_tr[base_tr.return_pct.notna()].copy()
taken["TradeDate"] = pd.to_datetime(taken.TradeDate).dt.normalize()
base_rets = taken["return_pct"].astype(float).to_numpy()
base_sum = float(base_rets.sum())
base_pts = float((base_rets * M).mean())
n0 = len(base_rets)
base_2026 = float(
    taken.assign(y=taken.TradeDate.dt.year).groupby("y").return_pct.sum().get(2026, 0)
)
print(f"base n={n0} ppt={base_pts:.4f} sum={base_sum:.4f} y2026={base_2026:.4f}")

cands = pd.read_csv(OUT / "reentry_candidates_raw.csv")
cands["TradeDate"] = pd.to_datetime(cands.TradeDate).dt.normalize()
cands["signal_dt"] = pd.to_datetime(cands.signal_dt)
cands["year"] = cands.TradeDate.dt.year
cands["pred"] = pd.to_numeric(cands.pred, errors="coerce")
cands["eod_return_pct"] = pd.to_numeric(cands.eod_return_pct, errors="coerce")
cands["first_return_pct"] = pd.to_numeric(cands.first_return_pct, errors="coerce")
cands["hhmm"] = cands.signal_dt.dt.hour * 100 + cands.signal_dt.dt.minute
print("cands", len(cands), "exit", cands.exit_reason.value_counts().to_dict())


def score(re: np.ndarray, years: np.ndarray) -> dict:
    book = np.concatenate([base_rets, re])
    y26 = base_2026 + float(re[years == 2026].sum()) if len(re) else base_2026
    return {
        "n": int(len(re)),
        "ppt": float((book * M).mean()),
        "sum": float(book.sum()),
        "y26": y26,
        "score": float(book.sum()) + y26,
        "dsum": float(book.sum()) - base_sum,
        "d26": y26 - base_2026,
        "re_ppt": float((re * M).mean()) if len(re) else float("nan"),
        "re_wr": float((re > 0).mean()) if len(re) else float("nan"),
    }


print("\n=== required re_ppt for add_ppt=5.75 ===")
for nr in [10, 15, 20, 25, 30, 40, 50, 60, 80]:
    R = (5.75 * (n0 + nr) - n0 * base_pts) / nr
    print(f"n_re={nr:3d} need re_ppt={R:.2f}")

# Oracle upper bound: pick best realized eod per day, then top-k
pool = cands[
    (cands["mode"] == "best_wing")
    & (cands["exit_reason"].isin(["stop_loss", "stop_pred"]))
].copy()
print(f"\noracle pool rows={len(pool)} days={pool.TradeDate.nunique()}")
idx = pool.groupby("TradeDate")["eod_return_pct"].idxmax()
oracle = pool.loc[idx].sort_values("eod_return_pct", ascending=False)
print(f"oracle day-best n={len(oracle)} re_ppt={(oracle.eod_return_pct * M).mean():.2f}")

orows = []
for k in list(range(5, 81, 5)) + [90, 100, 120, 150, len(oracle)]:
    h = oracle.head(int(k))
    s = score(h.eod_return_pct.to_numpy(), h.year.to_numpy())
    orows.append({"k": int(k), **s})
odf = pd.DataFrame(orows)
odf.to_csv(OUT / "additive_ppt_oracle_topk.csv", index=False)
print("\n=== ORACLE top-k by realized ===")
print(odf.to_string(index=False))
band_o = odf[(odf.ppt >= 5.5) & (odf.ppt <= 6.0)]
print(f"oracle in 5.5-6: {len(band_o)}")
if len(band_o):
    print(band_o.to_string(index=False))


def day_best(pool: pd.DataFrame, thr: float, policy: str) -> pd.DataFrame:
    ok = pool.loc[pool["pred"] >= thr]
    if ok.empty:
        return pd.DataFrame()
    if policy == "first_hit":
        return ok.sort_values(["TradeDate", "signal_dt"]).groupby("TradeDate", sort=False).head(1)
    return ok.loc[ok.groupby("TradeDate", sort=False)["pred"].idxmax()]


extra = []
universes = {
    "recovery": {"stop_pred"},
    "both_hs_rec": {"stop_loss", "stop_pred"},
    "hard_stop": {"stop_loss"},
}
for uni, reasons in universes.items():
    for mode in ["best_wing", "same_wing"]:
        p0 = cands[(cands["mode"] == mode) & (cands.exit_reason.isin(reasons))]
        for thr in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90]:
            for policy in ["best_in_window", "first_hit"]:
                hit = day_best(p0, thr, policy)
                if hit.empty:
                    continue
                variants = {
                    "all": hit,
                    "first_le_m5": hit[hit.first_return_pct <= -0.05],
                    "first_le_m10": hit[hit.first_return_pct <= -0.10],
                    "first_le_m15": hit[hit.first_return_pct <= -0.15],
                    "sig_ge_1200": hit[hit.hhmm >= 1200],
                    "sig_le_1200": hit[hit.hhmm <= 1200],
                    "sig_1030_1200": hit[(hit.hhmm >= 1030) & (hit.hhmm <= 1200)],
                    "sig_1200_1330": hit[(hit.hhmm >= 1200) & (hit.hhmm <= 1330)],
                }
                for vname, h in variants.items():
                    if h.empty:
                        continue
                    hs = h.sort_values("pred", ascending=False)
                    for k in [None, 10, 15, 20, 25, 30, 40, 50, 60]:
                        hh = hs if k is None else hs.head(k)
                        if len(hh) == 0:
                            continue
                        if k is not None and len(hs) < k:
                            continue
                        s = score(hh.eod_return_pct.to_numpy(), hh.year.to_numpy())
                        extra.append(
                            {
                                "universe": uni,
                                "mode": mode,
                                "policy": policy,
                                "thr": thr,
                                "filt": vname,
                                "topk": np.nan if k is None else k,
                                **s,
                            }
                        )

ex = pd.DataFrame(extra)
ex.to_csv(OUT / "additive_ppt_extra_filters.csv", index=False)
print(f"\nextra configs={len(ex)} max_ppt={ex.ppt.max():.4f}")
band2 = ex[(ex.ppt >= 5.5) & (ex.ppt <= 6.0)].sort_values("score", ascending=False)
print(f"extras in 5.5-6: {len(band2)}")
cols = [
    "universe",
    "mode",
    "policy",
    "thr",
    "filt",
    "topk",
    "n",
    "ppt",
    "sum",
    "y26",
    "score",
    "dsum",
    "d26",
    "re_ppt",
    "re_wr",
]
if len(band2):
    print(band2[cols].head(25).to_string(index=False))
    dual = band2[(band2.dsum > 0) & (band2.d26 >= -0.01)]
    print(f"dual-lift in band: {len(dual)}")
    if len(dual):
        print(dual[cols].head(15).to_string(index=False))
else:
    near = ex.assign(dist=(ex.ppt - 5.75).abs()).sort_values(["dist", "score"])
    print("nearest:")
    print(near[cols].head(15).to_string(index=False))
    print("top ppt dual-lift:")
    print(
        ex[(ex.dsum > 0) & (ex.d26 >= -0.5)]
        .sort_values("ppt", ascending=False)[cols]
        .head(15)
        .to_string(index=False)
    )
