"""Explore hard-stop reentry with post-SL delay + higher pred thr.

Does NOT modify the reentry notebook. Reads existing candidates + baseline trades.
"""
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
cands["exit_dt"] = pd.to_datetime(cands.exit_dt)
cands["year"] = cands.TradeDate.dt.year
cands["pred"] = pd.to_numeric(cands.pred, errors="coerce")
cands["eod_return_pct"] = pd.to_numeric(cands.eod_return_pct, errors="coerce")
cands["first_return_pct"] = pd.to_numeric(cands.first_return_pct, errors="coerce")
cands["mins_after_exit"] = (cands.signal_dt - cands.exit_dt).dt.total_seconds() / 60.0

# current recommended recovery baseline for comparison
REC_PPT = 5.513749
REC_SUM = 115.163829
REC_D26 = 0.338022
REC_NRE = 37
print(f"current recovery rule: ppt={REC_PPT} sum={REC_SUM} d2026={REC_D26} n_re={REC_NRE}")


def score(hit: pd.DataFrame) -> dict | None:
    if hit is None or len(hit) == 0:
        return None
    re = hit["eod_return_pct"].to_numpy(dtype=float)
    book = np.concatenate([base_rets, re])
    y26 = base_2026 + float(hit.loc[hit["year"] == 2026, "eod_return_pct"].sum())
    return {
        "n_re": int(len(hit)),
        "add_n": int(len(book)),
        "add_mean_pts": float((book * M).mean()),
        "add_sum": float(book.sum()),
        "add_2026": y26,
        "add_score": float(book.sum()) + y26,
        "d_sum": float(book.sum()) - base_sum,
        "d_2026": y26 - base_2026,
        "re_mean_pts": float((re * M).mean()),
        "re_wr": float((re > 0).mean()),
        "vs_rec_ppt": float((book * M).mean()) - REC_PPT,
        "vs_rec_sum": float(book.sum()) - REC_SUM,
    }


def day_hits(pool: pd.DataFrame, thr: float, policy: str) -> pd.DataFrame:
    ok = pool.loc[pool["pred"] >= thr]
    if ok.empty:
        return pd.DataFrame()
    if policy == "first_hit":
        return ok.sort_values(["TradeDate", "signal_dt"]).groupby("TradeDate", sort=False).head(1)
    return ok.loc[ok.groupby("TradeDate", sort=False)["pred"].idxmax()]


universes = {
    "hard_stop": {"stop_loss"},
    "both_hs_rec": {"stop_loss", "stop_pred"},
    "recovery": {"stop_pred"},  # reference sweeps with delay too
}
delays = [0, 5, 10, 15, 20, 30, 45]  # minutes after exit before signal allowed
thrs = [round(x, 2) for x in np.arange(0.50, 0.96, 0.01)]
first_max_list = [None, -0.12, -0.50, -0.70]  # optional first-leg filters

rows = []
for uni, reasons in universes.items():
    for mode in ["best_wing", "same_wing"]:
        pool0 = cands[(cands["mode"] == mode) & (cands.exit_reason.isin(reasons))].copy()
        if pool0.empty:
            continue
        for delay in delays:
            pool_d = pool0.loc[pool0["mins_after_exit"] >= delay]
            if pool_d.empty:
                continue
            for fr in first_max_list:
                if fr is None:
                    pool = pool_d
                    fr_label = np.nan
                else:
                    pool = pool_d.loc[pool_d["first_return_pct"] <= fr]
                    fr_label = fr
                if pool.empty:
                    continue
                for policy in ["best_in_window", "first_hit"]:
                    for thr in thrs:
                        hit = day_hits(pool, thr, policy)
                        s = score(hit)
                        if s is None:
                            continue
                        rows.append(
                            {
                                "universe": uni,
                                "mode": mode,
                                "policy": policy,
                                "delay_min": delay,
                                "first_max": fr_label,
                                "thr": thr,
                                **s,
                            }
                        )

sw = pd.DataFrame(rows)
sw.to_csv(OUT / "hardstop_delay_thr_sweep.csv", index=False)
print(f"sweep configs={len(sw)} max_ppt={sw.add_mean_pts.max():.4f}")

cols = [
    "universe",
    "mode",
    "policy",
    "delay_min",
    "first_max",
    "thr",
    "n_re",
    "add_mean_pts",
    "add_sum",
    "add_2026",
    "add_score",
    "d_sum",
    "d_2026",
    "re_mean_pts",
    "re_wr",
    "vs_rec_ppt",
    "vs_rec_sum",
]

# Focus: hard_stop only
hs = sw[sw.universe == "hard_stop"].copy()
print(f"\nhard_stop configs={len(hs)} max_ppt={hs.add_mean_pts.max():.4f}")

band = hs[(hs.add_mean_pts >= 5.5) & (hs.add_mean_pts <= 6.0) & (hs.d_sum > 0)].sort_values(
    ["add_score", "add_sum"], ascending=False
)
print(f"hard_stop in PPT 5.5-6 with d_sum>0: {len(band)}")
if len(band):
    print(band[cols].head(20).to_string(index=False))

# Best hard_stop by score / ppt among dual-lift-ish
dual = hs[(hs.d_sum > 0) & (hs.d_2026 >= -0.5)].sort_values(
    ["add_mean_pts", "add_score"], ascending=False
)
print("\n=== TOP hard_stop by add_mean_pts (d_sum>0, d_2026>=-0.5) ===")
print(dual[cols].head(20).to_string(index=False))

# Best with delay>=15 specifically
d15 = hs[(hs.delay_min >= 15) & (hs.d_sum > 0) & (hs.d_2026 >= -0.5)].sort_values(
    ["add_mean_pts", "add_score"], ascending=False
)
print("\n=== TOP hard_stop delay>=15min ===")
print(d15[cols].head(15).to_string(index=False))

# delay=15 slice: thr sweep summary at best_wing best_in_window no first filter
slice15 = hs[
    (hs.delay_min == 15)
    & (hs.mode == "best_wing")
    & (hs.policy == "best_in_window")
    & (hs.first_max.isna())
].sort_values("thr")
print("\n=== hard_stop · best_wing · best_in_window · delay=15 · no first_max (thr sweep) ===")
print(slice15[cols].to_string(index=False))

# Compare to recovery current: any hard_stop better on ppt AND sum AND 2026?
beat = hs[
    (hs.add_mean_pts >= REC_PPT)
    & (hs.add_sum >= REC_SUM)
    & (hs.d_2026 >= REC_D26 - 1e-9)
    & (hs.d_sum > 0)
].sort_values("add_score", ascending=False)
print(f"\nhard_stop beating current recovery on ppt+sum+2026: {len(beat)}")
if len(beat):
    print(beat[cols].head(10).to_string(index=False))

# Best overall including both_hs_rec
all_dual = sw[(sw.d_sum > 0) & (sw.d_2026 >= -0.5)].sort_values(
    ["add_mean_pts", "add_score"], ascending=False
)
print("\n=== GLOBAL top by ppt (all universes in this sweep) ===")
print(all_dual[cols].head(15).to_string(index=False))

# delay effect at fixed thr for hard_stop best_wing best_in_window
print("\n=== delay effect @ thr=0.70 / 0.80 / 0.85 (hard_stop, best_wing, best_in_window, no first_max) ===")
for thr in [0.70, 0.80, 0.85, 0.90]:
    sub = hs[
        (hs.thr == thr)
        & (hs.mode == "best_wing")
        & (hs.policy == "best_in_window")
        & (hs.first_max.isna())
    ].sort_values("delay_min")
    print(f"\nthr={thr}")
    print(sub[cols].to_string(index=False))

band.to_csv(OUT / "hardstop_delay_band_5p5_6.csv", index=False)
dual.head(40).to_csv(OUT / "hardstop_delay_top_ppt.csv", index=False)
print("\nWrote", OUT / "hardstop_delay_thr_sweep.csv")
