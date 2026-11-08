"""Fast additive-PPT optimizer for 1030-1330 reentry candidates.

Goal: additive book mean pts in [5.5, 6.0], max (sum + 2026).
Does not modify notebooks. Reads reentry_candidates_raw.csv.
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
PT_MULT = CAP / (LOT * 100.0)

base_tr = pd.read_csv(BT / "trades_all.csv")
taken = base_tr[base_tr.return_pct.notna()].copy()
taken["TradeDate"] = pd.to_datetime(taken.TradeDate).dt.normalize()
base_rets = taken["return_pct"].astype(float).to_numpy()
base_years = taken.assign(year=taken.TradeDate.dt.year).groupby("year").return_pct.sum().to_dict()
base_sum = float(base_rets.sum())
base_2026 = float(base_years.get(2026, 0))
base_pts = float((base_rets * PT_MULT).mean())
n0 = len(base_rets)
print(f"base n={n0} sum={base_sum:.4f} ppt={base_pts:.4f} y2026={base_2026:.4f}")

cands = pd.read_csv(OUT / "reentry_candidates_raw.csv")
cands["TradeDate"] = pd.to_datetime(cands.TradeDate).dt.normalize()
cands["signal_dt"] = pd.to_datetime(cands.signal_dt)
cands["year"] = cands.TradeDate.dt.year
cands["path_eff"] = pd.to_numeric(cands.path_eff, errors="coerce")
cands["move_vs_r5"] = pd.to_numeric(cands.move_vs_r5, errors="coerce")
cands["pred"] = pd.to_numeric(cands.pred, errors="coerce")
cands["eod_return_pct"] = pd.to_numeric(cands.eod_return_pct, errors="coerce")


def passes_gate(er, m, er_min, m_min, m_skip) -> bool:
    if er_min is not None and m_min is not None:
        if np.isfinite(er) and np.isfinite(m) and er >= er_min and m >= m_min:
            return False
    if m_skip is not None and np.isfinite(m) and m >= m_skip:
        return False
    return True


def gate_mask(df: pd.DataFrame, er_min, m_min, m_skip) -> np.ndarray:
    er = df["path_eff"].to_numpy()
    m = df["move_vs_r5"].to_numpy()
    ok = np.ones(len(df), dtype=bool)
    if er_min is not None and m_min is not None:
        block = np.isfinite(er) & np.isfinite(m) & (er >= er_min) & (m >= m_min)
        ok &= ~block
    if m_skip is not None:
        ok &= ~(np.isfinite(m) & (m >= m_skip))
    return ok


def day_hits_vectorized(pool: pd.DataFrame, thr: float, policy: str) -> pd.DataFrame:
    """One hit per day at thr. pool already gate-filtered."""
    ok = pool.loc[pool["pred"] >= thr]
    if ok.empty:
        return pd.DataFrame()
    if policy == "first_hit":
        idx = ok.sort_values(["TradeDate", "signal_dt"]).groupby("TradeDate", sort=False).head(1).index
        return ok.loc[idx]
    # best_in_window: max pred per day
    idx = ok.groupby("TradeDate", sort=False)["pred"].idxmax()
    return ok.loc[idx]


def score_hits(hit_df: pd.DataFrame) -> dict | None:
    if hit_df is None or len(hit_df) == 0:
        return None
    re = hit_df["eod_return_pct"].to_numpy(dtype=float)
    book = np.concatenate([base_rets, re])
    pts = book * PT_MULT
    y2026 = base_2026 + float(hit_df.loc[hit_df["year"] == 2026, "eod_return_pct"].sum())
    return {
        "n_re": int(len(hit_df)),
        "add_n": int(len(book)),
        "add_sum": float(book.sum()),
        "add_mean_pts": float(pts.mean()),
        "add_2026": y2026,
        "add_score": float(book.sum()) + y2026,
        "d_sum": float(book.sum()) - base_sum,
        "d_2026": y2026 - base_2026,
        "re_mean_pts": float((re * PT_MULT).mean()),
        "re_wr": float((re > 0).mean()),
        "re_sum": float(re.sum()),
    }


universes = {
    "hard_stop": {"stop_loss"},
    "recovery": {"stop_pred"},
    "both_hs_rec": {"stop_loss", "stop_pred"},
    "all_early": {"stop_loss", "stop_pred", "trend_exit"},
    "trend_exit": {"trend_exit"},
}
gates = [
    ("no_trend_gate", None, None, None),
    ("gate_er40_m50", 0.40, 0.50, None),
    ("gate_m_skip75", None, None, 0.75),
    ("gate_m_skip100", None, None, 1.00),
    ("gate_er40_m50_msk75", 0.40, 0.50, 0.75),
    ("gate_m_skip50", None, None, 0.50),
    ("gate_er50_m60", 0.50, 0.60, None),
]
thrs = [round(x, 2) for x in list(np.arange(0.40, 0.96, 0.01))]
# also a few ultra-high
thrs += [0.96, 0.97, 0.98, 0.99]

rows = []
# Prebuild gated pools
pool_cache: dict[tuple, pd.DataFrame] = {}
for uni, reasons in universes.items():
    for mode in ["same_wing", "best_wing"]:
        pool0 = cands[(cands["mode"] == mode) & (cands.exit_reason.isin(reasons))]
        if pool0.empty:
            continue
        for gname, er_min, m_min, m_skip in gates:
            key = (uni, mode, gname)
            pool_cache[key] = pool0.loc[gate_mask(pool0, er_min, m_min, m_skip)].copy()

print(f"cached pools: {len(pool_cache)}")

for (uni, mode, gname), pool in pool_cache.items():
    if pool.empty:
        continue
    for policy in ["first_hit", "best_in_window"]:
        for thr in thrs:
            hit = day_hits_vectorized(pool, thr, policy)
            s = score_hits(hit)
            if s is None:
                continue
            rows.append(
                {
                    "sel": "thr",
                    "universe": uni,
                    "mode": mode,
                    "policy": policy,
                    "trend_gate": gname,
                    "thr": thr,
                    "topk": np.nan,
                    **s,
                }
            )

print(f"thr sweep rows: {len(rows)}")

# Top-k by pred after day hit at a base thr (or at thr=0 with gate only)
# For each config, take all day-best (or first above thr), then keep global top-k by pred
topk_list = list(range(5, 81, 5)) + [90, 100, 120, 150]
base_thrs_for_topk = [0.40, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]

topk_rows = []
for (uni, mode, gname), pool in pool_cache.items():
    if pool.empty:
        continue
    for policy in ["first_hit", "best_in_window"]:
        for thr in base_thrs_for_topk:
            hit_all = day_hits_vectorized(pool, thr, policy)
            if hit_all.empty:
                continue
            hit_sorted = hit_all.sort_values("pred", ascending=False)
            for k in topk_list:
                if k > len(hit_sorted):
                    continue
                hit = hit_sorted.head(k)
                s = score_hits(hit)
                if s is None:
                    continue
                topk_rows.append(
                    {
                        "sel": "topk",
                        "universe": uni,
                        "mode": mode,
                        "policy": policy,
                        "trend_gate": gname,
                        "thr": thr,
                        "topk": k,
                        **s,
                    }
                )

print(f"topk sweep rows: {len(topk_rows)}")

# Also: among day hits, keep only those with re_mean potential via min pred AND
# optional min wing - already have thr. Try dual filter: thr + require day first_return
# below a level (worse first leg -> more room)? Skip - stick to pred selectivity.

sw = pd.DataFrame(rows + topk_rows)
sw.to_csv(OUT / "additive_ppt_fine_sweep.csv", index=False)

band = sw[(sw.add_mean_pts >= 5.5) & (sw.add_mean_pts <= 6.0) & (sw.n_re > 0)].sort_values(
    ["add_score", "add_sum"], ascending=False
)
band.to_csv(OUT / "band_add_ppt_5p5_6.csv", index=False)

print(f"fine sweep {len(sw)} | in additive PPT 5.5-6: {len(band)}")
print(f"add_mean_pts max={sw.add_mean_pts.max():.4f}  p99={sw.add_mean_pts.quantile(0.99):.4f}")

cols = [
    "sel",
    "universe",
    "mode",
    "policy",
    "trend_gate",
    "thr",
    "topk",
    "n_re",
    "add_mean_pts",
    "add_sum",
    "add_2026",
    "add_score",
    "d_sum",
    "d_2026",
    "re_mean_pts",
    "re_wr",
]

if len(band):
    print("\n=== TOP additive PPT 5.5-6 ===")
    print(band[cols].head(25).to_string(index=False))
    # prefer dual lift
    dual = band[(band.d_sum > 0) & (band.d_2026 >= -0.01)].sort_values(
        ["add_score", "add_sum"], ascending=False
    )
    print(f"\ndual-lift (d_sum>0, d_2026>=0) in band: {len(dual)}")
    if len(dual):
        print(dual[cols].head(15).to_string(index=False))
else:
    near = sw.copy()
    near["dist"] = (near.add_mean_pts - 5.75).abs()
    print("\n=== nearest to 5.75 ===")
    print(near.sort_values(["dist", "add_score"], ascending=[True, False])[cols].head(20).to_string(index=False))
    print("\n=== top add_mean_pts with d_sum>0 and d_2026>=-0.5 ===")
    lift = sw[(sw.d_sum > 0) & (sw.d_2026 >= -0.5)].sort_values("add_mean_pts", ascending=False)
    print(lift[cols].head(20).to_string(index=False))

# Best overall additive score among those with add_mean_pts>=5.5 (even if >6)
high = sw[sw.add_mean_pts >= 5.5].sort_values(["add_score", "add_sum"], ascending=False)
print(f"\nconfigs with add_mean_pts>=5.5: {len(high)}")
if len(high):
    print(high[cols].head(10).to_string(index=False))

print("\nWrote", OUT / "additive_ppt_fine_sweep.csv")
