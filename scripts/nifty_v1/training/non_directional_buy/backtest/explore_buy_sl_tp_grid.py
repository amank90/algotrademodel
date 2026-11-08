"""
Buy-strangle grid: mandatory tight SL + take-profit on premium %.

Uses cached entries + 1m path cache from explore_buy_strangle_param_grid.py.
Exit rules (per minute, close): first of SL / TP / hold-horizon.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve()
for p in [REPO, *REPO.parents]:
    if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
        ROOT = p
        break
else:
    raise FileNotFoundError("repo root")

OUT = ROOT / "data" / "backtests" / "v1" / "nifty" / "buy_strangle_0945_1200_30m_1h_param_explore"
CACHE = OUT / "_cache"
ENTRIES = CACHE / "entries_grid_all.parquet"
PATHS = CACHE / "path_cache_all.pkl"

THR_GRID = [0.70, 0.75, 0.80, 0.85]
SL_GRID = [-0.6, -0.7, -0.8, -1.0]  # premium %
TP_GRID = [2.0, 3.0, 4.0, 5.0]  # premium %
MODES = ["30m_only", "1h_only", "both_prefer_1h", "both_prefer_30m"]
YEARS = [2022, 2023, 2024, 2025, 2026]


def path_key(row: pd.Series) -> tuple:
    return (
        str(pd.Timestamp(row["TradeDate"]).date()),
        float(row["pe_strike"]),
        float(row["ce_strike"]),
        str(pd.Timestamp(row["ExpiryDate"]).date()),
        str(row["entry_clock"]),
    )


def max_dd(returns: pd.Series) -> float:
    v = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(float)
    if len(v) == 0:
        return float("nan")
    eq = np.concatenate([[0.0], np.cumsum(v)])
    return float((eq - np.maximum.accumulate(eq)).min())


def apply_sl_tp_hold(path: dict | None, hold: int, sl: float, tp: float, fb_ret: float, fb_pts: float) -> dict:
    if path is None or len(path["mins"]) == 0:
        return {"return_pct": fb_ret, "premium_points": fb_pts, "exit_reason": "fallback"}
    mins = path["mins"]
    mask = mins <= int(hold)
    if not mask.any():
        return {"return_pct": fb_ret, "premium_points": fb_pts, "exit_reason": "fallback"}
    for i in np.where(mask)[0]:
        r = float(path["ret_close"][i])
        if not np.isfinite(r):
            continue
        pts = float(path["pts_close"][i])
        if r < float(sl):
            return {"return_pct": r, "premium_points": pts, "exit_reason": "stop_loss"}
        if r >= float(tp):
            return {"return_pct": r, "premium_points": pts, "exit_reason": "take_profit"}
    exact = np.where(mins == int(hold))[0]
    idx = np.where(mask)[0]
    j = int(exact[-1]) if len(exact) else int(idx[-1])
    r = float(path["ret_close"][j])
    pts = float(path["pts_close"][j])
    if not np.isfinite(r):
        r, pts = fb_ret, fb_pts
    return {"return_pct": r, "premium_points": pts, "exit_reason": "hold_horizon"}


def sim(entries: pd.DataFrame, cache: dict, thr: float, mode: str, sl: float, tp: float) -> pd.DataFrame:
    sub = entries.loc[(entries["thr"] == thr) & (entries["horizon_mode"] == mode)].copy()
    rows = []
    for _, row in sub.iterrows():
        out = apply_sl_tp_hold(
            cache.get(path_key(row)),
            int(row["hold_minutes"]),
            sl,
            tp,
            float(row["target_ret_pct"]) if pd.notna(row["target_ret_pct"]) else np.nan,
            float(row["target_points"]) if pd.notna(row["target_points"]) else np.nan,
        )
        rows.append(
            {
                "year": int(pd.Timestamp(row["TradeDate"]).year),
                "horizon": row["horizon"],
                **out,
            }
        )
    return pd.DataFrame(rows).dropna(subset=["return_pct"])


def summarize(o: pd.DataFrame, thr, mode, sl, tp) -> dict:
    ys = o.groupby("year")["return_pct"].sum().to_dict()
    yvals = {y: float(ys.get(y, 0.0)) for y in YEARS}
    n_neg = sum(1 for y in YEARS if yvals[y] < -1e-9)
    reasons = o["exit_reason"].value_counts().to_dict()
    return {
        "thr": thr,
        "horizon_mode": mode,
        "sl": sl,
        "tp": tp,
        "n": len(o),
        "sum_return_pct": float(o["return_pct"].sum()),
        "mean_return_pct": float(o["return_pct"].mean()),
        "winrate": float((o["return_pct"] > 0).mean()),
        "max_dd": max_dd(o["return_pct"]),
        "points_per_trade": float(o["premium_points"].mean()) if o["premium_points"].notna().any() else np.nan,
        "n_neg_years": n_neg,
        "min_year_sum": min(yvals.values()),
        "n_sl": int(reasons.get("stop_loss", 0)),
        "n_tp": int(reasons.get("take_profit", 0)),
        "n_hold": int(reasons.get("hold_horizon", 0)),
        "frac_tp": float(reasons.get("take_profit", 0) / len(o)) if len(o) else np.nan,
        **{f"y{y}": yvals[y] for y in YEARS},
    }


def year_table(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, g in o.groupby("year"):
        rows.append(
            {
                "year": int(y),
                "n": len(g),
                "sum_ret": g["return_pct"].sum(),
                "mean_ret": g["return_pct"].mean(),
                "winrate": (g["return_pct"] > 0).mean(),
                "max_dd": max_dd(g["return_pct"]),
                "pts": g["premium_points"].mean(),
                "n_sl": int((g["exit_reason"] == "stop_loss").sum()),
                "n_tp": int((g["exit_reason"] == "take_profit").sum()),
                "n_hold": int((g["exit_reason"] == "hold_horizon").sum()),
            }
        )
    g = o
    rows.append(
        {
            "year": "ALL",
            "n": len(g),
            "sum_ret": g["return_pct"].sum(),
            "mean_ret": g["return_pct"].mean(),
            "winrate": (g["return_pct"] > 0).mean(),
            "max_dd": max_dd(g["return_pct"]),
            "pts": g["premium_points"].mean(),
            "n_sl": int((g["exit_reason"] == "stop_loss").sum()),
            "n_tp": int((g["exit_reason"] == "take_profit").sum()),
            "n_hold": int((g["exit_reason"] == "hold_horizon").sum()),
        }
    )
    return pd.DataFrame(rows)


def main() -> None:
    print("Load", ENTRIES)
    entries = pd.read_parquet(ENTRIES)
    with open(PATHS, "rb") as f:
        cache = pickle.load(f)
    print(f"entries={len(entries):,} paths={len(cache):,}")

    results = []
    for thr in THR_GRID:
        for mode in MODES:
            for sl in SL_GRID:
                for tp in TP_GRID:
                    o = sim(entries, cache, thr, mode, sl, tp)
                    if o.empty:
                        continue
                    results.append(summarize(o, thr, mode, sl, tp))
    res = pd.DataFrame(results)
    res = res.sort_values(
        ["n_neg_years", "min_year_sum", "sum_return_pct"],
        ascending=[True, False, False],
    ).reset_index(drop=True)
    out_csv = OUT / "grid_sl_tp_results.csv"
    res.to_csv(out_csv, index=False)
    print(f"Saved {len(res)} combos -> {out_csv}")

    show_cols = [
        "thr",
        "horizon_mode",
        "sl",
        "tp",
        "n",
        "sum_return_pct",
        "mean_return_pct",
        "winrate",
        "max_dd",
        "points_per_trade",
        "n_neg_years",
        "min_year_sum",
        "frac_tp",
        "y2022",
        "y2023",
        "y2024",
        "y2025",
        "y2026",
    ]

    def _r(df):
        x = df[show_cols].copy()
        for c in x.columns:
            if x[c].dtype.kind == "f":
                x[c] = x[c].round(2)
        return x

    print("\n=== Zero red years ===")
    z = res.loc[res["n_neg_years"] == 0]
    print(f"count={len(z)}")
    if len(z):
        print(_r(z.head(15)).to_string(index=False))

    print("\n=== Best: fewest red years, then min_year, then sum ===")
    print(_r(res.head(20)).to_string(index=False))

    print("\n=== Top overall sum (with SL+TP) ===")
    print(_r(res.sort_values("sum_return_pct", ascending=False).head(15)).to_string(index=False))

    print("\n=== Top among n_neg_years<=2 ===")
    print(_r(res.loc[res["n_neg_years"] <= 2].head(15)).to_string(index=False))

    # Year breakup for top few distinct-ish configs
    top_keys = res.head(5)[["thr", "horizon_mode", "sl", "tp"]].drop_duplicates()
    # also best sum with sl in {-0.7,-0.8}
    tight = res.loc[res["sl"].isin([-0.7, -0.8])].sort_values("sum_return_pct", ascending=False).head(3)
    pick = pd.concat([top_keys, tight[["thr", "horizon_mode", "sl", "tp"]]]).drop_duplicates()

    print("\n=== Year-wise for selected configs ===")
    for _, r in pick.iterrows():
        o = sim(entries, cache, float(r["thr"]), str(r["horizon_mode"]), float(r["sl"]), float(r["tp"]))
        print(f"\nthr={r['thr']} mode={r['horizon_mode']} SL={r['sl']} TP={r['tp']}")
        print(year_table(o).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
