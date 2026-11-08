"""Diagnose rolling backtest performance shift after June 2024."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
TRADES_ROOT = REPO / "data" / "models" / "v1" / "nifty" / "vol_rv_q90_rolling_6m_weekly" / "strangle_rolling_weekly"
FEATURES = REPO / "data" / "features" / "v1" / "nifty"
CUTOFF = pd.Timestamp("2024-06-01")
def load_all_trades() -> pd.DataFrame:
    # Latest CSV per week folder (mixes run tags when weeks re-run)
    paths: list[Path] = []
    for folder in sorted(TRADES_ROOT.iterdir()):
        if not folder.is_dir():
            continue
        csvs = sorted(folder.glob("strangle_trades_*.csv"))
        if csvs:
            paths.append(csvs[-1])
    frames = [pd.read_csv(p) for p in paths]
    df = pd.concat(frames, ignore_index=True)
    df["trade_date"] = pd.to_datetime(df["trade_date"], errors="coerce")
    df["entry_datetime"] = pd.to_datetime(df["entry_datetime"], errors="coerce")
    df["exit_datetime"] = pd.to_datetime(df["exit_datetime"], errors="coerce")
    df["oot_monday"] = pd.to_datetime(df["oot_monday"], errors="coerce")
    return df


def period_label(d: pd.Timestamp) -> str:
    return "post_jun2024" if d >= CUTOFF else "pre_jun2024"


def summarize(df: pd.DataFrame, label: str) -> dict:
    traded = df.loc[df["traded"] == True].copy()
    n = len(traded)
    wins = (traded["net_pnl_rupees"] > 0).sum() if n else 0
    pnl = traded["net_pnl_rupees"].sum() if n else 0.0
    return {
        "label": label,
        "trades": n,
        "win_rate": 100 * wins / n if n else np.nan,
        "total_pnl": pnl,
        "avg_pnl": pnl / n if n else np.nan,
        "avg_lots": traded["num_lots"].mean() if n else np.nan,
        "avg_credit_lot": traded["credit_per_lot_rupees"].mean() if n else np.nan,
        "avg_ratio": traded["rv_iv_ratio_ann"].mean() if n else np.nan,
        "avg_wing_iv": traded["wing_iv"].mean() if n else np.nan,
        "avg_pred_ann": traded["pred_q90_ann"].mean() if n else np.nan,
        "avg_actual_rv": traded["actual_rv"].mean() if n else np.nan,
        "pred_over_actual": (traded["pred_q90_rv"] / traded["actual_rv"]).mean() if n else np.nan,
        "sl_pct": 100 * (traded["exit_reason"] == "stop_loss").mean() if n else np.nan,
        "tp_pct": 100 * (traded["exit_reason"] == "take_profit").mean() if n else np.nan,
        "session_pct": 100 * (traded["exit_reason"] == "session_end").mean() if n else np.nan,
    }


def print_table(rows: list[dict], cols: list[str]):
    hdr = " | ".join(f"{c:>16}" for c in cols)
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        vals = []
        for c in cols:
            v = r.get(c, "")
            if isinstance(v, float):
                vals.append(f"{v:16.2f}" if abs(v) < 1e6 else f"{v:16,.0f}")
            else:
                vals.append(f"{str(v):>16}")
        print(" | ".join(vals))


def wing_pnl_by_period(traded: pd.DataFrame):
    traded = traded.copy()
    traded["period"] = traded["trade_date"].apply(period_label)
    g = (
        traded.groupby(["period", "strategy", "wing_k"], dropna=False)
        .agg(trades=("net_pnl_rupees", "count"), pnl=("net_pnl_rupees", "sum"), win_rate=("net_pnl_rupees", lambda s: 100 * (s > 0).mean()))
        .reset_index()
    )
    return g.sort_values(["strategy", "period", "wing_k"])


def monthly_pnl(traded: pd.DataFrame, strategy: str):
    t = traded.loc[traded["strategy"] == strategy].copy()
    t["month"] = t["trade_date"].dt.to_period("M").astype(str)
    return t.groupby("month").agg(trades=("net_pnl_rupees", "count"), pnl=("net_pnl_rupees", "sum"), win_rate=("net_pnl_rupees", lambda s: 100 * (s > 0).mean())).reset_index()


def load_entry_volume(traded: pd.DataFrame, sample_dates: list[pd.Timestamp] | None = None) -> pd.DataFrame:
    """Attach PE+CE volume and OI at entry for strangle legs."""
    dates = sample_dates or sorted(traded["trade_date"].dropna().unique())
    opt_cache: dict[tuple, pd.DataFrame] = {}
    rows = []
    read_cols = ["Datetime", "CE_PE", "ExpiryDate", "StrikePrice", "Spot_Close_Rounded", "Volume", "OpenInterest"]

    for d in dates:
        d = pd.Timestamp(d).normalize()
        year = d.year
        path = FEATURES / f"NIFTY_OPTION_PROCESSED_{year}.parquet"
        if not path.is_file():
            continue
        if year not in opt_cache:
            opt_cache[year] = pd.read_parquet(path, columns=read_cols)
            opt_cache[year]["Datetime"] = pd.to_datetime(opt_cache[year]["Datetime"])
            opt_cache[year]["ATM_Offset"] = (
                (opt_cache[year]["StrikePrice"] - opt_cache[year]["Spot_Close_Rounded"]) / 50
            ).round().astype("Int64")
        day_df = opt_cache[year]
        day_slice = day_df.loc[day_df["Datetime"].dt.normalize() == d]

        day_trades = traded.loc[traded["trade_date"].dt.normalize() == d]
        for _, tr in day_trades.iterrows():
            if not tr.get("traded"):
                continue
            ent = pd.Timestamp(tr["entry_datetime"])
            exp = pd.Timestamp(tr["ExpiryDate"]).normalize()
            k = int(tr["wing_k"])
            minute = day_slice.loc[day_slice["Datetime"] == ent]
            if minute.empty:
                # nearest minute
                idx = (day_slice["Datetime"] - ent).abs().idxmin() if len(day_slice) else None
                minute = day_slice.loc[[idx]] if idx is not None else minute
            if minute.empty:
                continue
            legs = minute.loc[
                (minute["ExpiryDate"].astype(str).str[:10] == str(exp.date()))
                & (
                    ((minute["CE_PE"] == "PE") & (minute.get("ATM_Offset", 0) == -k))
                    | ((minute["CE_PE"] == "CE") & (minute.get("ATM_Offset", 0) == k))
                )
            ]
            if legs.empty and "StrikePrice" in minute.columns:
                # fallback: no offset col
                legs = minute.loc[minute["ExpiryDate"].astype(str).str[:10] == str(exp.date())]
            vol = legs["Volume"].sum() if not legs.empty else np.nan
            oi = legs["OpenInterest"].sum() if not legs.empty else np.nan
            rows.append({
                "trade_date": d,
                "strategy": tr["strategy"],
                "wing_k": k,
                "num_lots": tr["num_lots"],
                "entry_volume": vol,
                "entry_oi": oi,
                "net_pnl_rupees": tr["net_pnl_rupees"],
                "exit_reason": tr["exit_reason"],
                "period": period_label(d),
            })
    return pd.DataFrame(rows)


def main():
    df = load_all_trades()
    print(f"Loaded {len(df)} rows from {df['model_folder'].nunique()} weeks")
    print(f"Strategies: {sorted(df['strategy'].unique())}\n")

    traded = df.loc[df["traded"] == True].copy()
    traded["period"] = traded["trade_date"].apply(period_label)

    # --- 1. Dynamic strategy pre/post ---
    dyn = "rv_dynamic_median_min4"
    if dyn not in traded["strategy"].values:
        dyn = [s for s in traded["strategy"].unique() if "dynamic" in s][0]

    print("=" * 70)
    print(f"DYNAMIC STRATEGY: {dyn}")
    rows = []
    for strat in [dyn]:
        for p in ["pre_jun2024", "post_jun2024", "ALL"]:
            sub = traded.loc[traded["strategy"] == strat]
            if p != "ALL":
                sub = sub.loc[sub["period"] == p]
            rows.append(summarize(sub, p))
    print_table(rows, ["label", "trades", "win_rate", "total_pnl", "avg_pnl", "sl_pct", "tp_pct", "avg_lots", "avg_credit_lot", "pred_over_actual"])

    # --- 2. Fixed wing comparison post June ---
    print("\n" + "=" * 70)
    print("FIXED WING - PRE vs POST June 2024 (total PnL & win rate)")
    fixed_strats = sorted([s for s in traded["strategy"].unique() if s.startswith("rv_fixed_w")])
    rows = []
    for strat in fixed_strats:
        for p in ["pre_jun2024", "post_jun2024"]:
            sub = traded.loc[(traded["strategy"] == strat) & (traded["period"] == p)]
            rows.append(summarize(sub, f"{strat}|{p}"))
    print_table(rows, ["label", "trades", "win_rate", "total_pnl", "avg_pnl", "sl_pct"])

    # Best fixed wing post-june
    post = pd.DataFrame([r for r in rows if "post_jun2024" in r["label"]])
    if not post.empty:
        best = post.loc[post["total_pnl"].idxmax()]
        worst = post.loc[post["total_pnl"].idxmin()]
        print(f"\nBest post-Jun fixed: {best['label']} pnl={best['total_pnl']:,.0f} wr={best['win_rate']:.1f}%")
        print(f"Worst post-Jun fixed: {worst['label']} pnl={worst['total_pnl']:,.0f} wr={worst['win_rate']:.1f}%")

    # --- 3. Monthly dynamic PnL ---
    print("\n" + "=" * 70)
    print(f"MONTHLY PnL - {dyn}")
    m = monthly_pnl(traded, dyn)
    for _, r in m.iterrows():
        flag = " <<<" if r["month"] >= "2024-06" and r["pnl"] < -3000 else ""
        print(f"  {r['month']}  trades={int(r['trades']):3d}  pnl={r['pnl']:+10,.0f}  wr={r['win_rate']:5.1f}%{flag}")

    # --- 4. Model calibration ---
    print("\n" + "=" * 70)
    print("MODEL CALIBRATION (pred vs actual on traded days)")
    for p in ["pre_jun2024", "post_jun2024"]:
        sub = traded.loc[(traded["strategy"] == dyn) & (traded["period"] == p)]
        if sub.empty:
            continue
        under = (sub["actual_rv"] > sub["pred_q90_rv"]).mean() * 100
        ratio_hi = (sub["rv_iv_ratio_ann"] > 0.50).mean() * 100
        print(f"  {p}: pred/actual>{1:.0%} on {under:.1f}% days | avg ratio={sub['rv_iv_ratio_ann'].mean():.3f} | ratio>0.50 on {ratio_hi:.1f}% entries")
        print(f"         avg pred_ann={sub['pred_q90_ann'].mean():.3f} actual_rv={sub['actual_rv'].mean():.4f} wing_iv={sub['wing_iv'].mean():.3f}")

    # --- 5. All dynamic variants ---
    print("\n" + "=" * 70)
    print("ALL DYNAMIC STRATEGY VARIANTS (pre vs post Jun 2024)")
    for strat in sorted(s for s in traded["strategy"].unique() if "dynamic" in s):
        for p in ["pre_jun2024", "post_jun2024"]:
            sub = traded.loc[(traded["strategy"] == strat) & (traded["period"] == p)]
            if sub.empty:
                continue
            sm = summarize(sub, f"{strat}|{p}")
            print(f"  {sm['label']}: n={sm['trades']} wr={sm['win_rate']:.1f}% pnl={sm['total_pnl']:+,.0f} sl={sm['sl_pct']:.1f}% ratio={sm['avg_ratio']:.3f}")

    # --- 6. Ratio buckets post-June ---
    print("\n" + "=" * 70)
    print(f"RV/IV RATIO BUCKETS post-Jun 2024 - {dyn}")
    post_dyn = traded.loc[(traded["strategy"] == dyn) & (traded["period"] == "post_jun2024")]
    for lo, hi in [(0.0, 0.45), (0.45, 0.50), (0.50, 0.55)]:
        b = post_dyn.loc[(post_dyn["rv_iv_ratio_ann"] >= lo) & (post_dyn["rv_iv_ratio_ann"] < hi)]
        if len(b):
            print(f"  [{lo:.2f},{hi:.2f}): n={len(b)} wr={100*(b['net_pnl_rupees']>0).mean():.1f}% pnl={b['net_pnl_rupees'].sum():,.0f}")

    # --- 7. Model underprediction ---
    print("\n" + "=" * 70)
    print("RV UNDERPREDICTION (actual_rv > pred_q90 = bad for short vol)")
    for p in ["pre_jun2024", "post_jun2024"]:
        sub = traded.loc[(traded["strategy"] == dyn) & (traded["period"] == p)]
        under = (sub["actual_rv"] > sub["pred_q90_rv"]).mean() * 100
        print(f"  {p}: actual > pred_q90 on {under:.1f}% of traded days")

    # --- min4-era deep dive (Jan-Nov 2024 only — apples-to-apples) ---
    print("\n" + "=" * 70)
    print("MIN4 ERA ONLY (Jan-Nov 2024) — fixed wing post-Jun comparison")
    era_end = pd.Timestamp("2024-11-20")
    era = traded.loc[(traded["trade_date"] < era_end) & (traded["strategy"].str.contains("min4"))]
    era_post = era.loc[era["trade_date"] >= CUTOFF]
    wing_rank = (
        era_post.groupby("strategy")
        .agg(trades=("net_pnl_rupees", "count"), pnl=("net_pnl_rupees", "sum"), wr=("net_pnl_rupees", lambda s: 100 * (s > 0).mean()))
        .sort_values("pnl", ascending=False)
    )
    print(wing_rank.to_string())
    print("\nTighter ratio filter on post-Jun dynamic min4:")
    dpost = era_post.loc[era_post["strategy"] == dyn]
    for thr in [0.55, 0.50, 0.48, 0.45]:
        sub = dpost.loc[dpost["rv_iv_ratio_ann"] <= thr]
        if len(sub):
            print(f"  ratio<={thr}: n={len(sub)} wr={100*(sub['net_pnl_rupees']>0).mean():.1f}% pnl={sub['net_pnl_rupees'].sum():+,.0f}")

    print("\nNOTE: min3/widest results (Nov 2024+) are a DIFFERENT period + config — not comparable to Jun-Nov 2024 min4 failure.")

    # --- 8. Wing mix shift ---
    print("\n" + "=" * 70)
    print("WING MIX (dynamic strategy)")
    for p in ["pre_jun2024", "post_jun2024"]:
        sub = traded.loc[(traded["strategy"] == dyn) & (traded["period"] == p)]
        wc = sub["wing_k"].value_counts(normalize=True).sort_index() * 100
        print(f"  {p}: " + ", ".join(f"w{int(k)}={v:.0f}%" for k, v in wc.items()))

    # --- 9. Volume/OI at entry ---
    print("\n" + "=" * 70)
    print("ENTRY VOLUME/OI (sample all traded days — may take a minute)")
    vol_df = load_entry_volume(traded.loc[traded["strategy"] == dyn])
    if not vol_df.empty:
        for p in ["pre_jun2024", "post_jun2024"]:
            sub = vol_df.loc[vol_df["period"] == p]
            print(f"  {p}: median entry_volume={sub['entry_volume'].median():,.0f} median OI={sub['entry_oi'].median():,.0f} (n={len(sub)})")
        try:
            from scipy.stats import mannwhitneyu
            pre_v = vol_df.loc[vol_df["period"] == "pre_jun2024", "entry_volume"].dropna()
            post_v = vol_df.loc[vol_df["period"] == "post_jun2024", "entry_volume"].dropna()
            if len(pre_v) and len(post_v):
                _, pval = mannwhitneyu(pre_v, post_v, alternative="two-sided")
                print(f"  Mann-Whitney entry volume pre vs post: p={pval:.4f} (means {pre_v.mean():,.0f} vs {post_v.mean():,.0f})")
        except ImportError:
            pass
        vol_df["low_vol"] = vol_df["entry_volume"] < vol_df["entry_volume"].median()
        for p in ["pre_jun2024", "post_jun2024"]:
            sub = vol_df.loc[vol_df["period"] == p]
            if sub.empty:
                continue
            hi = sub.loc[~sub["low_vol"]]
            lo = sub.loc[sub["low_vol"]]
            print(f"  {p} high-vol entries: wr={100*(hi['net_pnl_rupees']>0).mean():.1f}% pnl={hi['net_pnl_rupees'].sum():,.0f}")
            print(f"  {p} low-vol entries:  wr={100*(lo['net_pnl_rupees']>0).mean():.1f}% pnl={lo['net_pnl_rupees'].sum():,.0f}")
        vol_df["month"] = pd.to_datetime(vol_df["trade_date"]).dt.to_period("M").astype(str)
        print("  Monthly median entry volume (dynamic min4):")
        for m, g in vol_df.groupby("month"):
            dyn_g = g  # all from dyn filter
            print(f"    {m}: vol={dyn_g['entry_volume'].median():,.0f} wr={100*(dyn_g['net_pnl_rupees']>0).mean():.0f}% pnl={dyn_g['net_pnl_rupees'].sum():+,.0f}")
    else:
        print("  (could not load option volume data)")

    # --- 8. Near-expiry / lot sizing ---
    print("\n" + "=" * 70)
    print("LOT SIZING & NEAR EXPIRY (dynamic)")
    for p in ["pre_jun2024", "post_jun2024"]:
        sub = traded.loc[(traded["strategy"] == dyn) & (traded["period"] == p)]
        hi_lots = sub.loc[sub["num_lots"] >= 20]
        print(f"  {p}: avg DTE={sub['near_expiry_dte_days'].mean():.2f} avg lots={sub['num_lots'].mean():.1f} trades with lots>=20: {len(hi_lots)} ({100*len(hi_lots)/len(sub):.0f}%) wr_lots>=20={100*(hi_lots['net_pnl_rupees']>0).mean():.1f}% if any")

    # --- 9. Year totals all fixed vs dynamic ---
    print("\n" + "=" * 70)
    print("FULL-SAMPLE TOTAL PnL BY STRATEGY")
    tot = traded.groupby("strategy").agg(trades=("net_pnl_rupees", "count"), pnl=("net_pnl_rupees", "sum"), wr=("net_pnl_rupees", lambda s: 100*(s>0).mean())).sort_values("pnl", ascending=False)
    print(tot.to_string())


if __name__ == "__main__":
    main()
