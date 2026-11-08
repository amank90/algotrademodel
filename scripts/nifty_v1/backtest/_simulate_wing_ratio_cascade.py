"""Simulate cascade + wing/ratio grid post-June 2024."""
from __future__ import annotations

import gc
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

BACKTEST_DIR = Path(__file__).resolve().parent
if str(BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(BACKTEST_DIR))

import baseline_940_w7_sim as core
import rv_strangle_sim as rv

REPO = BACKTEST_DIR.parents[3]
COMBINE_DIR = REPO / "data" / "features" / "v1" / "nifty" / "combine_data_vol_1m"
MODEL_ROOT = REPO / "data" / "models" / "v1" / "nifty" / "vol_rv_q90_rolling_6m_weekly"
INDEX_PATH = MODEL_ROOT / "rolling_weekly_model_index.csv"
FEATURES_DIR = REPO / "data" / "features" / "v1" / "nifty"
TARGET_COL = "RealisedVolatility"
SAVE_INTERVAL_MIN = 1
CUTOFF = pd.Timestamp("2024-06-01")


@dataclass(frozen=True)
class Policy:
    name: str
    mode: str  # baseline | fixed | cascade
    ratio_p1: float = 0.55
    ratio_p2: float | None = None
    wing_p1_min: int = 4
    wing_p1_max: int = 6
    wing_p1_pick: str = "median"
    wing_p2: int | None = None  # fixed wing for phase 2
    wing_fixed: int | None = None


POLICIES = [
    Policy("baseline_median_w4-6_r55", "baseline", ratio_p1=0.55),
    Policy("fixed_w5_r55", "fixed", ratio_p1=0.55, wing_fixed=5),
    Policy("fixed_w6_r55", "fixed", ratio_p1=0.55, wing_fixed=6),
    Policy("fixed_w7_r55", "fixed", ratio_p1=0.55, wing_fixed=7),
    Policy("median_w4-6_r48", "baseline", ratio_p1=0.48),
    Policy("fixed_w6_r48", "fixed", ratio_p1=0.48, wing_fixed=6),
    Policy("fixed_w7_r48", "fixed", ratio_p1=0.48, wing_fixed=7),
    Policy("cascade_w4-6_r48_then_w7_r55", "cascade", ratio_p1=0.48, ratio_p2=0.55, wing_p2=7),
    Policy("cascade_w4-6_r48_then_w7_r50", "cascade", ratio_p1=0.48, ratio_p2=0.50, wing_p2=7),
    Policy("cascade_w4-6_r50_then_w7_r55", "cascade", ratio_p1=0.50, ratio_p2=0.55, wing_p2=7),
    Policy("cascade_w4-6_r48_then_w6_r55", "cascade", ratio_p1=0.48, ratio_p2=0.55, wing_p2=6),
]


def combined_paths(year: int, quarter: int) -> list[Path]:
    stem = f"NIFTY_COMBINED_VOL_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m"
    return [COMBINE_DIR / f"{stem}.parquet", COMBINE_DIR / f"{stem}.csv"]


def load_quarters(quarters: list[tuple[int, int]]) -> pd.DataFrame:
    frames = []
    for year, quarter in quarters:
        path = next((p for p in combined_paths(year, quarter) if p.exists()), None)
        if path is None:
            raise FileNotFoundError(f"Missing {year} Q{quarter}")
        df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, parse_dates=["Datetime"])
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    return out


def dates_to_quarters(dates: list[pd.Timestamp]) -> list[tuple[int, int]]:
    quarters: set[tuple[int, int]] = set()
    for d in dates:
        period = pd.Period(d, freq="M")
        quarters.add((period.year, (period.month - 1) // 3 + 1))
    return sorted(quarters)


def filter_oot_monfri(raw: pd.DataFrame, oot_mon: pd.Timestamp, oot_fri: pd.Timestamp) -> pd.DataFrame:
    start = pd.Timestamp(oot_mon).normalize()
    end = pd.Timestamp(oot_fri).normalize() + pd.Timedelta(hours=23, minutes=59, seconds=59)
    dt = pd.to_datetime(raw["Datetime"])
    return raw.loc[(dt >= start) & (dt <= end) & (dt.dt.weekday < 5)].copy()


def prepare_xy(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, pd.Series]:
    y = pd.to_numeric(df[TARGET_COL], errors="coerce")
    valid = y.notna() & np.isfinite(y)
    df = df.loc[valid].copy()
    y = y.loc[valid].astype(np.float32)
    X = pd.DataFrame(index=df.index)
    for col in feature_cols:
        X[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    return X.astype(np.float32), y


def apply_median_fill(X: pd.DataFrame, medians: dict[str, float]) -> None:
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(medians[col])


def score_week(model_dir: Path, oot_mon: pd.Timestamp, oot_fri: pd.Timestamp) -> pd.DataFrame:
    cache = model_dir / "scored_q90_cascade.parquet"
    if cache.is_file():
        df = pd.read_parquet(cache)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        return df
    pkl = model_dir / "lgbm_q90.pkl"
    with pkl.open("rb") as f:
        artifact = pickle.load(f)
    raw = load_quarters(dates_to_quarters([oot_mon, oot_fri]))
    oot = filter_oot_monfri(raw, oot_mon, oot_fri)
    del raw
    X, y = prepare_xy(oot, artifact["feature_cols"])
    if y.empty:
        return pd.DataFrame()
    apply_median_fill(X, artifact["median_fill"])
    pred = artifact["model"].predict(X, num_iteration=artifact["model"].num_trees())
    scored = oot.loc[y.index].copy()
    scored["pred_q90"] = pred
    scored["actual_rv"] = y.to_numpy()
    scored.to_parquet(cache, index=False)
    return scored


def _try_entry_at_minute(
    entry_idx: int,
    minutes_sorted: list,
    minute_groups: dict,
    price_lookups: dict,
    pred_rv_by_minute: dict,
    vol_row_by_minute: dict,
    trade_date: pd.Timestamp,
    *,
    wing_k: int | None,
    dynamic_wing: bool,
    min_wing_k: int,
    wing_max: int,
    wing_pick: str,
    ratio_max: float,
) -> dict | None:
    minute = minutes_sorted[entry_idx]
    ts = pd.Timestamp(minute)
    pred_rv = pred_rv_by_minute.get(ts)
    vol_row = vol_row_by_minute.get(ts)
    if vol_row is None or pred_rv is None or not np.isfinite(pred_rv):
        return None
    mdf = minute_groups[minute]
    near_exp = core.select_active_near_expiry(mdf, trade_date)
    if near_exp is None:
        return None
    tte_days = float(mdf.loc[mdf["_exp_norm"] == near_exp, "TTE_Minutes"].min() / (24.0 * 60.0))
    if not np.isfinite(tte_days) or tte_days > core.MAX_ACTIVE_EXPIRY_DTE_DAYS:
        return None

    if dynamic_wing:
        k, ratio_at_k, _ = rv.select_wing_offset(
            vol_row, pred_rv, ratio_max=ratio_max, min_wing_k=min_wing_k,
            wing_pick=wing_pick, wing_max=wing_max, minute_df=mdf, near_expiry=near_exp,
        )
    else:
        k = wing_k
        ratio_at_k = rv.rv_iv_ratio_ann(vol_row, pred_rv, int(k), minute_df=mdf, near_expiry=near_exp)

    if k is None or k < min_wing_k:
        return None
    if not rv.rv_passes_at_wing(vol_row, pred_rv, k, ratio_max, minute_df=mdf, near_expiry=near_exp):
        return None

    picked = core._pick_strangle_legs(mdf, -k, k, near_exp)
    if picked is None:
        return None
    pe_row, ce_row, expiry = picked
    ok, _ = core._legs_liquid(pe_row, ce_row)
    if not ok:
        return None

    legs = core._legs_from_rows(pe_row, ce_row)
    _, credit_per_lot = core._sim_pack(legs, num_lots=1)
    if credit_per_lot < core.MIN_ENTRY_CREDIT_RUPEES:
        return None
    num_lots = core.num_lots_from_allocation(credit_per_lot)
    if num_lots <= 0:
        return None
    sim_items, credit = core._sim_pack(legs, num_lots=num_lots)
    sim = core.simulate_strangle_from_entry(entry_idx, sim_items, credit, num_lots, minutes_sorted, price_lookups)
    if sim is None:
        return None
    wiv = rv.wing_iv_at_wing(vol_row, k, minute_df=mdf, near_expiry=near_exp)
    return {
        "trade_date": trade_date.date(),
        "entry_datetime": ts,
        "wing_k": k,
        "phase": "p1",
        "num_lots": int(num_lots),
        "rv_iv_ratio_ann": float(ratio_at_k),
        "pred_q90_rv": float(pred_rv),
        "wing_iv": wiv,
        "actual_rv": float(vol_row.get(TARGET_COL, np.nan)),
        "net_pnl_rupees": float(sim["net_pnl_rupees"]),
        "exit_reason": sim.get("exit_reason"),
    }


def simulate_cascade_day(
    day_df: pd.DataFrame,
    pred_rv_by_minute: dict,
    vol_row_by_minute: dict,
    policy: Policy,
) -> dict | None:
    if day_df.empty:
        return None
    minutes_sorted, minute_groups, price_lookups, entry_indices = rv.build_day_context(day_df)
    if not entry_indices:
        return None
    trade_date = pd.Timestamp(minutes_sorted[0]).normalize()

    if policy.mode == "baseline":
        return rv.simulate_rv_strangle_day(
            day_df, pred_rv_by_minute, vol_row_by_minute,
            wing_k=None, dynamic_wing=True,
            min_wing_k=policy.wing_p1_min, wing_pick=policy.wing_p1_pick,
            ratio_max=policy.ratio_p1, wing_max=policy.wing_p1_max,
        )

    if policy.mode == "fixed":
        return rv.simulate_rv_strangle_day(
            day_df, pred_rv_by_minute, vol_row_by_minute,
            wing_k=policy.wing_fixed, dynamic_wing=False,
            min_wing_k=policy.wing_p1_min, ratio_max=policy.ratio_p1,
        )

    # cascade: phase 1 w4-6 strict, then phase 2 wider wing relaxed
    for entry_idx in entry_indices:
        res = _try_entry_at_minute(
            entry_idx, minutes_sorted, minute_groups, price_lookups,
            pred_rv_by_minute, vol_row_by_minute, trade_date,
            wing_k=None, dynamic_wing=True,
            min_wing_k=policy.wing_p1_min, wing_max=policy.wing_p1_max,
            wing_pick=policy.wing_p1_pick, ratio_max=policy.ratio_p1,
        )
        if res is not None:
            res["phase"] = "p1"
            return res

    ratio_p2 = policy.ratio_p2 if policy.ratio_p2 is not None else policy.ratio_p1
    wing_p2 = policy.wing_p2 if policy.wing_p2 is not None else 7
    for entry_idx in entry_indices:
        res = _try_entry_at_minute(
            entry_idx, minutes_sorted, minute_groups, price_lookups,
            pred_rv_by_minute, vol_row_by_minute, trade_date,
            wing_k=wing_p2, dynamic_wing=False,
            min_wing_k=wing_p2, wing_max=wing_p2,
            wing_pick="fixed", ratio_max=ratio_p2,
        )
        if res is not None:
            res["phase"] = "p2"
            return res
    return None


def run_all_policies_on_scored(policies: list[Policy], scored: pd.DataFrame, features_dir: Path) -> pd.DataFrame:
    pred_rv_by_minute = {pd.Timestamp(r["Datetime"]): float(r["pred_q90"]) for _, r in scored.iterrows()}
    vol_row_by_minute = {pd.Timestamp(r["Datetime"]): r for _, r in scored.iterrows()}
    out_rows: list[dict] = []
    for trade_date in sorted(scored["Datetime"].dt.normalize().unique()):
        day_opts = rv.load_option_day(features_dir, pd.Timestamp(trade_date))
        td = pd.Timestamp(trade_date).date()
        if day_opts.empty:
            for policy in policies:
                out_rows.append({"trade_date": td, "traded": False, "policy": policy.name})
            continue
        for policy in policies:
            res = simulate_cascade_day(day_opts, pred_rv_by_minute, vol_row_by_minute, policy)
            if res is None:
                out_rows.append({"trade_date": td, "traded": False, "policy": policy.name})
            else:
                out_rows.append({"traded": True, "policy": policy.name, **res})
    return pd.DataFrame(out_rows)


def summarize(df: pd.DataFrame, label: str) -> dict:
    n_sess = len(df)
    traded = df.loc[df["traded"] == True]
    n = len(traded)
    wins = (traded["net_pnl_rupees"] > 0).sum() if n else 0
    pnl = traded["net_pnl_rupees"].sum() if n else 0.0
    p2 = traded.loc[traded.get("phase", "") == "p2"] if "phase" in traded.columns else traded.iloc[0:0]
    return {
        "policy": label,
        "session_days": n_sess,
        "days_traded": n,
        "trade_rate_pct": 100.0 * n / n_sess if n_sess else 0,
        "win_rate_pct": 100.0 * wins / n if n else 0,
        "total_pnl": pnl,
        "avg_pnl": pnl / n if n else 0,
        "p2_trades": len(p2),
        "p2_wr": 100.0 * (p2["net_pnl_rupees"] > 0).mean() if len(p2) else np.nan,
        "p2_pnl": p2["net_pnl_rupees"].sum() if len(p2) else 0,
        "avg_ratio": traded["rv_iv_ratio_ann"].mean() if n and "rv_iv_ratio_ann" in traded.columns else np.nan,
        "avg_wing": traded["wing_k"].mean() if n and "wing_k" in traded.columns else np.nan,
    }


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--from", dest="from_date", default="2024-06-01")
    parser.add_argument("--to", dest="to_date", default="2026-04-20")
    parser.add_argument("--max-weeks", type=int, default=0, help="0 = all")
    args = parser.parse_args()

    index = pd.read_csv(INDEX_PATH, parse_dates=["oot_monday", "oot_friday"])
    index = index.loc[
        (index["oot_monday"] >= pd.Timestamp(args.from_date))
        & (index["oot_monday"] <= pd.Timestamp(args.to_date))
    ]
    if args.max_weeks > 0:
        index = index.head(args.max_weeks)

    print(f"Weeks to simulate: {len(index)} ({args.from_date} to {args.to_date})")
    all_trades: list[pd.DataFrame] = []

    for i, row in index.iterrows():
        model_dir = Path(row["model_dir"])
        oot_mon, oot_fri = row["oot_monday"], row["oot_friday"]
        print(f"  [{row['step']}] {row['model_folder']} ...", flush=True)
        try:
            scored = score_week(model_dir, oot_mon, oot_fri)
        except Exception as e:
            print(f"    SKIP score: {e}")
            continue
        if scored.empty:
            continue
        t = run_all_policies_on_scored(POLICIES, scored, FEATURES_DIR)
        t["oot_monday"] = oot_mon
        t["period"] = "post" if oot_mon >= CUTOFF else "pre"
        all_trades.append(t)
        gc.collect()

    if not all_trades:
        print("No trades simulated")
        return

    full = pd.concat(all_trades, ignore_index=True)
    print("\n=== POST-JUNE 2024 (and full sample) POLICY COMPARISON ===\n")
    rows = []
    for policy in POLICIES:
        sub = full.loc[(full["policy"] == policy.name) & (full["period"] == "post")]
        rows.append(summarize(sub, policy.name))
    comp = pd.DataFrame(rows).sort_values("total_pnl", ascending=False)
    print(comp.to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    print("\n=== PRE-JUN 2024 (reference) ===")
    rows_pre = []
    for policy in POLICIES:
        sub = full.loc[(full["policy"] == policy.name) & (full["period"] == "pre")]
        if len(sub):
            rows_pre.append(summarize(sub, policy.name))
    if rows_pre:
        print(pd.DataFrame(rows_pre).sort_values("total_pnl", ascending=False).to_string(index=False, float_format=lambda x: f"{x:,.2f}"))

    # wing x ratio bucket on post-June baseline trades
    base = full.loc[(full["policy"] == "baseline_median_w4-6_r55") & (full["period"] == "post") & (full["traded"] == True)]
    if len(base):
        print("\n=== POST-JUN baseline: win rate by wing and ratio bucket ===")
        base = base.copy()
        base["ratio_bucket"] = pd.cut(base["rv_iv_ratio_ann"], bins=[0, 0.45, 0.50, 0.55], labels=["<0.45", "0.45-0.50", "0.50-0.55"])
        g = base.groupby(["wing_k", "ratio_bucket"], observed=True).agg(
            n=("net_pnl_rupees", "count"), wr=("net_pnl_rupees", lambda s: 100 * (s > 0).mean()), pnl=("net_pnl_rupees", "sum")
        )
        print(g.to_string())

    # cascade phase breakdown
    for pname in [p.name for p in POLICIES if p.mode == "cascade"]:
        sub = full.loc[(full["policy"] == pname) & (full["period"] == "post") & (full["traded"] == True)]
        if sub.empty:
            continue
        p1 = sub.loc[sub["phase"] == "p1"]
        p2 = sub.loc[sub["phase"] == "p2"]
        print(f"\n{pname} post-Jun phase split:")
        print(f"  phase1: n={len(p1)} wr={100*(p1['net_pnl_rupees']>0).mean():.1f}% pnl={p1['net_pnl_rupees'].sum():,.0f}")
        print(f"  phase2: n={len(p2)} wr={100*(p2['net_pnl_rupees']>0).mean():.1f}% pnl={p2['net_pnl_rupees'].sum():,.0f}")


if __name__ == "__main__":
    main()
