"""PE/CE premium distribution by expiry rank for Jan 2024/2025/2026."""
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import baseline_940_w7_sim as core

FEATURES_DIR = REPO / "data" / "features" / "v1" / "nifty"
ENTRY_TIME = dt_time(9, 40)
ENTRY_LAST = dt_time(13, 0)
WING_MIN = 4
WING_MAX = 12
EXP_RANK_LABELS = {0: "nearest", 1: "next", 2: "next_to_next"}

MONTHS = [
    (2024, "Jan 2024"),
    (2025, "Jan 2025"),
    (2026, "Jan 2026"),
]


def load_january(year: int) -> pd.DataFrame:
    path = core.processed_option_path(FEATURES_DIR, year)
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year, month=2, day=1)
    cols = [
        "Datetime", "CE_PE", "ExpiryDate", "StrikePrice", "Option_Close",
        "Spot_Close", "Spot_Close_Rounded", "TimeToExpiry",
    ]
    df = pd.read_parquet(
        path,
        engine="pyarrow",
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=cols,
    )
    if df.empty:
        return df
    df = core._normalize_option_df(df)
    df = core.add_atm_offset(df)
    df["Option_Type"] = df["Option_Type"].astype(str).str.upper()
    t = df["Datetime"].dt.time
    df = df.loc[(t >= ENTRY_TIME) & (t <= ENTRY_LAST)].copy()
    off = df["ATM_Offset"].abs()
    df = df.loc[off.between(WING_MIN, WING_MAX, inclusive="both")].copy()
    df["wing_k"] = off.astype(int)
    pairs = (
        df[["Datetime", "ExpiryDate"]]
        .drop_duplicates()
        .sort_values(["Datetime", "ExpiryDate"])
    )
    pairs["exp_rank"] = pairs.groupby("Datetime", sort=False).cumcount().astype(np.int8)
    df = df.merge(pairs, on=["Datetime", "ExpiryDate"], how="inner")
    df = df.loc[df["exp_rank"] <= 2].copy()
    df["premium"] = df["Option_Close"].astype(float)
    df = df.loc[np.isfinite(df["premium"]) & (df["premium"] > 0)]
    return df


def pct_row(s: pd.Series) -> dict:
    q = s.quantile([0.05, 0.25, 0.50, 0.75, 0.95])
    return {
        "n": int(s.count()),
        "mean": round(float(s.mean()), 2),
        "std": round(float(s.std()), 2),
        "min": round(float(s.min()), 2),
        "p05": round(float(q.loc[0.05]), 2),
        "p25": round(float(q.loc[0.25]), 2),
        "p50": round(float(q.loc[0.50]), 2),
        "p75": round(float(q.loc[0.75]), 2),
        "p95": round(float(q.loc[0.95]), 2),
        "max": round(float(s.max()), 2),
    }


def summarize(df: pd.DataFrame, month_label: str) -> pd.DataFrame:
    rows = []
    for rank in (0, 1, 2):
        for leg in ("PE", "CE"):
            sub = df.loc[(df["exp_rank"] == rank) & (df["Option_Type"] == leg), "premium"]
            if sub.empty:
                continue
            row = pct_row(sub)
            row.update(
                {
                    "month": month_label,
                    "exp_rank": rank,
                    "expiry": EXP_RANK_LABELS[rank],
                    "leg": leg,
                }
            )
            rows.append(row)
    return pd.DataFrame(rows)


def by_wing_median(df: pd.DataFrame, month_label: str) -> pd.DataFrame:
    g = (
        df.groupby(["exp_rank", "Option_Type", "wing_k"], observed=True)["premium"]
        .median()
        .reset_index()
    )
    g["month"] = month_label
    g["expiry"] = g["exp_rank"].map(EXP_RANK_LABELS)
    g = g.rename(columns={"Option_Type": "leg", "premium": "median_premium"})
    return g


def main() -> None:
    all_summaries: list[pd.DataFrame] = []
    all_wing: list[pd.DataFrame] = []
    for year, label in MONTHS:
        print(f"Loading {label}...")
        df = load_january(year)
        print(f"  rows: {len(df):,}")
        all_summaries.append(summarize(df, label))
        all_wing.append(by_wing_median(df, label))

    summary = pd.concat(all_summaries, ignore_index=True)
    wing = pd.concat(all_wing, ignore_index=True)

    out_dir = Path(__file__).parent
    summary_path = out_dir / "premium_dist_jan2024_2026_by_exp_rank.csv"
    wing_path = out_dir / "premium_dist_jan2024_2026_by_exp_rank_wing_median.csv"
    summary.to_csv(summary_path, index=False)
    wing.to_csv(wing_path, index=False)

    print("\n=== Premium distribution (₹, Option_Close mid) | entry 09:40-13:00 | wings k=4..12 ===\n")
    show_cols = [
        "month",
        "expiry",
        "leg",
        "n",
        "mean",
        "p05",
        "p25",
        "p50",
        "p75",
        "p95",
        "max",
    ]
    for month in summary["month"].unique():
        print(f"\n--- {month} ---")
        print(
            summary.loc[summary["month"] == month, show_cols].to_string(index=False)
        )

    print("\n\n=== Median premium by wing k (selected) ===")
    for month in wing["month"].unique():
        print(f"\n--- {month} ---")
        w = wing.loc[wing["month"] == month]
        piv_pe = w.loc[w["leg"] == "PE"].pivot_table(
            index="wing_k", columns=["expiry"], values="median_premium", aggfunc="first"
        )
        piv_ce = w.loc[w["leg"] == "CE"].pivot_table(
            index="wing_k", columns=["expiry"], values="median_premium", aggfunc="first"
        )
        print("PE:")
        print(piv_pe.round(2).to_string())
        print("CE:")
        print(piv_ce.round(2).to_string())

    print(f"\nSaved: {summary_path}")
    print(f"Saved: {wing_path}")


if __name__ == "__main__":
    main()
