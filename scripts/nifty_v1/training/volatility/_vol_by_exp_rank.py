"""Volume / OI by exp_rank for Jan months."""
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import baseline_940_w7_sim as core

FEATURES = REPO / "data" / "features" / "v1" / "nifty"
ENTRY_TIME, ENTRY_LAST = dt_time(9, 40), dt_time(13, 0)
LABELS = {0: "nearest", 1: "next", 2: "next_to_next"}


def load_jan(year: int) -> pd.DataFrame:
    path = core.processed_option_path(FEATURES, year)
    start = pd.Timestamp(year=year, month=1, day=1)
    end = pd.Timestamp(year=year, month=2, day=1)
    cols = [
        "Datetime",
        "CE_PE",
        "ExpiryDate",
        "StrikePrice",
        "Option_Close",
        "Volume",
        "OpenInterest",
        "Spot_Close",
        "Spot_Close_Rounded",
        "TimeToExpiry",
    ]
    df = pd.read_parquet(
        path,
        engine="pyarrow",
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=cols,
    )
    df = core._normalize_option_df(df)
    df = core.add_atm_offset(df)
    t = df["Datetime"].dt.time
    df = df.loc[(t >= ENTRY_TIME) & (t <= ENTRY_LAST)].copy()
    off = df["ATM_Offset"].abs()
    df = df.loc[off.between(4, 12)].copy()
    pairs = (
        df[["Datetime", "ExpiryDate"]]
        .drop_duplicates()
        .sort_values(["Datetime", "ExpiryDate"])
    )
    pairs["exp_rank"] = pairs.groupby("Datetime", sort=False).cumcount().astype(np.int8)
    df = df.merge(pairs, on=["Datetime", "ExpiryDate"], how="inner")
    df = df.loc[df["exp_rank"] <= 2].copy()
    df["Volume"] = pd.to_numeric(df["Volume"], errors="coerce").fillna(0)
    df["OpenInterest"] = pd.to_numeric(df["OpenInterest"], errors="coerce").fillna(0)
    return df


def main() -> None:
    rows = []
    for year in (2024, 2025, 2026):
        df = load_jan(year)
        for rank in (0, 1, 2):
            sub = df.loc[df["exp_rank"] == rank].copy()
            sub["td"] = sub["Datetime"].dt.normalize()
            daily_vol = sub.groupby("td")["Volume"].sum()
            oi = (
                sub.groupby(["td", "ExpiryDate", "StrikePrice", "Option_Type"])[
                    "OpenInterest"
                ]
                .max()
                .reset_index()
            )
            daily_oi = oi.groupby("td")["OpenInterest"].sum()
            rows.append(
                {
                    "year": year,
                    "expiry": LABELS[rank],
                    "sum_volume": int(sub["Volume"].sum()),
                    "median_daily_volume": int(daily_vol.median()) if len(daily_vol) else 0,
                    "mean_daily_volume": int(daily_vol.mean()) if len(daily_vol) else 0,
                    "median_daily_OI": int(daily_oi.median()) if len(daily_oi) else 0,
                    "mean_daily_OI": int(daily_oi.mean()) if len(daily_oi) else 0,
                }
            )
    out = pd.DataFrame(rows)
    out["vol_share_pct"] = (
        out.groupby("year")["sum_volume"].transform(lambda s: 100 * s / s.sum()).round(1)
    )
    print(out.to_string(index=False))
    print()
    for y in (2024, 2025, 2026):
        s = out.loc[out["year"] == y].set_index("expiry")
        n = s.loc["nearest", "sum_volume"]
        print(
            f"{y}: next/nearest={s.loc['next', 'sum_volume'] / n:.2f}x | "
            f"n2n/nearest={s.loc['next_to_next', 'sum_volume'] / n:.2f}x | "
            f"OI next/nearest={s.loc['next', 'median_daily_OI'] / max(s.loc['nearest', 'median_daily_OI'], 1):.2f}x | "
            f"OI n2n/nearest={s.loc['next_to_next', 'median_daily_OI'] / max(s.loc['nearest', 'median_daily_OI'], 1):.2f}x"
        )


if __name__ == "__main__":
    main()
