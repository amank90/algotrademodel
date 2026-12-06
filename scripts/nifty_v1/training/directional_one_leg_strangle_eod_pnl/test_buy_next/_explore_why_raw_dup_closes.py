"""Why does raw NIFTY_OPTION have two closes for the same minute key?"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

RAW = REPO / "data/raw_data/nifty/NIFTY_OPTION_2026.parquet"


def load_day(day: str) -> pd.DataFrame:
    schema = pq.ParquetFile(str(RAW)).schema_arrow.names
    print("RAW schema:", schema)
    cols = list(schema)
    df = pq.read_table(
        str(RAW),
        columns=cols,
        filters=[
            ("Datetime", ">=", pd.Timestamp(day)),
            ("Datetime", "<", pd.Timestamp(day) + pd.Timedelta(days=1)),
        ],
    ).to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    side = "CE/PE" if "CE/PE" in df.columns else "CE_PE"
    df["side"] = df[side].astype(str).str.upper().str.strip()
    return df


def main() -> None:
    day = "2026-03-24"
    df = load_day(day)
    key = ["Datetime", "ExpiryDate", "StrikePrice", "side"]

    # Focus example
    ex = df.loc[
        (df["Datetime"] == pd.Timestamp("2026-03-24 15:15:00"))
        & (df["StrikePrice"] == 23300)
        & (df["ExpiryDate"] == pd.Timestamp("2026-04-07"))
        & (df["side"] == "PE")
    ].copy()
    print("\n=== Example duplicate rows (full) ===")
    print(ex.to_string(index=False))
    print("\ncolumn-wise equal?")
    if len(ex) == 2:
        a, b = ex.iloc[0], ex.iloc[1]
        for c in ex.columns:
            va, vb = a[c], b[c]
            same = va == vb if not (pd.isna(va) and pd.isna(vb)) else True
            if not same:
                print(f"  DIFF {c}: {va!r} vs {vb!r}")

    # Global dup stats for the day
    vc = df.groupby(key, sort=False).size().reset_index(name="n")
    dups = vc.loc[vc["n"] > 1]
    print(f"\n{day}: rows={len(df):,} unique keys={len(vc):,} dup_keys={len(dups):,}")
    print("dup multiplicity:\n", dups["n"].value_counts().to_string())

    m = df.merge(dups[key], on=key)
    # Within each dup key, compare OHLC
    def agg(g: pd.DataFrame) -> pd.Series:
        return pd.Series(
            {
                "n": len(g),
                "nuniq_open": g["Open"].nunique(dropna=False),
                "nuniq_high": g["High"].nunique(dropna=False),
                "nuniq_low": g["Low"].nunique(dropna=False),
                "nuniq_close": g["Close"].nunique(dropna=False),
                "nuniq_vol": g["Volume"].nunique(dropna=False) if "Volume" in g else np.nan,
                "nuniq_oi": g["OpenInterest"].nunique(dropna=False) if "OpenInterest" in g else np.nan,
                "open_list": list(g["Open"].values),
                "high_list": list(g["High"].values),
                "low_list": list(g["Low"].values),
                "close_list": list(g["Close"].values),
                "vol_list": list(g["Volume"].values) if "Volume" in g else None,
                "oi_list": list(g["OpenInterest"].values) if "OpenInterest" in g else None,
            }
        )

    stats = m.groupby(key, sort=False).apply(agg, include_groups=False).reset_index()
    print("\nAmong dup keys:")
    for c in ["nuniq_open", "nuniq_high", "nuniq_low", "nuniq_close", "nuniq_vol", "nuniq_oi"]:
        if c in stats.columns:
            print(f"  {c}>1: {int((stats[c] > 1).sum())} / {len(stats)}")

    # Patterns: is 2nd bar a revision of 1st?
    # e.g. 2nd.Open == 1st.Close, or 2nd nested in 1st range, etc.
    rows = []
    for _, g in m.groupby(key, sort=False):
        if len(g) != 2:
            continue
        r0, r1 = g.iloc[0], g.iloc[1]
        rows.append(
            {
                "Datetime": r0["Datetime"],
                "close0": float(r0["Close"]),
                "close1": float(r1["Close"]),
                "open0": float(r0["Open"]),
                "open1": float(r1["Open"]),
                "high0": float(r0["High"]),
                "high1": float(r1["High"]),
                "low0": float(r0["Low"]),
                "low1": float(r1["Low"]),
                "vol0": float(r0["Volume"]) if "Volume" in g else np.nan,
                "vol1": float(r1["Volume"]) if "Volume" in g else np.nan,
                "oi0": float(r0["OpenInterest"]) if "OpenInterest" in g else np.nan,
                "oi1": float(r1["OpenInterest"]) if "OpenInterest" in g else np.nan,
                "abs_dclose": abs(float(r0["Close"]) - float(r1["Close"])),
                "second_open_eq_first_close": float(r1["Open"]) == float(r0["Close"]),
                "second_open_eq_first_open": float(r1["Open"]) == float(r0["Open"]),
                "identical_ohlc": (
                    float(r0["Open"]) == float(r1["Open"])
                    and float(r0["High"]) == float(r1["High"])
                    and float(r0["Low"]) == float(r1["Low"])
                    and float(r0["Close"]) == float(r1["Close"])
                ),
                "only_close_differs": (
                    float(r0["Open"]) == float(r1["Open"])
                    and float(r0["High"]) == float(r1["High"])
                    and float(r0["Low"]) == float(r1["Low"])
                    and float(r0["Close"]) != float(r1["Close"])
                ),
            }
        )
    pat = pd.DataFrame(rows)
    print(f"\n2-row dup keys analyzed: {len(pat)}")
    if len(pat):
        print(
            " identical_ohlc:",
            int(pat["identical_ohlc"].sum()),
            " only_close_differs:",
            int(pat["only_close_differs"].sum()),
            " second_open_eq_first_close:",
            int(pat["second_open_eq_first_close"].sum()),
            " second_open_eq_first_open:",
            int(pat["second_open_eq_first_open"].sum()),
        )
        print(
            " close equal:",
            int((pat["close0"] == pat["close1"]).sum()),
            " mean|dclose|:",
            float(pat["abs_dclose"].mean()),
            " max|dclose|:",
            float(pat["abs_dclose"].max()),
        )
        print(
            " vol equal:",
            int((pat["vol0"] == pat["vol1"]).sum()),
            " oi equal:",
            int((pat["oi0"] == pat["oi1"]).sum()),
        )
        print("\nSample differing dups:")
        print(
            pat.loc[pat["abs_dclose"] > 0]
            .sort_values("abs_dclose", ascending=False)
            .head(12)[
                [
                    "Datetime",
                    "open0",
                    "high0",
                    "low0",
                    "close0",
                    "vol0",
                    "open1",
                    "high1",
                    "low1",
                    "close1",
                    "vol1",
                    "second_open_eq_first_close",
                ]
            ]
            .to_string(index=False)
        )

    # Time-of-day concentration of dups
    if len(dups):
        dd = dups.copy()
        dd["hm"] = pd.to_datetime(dd["Datetime"]).dt.strftime("%H:%M")
        print("\nDup keys by clock (top 15):")
        print(dd["hm"].value_counts().head(15).to_string())

    # Search ingestion scripts for hints
    print("\n=== Look for fetch/append logic mentions ===")


if __name__ == "__main__":
    main()
