"""Confirm duplicate Datetime/strike/expiry/side bars with different Close drive greek diffs."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

PROCESSED = REPO / "data/features/v1/nifty/NIFTY_OPTION_PROCESSED_2026.parquet"
RAW = REPO / "data/raw_data/nifty/NIFTY_OPTION_2026.parquet"


def show_proc(ts: str, strike: int, exp: str, side: str = "PE") -> None:
    df = pq.read_table(
        str(PROCESSED),
        columns=[
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Spot_Close",
            "IV",
            "Vega",
        ],
        filters=[
            ("Datetime", "==", pd.Timestamp(ts)),
            ("StrikePrice", "==", strike),
        ],
    ).to_pandas()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df = df.loc[
        (df["CE_PE"] == side) & (df["ExpiryDate"] == pd.Timestamp(exp).normalize())
    ]
    print(f"\nPROCESSED {ts} {side} K={strike} exp={exp}: n={len(df)}")
    print(df.to_string(index=False))
    if len(df) > 1:
        print("  -> DUPLICATE key with different Option_Close:", df["Option_Close"].tolist())


def show_raw(ts: str, strike: int, exp: str, side: str = "PE") -> None:
    # raw uses CE/PE
    df = pq.read_table(
        str(RAW),
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open", "High", "Low", "Close"],
        filters=[
            ("Datetime", "==", pd.Timestamp(ts)),
            ("StrikePrice", "==", strike),
        ],
    ).to_pandas()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE/PE"] = df["CE/PE"].astype(str).str.upper().str.replace("CE/PE", "").str.strip()
    # normalize values like 'PE' / 'P'
    df["side"] = df["CE/PE"].astype(str).str.upper()
    df = df.loc[
        (df["side"].str.contains(side)) & (df["ExpiryDate"] == pd.Timestamp(exp).normalize())
    ]
    print(f"\nRAW {ts} {side} K={strike} exp={exp}: n={len(df)}")
    print(df.to_string(index=False))
    if len(df) > 1:
        print("  -> DUPLICATE key with different Close:", df["Close"].tolist())


def dup_rate_processed_day(day: str) -> None:
    df = pq.read_table(
        str(PROCESSED),
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close"],
        filters=[
            ("Datetime", ">=", pd.Timestamp(day)),
            ("Datetime", "<", pd.Timestamp(day) + pd.Timedelta(days=1)),
        ],
    ).to_pandas()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    key = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"]
    vc = df.groupby(key, sort=False).size().reset_index(name="n")
    dups = vc.loc[vc["n"] > 1]
    print(f"\n{day} processed: rows={len(df):,} unique keys={len(vc):,} dup keys={len(dups):,}")
    if len(dups):
        # how often closes differ within dup key
        m = df.merge(dups[key], on=key)
        nunique_close = m.groupby(key)["Option_Close"].nunique()
        print(
            f"  dup keys with >1 distinct Option_Close: "
            f"{int((nunique_close > 1).sum()):,} / {len(dups):,}"
        )
        print("  sample dup keys:")
        print(dups.head(8).to_string(index=False))


def main() -> None:
    cases = [
        ("2026-03-24 15:15:00", 23300, "2026-04-07"),
        ("2026-03-25 10:04:00", 23150, "2026-04-07"),
        ("2026-03-25 13:30:00", 23150, "2026-04-07"),
    ]
    for ts, k, exp in cases:
        show_proc(ts, k, exp)
        show_raw(ts, k, exp)

    dup_rate_processed_day("2026-03-24")
    dup_rate_processed_day("2026-03-25")

    # How combine dedups: keep last
    print("\nIf drop_duplicates(keep='last') on processed at 15:15 PE 23300:")
    df = pq.read_table(
        str(PROCESSED),
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "IV", "Vega"],
        filters=[
            ("Datetime", "==", pd.Timestamp("2026-03-24 15:15:00")),
            ("StrikePrice", "==", 23300),
        ],
    ).to_pandas()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df = df.loc[
        (df["CE_PE"] == "PE") & (df["ExpiryDate"] == pd.Timestamp("2026-04-07"))
    ].reset_index(drop=True)
    print("order in file:")
    print(df.to_string())
    last = df.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")
    first = df.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="first")
    print("keep=first Close/IV/Vega:", first[["Option_Close", "IV", "Vega"]].iloc[0].to_dict())
    print("keep=last  Close/IV/Vega:", last[["Option_Close", "IV", "Vega"]].iloc[0].to_dict())
    print("OLD cache matched keep=first; NEW combine matched keep=last")


if __name__ == "__main__":
    main()
