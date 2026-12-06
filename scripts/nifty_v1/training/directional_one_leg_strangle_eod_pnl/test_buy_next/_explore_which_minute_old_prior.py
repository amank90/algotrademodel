"""Find which prior-day minute the OLD prior_eod greeks came from; inspect 15:15 inputs."""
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

MAIN_CACHE = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
    / "_cache_joined_buy_next_0945_1400_f32.parquet"
)
TEST_CACHE = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
    / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"
)
PROCESSED = REPO / "data/features/v1/nifty/NIFTY_OPTION_PROCESSED_2026.parquet"
RAW = REPO / "data/raw_data/nifty/NIFTY_OPTION_2026.parquet"
SPOT_CANDS = list((REPO / "data").rglob("*NIFTY*SPOT*2026*")) + list(
    (REPO / "data").rglob("*nifty*spot*1m*")
)

KEY = ["Datetime", "side", "wing_k"]
PRIOR = pd.Timestamp("2026-03-24")
EOD = PRIOR + pd.Timedelta(hours=15, minutes=15)


def read_cache(path: Path) -> pd.DataFrame:
    cols = [
        "Datetime",
        "side",
        "wing_k",
        "strike",
        "ExpiryDate",
        "iv",
        "vega",
        "d_iv_prior_eod",
        "d_vega_prior_eod",
    ]
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    cols = [c for c in cols if c in names]
    df = pq.read_table(
        str(path),
        columns=cols,
        filters=[
            ("Datetime", ">=", pd.Timestamp("2026-03-25")),
            ("Datetime", "<", pd.Timestamp("2026-03-26")),
        ],
    ).to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["side"] = df["side"].astype(str)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
    df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    return df


def main() -> None:
    print("spot candidates:", [str(p) for p in SPOT_CANDS[:10]])
    old = read_cache(MAIN_CACHE)
    new = read_cache(TEST_CACHE)
    j = old.merge(new, on=KEY, suffixes=("_old", "_new"))
    j["prior_vega_old"] = j["vega_old"] - j["d_vega_prior_eod_old"]
    j["prior_vega_new"] = j["vega_new"] - j["d_vega_prior_eod_new"]
    j["prior_iv_old"] = j["iv_old"] - j["d_iv_prior_eod_old"]
    j["prior_iv_new"] = j["iv_new"] - j["d_iv_prior_eod_new"]
    ne = ~np.isclose(j["prior_vega_old"], j["prior_vega_new"], equal_nan=True)
    d = j.loc[ne].drop_duplicates(["side", "wing_k", "strike_old", "ExpiryDate_old"])
    print("unique diff contracts", len(d))

    # load full prior day for strike 23300 PE
    strike = 23300.0
    exp = pd.Timestamp("2026-04-07")  # from earlier; confirm from d
    print(d[["side", "wing_k", "strike_old", "ExpiryDate_old", "prior_vega_old", "prior_vega_new", "prior_iv_old", "prior_iv_new"]].to_string(index=False))
    exp = pd.Timestamp(d["ExpiryDate_old"].iloc[0]).normalize()
    side = str(d["side"].iloc[0]).upper()
    prior_vega_old = float(d["prior_vega_old"].iloc[0])
    prior_iv_old = float(d["prior_iv_old"].iloc[0])
    prior_vega_new = float(d["prior_vega_new"].iloc[0])
    prior_iv_new = float(d["prior_iv_new"].iloc[0])

    proc = pq.read_table(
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
            "Delta",
            "Gamma",
        ],
        filters=[
            ("Datetime", ">=", PRIOR),
            ("Datetime", "<", PRIOR + pd.Timedelta(days=1)),
            ("StrikePrice", "==", int(strike)),
        ],
    ).to_pandas()
    proc["Datetime"] = pd.to_datetime(proc["Datetime"])
    proc["ExpiryDate"] = pd.to_datetime(proc["ExpiryDate"]).dt.normalize()
    proc["CE_PE"] = proc["CE_PE"].astype(str).str.upper()
    sub = proc.loc[(proc["CE_PE"] == side) & (proc["ExpiryDate"] == exp)].sort_values("Datetime")
    print(f"\nprocessed bars {side} K={strike} exp={exp.date()}: {len(sub)}")

    # minutes matching old vega / old iv
    vega_hit = sub.loc[np.isclose(sub["Vega"].to_numpy(dtype=float), prior_vega_old, rtol=1e-5, atol=1e-3)]
    iv_hit = sub.loc[np.isclose(sub["IV"].to_numpy(dtype=float), prior_iv_old, rtol=1e-5, atol=1e-5)]
    print(f"minutes matching old prior_vega: {len(vega_hit)}")
    if len(vega_hit):
        print(vega_hit[["Datetime", "Option_Close", "Spot_Close", "IV", "Vega"]].to_string(index=False))
    print(f"minutes matching old prior_iv: {len(iv_hit)}")
    if len(iv_hit):
        print(iv_hit[["Datetime", "Option_Close", "Spot_Close", "IV", "Vega"]].to_string(index=False))

    eod = sub.loc[sub["Datetime"] == EOD]
    print("\nCURRENT processed at 15:15:")
    print(eod[["Datetime", "Option_Close", "Spot_Close", "IV", "Vega", "Delta", "Gamma"]].to_string(index=False))
    print(
        f"new prior matches 15:15? iv={np.isclose(prior_iv_new, float(eod['IV'].iloc[0]))} "
        f"vega={np.isclose(prior_vega_new, float(eod['Vega'].iloc[0]))}"
    )

    # Compare option/spot path around EOD vs matched old minute
    if len(vega_hit):
        old_ts = pd.Timestamp(vega_hit["Datetime"].iloc[0])
        print(f"\nOld snapshot appears to have used prior_eod = {old_ts} (not {EOD})")
        # show nearby bars
        near = sub.loc[
            (sub["Datetime"] >= old_ts - pd.Timedelta(minutes=5))
            & (sub["Datetime"] <= EOD + pd.Timedelta(minutes=2))
        ]
        print("\nBars from old-matched minute through 15:15:")
        print(near[["Datetime", "Option_Close", "Spot_Close", "IV", "Vega"]].to_string(index=False))

    # Raw schema / CEPE column name
    raw_schema = pq.ParquetFile(str(RAW)).schema_arrow.names
    print("\nraw schema sample:", raw_schema[:30])
    # guess side column
    side_col = next((c for c in raw_schema if c.upper() in ("CE_PE", "OPTION_TYPE", "TYPE", "CEPE")), None)
    close_col = next((c for c in raw_schema if c in ("Option_Close", "Close", "close")), None)
    print("side_col", side_col, "close_col", close_col)

    # For same-day level diffs at 23150
    print("\n=== Same-day level diff contracts vs current processed ===")
    for ts, k in [(pd.Timestamp("2026-03-25 10:04:00"), 23150), (pd.Timestamp("2026-03-25 13:30:00"), 23150)]:
        hit = pq.read_table(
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
                ("Datetime", "==", ts),
                ("StrikePrice", "==", k),
            ],
        ).to_pandas()
        if hit.empty:
            print(ts, "K", k, "NO processed row")
            continue
        hit["CE_PE"] = hit["CE_PE"].astype(str).str.upper()
        hit = hit.loc[hit["CE_PE"] == "PE"]
        print(ts, "processed rows", len(hit))
        print(hit.to_string(index=False))
        # compare to caches
        row_old = old.loc[(old["Datetime"] == ts) & (old["side"] == "PE") & (old["strike"] == float(k))]
        row_new = new.loc[(new["Datetime"] == ts) & (new["side"] == "PE") & (new["strike"] == float(k))]
        print("cache old iv/vega:", row_old[["wing_k", "iv", "vega"]].to_string(index=False) if len(row_old) else None)
        print("cache new iv/vega:", row_new[["wing_k", "iv", "vega"]].to_string(index=False) if len(row_new) else None)
        if len(hit) and len(row_old) and len(row_new):
            piv = float(hit["IV"].iloc[0])
            print(
                f"  |old-proc|iv={abs(float(row_old['iv'].iloc[0])-piv):.6g} "
                f"|new-proc|iv={abs(float(row_new['iv'].iloc[0])-piv):.6g}"
            )


if __name__ == "__main__":
    main()
