"""Read-only: was old greek snapshot wrong, or did underlying option/spot inputs change?

We no longer have the pre-Nov-10 processed file. We DO have:
- main joined cache (Nov 3) = old feature values
- current combine (Nov 13) / jun_jul cache = new feature values
- current NIFTY_OPTION_PROCESSED_2026 (Nov 10)
- current raw NIFTY_OPTION_2026 (Nov 8)

Strategy:
1. On 2026-03-25 rows where d_*_prior_eod differs, recover implied prior-EOD levels
   from both caches: prior = now - d_prior_eod
2. Identify the prior_eod timestamp used by combine (prior trade date + EOD_MIN)
3. Look up that exact option contract in CURRENT processed tape
4. See whether current processed matches NEW (combine) or OLD (main cache)
5. Also compare Option_Close / Spot used for IV — if prices identical, IV solver
   difference; if prices differ, raw/processed refresh changed inputs
"""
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
COMBINE = (
    REPO
    / "data/features/v1/nifty/combine_data_one_leg_directional_eod_0945_1400_next_nearest"
    / "NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_2026_Q1_1m.parquet"
)
PROCESSED = REPO / "data/features/v1/nifty/NIFTY_OPTION_PROCESSED_2026.parquet"
RAW = REPO / "data/raw_data/nifty/NIFTY_OPTION_2026.parquet"

KEY = ["Datetime", "side", "wing_k"]
EOD_MIN = None  # filled from lib


def read_lib_eod_min() -> int:
    import importlib.util

    lib = (
        REPO
        / "algotrademodel/scripts/nifty_v1/training/directional_one_leg_strangle_eod_pnl/features"
        / "combine_one_leg_0945_1400_next_nearest_lib.py"
    )
    spec = importlib.util.spec_from_file_location("comb_lib", lib)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return int(mod.EOD_MIN)


def read_span(path: Path, start: str, end: str, cols: list[str]) -> pd.DataFrame:
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    want = list(dict.fromkeys(c for c in cols if c in names))
    df = pq.read_table(
        str(path),
        columns=want,
        filters=[
            ("Datetime", ">=", pd.Timestamp(start)),
            ("Datetime", "<", pd.Timestamp(end)),
        ],
    ).to_pandas()
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    return df


def main() -> None:
    global EOD_MIN
    EOD_MIN = read_lib_eod_min()
    print("EOD_MIN (minutes from midnight) =", EOD_MIN, "=> clock", f"{EOD_MIN//60:02d}:{EOD_MIN%60:02d}")

    day = "2026-03-25"
    prior = "2026-03-24"
    cols_m = [
        *KEY,
        "strike",
        "ExpiryDate",
        "iv",
        "vega",
        "gamma",
        "abs_delta",
        "credit_pct_spot",
        "d_iv_prior_eod",
        "d_vega_prior_eod",
        "d_gamma_prior_eod",
        "d_abs_delta_prior_eod",
        "d_credit_pct_prior_eod",
    ]

    main = read_span(MAIN_CACHE, day, "2026-03-26", cols_m)
    test = read_span(TEST_CACHE, day, "2026-03-26", cols_m)
    comb = read_span(COMBINE, day, "2026-03-26", cols_m + ["Spot_Close"])

    for df in (main, test, comb):
        df["side"] = df["side"].astype(str)
        df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
        if "strike" in df.columns:
            df["strike"] = pd.to_numeric(df["strike"], errors="coerce")
        if "ExpiryDate" in df.columns:
            df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()

    j = main.merge(test, on=KEY, suffixes=("_old", "_new"))
    # attach combine strike/expiry/spot if missing from cache
    extra = comb[
        [
            c
            for c in KEY
            + ["strike", "ExpiryDate", "Spot_Close", "iv", "vega", "d_vega_prior_eod"]
            if c in comb.columns
        ]
    ].rename(
        columns={
            "strike": "strike_c",
            "ExpiryDate": "ExpiryDate_c",
            "Spot_Close": "Spot_Close_c",
            "iv": "iv_c",
            "vega": "vega_c",
            "d_vega_prior_eod": "d_vega_prior_eod_c",
        }
    )
    j = j.merge(extra, on=KEY, how="left")

    # rows where prior_eod lag differs
    vo = pd.to_numeric(j["d_vega_prior_eod_old"], errors="coerce")
    vn = pd.to_numeric(j["d_vega_prior_eod_new"], errors="coerce")
    ne = ~((vo == vn) | (vo.isna() & vn.isna()))
    d = j.loc[ne].copy()
    print(f"rows with d_vega_prior_eod old!=new on {day}: {len(d):,}")

    # recover implied prior levels (lag names use short metric key)
    lag_map = {
        "iv": "d_iv_prior_eod",
        "vega": "d_vega_prior_eod",
        "gamma": "d_gamma_prior_eod",
        "abs_delta": "d_abs_delta_prior_eod",
        "credit_pct_spot": "d_credit_pct_prior_eod",
    }
    for base, lag in lag_map.items():
        d[f"prior_{base}_old"] = pd.to_numeric(d[f"{base}_old"], errors="coerce") - pd.to_numeric(
            d[f"{lag}_old"], errors="coerce"
        )
        d[f"prior_{base}_new"] = pd.to_numeric(d[f"{base}_new"], errors="coerce") - pd.to_numeric(
            d[f"{lag}_new"], errors="coerce"
        )

    # unique contracts involved
    d["strike"] = pd.to_numeric(d.get("strike_old", d.get("strike_c")), errors="coerce")
    if "ExpiryDate_old" in d.columns:
        d["ExpiryDate"] = pd.to_datetime(d["ExpiryDate_old"]).dt.normalize()
    else:
        d["ExpiryDate"] = pd.to_datetime(d["ExpiryDate_c"]).dt.normalize()

    prior_ts = pd.Timestamp(prior) + pd.Timedelta(minutes=EOD_MIN)
    print("expected prior_eod timestamp:", prior_ts)

    # summarize how much prior level moved
    print("\nImplied prior-EOD level shift (old cache vs new):")
    for base in ["iv", "vega", "gamma", "abs_delta"]:
        a = d[f"prior_{base}_old"]
        b = d[f"prior_{base}_new"]
        print(
            f"  {base}: n={len(d)} mean|d|={(a-b).abs().mean():.6g} "
            f"max|d|={(a-b).abs().max():.6g} "
            f"pct_changed={((a-b).abs()>1e-12).mean()*100:.2f}%"
        )

    # Load processed option tape for prior day afternoon + day itself for those strikes
    strikes = sorted({int(round(float(x))) for x in d["strike"].dropna().unique()})
    print(f"\nunique strikes in diff rows: {len(strikes)} -> {strikes[:12]}...")

    schema = set(pq.ParquetFile(str(PROCESSED)).schema_arrow.names)
    pcols = [
        c
        for c in [
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Spot_Close",
            "IV",
            "Delta",
            "Vega",
            "Gamma",
        ]
        if c in schema
    ]
    print("processed cols:", pcols)

    # Read prior day window around EOD and also exact prior_ts
    proc = pq.read_table(
        str(PROCESSED),
        columns=pcols,
        filters=[
            ("Datetime", ">=", pd.Timestamp(prior)),
            ("Datetime", "<", pd.Timestamp(prior) + pd.Timedelta(days=1)),
            ("StrikePrice", "in", strikes),
        ],
    ).to_pandas()
    proc["Datetime"] = pd.to_datetime(proc["Datetime"])
    proc["ExpiryDate"] = pd.to_datetime(proc["ExpiryDate"]).dt.normalize()
    proc["CE_PE"] = proc["CE_PE"].astype(str).str.upper()
    proc["StrikePrice"] = pd.to_numeric(proc["StrikePrice"], errors="coerce")
    print(f"processed prior-day rows for those strikes: {len(proc):,}")

    # For each unique (side, wing, strike, expiry) in diff set, compare prior_ts lookup
    u = d.drop_duplicates(["side", "wing_k", "strike", "ExpiryDate"]).copy()
    print(f"unique contracts in diff set: {len(u)}")

    rows = []
    for _, r in u.iterrows():
        side = str(r["side"]).upper()
        strike = float(r["strike"])
        exp = pd.Timestamp(r["ExpiryDate"]).normalize()
        sub = proc.loc[
            (proc["CE_PE"] == side)
            & (proc["ExpiryDate"] == exp)
            & np.isclose(proc["StrikePrice"], strike)
        ].sort_values("Datetime")
        at = sub.loc[sub["Datetime"] == prior_ts]
        # nearest at-or-before EOD
        before = sub.loc[sub["Datetime"] <= prior_ts]
        last = before.iloc[-1] if len(before) else None
        exact = at.iloc[-1] if len(at) else None
        rows.append(
            {
                "side": side,
                "wing_k": int(r["wing_k"]),
                "strike": strike,
                "ExpiryDate": str(exp.date()),
                "n_prior_day_bars": len(sub),
                "has_exact_eod": exact is not None,
                "exact_IV": float(exact["IV"]) if exact is not None else np.nan,
                "exact_Vega": float(exact["Vega"]) if exact is not None else np.nan,
                "exact_opt": float(exact["Option_Close"]) if exact is not None else np.nan,
                "exact_spot": float(exact["Spot_Close"]) if exact is not None else np.nan,
                "last_ts": None if last is None else str(last["Datetime"]),
                "last_IV": float(last["IV"]) if last is not None else np.nan,
                "last_Vega": float(last["Vega"]) if last is not None else np.nan,
                "prior_iv_old": float(r["prior_iv_old"]),
                "prior_iv_new": float(r["prior_iv_new"]),
                "prior_vega_old": float(r["prior_vega_old"]),
                "prior_vega_new": float(r["prior_vega_new"]),
            }
        )
    cmp = pd.DataFrame(rows)
    print("\nContract-level prior_eod vs CURRENT processed:")
    print(
        cmp[
            [
                "side",
                "wing_k",
                "strike",
                "has_exact_eod",
                "n_prior_day_bars",
                "prior_iv_old",
                "prior_iv_new",
                "exact_IV",
                "prior_vega_old",
                "prior_vega_new",
                "exact_Vega",
            ]
        ]
        .head(20)
        .to_string(index=False)
    )

    # Match scores
    if len(cmp):
        for feat, oldc, newc, proc_c in [
            ("iv", "prior_iv_old", "prior_iv_new", "exact_IV"),
            ("vega", "prior_vega_old", "prior_vega_new", "exact_Vega"),
        ]:
            o = pd.to_numeric(cmp[oldc], errors="coerce")
            n = pd.to_numeric(cmp[newc], errors="coerce")
            p = pd.to_numeric(cmp[proc_c], errors="coerce")
            print(
                f"\n{feat}: close(old,proc)={np.isclose(o,p,rtol=1e-4,atol=1e-4,equal_nan=True).sum()}/{len(cmp)} "
                f"| close(new,proc)={np.isclose(n,p,rtol=1e-4,atol=1e-4,equal_nan=True).sum()}/{len(cmp)} "
                f"| mean|old-proc|={(o-p).abs().mean():.6g} mean|new-proc|={(n-p).abs().mean():.6g}"
            )

    # Now check CURRENT-day level rows that differ (the ~2 iv level diffs)
    print("\n=== Same-day LEVEL diffs (not just lags) on 2026-03-25 ===")
    vo = pd.to_numeric(j["iv_old"], errors="coerce")
    vn = pd.to_numeric(j["iv_new"], errors="coerce")
    ne_iv = ~((vo == vn) | (vo.isna() & vn.isna()))
    print(f"iv level diffs: {int(ne_iv.sum())}")
    if ne_iv.any():
        s = j.loc[ne_iv, KEY + [c for c in j.columns if c.startswith("iv") or c.startswith("vega") or c.startswith("strike") or c.startswith("Expiry") or c.startswith("Spot")]].copy()
        print(s.head(10).to_string(index=False))

        # lookup these timestamps in processed
        proc_day = pq.read_table(
            str(PROCESSED),
            columns=pcols,
            filters=[
                ("Datetime", ">=", pd.Timestamp(day)),
                ("Datetime", "<", pd.Timestamp(day) + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strikes if strikes else [0]),
            ],
        ).to_pandas()
        proc_day["Datetime"] = pd.to_datetime(proc_day["Datetime"])
        proc_day["ExpiryDate"] = pd.to_datetime(proc_day["ExpiryDate"]).dt.normalize()
        proc_day["CE_PE"] = proc_day["CE_PE"].astype(str).str.upper()

        for _, r in j.loc[ne_iv].head(5).iterrows():
            strike = float(r.get("strike_c", r.get("strike_old", np.nan)))
            exp = pd.to_datetime(r.get("ExpiryDate_c", r.get("ExpiryDate_old"))).normalize()
            side = str(r["side"]).upper()
            ts = pd.Timestamp(r["Datetime"])
            hit = proc_day.loc[
                (proc_day["Datetime"] == ts)
                & (proc_day["CE_PE"] == side)
                & (proc_day["ExpiryDate"] == exp)
                & np.isclose(proc_day["StrikePrice"], strike)
            ]
            print(
                f"\n{ts} {side} K={strike} exp={exp.date()} "
                f"old_iv={r['iv_old']} new_iv={r['iv_new']} "
                f"proc_rows={len(hit)}"
            )
            if len(hit):
                h = hit.iloc[0]
                print(
                    f"  processed IV={h['IV']} Vega={h['Vega']} "
                    f"Option_Close={h['Option_Close']} Spot={h['Spot_Close']}"
                )
                print(
                    f"  |old-proc|iv={(float(r['iv_old'])-float(h['IV'])):.6g} "
                    f"|new-proc|iv={(float(r['iv_new'])-float(h['IV'])):.6g}"
                )

    # Check whether prior_eod OLD values match ANY minute on prior day (maybe old used different clock)
    print("\n=== Does old prior_vega match some other minute on prior day? ===")
    matched_other = 0
    matched_exact = 0
    no_match = 0
    for _, r in cmp.iterrows():
        side = r["side"]
        strike = float(r["strike"])
        exp = pd.Timestamp(r["ExpiryDate"]).normalize()
        sub = proc.loc[
            (proc["CE_PE"] == side)
            & (proc["ExpiryDate"] == exp)
            & np.isclose(proc["StrikePrice"], strike)
        ]
        if sub.empty:
            no_match += 1
            continue
        pv = float(r["prior_vega_old"])
        # exact EOD
        if np.isclose(float(r["exact_Vega"]) if np.isfinite(r["exact_Vega"]) else np.nan, pv, rtol=1e-4, atol=1e-3, equal_nan=False):
            matched_exact += 1
            continue
        # any minute
        if np.isclose(sub["Vega"].to_numpy(dtype=float), pv, rtol=1e-4, atol=1e-3).any():
            matched_other += 1
        else:
            no_match += 1
    print(
        f"contracts: exact_EOD_match_old={matched_exact} "
        f"other_minute_match_old={matched_other} no_match_in_current_proc={no_match} / {len(cmp)}"
    )

    # Same for NEW
    matched_exact_n = 0
    for _, r in cmp.iterrows():
        if np.isclose(
            float(r["exact_Vega"]) if np.isfinite(r["exact_Vega"]) else np.nan,
            float(r["prior_vega_new"]),
            rtol=1e-4,
            atol=1e-3,
            equal_nan=False,
        ):
            matched_exact_n += 1
    print(f"new prior_vega matches exact EOD in current processed: {matched_exact_n}/{len(cmp)}")

    # Raw file: for contracts where old doesn't match current processed EOD, compare raw Option_Close
    # at prior_ts — if raw exists, recompute whether IV could differ only from solver
    print("\n=== Raw option availability at prior EOD for mismatched contracts ===")
    raw_schema = set(pq.ParquetFile(str(RAW)).schema_arrow.names)
    rcols = [c for c in ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Open", "High", "Low", "Close"] if c in raw_schema]
    # also Spot?
    print("raw cols:", rcols)
    raw = pq.read_table(
        str(RAW),
        columns=rcols,
        filters=[
            ("Datetime", ">=", prior_ts - pd.Timedelta(minutes=5)),
            ("Datetime", "<=", prior_ts + pd.Timedelta(minutes=5)),
            ("StrikePrice", "in", strikes),
        ],
    ).to_pandas()
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    print(f"raw rows near prior EOD: {len(raw):,}")

    # Show a few mismatched contracts in detail
    print("\nDetail (first 8 contracts):")
    print(cmp.head(8).to_string(index=False))


if __name__ == "__main__":
    main()
