"""Read-only: are greek diffs from prior_eod lags? which cache matches current combine/option?"""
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
COMBINE = next(
    (REPO / "data").rglob("NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_2026_Q1_1m.parquet")
)
KEY = ["Datetime", "side", "wing_k"]
LEVELS = ["iv", "vega", "gamma", "abs_delta", "credit_pct_spot"]
LAGS = [
    "d_iv_prior_eod",
    "d_vega_prior_eod",
    "d_gamma_prior_eod",
    "d_abs_delta_prior_eod",
    "d_credit_pct_prior_eod",
]


def read(path: Path, start: str, end: str, cols: list[str]) -> pd.DataFrame:
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    want = list(dict.fromkeys(c for c in [*KEY, *cols] if c in names))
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
    df["side"] = df["side"].astype(str)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
    return df


def eq_stats(a: pd.Series, b: pd.Series) -> dict:
    va = pd.to_numeric(a, errors="coerce").to_numpy(dtype=float)
    vb = pd.to_numeric(b, errors="coerce").to_numpy(dtype=float)
    exact = (va == vb) | (np.isnan(va) & np.isnan(vb))
    close = np.isclose(va, vb, rtol=1e-5, atol=1e-5, equal_nan=True)
    return {
        "n": len(va),
        "exact": int(exact.sum()),
        "close": int(close.sum()),
        "max_abs": float(np.nanmax(np.abs(va - vb))) if len(va) else np.nan,
    }


def main() -> None:
    print("combine:", COMBINE)
    print("combine mtime", pd.Timestamp(COMBINE.stat().st_mtime, unit="s"))
    print("main cache mtime", pd.Timestamp(MAIN_CACHE.stat().st_mtime, unit="s"))
    print("test cache mtime", pd.Timestamp(TEST_CACHE.stat().st_mtime, unit="s"))

    day = "2026-03-25"
    # include prior day for eod reconstruction
    cols = LEVELS + LAGS
    main = read(MAIN_CACHE, "2026-03-24", "2026-03-26", cols)
    test = read(TEST_CACHE, "2026-03-24", "2026-03-26", cols)
    comb = read(COMBINE, "2026-03-24", "2026-03-26", cols)

    print("\n=== Full-day equality vs current combine (2026-03-25) ===")
    m25 = main.loc[main["Datetime"].dt.normalize() == pd.Timestamp(day)]
    t25 = test.loc[test["Datetime"].dt.normalize() == pd.Timestamp(day)]
    c25 = comb.loc[comb["Datetime"].dt.normalize() == pd.Timestamp(day)]
    print(f"rows main={len(m25)} test={len(t25)} combine={len(c25)}")

    j = m25.merge(t25, on=KEY, suffixes=("_m", "_t"))
    j = j.merge(c25, on=KEY, how="left")
    print(f"aligned keys main∩test: {len(j)} | matched combine: {j['iv'].notna().sum() if 'iv' in j.columns else 'NA'}")

    print("\nLevel features: main vs test vs combine")
    for f in LEVELS:
        st_mt = eq_stats(j[f"{f}_m"], j[f"{f}_t"])
        st_mc = eq_stats(j[f"{f}_m"], j[f])
        st_tc = eq_stats(j[f"{f}_t"], j[f])
        print(
            f"  {f}: main==test exact {st_mt['exact']}/{st_mt['n']} | "
            f"main==comb close {st_mc['close']}/{st_mc['n']} max|d|={st_mc['max_abs']:.6g} | "
            f"test==comb close {st_tc['close']}/{st_tc['n']} max|d|={st_tc['max_abs']:.6g}"
        )

    print("\nLag prior_eod features: main vs test vs combine")
    for f in LAGS:
        if f"{f}_m" not in j.columns:
            continue
        st_mt = eq_stats(j[f"{f}_m"], j[f"{f}_t"])
        st_mc = eq_stats(j[f"{f}_m"], j[f])
        st_tc = eq_stats(j[f"{f}_t"], j[f])
        print(
            f"  {f}: main==test exact {st_mt['exact']}/{st_mt['n']} | "
            f"main==comb close {st_mc['close']}/{st_mc['n']} max|d|={st_mc['max_abs']:.6g} | "
            f"test==comb close {st_tc['close']}/{st_tc['n']} max|d|={st_tc['max_abs']:.6g}"
        )

    # Reconstruct implied prior_eod level: level_now - d_prior_eod
    print("\n=== Implied prior-EOD level (now - d_prior_eod) on 2026-03-25 ===")
    for base, lag in [
        ("iv", "d_iv_prior_eod"),
        ("vega", "d_vega_prior_eod"),
        ("gamma", "d_gamma_prior_eod"),
        ("abs_delta", "d_abs_delta_prior_eod"),
        ("credit_pct_spot", "d_credit_pct_prior_eod"),
    ]:
        pm = pd.to_numeric(j[f"{base}_m"], errors="coerce") - pd.to_numeric(
            j[f"{lag}_m"], errors="coerce"
        )
        pt = pd.to_numeric(j[f"{base}_t"], errors="coerce") - pd.to_numeric(
            j[f"{lag}_t"], errors="coerce"
        )
        pc = pd.to_numeric(j[base], errors="coerce") - pd.to_numeric(j[lag], errors="coerce")
        # unique implied prior values
        print(
            f"  {base}: unique implied prior main={pm.round(8).nunique()} "
            f"test={pt.round(8).nunique()} comb={pc.round(8).nunique()} | "
            f"prior main==test {(np.isclose(pm, pt, equal_nan=True)).mean()*100:.2f}% | "
            f"prior test==comb {(np.isclose(pt, pc, equal_nan=True)).mean()*100:.2f}% | "
            f"prior main==comb {(np.isclose(pm, pc, equal_nan=True)).mean()*100:.2f}%"
        )

    # Check prior trading day last bars' level greeks in each source
    print("\n=== Prior day 2026-03-24 last available level by (side, wing_k) ===")
    for lab, df in ("main", main), ("test", test), ("comb", comb):
        d24 = df.loc[df["Datetime"].dt.normalize() == pd.Timestamp("2026-03-24")].copy()
        if d24.empty:
            print(lab, "empty")
            continue
        last = (
            d24.sort_values("Datetime")
            .groupby(["side", "wing_k"], as_index=False)
            .tail(1)[["side", "wing_k", "Datetime", "iv", "vega", "gamma", "abs_delta"]]
        )
        print(f"{lab}: n_groups={len(last)} last_time={last['Datetime'].max()}")

    # Join last-of-day 24 across sources
    def last_ofday(df):
        d24 = df.loc[df["Datetime"].dt.normalize() == pd.Timestamp("2026-03-24")]
        return (
            d24.sort_values("Datetime")
            .groupby(["side", "wing_k"], as_index=False)
            .tail(1)[["side", "wing_k", "iv", "vega", "gamma", "abs_delta", "credit_pct_spot"]]
        )

    lm, lt, lc = last_ofday(main), last_ofday(test), last_ofday(comb)
    jj = lm.merge(lt, on=["side", "wing_k"], suffixes=("_m", "_t")).merge(
        lc, on=["side", "wing_k"], how="left"
    )
    print("\nPrior-day last bar equality:")
    for f in LEVELS:
        st_mt = eq_stats(jj[f"{f}_m"], jj[f"{f}_t"])
        st_tc = eq_stats(jj[f"{f}_t"], jj[f])
        st_mc = eq_stats(jj[f"{f}_m"], jj[f])
        print(
            f"  {f}: main==test {st_mt['exact']}/{st_mt['n']} | "
            f"test==comb close {st_tc['close']}/{st_tc['n']} | "
            f"main==comb close {st_mc['close']}/{st_mc['n']} "
            f"max|main-comb|={st_mc['max_abs']:.6g} max|test-comb|={st_tc['max_abs']:.6g}"
        )

    # float32 cast effect: does combine cast to f32 match test cache?
    print("\n=== float32 cast of combine vs caches (2026-03-25 levels) ===")
    for f in LEVELS:
        vc = pd.to_numeric(j[f], errors="coerce").astype("float32").astype("float64")
        vm = pd.to_numeric(j[f"{f}_m"], errors="coerce")
        vt = pd.to_numeric(j[f"{f}_t"], errors="coerce")
        print(
            f"  {f}: f32(comb)==main {(vm.to_numpy()==vc.to_numpy()).sum()}/{len(j)} | "
            f"f32(comb)==test {(vt.to_numpy()==vc.to_numpy()).sum()}/{len(j)}"
        )

    # Across all train-window diff days: tally whether test or main matches combine more
    print("\n=== Train-window sample days: who matches current combine on prior_eod? ===")
    days = ["2026-01-29", "2026-03-18", "2026-03-25"]
    for day0 in days:
        m = read(MAIN_CACHE, day0, str(pd.Timestamp(day0) + pd.Timedelta(days=1))[:10], LAGS + LEVELS)
        t = read(TEST_CACHE, day0, str(pd.Timestamp(day0) + pd.Timedelta(days=1))[:10], LAGS + LEVELS)
        # combine may be Q4 2025 or Q1 2026
        y, q = pd.Timestamp(day0).year, (pd.Timestamp(day0).month - 1) // 3 + 1
        cpath = next(
            (REPO / "data").rglob(
                f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{y}_Q{q}_1m.parquet"
            ),
            None,
        )
        if cpath is None:
            print(day0, "no combine")
            continue
        c = read(cpath, day0, str(pd.Timestamp(day0) + pd.Timedelta(days=1))[:10], LAGS + LEVELS)
        jj2 = m.merge(t, on=KEY, suffixes=("_m", "_t")).merge(c, on=KEY, how="inner")
        f = "d_vega_prior_eod"
        vm = pd.to_numeric(jj2[f"{f}_m"], errors="coerce")
        vt = pd.to_numeric(jj2[f"{f}_t"], errors="coerce")
        vc = pd.to_numeric(jj2[f], errors="coerce")
        ne = ~np.isclose(vm, vt, equal_nan=True, rtol=0, atol=0)
        if ne.sum() == 0:
            print(day0, "no d_vega_prior_eod diffs")
            continue
        close_m = np.isclose(vm[ne], vc[ne], equal_nan=True, rtol=1e-5, atol=1e-5)
        close_t = np.isclose(vt[ne], vc[ne], equal_nan=True, rtol=1e-5, atol=1e-5)
        print(
            f"{day0} {cpath.name}: n_diff={int(ne.sum())} "
            f"diff-rows match combine main={int(close_m.sum())} test={int(close_t.sum())}"
        )


if __name__ == "__main__":
    main()
