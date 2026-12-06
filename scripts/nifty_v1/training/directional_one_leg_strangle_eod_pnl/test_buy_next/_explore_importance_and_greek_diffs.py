"""Read-only: (1) importance concentration on main models (2) greek/IV diff origin."""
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

MAIN = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
)
TEST = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)
MAIN_CACHE = MAIN / "_cache_joined_buy_next_0945_1400_f32.parquet"
TEST_CACHE = TEST / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"

WEEKS = [
    "2026-06-01",
    "2026-06-15",
    "2026-06-29",
    "2026-07-13",
    "2026-07-27",
]
HORIZONS = ["10m", "15m", "20m", "30m"]
KEY = ["Datetime", "side", "wing_k"]
GREEKISH = [
    "iv",
    "abs_delta",
    "vega",
    "gamma",
    "vega_chg_15m",
    "gamma_chg_15m",
    "credit_pct_spot",
]


def importance_concentration(path: Path) -> dict:
    df = pd.read_csv(path)
    # expect columns feature, gain (or gain_share)
    if "gain" in df.columns:
        g = pd.to_numeric(df["gain"], errors="coerce").fillna(0.0)
    elif "gain_share" in df.columns:
        g = pd.to_numeric(df["gain_share"], errors="coerce").fillna(0.0)
    else:
        raise KeyError(path)
    g = g.to_numpy(dtype=float)
    total = g.sum()
    if total <= 0:
        return {"n": len(g), "top1": np.nan, "top5": np.nan, "top10": np.nan, "hhi": np.nan}
    share = np.sort(g)[::-1] / total
    hhi = float((share**2).sum())  # 1/n..1 ; higher = more concentrated
    return {
        "n": int(len(g)),
        "top1": float(share[0]),
        "top5": float(share[:5].sum()),
        "top10": float(share[:10].sum()),
        "hhi": hhi,
        "eff_n": float(1.0 / hhi) if hhi > 0 else np.nan,  # effective # features
        "top1_name": str(df.iloc[int(np.argmax(g))]["feature"])
        if "feature" in df.columns
        else None,
    }


def part1() -> pd.DataFrame:
    rows = []
    for w in WEEKS:
        for h in HORIZONS:
            p = MAIN / w / h / "importance_binary.csv"
            if not p.exists():
                continue
            c = importance_concentration(p)
            c.update({"week": w, "horizon": h, "group": "main"})
            rows.append(c)
            p2 = TEST / w / h / "importance_binary.csv"
            if p2.exists():
                c2 = importance_concentration(p2)
                c2.update({"week": w, "horizon": h, "group": "jun_jul"})
                rows.append(c2)
    return pd.DataFrame(rows)


def read_rows(path: Path, start: pd.Timestamp, end: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    want = list(dict.fromkeys(c for c in [*KEY, *cols] if c in names))
    df = pq.read_table(
        str(path),
        columns=want,
        filters=[
            ("Datetime", ">=", start),
            ("Datetime", "<", end + pd.Timedelta(days=1)),
        ],
    ).to_pandas()
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["side"] = df["side"].astype(str)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
    return df


def find_diff_keys() -> pd.DataFrame:
    # Focus on heaviest diff day from prior explore
    day = pd.Timestamp("2026-03-25")
    feats = pd.read_csv(MAIN / "2026-06-01/10m/features.csv")["feature"].astype(str).tolist()
    value_cols = [c for c in feats if c not in KEY]
    a = read_rows(MAIN_CACHE, day, day, value_cols)
    b = read_rows(TEST_CACHE, day, day, value_cols)
    m = a.merge(b, on=KEY, how="inner", suffixes=("_m", "_t"))
    bad = np.zeros(len(m), dtype=bool)
    for c in value_cols:
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        bad |= ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
    d = m.loc[bad].copy()
    d["TradeDate"] = d["Datetime"].dt.normalize()
    return d, value_cols


def combine_paths() -> dict:
    nifty = REPO / "data/features/nifty"  # guess; locate combine dir
    # find from known pattern
    cands = list(
        (REPO / "data").rglob("NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_2026_Q1_1m.parquet")
    )
    out = {}
    for p in cands:
        out[p.name] = p
    # also Q1/Q2 2025-2026
    for yq in [
        "2025_Q4",
        "2026_Q1",
        "2026_Q2",
    ]:
        hits = list(
            (REPO / "data").rglob(
                f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{yq}_1m.parquet"
            )
        )
        for h in hits:
            out[h.name] = h
    return out


def lookup_option_greeks(day: pd.Timestamp, sample: pd.DataFrame) -> pd.DataFrame:
    """Pull raw/processed option rows for differing sample strikes."""
    year = int(day.year)
    processed = REPO / "data" / "features" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"
    # search
    hits = list((REPO / "data").rglob(f"NIFTY_OPTION_PROCESSED_{year}.parquet"))
    raw_hits = list((REPO / "data").rglob(f"NIFTY_OPTION_{year}.parquet"))
    print("processed hits:", [str(h) for h in hits[:3]])
    print("raw hits:", [str(h) for h in raw_hits[:3]])
    if not hits:
        return pd.DataFrame()
    fp = hits[0]
    strikes = sorted({int(round(float(x))) for x in sample.get("strike", pd.Series(dtype=float)).dropna()})
    # sample may not have strike; derive from wing if needed — keys only have wing_k
    # read a small time window for the day and match Datetime+CE_PE roughly via side
    cols_try = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "CE_PE",
        "Option_Close",
        "IV",
        "Delta",
        "Vega",
        "Gamma",
        "Spot_Close",
    ]
    schema = set(pq.ParquetFile(str(fp)).schema_arrow.names)
    cols = [c for c in cols_try if c in schema]
    # case variants
    for alt in ("iv", "delta", "vega", "gamma", "ImpliedVolatility"):
        if alt in schema and alt not in cols:
            cols.append(alt)
    print("option cols available:", cols)
    tape = pq.read_table(
        str(fp),
        columns=cols,
        filters=[
            ("Datetime", ">=", day),
            ("Datetime", "<", day + pd.Timedelta(days=1)),
        ],
    ).to_pandas()
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    return tape


def main() -> None:
    print("========== PART 1: importance concentration (main rolling) ==========")
    imp = part1()
    main_imp = imp.loc[imp["group"] == "main"]
    print("\nPer week x horizon (main):")
    show = main_imp[
        ["week", "horizon", "top1_name", "top1", "top5", "top10", "hhi", "eff_n"]
    ].copy()
    for c in ["top1", "top5", "top10", "hhi"]:
        show[c] = (show[c] * 100).round(2)
    show["eff_n"] = show["eff_n"].round(1)
    print(show.to_string(index=False))
    print("\nAverages main:")
    print(
        main_imp[["top1", "top5", "top10", "hhi", "eff_n"]]
        .mean()
        .to_frame("mean")
        .T.assign(top1=lambda d: d.top1 * 100, top5=lambda d: d.top5 * 100, top10=lambda d: d.top10 * 100)
        .round(2)
        .to_string(index=False)
    )
    # greekish share of total gain
    greek_shares = []
    for w in WEEKS:
        for h in HORIZONS:
            p = MAIN / w / h / "importance_binary.csv"
            if not p.exists():
                continue
            df = pd.read_csv(p)
            g = pd.to_numeric(df["gain"], errors="coerce").fillna(0.0)
            total = g.sum()
            is_g = df["feature"].astype(str).str.contains(
                "iv|delta|vega|gamma|credit", case=False, regex=True
            )
            greek_shares.append(
                {
                    "week": w,
                    "horizon": h,
                    "greek_family_share_pct": float(g[is_g].sum() / total * 100) if total else np.nan,
                    "vix_spot_path_share_pct": float(
                        g[
                            df["feature"]
                            .astype(str)
                            .str.contains("vix|spot|path_eff|vwap|break", case=False, regex=True)
                        ].sum()
                        / total
                        * 100
                    )
                    if total
                    else np.nan,
                }
            )
    gs = pd.DataFrame(greek_shares)
    print("\nGain share by family (main):")
    print(gs.round(2).to_string(index=False))
    print(
        "mean greek-family share %:",
        round(gs["greek_family_share_pct"].mean(), 2),
        "| mean vix/spot/path/break %:",
        round(gs["vix_spot_path_share_pct"].mean(), 2),
    )

    print("\n========== PART 2: why greek values differ ==========")
    # cache mtimes vs combine mtimes
    print("cache mtimes:")
    for lab, p in ("main_cache", MAIN_CACHE), ("test_cache", TEST_CACHE):
        print(f"  {lab}: {p.name} mtime={pd.Timestamp(p.stat().st_mtime, unit='s')} size={p.stat().st_size/1e6:.1f}MB")

    combos = combine_paths()
    print("\ncombine files found:")
    for name, p in sorted(combos.items()):
        print(f"  {name} mtime={pd.Timestamp(p.stat().st_mtime, unit='s')} size={p.stat().st_size/1e6:.1f}MB")

    d, value_cols = find_diff_keys()
    print(f"\n2026-03-25 diff rows: {len(d):,}")
    # which features differ on that day
    diffs = []
    for c in value_cols:
        vm = pd.to_numeric(d[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        vt = pd.to_numeric(d[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        ne = ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
        if ne.any():
            diffs.append(
                {
                    "feature": c,
                    "n_diff": int(ne.sum()),
                    "max_abs": float(np.nanmax(np.abs(vm[ne] - vt[ne]))),
                    "median_abs": float(np.nanmedian(np.abs(vm[ne] - vt[ne]))),
                    "main_nan": int(np.isnan(vm[ne]).sum()),
                    "test_nan": int(np.isnan(vt[ne]).sum()),
                }
            )
    ddf = pd.DataFrame(diffs).sort_values("n_diff", ascending=False)
    print(ddf.head(20).to_string(index=False))

    # sample a few rows for iv/vega/gamma
    sample_cols = [c for c in GREEKISH if f"{c}_m" in d.columns]
    show_cols = KEY + [x for c in sample_cols for x in (f"{c}_m", f"{c}_t")]
    samp = d.sort_values("Datetime").head(8)
    print("\nSample differing rows (main vs test):")
    with pd.option_context("display.max_columns", 40, "display.width", 200):
        print(samp[show_cols].to_string(index=False))

    # Compare combine source for those timestamps if available
    q1 = None
    for name, p in combos.items():
        if "2026_Q1" in name:
            q1 = p
            break
    if q1 is not None:
        print(f"\nReading combine source {q1.name} for 2026-03-25 ...")
        names = set(pq.ParquetFile(str(q1)).schema_arrow.names)
        want = [c for c in [*KEY, *GREEKISH, "strike", "ExpiryDate", "spot_close", "option_close", "iv"] if c in names]
        # fuzzy
        for c in names:
            cl = c.lower()
            if any(k in cl for k in ("iv", "vega", "gamma", "delta", "credit", "wing", "side", "datetime", "strike")):
                if c not in want:
                    want.append(c)
        want = list(dict.fromkeys(want))[:80]
        print("combine cols sample:", want[:40])
        comb = pq.read_table(
            str(q1),
            columns=[c for c in want if c in names],
            filters=[
                ("Datetime", ">=", pd.Timestamp("2026-03-25")),
                ("Datetime", "<", pd.Timestamp("2026-03-26")),
            ],
        ).to_pandas()
        comb["Datetime"] = pd.to_datetime(comb["Datetime"])
        if "side" in comb.columns:
            comb["side"] = comb["side"].astype(str)
        if "wing_k" in comb.columns:
            comb["wing_k"] = pd.to_numeric(comb["wing_k"], errors="coerce")
        # join sample keys to combine
        keys = samp[KEY].drop_duplicates()
        if set(KEY).issubset(comb.columns):
            j = keys.merge(comb, on=KEY, how="left")
            print(f"combine matches for sample keys: {j['Datetime'].notna().sum()}/{len(keys)}")
            # compare combine vs main cache / test cache for iv/vega
            for feat in ["iv", "vega", "gamma", "abs_delta"]:
                if feat in comb.columns and f"{feat}_m" in samp.columns:
                    jj = samp.merge(comb[[*KEY, feat]], on=KEY, how="left")
                    vm = pd.to_numeric(jj[f"{feat}_m"], errors="coerce")
                    vt = pd.to_numeric(jj[f"{feat}_t"], errors="coerce")
                    vc = pd.to_numeric(jj[feat], errors="coerce")
                    print(
                        f"  {feat}: combine==main {(vm==vc).sum()}/{len(jj)} | "
                        f"combine==test {(vt==vc).sum()}/{len(jj)} | "
                        f"main==test {(vm==vt).sum()}/{len(jj)}"
                    )
        else:
            print("combine missing KEY cols", [c for c in KEY if c not in comb.columns])

    # Across full train window: is main or test closer to current combine?
    print("\n--- Prefer which cache vs current combine (2026-03-25) ---")
    if q1 is not None and set(KEY).issubset(comb.columns):
        # use all diff rows that day
        for feat in ["iv", "vega", "gamma", "abs_delta", "credit_pct_spot"]:
            if feat not in comb.columns:
                # try case
                matches = [c for c in comb.columns if c.lower() == feat.lower()]
                if not matches:
                    print(f"  {feat}: not in combine")
                    continue
                feat_c = matches[0]
            else:
                feat_c = feat
            jj = d.merge(comb[[*KEY, feat_c]].rename(columns={feat_c: "c"}), on=KEY, how="left")
            vm = pd.to_numeric(jj[f"{feat}_m"], errors="coerce")
            vt = pd.to_numeric(jj[f"{feat}_t"], errors="coerce")
            vc = pd.to_numeric(jj["c"], errors="coerce")
            # among rows where main!=test
            ne = ~((vm == vt) | (vm.isna() & vt.isna()))
            if not ne.any():
                continue
            eq_m = (vm[ne] == vc[ne]) | (vm[ne].isna() & vc[ne].isna())
            eq_t = (vt[ne] == vc[ne]) | (vt[ne].isna() & vc[ne].isna())
            close_m = np.isclose(vm[ne].fillna(np.nan), vc[ne].fillna(np.nan), equal_nan=True, rtol=1e-5, atol=1e-5)
            close_t = np.isclose(vt[ne].fillna(np.nan), vc[ne].fillna(np.nan), equal_nan=True, rtol=1e-5, atol=1e-5)
            print(
                f"  {feat} (n_diff={int(ne.sum())}): "
                f"exact main={int(eq_m.sum())} test={int(eq_t.sum())} | "
                f"close main={int(close_m.sum())} test={int(close_t.sum())}"
            )

    out = (
        REPO
        / "data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15/compare_vs_baseline_2022_2026_tuned"
    )
    out.mkdir(parents=True, exist_ok=True)
    imp.to_csv(out / "importance_concentration.csv", index=False)
    gs.to_csv(out / "importance_family_share.csv", index=False)
    ddf.to_csv(out / "greek_diff_features_20260325.csv", index=False)
    print("\nWrote CSVs to", out)


if __name__ == "__main__":
    main()
