"""Read-only: compare feature VALUES main vs jun_jul caches (train + OOT)."""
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
else:
    raise FileNotFoundError("workspace root not found")

MAIN_DIR = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
)
TEST_DIR = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)
MAIN_CACHE = MAIN_DIR / "_cache_joined_buy_next_0945_1400_f32.parquet"
TEST_CACHE = TEST_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"

WEEK = "2026-06-01"
# From both summaries for 2026-06-01/10m
TRAIN_START = pd.Timestamp("2025-12-01")
TRAIN_END = pd.Timestamp("2026-05-29")
OOT_START = pd.Timestamp("2026-06-01")
OOT_END = pd.Timestamp("2026-06-05")

KEY = ["Datetime", "side", "wing_k"]


def feats(root: Path) -> list[str]:
    return pd.read_csv(root / WEEK / "10m" / "features.csv")["feature"].astype(str).tolist()


def read_window(path: Path, start: pd.Timestamp, end: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    want = list(dict.fromkeys([*KEY, "TradeDate", *cols]))
    pf = pq.ParquetFile(str(path))
    names = set(pf.schema_arrow.names)
    cols_ok = [c for c in want if c in names]
    missing = [c for c in want if c not in names]
    if missing:
        print(f"  WARN missing cols in {path.name}: {missing[:10]}")
    # Prefer TradeDate filter if present; else Datetime
    # Caches may lack TradeDate; filter on Datetime day span with small pad.
    filters = [
        ("Datetime", ">=", pd.Timestamp(start)),
        ("Datetime", "<", pd.Timestamp(end) + pd.Timedelta(days=1)),
    ]
    table = pq.read_table(str(path), columns=cols_ok, filters=filters)
    df = table.to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if "TradeDate" in df.columns:
        df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    else:
        df["TradeDate"] = df["Datetime"].dt.normalize()
    # Safety clip
    m = (df["TradeDate"] >= pd.Timestamp(start).normalize()) & (
        df["TradeDate"] <= pd.Timestamp(end).normalize()
    )
    return df.loc[m].copy()


def compare(name: str, a: pd.DataFrame, b: pd.DataFrame, feature_cols: list[str]) -> dict:
    print(f"\n===== {name} =====")
    print(f"main rows={len(a):,} test rows={len(b):,}")
    print(f"main days={a['TradeDate'].nunique()} test days={b['TradeDate'].nunique()}")

    for df in (a, b):
        df["side"] = df["side"].astype(str)
        df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")

    # Dup keys?
    for lab, df in ("main", a), ("test", b):
        d = df.duplicated(KEY).sum()
        if d:
            print(f"  {lab} duplicate keys: {d:,}")

    m = a.merge(b, on=KEY, how="outer", suffixes=("_m", "_t"), indicator=True)
    only_m = int((m["_merge"] == "left_only").sum())
    only_t = int((m["_merge"] == "right_only").sum())
    both = m.loc[m["_merge"] == "both"].copy()
    print(f"aligned keys: both={len(both):,} only_main={only_m:,} only_test={only_t:,}")

    # Keys used in merge keep unsuffixed names; skip them in value compare.
    value_cols = [c for c in feature_cols if c not in KEY]
    rows = []
    n_exact_all = 0
    n_close_all = 0
    bad_feats = []
    for c in value_cols:
        cm, ct = f"{c}_m", f"{c}_t"
        if cm not in both.columns or ct not in both.columns:
            rows.append({"feature": c, "status": "missing_after_merge"})
            continue
        vm = pd.to_numeric(both[cm], errors="coerce").to_numpy(dtype=float)
        vt = pd.to_numeric(both[ct], errors="coerce").to_numpy(dtype=float)
        # exact including NaN equality
        exact = (vm == vt) | (np.isnan(vm) & np.isnan(vt))
        close = np.isclose(vm, vt, rtol=1e-5, atol=1e-5, equal_nan=True)
        n_exact = int(exact.sum())
        n_close = int(close.sum())
        n = len(both)
        max_abs = float(np.nanmax(np.abs(vm - vt))) if n else float("nan")
        mean_abs = float(np.nanmean(np.abs(vm - vt))) if n else float("nan")
        # nan pattern mismatch
        nan_m = np.isnan(vm).sum()
        nan_t = np.isnan(vt).sum()
        st = "exact" if n_exact == n else ("close" if n_close == n else "DIFF")
        if st == "DIFF":
            bad_feats.append(c)
        rows.append(
            {
                "feature": c,
                "status": st,
                "n": n,
                "n_exact": n_exact,
                "n_close": n_close,
                "pct_exact": n_exact / n if n else float("nan"),
                "pct_close": n_close / n if n else float("nan"),
                "max_abs_diff": max_abs,
                "mean_abs_diff": mean_abs,
                "nan_main": int(nan_m),
                "nan_test": int(nan_t),
            }
        )
        if n_exact == n:
            n_exact_all += 1
        if n_close == n:
            n_close_all += 1

    # How many rows are fully exact across all features?
    if len(both) and value_cols:
        ok_exact = np.ones(len(both), dtype=bool)
        ok_close = np.ones(len(both), dtype=bool)
        for c in value_cols:
            vm = pd.to_numeric(both[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
            vt = pd.to_numeric(both[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
            ok_exact &= (vm == vt) | (np.isnan(vm) & np.isnan(vt))
            ok_close &= np.isclose(vm, vt, rtol=1e-5, atol=1e-5, equal_nan=True)
        print(
            f"rows fully exact all feats: {ok_exact.sum():,}/{len(both):,} "
            f"({ok_exact.mean()*100:.2f}%)"
        )
        print(
            f"rows fully close all feats: {ok_close.sum():,}/{len(both):,} "
            f"({ok_close.mean()*100:.2f}%)"
        )
        print(
            f"features exact: {n_exact_all}/{len(value_cols)} | "
            f"close: {n_close_all}/{len(value_cols)}"
        )
        if bad_feats:
            print(
                f"DIFF features ({len(bad_feats)}): "
                f"{bad_feats[:15]}{'...' if len(bad_feats)>15 else ''}"
            )
            worst = sorted(
                [r for r in rows if r.get("status") == "DIFF"],
                key=lambda r: -(r.get("max_abs_diff") or 0),
            )[:8]
            for r in worst:
                print(
                    f"  {r['feature']}: exact={r['pct_exact']*100:.2f}% "
                    f"close={r['pct_close']*100:.2f}% max|d|={r['max_abs_diff']:.6g} "
                    f"nan {r['nan_main']}/{r['nan_test']}"
                )

    return {
        "window": name,
        "n_main": len(a),
        "n_test": len(b),
        "n_both": len(both),
        "only_main": only_m,
        "only_test": only_t,
        "n_feat_exact": n_exact_all,
        "n_feat_close": n_close_all,
        "n_feat": len(value_cols),
        "n_diff_feats": len(bad_feats),
        "diff_feats": bad_feats,
        "detail": rows,
    }


def main() -> None:
    fm, ft = feats(MAIN_DIR), feats(TEST_DIR)
    print("feature list equal:", fm == ft, "n", len(fm), len(ft))
    if fm != ft:
        print("only_main", sorted(set(fm) - set(ft)))
        print("only_test", sorted(set(ft) - set(fm)))
    cols = fm  # use main list

    print("Reading TRAIN window", TRAIN_START.date(), "->", TRAIN_END.date())
    a_tr = read_window(MAIN_CACHE, TRAIN_START, TRAIN_END, cols)
    b_tr = read_window(TEST_CACHE, TRAIN_START, TRAIN_END, cols)
    tr = compare("TRAIN (for OOT week 2026-06-01)", a_tr, b_tr, cols)

    print("\nReading OOT window", OOT_START.date(), "->", OOT_END.date())
    a_oo = read_window(MAIN_CACHE, OOT_START, OOT_END, cols)
    b_oo = read_window(TEST_CACHE, OOT_START, OOT_END, cols)
    oo = compare("OOT week 2026-06-01..05", a_oo, b_oo, cols)

    # Sample a few known VIX / spot cols on OOT if present
    for c in ("vix_close", "d_vix_0916", "d_spot_pct_0916", "path_eff"):
        if c in cols and len(a_oo) and len(b_oo):
            # first overlapping key
            pass

    out = REPO / "data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15/compare_vs_baseline_2022_2026_tuned"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(tr["detail"]).to_csv(out / "feature_parity_train_2026-06-01.csv", index=False)
    pd.DataFrame(oo["detail"]).to_csv(out / "feature_parity_oot_2026-06-01.csv", index=False)
    print("\nWrote detail CSVs under", out)


if __name__ == "__main__":
    main()
