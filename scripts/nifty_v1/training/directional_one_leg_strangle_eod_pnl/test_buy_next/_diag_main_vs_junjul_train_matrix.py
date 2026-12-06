"""Diagnose why post-overlay jun_jul retrain != MAIN original for 2026-06-01/10m."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

MAIN = REPO / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
TEST = REPO / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
MAIN_CACHE = MAIN / "_cache_joined_buy_next_0945_1400_f32.parquet"
TEST_CACHE = TEST / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"
WEEK, H = "2026-06-01", "10m"
KEY = ["Datetime", "side", "wing_k"]
FIT_FRAC, VAL_SPLIT_SEED = 0.7, 42
POS_THRESHOLD = 2.0
RET = "return_10m_pct"


def load_span(path: Path, cols: list[str], t0, t1) -> pd.DataFrame:
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    use = [c for c in cols if c in names]
    df = pq.read_table(
        str(path),
        columns=use,
        filters=[("Datetime", ">=", t0), ("Datetime", "<=", t1)],
    ).to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["side"] = df["side"].astype(str)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
    df["TradeDate"] = df["Datetime"].dt.normalize()
    return df


def split_days(train_df: pd.DataFrame):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    n_fit = min(max(1, int(np.floor(len(days) * FIT_FRAC))), len(days) - 1)
    rng = np.random.default_rng(VAL_SPLIT_SEED)
    perm = rng.permutation(len(days))
    fit_days = set(days[perm[:n_fit]])
    val_days = set(days[perm[n_fit:]])
    return fit_days, val_days


def main() -> None:
    orig = pickle.loads((MAIN / WEEK / H / "lgbm_binary_pos.pkl").read_bytes())
    feats = list(orig["features"])
    train_start = pd.Timestamp(orig["train_start"])
    train_end = pd.Timestamp(orig["train_end"])
    print("train", train_start.date(), "->", train_end.date())
    print("MAIN cache", MAIN_CACHE.exists(), "TEST cache", TEST_CACHE.exists())

    cols = list(dict.fromkeys([*KEY, "TradeDate", RET, *feats]))
    # TradeDate not in parquet usually
    cols = [c for c in cols if c != "TradeDate"]

    a = load_span(MAIN_CACHE, cols, train_start, train_end)
    b = load_span(TEST_CACHE, cols, train_start, train_end)
    print("rows MAIN", len(a), "TEST", len(b))
    print("unique keys MAIN", a.drop_duplicates(KEY).shape[0], "TEST", b.drop_duplicates(KEY).shape[0])
    print("dup keys MAIN", len(a) - a.drop_duplicates(KEY).shape[0], "TEST", len(b) - b.drop_duplicates(KEY).shape[0])

    # key set compare
    ka = set(map(tuple, a[KEY].itertuples(index=False, name=None)))
    kb = set(map(tuple, b[KEY].itertuples(index=False, name=None)))
    print("keys only MAIN", len(ka - kb), "only TEST", len(kb - ka), "both", len(ka & kb))

    # value diffs on inner keys (features + return)
    m = a.merge(b, on=KEY, how="inner", suffixes=("_m", "_t"))
    print("inner merge rows", len(m), "(if > unique keys, dups exploded)")

    # dedup each to last then compare
    a1 = a.drop_duplicates(KEY, keep="last")
    b1 = b.drop_duplicates(KEY, keep="last")
    m1 = a1.merge(b1, on=KEY, how="inner", suffixes=("_m", "_t"))
    print("inner after dedup-last", len(m1))

    value_cols = [c for c in feats + [RET] if c not in KEY]
    bad_feat = np.zeros(len(m1), dtype=bool)
    bad_ret = np.zeros(len(m1), dtype=bool)
    per = {}
    for c in value_cols:
        cm, ct = f"{c}_m", f"{c}_t"
        if cm not in m1.columns or ct not in m1.columns:
            per[c] = "MISSING"
            continue
        vm = pd.to_numeric(m1[cm], errors="coerce").to_numpy(float)
        vt = pd.to_numeric(m1[ct], errors="coerce").to_numpy(float)
        diff = ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
        per[c] = int(diff.sum())
        if c == RET:
            bad_ret |= diff
        else:
            bad_feat |= diff
    n_feat_diff = int(bad_feat.sum())
    n_ret_diff = int(bad_ret.sum())
    print(f"feature-diff rows: {n_feat_diff:,} / {len(m1):,}")
    print(f"return-diff rows: {n_ret_diff:,} / {len(m1):,}")
    top = sorted(((k, v) for k, v in per.items() if isinstance(v, int) and v > 0), key=lambda x: -x[1])[:15]
    print("top differing cols:", top)

    # day split compare
    fa, va = split_days(a1)
    fb, vb = split_days(b1)
    print("fit days equal", fa == fb, "val days equal", va == vb)
    print("n TradeDates MAIN", a1["TradeDate"].nunique(), "TEST", b1["TradeDate"].nunique())

    # row-order check: sort both by KEY and compare feature matrices for fit days
    fit_a = a1.loc[a1["TradeDate"].isin(fa)].sort_values(KEY).reset_index(drop=True)
    fit_b = b1.loc[b1["TradeDate"].isin(fb)].sort_values(KEY).reset_index(drop=True)
    print("fit rows sorted MAIN", len(fit_a), "TEST", len(fit_b))
    if len(fit_a) == len(fit_b) and (fit_a[KEY].values == fit_b[KEY].values).all():
        Xm = fit_a[feats].to_numpy(dtype=np.float64)
        Xt = fit_b[feats].to_numpy(dtype=np.float64)
        same = np.isclose(Xm, Xt, rtol=0, atol=0, equal_nan=True) | (np.isnan(Xm) & np.isnan(Xt))
        # equal_nan via isclose may not work for nan; use manual
        eq = (Xm == Xt) | (np.isnan(Xm) & np.isnan(Xt))
        print("sorted fit feature cells equal", bool(eq.all()), "row diffs", int((~eq.all(axis=1)).sum()))
        ym = (pd.to_numeric(fit_a[RET], errors="coerce") > POS_THRESHOLD).to_numpy()
        yt = (pd.to_numeric(fit_b[RET], errors="coerce") > POS_THRESHOLD).to_numpy()
        # handle nan labels
        rm = pd.to_numeric(fit_a[RET], errors="coerce")
        rt = pd.to_numeric(fit_b[RET], errors="coerce")
        print("return exact equal", bool(((rm == rt) | (rm.isna() & rt.isna())).all()))
        print("label equal where both finite", bool((ym[rm.notna() & rt.notna()] == yt[rm.notna() & rt.notna()]).all()))
    else:
        print("fit key sequences differ after sort — set mismatch or order issue")
        # compare multisets of keys
        print("fit key set only MAIN", len(set(map(tuple, fit_a[KEY].itertuples(index=False, name=None))) - set(map(tuple, fit_b[KEY].itertuples(index=False, name=None)))))
        print("fit key set only TEST", len(set(map(tuple, fit_b[KEY].itertuples(index=False, name=None))) - set(map(tuple, fit_a[KEY].itertuples(index=False, name=None)))))

    # natural row order (as in cache) for fit subset — affects bagging indices
    fit_a_nat = a.loc[a["TradeDate"].isin(fa)]
    fit_b_nat = b.loc[b["TradeDate"].isin(fb)]
    print("\nnatural-order fit rows MAIN", len(fit_a_nat), "TEST", len(fit_b_nat))
    if len(fit_a_nat) == len(fit_b_nat):
        same_keys = (fit_a_nat[KEY].reset_index(drop=True) == fit_b_nat[KEY].reset_index(drop=True)).all().all()
        print("natural key order identical", bool(same_keys))
    else:
        print("natural fit row counts differ")

    # compare saved jun_jul model vs main for this week
    tp = TEST / WEEK / H / "lgbm_binary_pos.pkl"
    if tp.exists():
        tobj = pickle.loads(tp.read_bytes())
        print("\nsaved TEST model trees", tobj["model"].num_trees(), "MAIN", orig["model"].num_trees())
        print("model_to_string eq", tobj["model"].model_to_string() == orig["model"].model_to_string())
        sa = json.loads((MAIN / WEEK / H / "summary.json").read_text())
        sb = json.loads((TEST / WEEK / H / "summary.json").read_text())
        print("summaries n_fit", sa.get("n_fit_rows"), sb.get("n_fit_rows"), "best_iter", sa.get("best_iteration"), sb.get("best_iteration"))


if __name__ == "__main__":
    main()
