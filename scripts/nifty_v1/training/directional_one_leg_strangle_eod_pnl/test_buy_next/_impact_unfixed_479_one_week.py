"""Quantify model change for 2026-06-01/10m when trained WITHOUT the ~479 feature fix.

Trains on before_old_overlay cache; also reports features-fixed/returns-unfixed for contrast.
Compares OOT preds vs original Nov 3 booster on the SAME OOT X (from MAIN / fixed cache).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import lightgbm as lgb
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
UNFIXED = TEST / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.before_old_overlay.parquet"
FEAT_FIXED_RET_BAD = TEST / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.before_return_overlay.parquet"
WEEK, H = "2026-06-01", "10m"
KEY = ["Datetime", "side", "wing_k"]
POS_THRESHOLD = 2.0
RET_COL = "return_10m_pct"
LABEL_COL = "y_pos_10m"
FIT_FRAC, VAL_SPLIT_SEED = 0.7, 42
WEIGHT_HALF_LIFE_DAYS, WEIGHT_FLOOR = 45.0, 0.35
LGBM_NUM_BOOST_ROUND, LGBM_EARLY_STOPPING, MIN_TREES = 3000, 80, 150
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]
CAT_FEATURES = ["day_of_week"]
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.03,
    "num_leaves": 31,
    "max_depth": 6,
    "min_data_in_leaf": 120,
    "min_gain_to_split": 0.0,
    "feature_fraction": 0.7,
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "lambda_l1": 0.5,
    "lambda_l2": 1.0,
    "max_bin": 255,
    "is_unbalance": False,
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}


def cast_categoricals(X):
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def features_X(df, feature_cols):
    X = df.reindex(columns=feature_cols)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    return cast_categoricals(X)


def recency_weights(df, *, anchor):
    age = (pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()).dt.days.to_numpy(float)
    w = np.exp(-np.log(2.0) * np.clip(age, 0, None) / WEIGHT_HALF_LIFE_DAYS)
    w = np.clip(w, WEIGHT_FLOOR, 1.0)
    w = w * (len(w) / w.sum())
    return w.astype(float)


def xy_w(df, feature_cols, *, anchor):
    y_raw = pd.to_numeric(df[LABEL_COL], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok], feature_cols)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    w = recency_weights(df.loc[ok], anchor=anchor)
    return X.reset_index(drop=True), y, w


def xy(df, feature_cols):
    y_raw = pd.to_numeric(df[LABEL_COL], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok], feature_cols)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    return X.reset_index(drop=True), y


def split_fit_val(train_df):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    n_fit = min(max(1, int(np.floor(len(days) * FIT_FRAC))), len(days) - 1)
    rng = np.random.default_rng(VAL_SPLIT_SEED)
    perm = rng.permutation(len(days))
    fit_days, val_days = set(days[perm[:n_fit]]), set(days[perm[n_fit:]])
    return (
        train_df.loc[train_df["TradeDate"].isin(fit_days)].copy(),
        train_df.loc[train_df["TradeDate"].isin(val_days)].copy(),
    )


def train_binary(X_tr, y_tr, X_va, y_va, w_tr, w_va, feature_cols, spw):
    params = dict(LGBM_PARAMS)
    params["scale_pos_weight"] = float(spw)
    params["is_unbalance"] = False
    dtrain = lgb.Dataset(
        X_tr, label=y_tr, weight=w_tr, feature_name=list(feature_cols),
        categorical_feature=CAT_FEATURES, free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va, label=y_va, weight=w_va, reference=dtrain, feature_name=list(feature_cols),
        categorical_feature=CAT_FEATURES, free_raw_data=False,
    )
    booster = lgb.train(
        params=params, train_set=dtrain, num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[dtrain, dvalid], valid_names=["fit", "val"],
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
    )
    if int(booster.best_iteration or 0) < MIN_TREES:
        pr = dict(params)
        pr["min_data_in_leaf"] = min(int(pr.get("min_data_in_leaf", 200)), 80)
        pr["num_leaves"] = max(int(pr.get("num_leaves", 31)), 63)
        pr["learning_rate"] = min(float(pr.get("learning_rate", 0.03)), 0.05)
        booster = lgb.train(
            params=pr, train_set=dtrain, num_boost_round=MIN_TREES,
            valid_sets=[dtrain, dvalid], valid_names=["fit", "val"], callbacks=None,
        )
    return booster


def predict_proba(booster, X):
    n_iter = int(booster.best_iteration or 0)
    if n_iter <= 0:
        n_iter = -1
    return booster.predict(X.to_numpy(dtype=float), num_iteration=n_iter)


def load_train_oot(cache: Path, feature_cols, train_start, train_end, oot_mon, oot_fri):
    need = list(dict.fromkeys([*KEY, RET_COL, *feature_cols]))
    names = set(pq.ParquetFile(str(cache)).schema_arrow.names)
    cols = [c for c in need if c in names]
    df = pq.read_table(
        str(cache),
        columns=cols,
        filters=[("Datetime", ">=", train_start), ("Datetime", "<", oot_fri + pd.Timedelta(days=1))],
    ).to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["TradeDate"] = df["Datetime"].dt.normalize()
    ret = pd.to_numeric(df[RET_COL], errors="coerce")
    df[LABEL_COL] = (ret > POS_THRESHOLD).astype(float)
    df.loc[ret.isna(), LABEL_COL] = np.nan
    train_df = df.loc[
        (df["TradeDate"] >= train_start.normalize()) & (df["TradeDate"] <= train_end.normalize())
    ].copy()
    oot_df = df.loc[
        (df["TradeDate"] >= oot_mon.normalize()) & (df["TradeDate"] <= oot_fri.normalize())
    ].copy()
    return train_df, oot_df


def count_train_diffs(cache: Path, feature_cols, train_start, train_end):
    """Feature + return diffs vs MAIN on train window."""
    need = list(dict.fromkeys([*KEY, RET_COL, *feature_cols]))
    a = pq.read_table(
        str(MAIN_CACHE),
        columns=[c for c in need if c in set(pq.ParquetFile(str(MAIN_CACHE)).schema_arrow.names)],
        filters=[("Datetime", ">=", train_start), ("Datetime", "<=", train_end)],
    ).to_pandas()
    b = pq.read_table(
        str(cache),
        columns=[c for c in need if c in set(pq.ParquetFile(str(cache)).schema_arrow.names)],
        filters=[("Datetime", ">=", train_start), ("Datetime", "<=", train_end)],
    ).to_pandas()
    for d in (a, b):
        d["Datetime"] = pd.to_datetime(d["Datetime"])
        d["side"] = d["side"].astype(str)
        d["wing_k"] = pd.to_numeric(d["wing_k"], errors="coerce")
    m = a.merge(b, on=KEY, how="inner", suffixes=("_m", "_t"))
    bad_f = np.zeros(len(m), dtype=bool)
    for c in feature_cols:
        if c in KEY:
            continue
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(float)
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(float)
        bad_f |= ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
    vm = pd.to_numeric(m[f"{RET_COL}_m"], errors="coerce").to_numpy(float)
    vt = pd.to_numeric(m[f"{RET_COL}_t"], errors="coerce").to_numpy(float)
    bad_r = ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
    both = np.isfinite(vm) & np.isfinite(vt)
    lab_flip = ((vm > POS_THRESHOLD) != (vt > POS_THRESHOLD)) & both
    return {
        "n": len(m),
        "feat_diff_rows": int(bad_f.sum()),
        "feat_diff_pct": 100.0 * bad_f.mean(),
        "ret_diff_rows": int(bad_r.sum()),
        "label_flip_rows": int(lab_flip.sum()),
    }


def run_case(name: str, cache: Path, feature_cols, train_start, train_end, oot_mon, oot_fri, X_oot_ref, p_orig):
    print(f"\n=== CASE: {name} ===")
    print("cache", cache.name)
    diffs = count_train_diffs(cache, feature_cols, train_start, train_end)
    print("train-window vs MAIN:", diffs)
    train_df, _oot_from_cache = load_train_oot(cache, feature_cols, train_start, train_end, oot_mon, oot_fri)
    fit_df, val_df = split_fit_val(train_df)
    X_fit, y_fit, w_fit = xy_w(fit_df, feature_cols, anchor=train_end)
    X_val, y_val, w_val = xy_w(val_df, feature_cols, anchor=train_end)
    spw = float((y_fit == 0).sum()) / float(max((y_fit == 1).sum(), 1))
    print("n_fit/val", len(y_fit), len(y_val), "spw", spw)
    model = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feature_cols, spw)
    # score on REFERENCE OOT X (original/fixed) so only the model differs
    p = predict_proba(model, X_oot_ref)
    d = np.abs(p_orig - p)
    thr = 0.60
    gate = ((p_orig >= thr) != (p >= thr)).sum()
    print(
        f"vs ORIG on same OOT X: identical={(p_orig == p).sum():,}/{len(p):,} "
        f"close1e-3={np.isclose(p_orig, p, rtol=0, atol=1e-3).sum():,}/{len(p):,} "
        f"max|d|={d.max():.6g} mean|d|={d.mean():.6g} median|d|={np.median(d):.6g} "
        f"corr={np.corrcoef(p_orig, p)[0, 1]:.6f}"
    )
    print(f"gate {thr} disagree: {gate:,} ({100.0 * gate / len(p):.2f}%)")
    # also AND-gate style: both horizons not available; report p>=0.5 / 0.7 too
    for t in (0.50, 0.54, 0.70):
        g = int(((p_orig >= t) != (p >= t)).sum())
        print(f"  thr {t}: disagree {g} ({100.0 * g / len(p):.2f}%)")
    return {"name": name, **diffs, "max_abs": float(d.max()), "mean_abs": float(d.mean()),
            "corr": float(np.corrcoef(p_orig, p)[0, 1]), "gate60_pct": 100.0 * gate / len(p),
            "model_eq": model.model_to_string() == pickle.loads((MAIN / WEEK / H / "lgbm_binary_pos.pkl").read_bytes())["model"].model_to_string()}


def main():
    orig = pickle.loads((MAIN / WEEK / H / "lgbm_binary_pos.pkl").read_bytes())
    feats = list(orig["features"])
    summ = json.loads((MAIN / WEEK / H / "summary.json").read_text())
    train_start = pd.Timestamp(orig["train_start"])
    train_end = pd.Timestamp(orig["train_end"])
    oot_mon = pd.Timestamp(orig["oot_monday"])
    oot_fri = pd.Timestamp(summ["oot_friday"])
    print("WEEK", WEEK, H)
    print("train", train_start.date(), "->", train_end.date())

    # reference OOT X from MAIN (same as original scoring inputs for this week)
    _, oot_main = load_train_oot(MAIN_CACHE, feats, train_start, train_end, oot_mon, oot_fri)
    X_oot_ref, _ = xy(oot_main, feats)
    p_orig = predict_proba(orig["model"], X_oot_ref)
    print("ref OOT rows", len(X_oot_ref))

    run_case(
        "NO_FIX (before feature overlay ~479 feat diffs + return diffs)",
        UNFIXED, feats, train_start, train_end, oot_mon, oot_fri, X_oot_ref, p_orig,
    )
    run_case(
        "FEAT_FIXED_ONLY (returns still wrong)",
        FEAT_FIXED_RET_BAD, feats, train_start, train_end, oot_mon, oot_fri, X_oot_ref, p_orig,
    )
    print("\nDONE")


if __name__ == "__main__":
    main()
