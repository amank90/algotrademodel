"""Reproduce 2026-06-01/10m with exact notebook recipe; isolate LGBM nondeterminism."""
from __future__ import annotations

import pickle
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
MAIN = REPO / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
TEST = REPO / (
    "data/models/v1/nifty/"
    "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_pipeline_jun_jul2026"
)
CACHE = TEST / "_cache_joined_buy_next_0945_1400_test_pipeline_jun_jul2026_f32.parquet"
KEY = ["Datetime", "side", "wing_k"]
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]
FIT_FRAC = 0.7
VAL_SPLIT_SEED = 42
LGBM_NUM_BOOST_ROUND = 3000
LGBM_EARLY_STOPPING = 80
MIN_TREES = 150
USE_RECENCY_WEIGHTS = True
WEIGHT_HALF_LIFE_DAYS = 45.0
WEIGHT_FLOOR = 0.35
WEIGHT_NORMALIZE_MEAN = True
WEEK, H = "2026-06-01", "10m"


def load_obj(p):
    return pickle.loads(p.read_bytes())


def features_X(df, feature_cols):
    X = df.reindex(columns=feature_cols)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def recency_weights(df, *, anchor):
    if not USE_RECENCY_WEIGHTS:
        return np.ones(len(df), dtype=float)
    age_days = (pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()).dt.days.to_numpy(
        dtype=float
    )
    age_days = np.clip(age_days, 0, None)
    w = np.exp(-np.log(2.0) * age_days / float(WEIGHT_HALF_LIFE_DAYS))
    w = np.clip(w, float(WEIGHT_FLOOR), 1.0)
    if WEIGHT_NORMALIZE_MEAN and len(w):
        w = w * (len(w) / w.sum())
    return w.astype(float)


def xy_w(df, label_col, feature_cols, *, anchor):
    y_raw = pd.to_numeric(df[label_col], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok], feature_cols)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    w = recency_weights(df.loc[ok], anchor=anchor)
    return X.reset_index(drop=True), y, w


def split_fit_val(train_df):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
    n_fit_days = min(n_fit_days, len(days) - 1)
    rng = np.random.default_rng(int(VAL_SPLIT_SEED))
    perm = rng.permutation(len(days))
    fit_days = set(days[perm[:n_fit_days]])
    val_days = set(days[perm[n_fit_days:]])
    return (
        train_df.loc[train_df["TradeDate"].isin(fit_days)].copy(),
        train_df.loc[train_df["TradeDate"].isin(val_days)].copy(),
    )


def train_binary(X_tr, y_tr, X_va, y_va, w_tr, w_va, feature_cols, cat, params, *, deterministic, n_jobs):
    p = dict(params)
    p["n_jobs"] = n_jobs
    if deterministic:
        p["deterministic"] = True
        p["force_row_wise"] = True
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=list(feature_cols),
        categorical_feature=cat or "auto",
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va,
        reference=dtrain,
        feature_name=list(feature_cols),
        categorical_feature=cat or "auto",
        free_raw_data=False,
    )
    booster = lgb.train(
        params=p,
        train_set=dtrain,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=False)],
    )
    best = int(booster.best_iteration or 0)
    if best < MIN_TREES:
        pref = dict(p)
        pref["min_data_in_leaf"] = min(int(pref.get("min_data_in_leaf", 200)), 80)
        pref["num_leaves"] = max(int(pref.get("num_leaves", 31)), 63)
        pref["learning_rate"] = min(float(pref.get("learning_rate", 0.03)), 0.05)
        booster = lgb.train(
            params=pref,
            train_set=dtrain,
            num_boost_round=MIN_TREES,
            valid_sets=[dtrain, dvalid],
            valid_names=["fit", "val"],
            callbacks=None,
        )
    return booster


def prepare():
    oa = load_obj(MAIN / WEEK / H / "lgbm_binary_pos.pkl")
    ob = load_obj(TEST / WEEK / H / "lgbm_binary_pos.pkl")
    feats = list(oa["features"])
    cat = list(oa.get("categorical_features") or [])
    label, tret, thr = oa["label"], oa["target_return"], float(oa["pos_threshold"])
    ts, te = pd.Timestamp(oa["train_start"]), pd.Timestamp(oa["train_end"])
    names = set(pq.ParquetFile(CACHE).schema_arrow.names)
    cols = [c for c in dict.fromkeys([*KEY, "Datetime", tret, *feats]) if c in names]
    df = pd.read_parquet(CACHE, columns=cols)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["TradeDate"] = df["Datetime"].dt.normalize()
    train_df = df.loc[(df["TradeDate"] >= ts.normalize()) & (df["TradeDate"] <= te.normalize())].copy()
    ret = pd.to_numeric(train_df[tret], errors="coerce")
    train_df[label] = np.where(ret.notna(), (ret.to_numpy() > thr).astype(np.float32), np.float32(np.nan))
    fit_df, val_df = split_fit_val(train_df)
    X_fit, y_fit, w_fit = xy_w(fit_df, label, feats, anchor=te)
    X_val, y_val, w_val = xy_w(val_df, label, feats, anchor=te)
    params = dict(oa["lgbm_params"])
    for k in ["num_iterations", "categorical_column"]:
        params.pop(k, None)
    params["scale_pos_weight"] = float(oa["scale_pos_weight"])
    params["is_unbalance"] = False
    return oa, ob, feats, cat, params, X_fit, y_fit, w_fit, X_val, y_val, w_val


def main():
    oa, ob, feats, cat, params, X_fit, y_fit, w_fit, X_val, y_val, w_val = prepare()
    print("fit/val", len(X_fit), len(X_val), "spw", params["scale_pos_weight"])

    def run(tag, det, nj):
        print(f"\n=== {tag} ===", flush=True)
        b = train_binary(
            X_fit, y_fit, X_val, y_val, w_fit, w_val, feats, cat, params,
            deterministic=det, n_jobs=nj,
        )
        s = b.model_to_string()
        print("trees", b.num_trees(), "==MAIN", s == oa["model"].model_to_string(), "==TEST", s == ob["model"].model_to_string())
        return s

    a = run("nondet_njobs-1_A", False, -1)
    b = run("nondet_njobs-1_B", False, -1)
    print("nondet A==B", a == b)
    c = run("det_njobs1_A", True, 1)
    d = run("det_njobs1_B", True, 1)
    print("det A==B", c == d)
    e = run("det_njobs-1_A", True, -1)
    f = run("det_njobs-1_B", True, -1)
    print("det n_jobs=-1 A==B", e == f)
    print("det_j1 == MAIN", c == oa["model"].model_to_string())
    print("det_j1 == TEST", c == ob["model"].model_to_string())


if __name__ == "__main__":
    main()
