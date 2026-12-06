"""One-week replication test: retrain 2026-06-01/10m from MAIN cache and compare to saved original.

Does not overwrite any models. Prints whether we can reproduce the booster/preds.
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

MAIN = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
)
CACHE = MAIN / "_cache_joined_buy_next_0945_1400_f32.parquet"
WEEK = "2026-06-01"
H = "10m"
ORIG_PKL = MAIN / WEEK / H / "lgbm_binary_pos.pkl"
ORIG_SUM = MAIN / WEEK / H / "summary.json"

POS_THRESHOLD = 2.0
RET_COL = "return_10m_pct"
LABEL_COL = "y_pos_10m"
FIT_FRAC = 0.7
VAL_SPLIT_SEED = 42
VAL_SPLIT_MODE = "random"
USE_RECENCY_WEIGHTS = True
WEIGHT_HALF_LIFE_DAYS = 45.0
WEIGHT_FLOOR = 0.35
WEIGHT_NORMALIZE_MEAN = True
USE_SCALE_POS_WEIGHT = True
LGBM_NUM_BOOST_ROUND = 3000
LGBM_EARLY_STOPPING = 80
MIN_TREES = 150
QUIET_LGB = True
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


def cast_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def features_X(df: pd.DataFrame, feature_cols: list[str]) -> pd.DataFrame:
    X = df.reindex(columns=feature_cols)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    return cast_categoricals(X)


def recency_weights(df: pd.DataFrame, *, anchor: pd.Timestamp) -> np.ndarray:
    if not USE_RECENCY_WEIGHTS:
        return np.ones(len(df), dtype=float)
    age_days = (
        pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()
    ).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, 0, None)
    w = np.exp(-np.log(2.0) * age_days / float(WEIGHT_HALF_LIFE_DAYS))
    w = np.clip(w, float(WEIGHT_FLOOR), 1.0)
    if WEIGHT_NORMALIZE_MEAN and len(w):
        w = w * (len(w) / w.sum())
    return w.astype(float)


def xy_w(df: pd.DataFrame, feature_cols: list[str], *, anchor: pd.Timestamp):
    y_raw = pd.to_numeric(df[LABEL_COL], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok], feature_cols)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    w = recency_weights(df.loc[ok], anchor=anchor)
    return X.reset_index(drop=True), y, w


def xy(df: pd.DataFrame, feature_cols: list[str]):
    y_raw = pd.to_numeric(df[LABEL_COL], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok], feature_cols)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    return X.reset_index(drop=True), y


def split_fit_val(train_df: pd.DataFrame):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
    n_fit_days = min(n_fit_days, len(days) - 1)
    rng = np.random.default_rng(int(VAL_SPLIT_SEED))
    perm = rng.permutation(len(days))
    fit_days = set(days[perm[:n_fit_days]])
    val_days = set(days[perm[n_fit_days:]])
    fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
    val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()
    return fit_df, val_df, len(fit_days), len(val_days)


def train_binary(X_tr, y_tr, X_va, y_va, w_tr, w_va, feature_cols, scale_pos_weight, params):
    p = dict(params)
    if scale_pos_weight is not None and np.isfinite(scale_pos_weight) and scale_pos_weight > 0:
        p["scale_pos_weight"] = float(scale_pos_weight)
        p["is_unbalance"] = False
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=list(feature_cols),
        categorical_feature=CAT_FEATURES,
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va,
        reference=dtrain,
        feature_name=list(feature_cols),
        categorical_feature=CAT_FEATURES,
        free_raw_data=False,
    )
    callbacks = [lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=not QUIET_LGB)]
    booster = lgb.train(
        params=p,
        train_set=dtrain,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=callbacks,
    )
    best = int(booster.best_iteration or 0)
    print(f"  early-stop best_iteration={best}")
    if best < MIN_TREES:
        print(f"  best < MIN_TREES={MIN_TREES} -> refit path")
        params_refit = dict(p)
        params_refit["min_data_in_leaf"] = min(int(params_refit.get("min_data_in_leaf", 200)), 80)
        params_refit["num_leaves"] = max(int(params_refit.get("num_leaves", 31)), 63)
        params_refit["learning_rate"] = min(float(params_refit.get("learning_rate", 0.03)), 0.05)
        booster = lgb.train(
            params=params_refit,
            train_set=dtrain,
            num_boost_round=MIN_TREES,
            valid_sets=[dtrain, dvalid],
            valid_names=["fit", "val"],
            callbacks=None,
        )
    return booster


def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    if n_iter <= 0:
        n_iter = -1
    return booster.predict(X.to_numpy(dtype=float), num_iteration=n_iter)


def main() -> None:
    print("WEEK", WEEK, H)
    print("ORIG", ORIG_PKL)
    print("CACHE", CACHE)
    orig = pickle.loads(ORIG_PKL.read_bytes())
    feature_cols = list(orig["features"])
    summ = json.loads(ORIG_SUM.read_text(encoding="utf-8"))
    train_start = pd.Timestamp(orig["train_start"])
    train_end = pd.Timestamp(orig["train_end"])
    oot_mon = pd.Timestamp(orig["oot_monday"])
    oot_fri = pd.Timestamp(summ["oot_friday"])
    print("train", train_start.date(), "->", train_end.date())
    print("oot", oot_mon.date(), "->", oot_fri.date())
    print("orig scale_pos_weight", orig.get("scale_pos_weight"))
    print("orig num_trees", orig["model"].num_trees())
    print("orig model_to_string hash len", len(orig["model"].model_to_string()))

    need = list(
        dict.fromkeys(
            [
                "Datetime",
                "side",
                "wing_k",
                RET_COL,
                *feature_cols,
            ]
        )
    )
    names = set(pq.ParquetFile(str(CACHE)).schema_arrow.names)
    if LABEL_COL in names:
        need.append(LABEL_COL)
    cols = [c for c in need if c in names]
    print("reading MAIN cache columns", len(cols), "...")
    df = pq.read_table(
        str(CACHE),
        columns=cols,
        filters=[
            ("Datetime", ">=", train_start),
            ("Datetime", "<", oot_fri + pd.Timedelta(days=1)),
        ],
    ).to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["TradeDate"] = df["Datetime"].dt.normalize()
    if LABEL_COL not in df.columns:
        ret = pd.to_numeric(df[RET_COL], errors="coerce")
        df[LABEL_COL] = (ret > POS_THRESHOLD).astype(float)
        df.loc[ret.isna(), LABEL_COL] = np.nan
    else:
        # ensure consistent with return threshold if both present
        pass

    train_df = df.loc[
        (df["TradeDate"] >= train_start.normalize())
        & (df["TradeDate"] <= train_end.normalize())
    ].copy()
    oot_df = df.loc[
        (df["TradeDate"] >= oot_mon.normalize()) & (df["TradeDate"] <= oot_fri.normalize())
    ].copy()
    print("train_df", len(train_df), "days", train_df["TradeDate"].nunique())
    print("oot_df", len(oot_df))

    fit_df, val_df, n_fit_days, n_val_days = split_fit_val(train_df)
    print("fit/val days", n_fit_days, n_val_days, "rows", len(fit_df), len(val_df))

    X_fit, y_fit, w_fit = xy_w(fit_df, feature_cols, anchor=train_end)
    X_val, y_val, w_val = xy_w(val_df, feature_cols, anchor=train_end)
    X_oot, y_oot = xy(oot_df, feature_cols)
    print("labelled fit/val/oot", len(y_fit), len(y_val), len(y_oot))
    print("summary expected n_fit/n_val/n_oot", summ.get("n_fit_rows"), summ.get("n_val_rows"), summ.get("n_oot_rows"))
    n_pos = int((y_fit == 1).sum())
    n_neg = int((y_fit == 0).sum())
    spw = (float(n_neg) / float(n_pos)) if (USE_SCALE_POS_WEIGHT and n_pos > 0) else None
    print("spw recomputed", spw, "orig", orig.get("scale_pos_weight"), "match", np.isclose(spw, orig.get("scale_pos_weight")))

    # --- A) train twice with current params (n_jobs=-1) ---
    print("\n=== A) retrain twice on MAIN cache (same recipe as original) ===")
    m1 = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feature_cols, spw, LGBM_PARAMS)
    m2 = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feature_cols, spw, LGBM_PARAMS)
    p1 = predict_proba(m1, X_oot)
    p2 = predict_proba(m2, X_oot)
    print(
        f"retrain1 vs retrain2: identical={(p1 == p2).sum():,}/{len(p1):,} "
        f"max|d|={np.max(np.abs(p1 - p2)):.6g}"
    )
    print("trees", m1.num_trees(), m2.num_trees(), "model_str_eq", m1.model_to_string() == m2.model_to_string())

    # --- B) compare to original saved booster on same OOT X ---
    print("\n=== B) retrain1 vs ORIGINAL saved booster (same OOT X from MAIN) ===")
    p0 = predict_proba(orig["model"], X_oot)
    print(
        f"orig vs retrain1: identical={(p0 == p1).sum():,}/{len(p0):,} "
        f"close1e-6={np.isclose(p0, p1, rtol=0, atol=1e-6).sum():,}/{len(p0):,} "
        f"max|d|={np.max(np.abs(p0 - p1)):.6g} mean|d|={np.mean(np.abs(p0 - p1)):.6g} "
        f"corr={np.corrcoef(p0, p1)[0, 1]:.6f}"
    )
    thr = 0.60
    dis = ((p0 >= thr) != (p1 >= thr)).sum()
    print(f"gate {thr} disagree: {dis:,} ({dis / len(p0) * 100:.2f}%)")
    print("model_to_string eq orig?", orig["model"].model_to_string() == m1.model_to_string())
    print("num_trees orig/retrain", orig["model"].num_trees(), m1.num_trees())

    # --- C) deterministic single-thread retrain twice ---
    print("\n=== C) deterministic+force_row_wise+n_jobs=1, train twice ===")
    params_det = dict(LGBM_PARAMS)
    params_det["n_jobs"] = 1
    params_det["deterministic"] = True
    params_det["force_row_wise"] = True
    md1 = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feature_cols, spw, params_det)
    md2 = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feature_cols, spw, params_det)
    pd1 = predict_proba(md1, X_oot)
    pd2 = predict_proba(md2, X_oot)
    print(
        f"det1 vs det2: identical={(pd1 == pd2).sum():,}/{len(pd1):,} "
        f"max|d|={np.max(np.abs(pd1 - pd2)):.6g}"
    )
    print(
        f"orig vs det1: identical={(p0 == pd1).sum():,}/{len(p0):,} "
        f"max|d|={np.max(np.abs(p0 - pd1)):.6g} corr={np.corrcoef(p0, pd1)[0, 1]:.6f}"
    )

    print("\nDONE")


if __name__ == "__main__":
    main()
