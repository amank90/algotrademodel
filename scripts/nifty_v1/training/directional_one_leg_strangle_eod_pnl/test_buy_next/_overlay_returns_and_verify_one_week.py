"""Overlay missing return_* (labels) from MAIN onto jun_jul cache, retrain 2026-06-01/10m, verify vs original.

Root cause after feature overlay: return_* still differed (~80 rows) → label flips → different models.
"""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import pyarrow as pa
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
KEY = ["Datetime", "side", "wing_k"]
RETS = ["return_10m_pct", "return_15m_pct", "return_20m_pct", "return_30m_pct"]
WEEK, H = "2026-06-01", "10m"

POS_THRESHOLD = 2.0
LABEL_COL = "y_pos_10m"
RET_COL = "return_10m_pct"
FIT_FRAC = 0.7
VAL_SPLIT_SEED = 42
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


def overlay_returns() -> dict:
    print("Reading jun_jul cache...")
    test = pq.read_table(str(TEST_CACHE)).to_pandas()
    test["Datetime"] = pd.to_datetime(test["Datetime"])
    test["side"] = test["side"].astype(str)
    test["wing_k"] = pd.to_numeric(test["wing_k"], errors="coerce")
    t0, t1 = test["Datetime"].min(), test["Datetime"].max()
    print("jun_jul rows", len(test), t0, "->", t1)

    names = set(pq.ParquetFile(str(MAIN_CACHE)).schema_arrow.names)
    want = [c for c in [*KEY, *RETS] if c in names]
    print("Reading MAIN overlap returns...")
    main = pq.read_table(
        str(MAIN_CACHE),
        columns=want,
        filters=[("Datetime", ">=", pd.Timestamp(t0)), ("Datetime", "<=", pd.Timestamp(t1))],
    ).to_pandas()
    main["Datetime"] = pd.to_datetime(main["Datetime"])
    main["side"] = main["side"].astype(str)
    main["wing_k"] = pd.to_numeric(main["wing_k"], errors="coerce")
    main = main.drop_duplicates(KEY, keep="last")
    print("main overlap", len(main))

    m = test.merge(main, on=KEY, how="inner", suffixes=("_t", "_m"))
    before = {}
    bad = np.zeros(len(m), dtype=bool)
    for c in RETS:
        if f"{c}_t" not in m.columns:
            continue
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(float)
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(float)
        d = ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
        before[c] = int(d.sum())
        bad |= d
    print("return diffs BEFORE:", before, "rows", int(bad.sum()))

    # backup once
    bak = TEST / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.before_return_overlay.parquet"
    if not bak.exists():
        shutil.copy2(TEST_CACHE, bak)
        print("backup ->", bak.name)

    test2 = test.set_index(KEY, drop=False)
    main2 = main.set_index(KEY, drop=False)
    common = test2.index.intersection(main2.index)
    for c in RETS:
        if c in test2.columns and c in main2.columns:
            test2.loc[common, c] = main2.loc[common, c].to_numpy()
    test2 = test2.reset_index(drop=True)

    m2 = test2.merge(main, on=KEY, how="inner", suffixes=("_t", "_m"))
    after = {}
    bad2 = np.zeros(len(m2), dtype=bool)
    for c in RETS:
        vt = pd.to_numeric(m2[f"{c}_t"], errors="coerce").to_numpy(float)
        vm = pd.to_numeric(m2[f"{c}_m"], errors="coerce").to_numpy(float)
        d = ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
        after[c] = int(d.sum())
        bad2 |= d
    print("return diffs AFTER:", after, "rows", int(bad2.sum()))

    for c in RETS:
        if c in test2.columns and pd.api.types.is_float_dtype(test2[c]):
            test2[c] = test2[c].astype("float32")
    tmp = TEST / "_cache_joined_tmp_return_overlay.parquet"
    pq.write_table(pa.Table.from_pandas(test2, preserve_index=False), str(tmp), compression="zstd")
    tmp.replace(TEST_CACHE)
    print("wrote", TEST_CACHE.name)
    return {"before": before, "after": after, "n_after": int(bad2.sum())}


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
    age_days = (
        pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()
    ).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, 0, None)
    w = np.exp(-np.log(2.0) * age_days / float(WEIGHT_HALF_LIFE_DAYS))
    w = np.clip(w, float(WEIGHT_FLOOR), 1.0)
    if WEIGHT_NORMALIZE_MEAN and len(w):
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
    n_fit_days = min(max(1, int(np.floor(len(days) * FIT_FRAC))), len(days) - 1)
    rng = np.random.default_rng(VAL_SPLIT_SEED)
    perm = rng.permutation(len(days))
    fit_days = set(days[perm[:n_fit_days]])
    val_days = set(days[perm[n_fit_days:]])
    return (
        train_df.loc[train_df["TradeDate"].isin(fit_days)].copy(),
        train_df.loc[train_df["TradeDate"].isin(val_days)].copy(),
    )


def train_binary(X_tr, y_tr, X_va, y_va, w_tr, w_va, feature_cols, spw):
    params = dict(LGBM_PARAMS)
    if spw is not None and np.isfinite(spw) and spw > 0:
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
        callbacks=[lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=not QUIET_LGB)],
    )
    best = int(booster.best_iteration or 0)
    print("best_iteration", best)
    if best < MIN_TREES:
        print("refit to", MIN_TREES)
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


def verify_one_week() -> None:
    orig = pickle.loads((MAIN / WEEK / H / "lgbm_binary_pos.pkl").read_bytes())
    feats = list(orig["features"])
    summ = json.loads((MAIN / WEEK / H / "summary.json").read_text())
    train_start = pd.Timestamp(orig["train_start"])
    train_end = pd.Timestamp(orig["train_end"])
    oot_mon = pd.Timestamp(orig["oot_monday"])
    oot_fri = pd.Timestamp(summ["oot_friday"])

    need = list(dict.fromkeys([*KEY, RET_COL, *feats]))
    names = set(pq.ParquetFile(str(TEST_CACHE)).schema_arrow.names)
    cols = [c for c in need if c in names]
    print("train from jun_jul cache after return overlay...")
    df = pq.read_table(
        str(TEST_CACHE),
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
    fit_df, val_df = split_fit_val(train_df)
    X_fit, y_fit, w_fit = xy_w(fit_df, feats, anchor=train_end)
    X_val, y_val, w_val = xy_w(val_df, feats, anchor=train_end)
    X_oot, _ = xy(oot_df, feats)
    spw = float((y_fit == 0).sum()) / float((y_fit == 1).sum())
    print("n_fit/val/oot", len(y_fit), len(y_val), len(X_oot), "spw", spw)
    print("expected", summ.get("n_fit_rows"), summ.get("n_val_rows"), summ.get("n_oot_rows"), orig.get("scale_pos_weight"))
    print("spw match", np.isclose(spw, orig.get("scale_pos_weight")))
    print("counts match", len(y_fit) == summ.get("n_fit_rows") and len(y_val) == summ.get("n_val_rows"))

    model = train_binary(X_fit, y_fit, X_val, y_val, w_fit, w_val, feats, spw)
    p0 = predict_proba(orig["model"], X_oot)
    p1 = predict_proba(model, X_oot)
    print(
        f"orig vs jun_jul-retrain: identical={(p0 == p1).sum():,}/{len(p0):,} "
        f"max|d|={np.max(np.abs(p0 - p1)):.6g} corr={np.corrcoef(p0, p1)[0, 1]:.6f}"
    )
    print("model_to_string eq", orig["model"].model_to_string() == model.model_to_string())
    thr = 0.60
    dis = int(((p0 >= thr) != (p1 >= thr)).sum())
    print(f"gate {thr} disagree {dis} ({dis / len(p0) * 100:.2f}%)")
    ok = (p0 == p1).all() and (orig["model"].model_to_string() == model.model_to_string())
    print("REPLICATE_OK" if ok else "REPLICATE_FAIL")


def main() -> None:
    meta = overlay_returns()
    print("overlay meta", meta)
    if meta["n_after"] != 0:
        raise SystemExit("return overlay incomplete")
    verify_one_week()


if __name__ == "__main__":
    main()
