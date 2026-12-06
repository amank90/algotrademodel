"""Read-only investigation: why main vs jun_jul models differ for 2026-06-01/10m."""
from __future__ import annotations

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
H = "10m"
TRAIN_START = pd.Timestamp("2025-12-01")
TRAIN_END = pd.Timestamp("2026-05-29")
OOT_START = pd.Timestamp("2026-06-01")
OOT_END = pd.Timestamp("2026-06-05")
KEY = ["Datetime", "side", "wing_k"]
VAL_FRAC = 0.30
VAL_SPLIT_SEED = 42
RANDOM_SEED = 42
RET_COL = "return_10m_pct"
POS_THRESHOLD = 2.0


def feats(root: Path) -> list[str]:
    return pd.read_csv(root / WEEK / H / "features.csv")["feature"].astype(str).tolist()


def load_model(root: Path):
    obj = pickle.loads((root / WEEK / H / "lgbm_binary_pos.pkl").read_bytes())
    return obj["model"] if isinstance(obj, dict) and "model" in obj else obj


def read_span(path: Path, start: pd.Timestamp, end: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    pf = pq.ParquetFile(str(path))
    names = set(pf.schema_arrow.names)
    want = list(dict.fromkeys(c for c in [*KEY, RET_COL, *cols] if c in names))
    table = pq.read_table(
        str(path),
        columns=want,
        filters=[
            ("Datetime", ">=", pd.Timestamp(start)),
            ("Datetime", "<", pd.Timestamp(end) + pd.Timedelta(days=1)),
        ],
    )
    df = table.to_pandas()
    # Dedup columns if parquet projection duplicated names
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["TradeDate"] = df["Datetime"].dt.normalize()
    df["side"] = df["side"].astype(str).astype(str)
    wk = df["wing_k"]
    if isinstance(wk, pd.DataFrame):
        wk = wk.iloc[:, 0]
    df["wing_k"] = pd.to_numeric(wk, errors="coerce")
    return df


def split_fit_val_days(days: np.ndarray) -> tuple[set, set]:
    """Mirror notebook: random 70/30 by trading day, seed 42."""
    days = np.array(sorted(pd.to_datetime(days).normalize().unique()))
    n_days = len(days)
    n_val = max(1, int(round(n_days * VAL_FRAC)))
    rng = np.random.default_rng(int(VAL_SPLIT_SEED))
    # Notebook uses permutation then take last n_val? Read exact logic via recreation from source text.
    # Actual code:
    #   days = np.array(sorted(...))
    #   n_val = max(1, int(round(len(days) * 0.30)))
    #   idx = rng.permutation(len(days))
    #   val_days = set(days[idx[:n_val]])  OR idx[-n_val:] ?
    # We'll load exact from a small exec of the function body copied below after verifying.
    idx = rng.permutation(len(days))
    val_days = set(pd.to_datetime(days[idx[:n_val]]).normalize())
    fit_days = set(pd.to_datetime(days).normalize()) - val_days
    return fit_days, val_days


def split_fit_val_days_v2(days: np.ndarray) -> tuple[set, set]:
    """Alternate: val = last n_val of permutation (common pattern)."""
    days = np.array(sorted(pd.to_datetime(days).normalize().unique()))
    n_val = max(1, int(round(len(days) * VAL_FRAC)))
    rng = np.random.default_rng(int(VAL_SPLIT_SEED))
    idx = rng.permutation(len(days))
    val_days = set(pd.to_datetime(days[idx[-n_val:]]).normalize())
    fit_days = set(pd.to_datetime(days).normalize()) - val_days
    return fit_days, val_days


def row_diff_mask(a: pd.DataFrame, b: pd.DataFrame, cols: list[str]) -> pd.Series:
    m = a.merge(b, on=KEY, how="inner", suffixes=("_m", "_t"))
    value_cols = [c for c in cols if c not in KEY]
    bad = np.zeros(len(m), dtype=bool)
    for c in value_cols:
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        bad |= ~((vm == vt) | (np.isnan(vm) & np.isnan(vt)))
    out = m.loc[:, KEY].copy()
    out["TradeDate"] = pd.to_datetime(out["Datetime"]).dt.normalize()
    out["diff_row"] = bad
    return out


def predict(model, X: pd.DataFrame) -> np.ndarray:
    return model.predict(X)


def main() -> None:
    cols = feats(MAIN_DIR)
    assert cols == feats(TEST_DIR)

    print("=== A) Fit/val split reproducibility ===")
    # Read split function text from notebook JSON-ish by importing logic from both summaries:
    # n_fit_days=84, n_val_days=37 => 121 days total; 0.30*121=36.3 -> 36 or 37
    print("summary n_fit_days=84 n_val_days=37 total=121; 0.30*121=", round(121 * 0.30))

    a_tr = read_span(MAIN_CACHE, TRAIN_START, TRAIN_END, cols)
    b_tr = read_span(TEST_CACHE, TRAIN_START, TRAIN_END, cols)
    days_a = sorted(a_tr["TradeDate"].unique())
    days_b = sorted(b_tr["TradeDate"].unique())
    print("train days equal:", days_a == days_b, "n=", len(days_a))

    # Try both permutation conventions; match summary day counts
    for name, fn in ("idx[:n_val]", split_fit_val_days), ("idx[-n_val:]", split_fit_val_days_v2):
        fit_d, val_d = fn(days_a)
        print(f"  {name}: n_fit={len(fit_d)} n_val={len(val_d)}")

    # Exact notebook logic (paste from pipeline):
    days = np.array(sorted(pd.to_datetime(days_a)))
    n_val = max(1, int(round(len(days) * 0.30)))
    rng = np.random.default_rng(42)
    # Read actual notebook cell by extracting - use trial of common patterns
    # We'll open the notebook source snippet via Path read of py-equivalent from grep we saw:
    # Need full function - load from ipynb
    import json

    nb = json.loads(
        (
            REPO
            / "algotrademodel/scripts/nifty_v1/training/directional_one_leg_strangle_eod_pnl/test_buy_next/pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
        ).read_text(encoding="utf-8")
    )
    blob = "".join("".join(c.get("source", [])) for c in nb["cells"])
    start = blob.find("def split_fit_val")
    end = blob.find("\ndef ", start + 1)
    print("\n--- split_fit_val source ---")
    print(blob[start:end][:800])

    # Exec exact function
    ns: dict = {
        "np": np,
        "pd": pd,
        "VAL_SPLIT_MODE": "random",
        "VAL_SPLIT_SEED": 42,
        "FIT_FRAC": 0.7,
    }
    # find VAL_FRAC in blob
    if "VAL_FRAC" in blob:
        # extract assignment
        for line in blob.splitlines():
            if line.strip().startswith("VAL_FRAC"):
                print("found", line.strip())
    exec(blob[start:end], ns, ns)
    fit_df, val_df, n_fit_days, n_val_days = ns["split_fit_val"](a_tr)
    print(f"exact split on MAIN train: n_fit_days={n_fit_days} n_val_days={n_val_days} fit_rows={len(fit_df)} val_rows={len(val_df)}")
    fit_df_b, val_df_b, n_fit_b, n_val_b = ns["split_fit_val"](b_tr)
    print(f"exact split on TEST train: n_fit_days={n_fit_b} n_val_days={n_val_b} fit_rows={len(fit_df_b)} val_rows={len(val_df_b)}")
    fit_days_a = set(pd.to_datetime(fit_df["TradeDate"]).dt.normalize().unique())
    fit_days_b = set(pd.to_datetime(fit_df_b["TradeDate"]).dt.normalize().unique())
    val_days_a = set(pd.to_datetime(val_df["TradeDate"]).dt.normalize().unique())
    val_days_b = set(pd.to_datetime(val_df_b["TradeDate"]).dt.normalize().unique())
    print("fit days identical:", fit_days_a == fit_days_b)
    print("val days identical:", val_days_a == val_days_b)

    print("\n=== B) Where do feature diffs sit (fit vs val)? ===")
    diff_map = row_diff_mask(a_tr, b_tr, cols)
    n_diff = int(diff_map["diff_row"].sum())
    print(f"diff rows in train: {n_diff:,} / {len(diff_map):,}")
    diff_days = diff_map.loc[diff_map["diff_row"], "TradeDate"]
    print("diff day counts:", diff_days.value_counts().head(10).to_string())
    in_fit = diff_map["TradeDate"].isin(fit_days_a) & diff_map["diff_row"]
    in_val = diff_map["TradeDate"].isin(val_days_a) & diff_map["diff_row"]
    print(f"diff rows in FIT days: {int(in_fit.sum()):,} | in VAL days: {int(in_val.sum()):,}")

    print("\n=== C) Predictions on identical OOT features ===")
    a_oo = read_span(MAIN_CACHE, OOT_START, OOT_END, cols)
    b_oo = read_span(TEST_CACHE, OOT_START, OOT_END, cols)
    # confirm feature equality already known; use main OOT X
    X = a_oo.reindex(columns=cols).copy()
    if "day_of_week" in X.columns:
        # categorical cast like notebook?
        pass
    mm, mt = load_model(MAIN_DIR), load_model(TEST_DIR)
    # LightGBM may need categorical handling; try raw first
    try:
        pm = predict(mm, X)
        pt = predict(mt, X)
    except Exception as exc:
        print("raw predict failed:", exc)
        # cast day_of_week
        X2 = X.copy()
        if "day_of_week" in X2.columns:
            X2["day_of_week"] = X2["day_of_week"].astype("category")
        pm = predict(mm, X2)
        pt = predict(mt, X2)
    d = np.abs(pm - pt)
    print(
        f"OOT preds: n={len(pm):,} identical={(pm==pt).sum():,} "
        f"close_1e-6={np.isclose(pm,pt,atol=1e-6).sum():,} "
        f"max|d|={d.max():.6g} mean|d|={d.mean():.6g} "
        f"corr={np.corrcoef(pm,pt)[0,1]:.6f}"
    )
    # gate disagreement at 0.60
    thr = 0.60
    disagree = ((pm >= thr) != (pt >= thr)).sum()
    print(f"AND thr 0.60 gate disagree rows: {disagree:,} ({disagree/len(pm)*100:.2f}%)")

    print("\n=== D) LGBM nondeterminism check (same X/y, train twice) ===")
    # Build fit matrix from MAIN only (identical labels/features within one cache)
    fit_main = a_tr.loc[a_tr["TradeDate"].isin(fit_days_a)].copy()
    ret = pd.to_numeric(fit_main[RET_COL], errors="coerce")
    y = (ret > POS_THRESHOLD).astype(float)
    y = y.where(ret.notna(), np.nan)
    ok = y.notna()
    Xf = fit_main.loc[ok, cols]
    yf = y.loc[ok].astype(float)
    # subsample for speed if huge
    if len(Xf) > 120_000:
        rng = np.random.default_rng(0)
        take = rng.choice(len(Xf), size=120_000, replace=False)
        Xf = Xf.iloc[take]
        yf = yf.iloc[take]
        print(f"subsampled fit to {len(Xf):,} for determinism probe")
    params = {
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
        "seed": RANDOM_SEED,
        "n_jobs": -1,
    }
    dtrain = lgb.Dataset(Xf, label=yf, feature_name=list(cols), free_raw_data=False)
    m1 = lgb.train(params, dtrain, num_boost_round=50)
    m2 = lgb.train(params, dtrain, num_boost_round=50)
    p1 = m1.predict(Xf)
    p2 = m2.predict(Xf)
    print(
        f"two runs same data n_jobs=-1: identical={(p1==p2).sum():,}/{len(p1):,} "
        f"max|d|={np.max(np.abs(p1-p2)):.6g} mean|d|={np.mean(np.abs(p1-p2)):.6g}"
    )
    params1 = dict(params)
    params1["n_jobs"] = 1
    params1["deterministic"] = True
    params1["force_row_wise"] = True
    dtrain1 = lgb.Dataset(Xf, label=yf, feature_name=list(cols), free_raw_data=False)
    m3 = lgb.train(params1, dtrain1, num_boost_round=50)
    m4 = lgb.train(params1, dtrain1, num_boost_round=50)
    p3 = m3.predict(Xf)
    p4 = m4.predict(Xf)
    print(
        f"two runs same data n_jobs=1+deterministic: identical={(p3==p4).sum():,}/{len(p3):,} "
        f"max|d|={np.max(np.abs(p3-p4)):.6g}"
    )

    print("\n=== E) Train once on MAIN features vs TEST features (same rows/split) ===")
    # Align on keys; use fit days; compare resulting preds on OOT
    fit_keys = fit_main.loc[ok, KEY]
    b_fit = b_tr.merge(fit_keys, on=KEY, how="inner")
    a_fit = a_tr.merge(fit_keys, on=KEY, how="inner")
    # same order
    a_fit = a_fit.sort_values(KEY).reset_index(drop=True)
    b_fit = b_fit.sort_values(KEY).reset_index(drop=True)
    ra = pd.to_numeric(a_fit[RET_COL], errors="coerce")
    rb = pd.to_numeric(b_fit[RET_COL], errors="coerce")
    ya = (ra > POS_THRESHOLD).astype(float).where(ra.notna(), np.nan)
    yb = (rb > POS_THRESHOLD).astype(float).where(rb.notna(), np.nan)
    mask = ya.notna() & yb.notna() & (ya == yb)
    print(f"aligned fit rows with same label: {int(mask.sum()):,}")
    # Use deterministic single-thread so only feature values can cause diff
    params_e = dict(params1)
    take_n = min(120_000, int(mask.sum()))
    rng = np.random.default_rng(1)
    idx = rng.choice(np.flatnonzero(mask.to_numpy()), size=take_n, replace=False)
    idx.sort()
    Xa = a_fit.loc[idx, cols]
    Xb = b_fit.loc[idx, cols]
    yy = ya.iloc[idx].astype(float)
    feat_equal = np.allclose(
        Xa.to_numpy(dtype=float), Xb.to_numpy(dtype=float), equal_nan=True, rtol=0, atol=0
    )
    # exact equality check
    exact = np.array_equal(Xa.to_numpy(), Xb.to_numpy(), equal_nan=True)
    print(f"subsample feature matrices exact equal: {exact}")
    n_row_diff = (
        ~np.isclose(
            Xa.to_numpy(dtype=float),
            Xb.to_numpy(dtype=float),
            rtol=0,
            atol=0,
            equal_nan=True,
        )
    ).any(axis=1).sum()
    print(f"subsample rows with any feat diff: {n_row_diff:,}/{take_n:,}")

    da = lgb.Dataset(Xa, label=yy, feature_name=list(cols), free_raw_data=False)
    db = lgb.Dataset(Xb, label=yy, feature_name=list(cols), free_raw_data=False)
    ma = lgb.train(params_e, da, num_boost_round=50)
    mb = lgb.train(params_e, db, num_boost_round=50)
    # OOT preds
    Xo = a_oo.reindex(columns=cols)
    pa = ma.predict(Xo)
    pb = mb.predict(Xo)
    print(
        f"OOT preds MAIN-X vs TEST-X train (det): identical={(pa==pb).sum():,}/{len(pa):,} "
        f"max|d|={np.max(np.abs(pa-pb)):.6g} mean|d|={np.mean(np.abs(pa-pb)):.6g}"
    )

    # Control: train twice on MAIN-X only
    ma2 = lgb.train(params_e, da, num_boost_round=50)
    pa2 = ma2.predict(Xo)
    print(
        f"control twice MAIN-X (det): identical={(pa==pa2).sum():,}/{len(pa):,} "
        f"max|d|={np.max(np.abs(pa-pa2)):.6g}"
    )


if __name__ == "__main__":
    main()
