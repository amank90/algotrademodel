"""Why NEW != MAIN dumps despite matching meta: data parity + LGBM determinism."""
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
MAIN_CACHE = MAIN / "_cache_joined_buy_next_0945_1400_f32.parquet"
TEST_CACHE = TEST / "_cache_joined_buy_next_0945_1400_test_pipeline_jun_jul2026_f32.parquet"
WEEK, H = "2026-06-01", "10m"
KEY = ["Datetime", "side", "wing_k"]


def load_pkl(p: Path):
    return pickle.loads(p.read_bytes())


def prep_xy(df: pd.DataFrame, feats: list[str], tret: str, thr: float, label: str | None):
    out = df.sort_values(KEY).reset_index(drop=True)
    X = out.reindex(columns=feats).copy()
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    ret = pd.to_numeric(out[tret], errors="coerce")
    if label and label in out.columns:
        y = pd.to_numeric(out[label], errors="coerce")
    else:
        y = pd.Series(np.where(ret.notna(), (ret > thr).astype(np.float32), np.nan), index=out.index)
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask].astype(int)
    return out.loc[mask, KEY].reset_index(drop=True), X.reset_index(drop=True), y.reset_index(drop=True)


def train_once(X: pd.DataFrame, y: pd.Series, params: dict, cat: list[str], deterministic: bool):
    p = dict(params)
    p["n_jobs"] = 1
    if deterministic:
        p["deterministic"] = True
        p["force_row_wise"] = True
    # drop num_iterations from params if present; pass as num_boost_round
    n_iter = int(p.pop("num_iterations", 150))
    p.pop("categorical_column", None)
    dtrain = lgb.Dataset(
        X,
        label=y,
        categorical_feature=[c for c in cat if c in X.columns],
        free_raw_data=False,
    )
    booster = lgb.train(p, dtrain, num_boost_round=n_iter)
    return booster


def main() -> None:
    oa = load_pkl(MAIN / WEEK / H / "lgbm_binary_pos.pkl")
    ob = load_pkl(TEST / WEEK / H / "lgbm_binary_pos.pkl")
    feats = list(oa["features"])
    ts, te = pd.Timestamp(oa["train_start"]), pd.Timestamp(oa["train_end"])
    tret, thr, label = oa["target_return"], float(oa["pos_threshold"]), oa["label"]
    cat = list(oa.get("categorical_features") or [])
    params = dict(oa["lgbm_params"])
    print("meta equal", {k: oa[k] == ob[k] for k in oa if k != "model"})
    print("dump equal", oa["model"].model_to_string() == ob["model"].model_to_string())

    cols = list(dict.fromkeys([*KEY, "TradeDate", tret, label, *feats]))
    names = set(pq.ParquetFile(MAIN_CACHE).schema_arrow.names)
    cols = [c for c in cols if c in names]

    def win(path):
        df = pd.read_parquet(path, columns=cols)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = (
            pd.to_datetime(df["TradeDate"]).dt.normalize()
            if "TradeDate" in df.columns
            else df["Datetime"].dt.normalize()
        )
        return df.loc[(df["TradeDate"] >= ts.normalize()) & (df["TradeDate"] <= te.normalize())].copy()

    m = win(MAIN_CACHE)
    t = win(TEST_CACHE)
    print("rows", len(m), len(t), "dups", m.duplicated(KEY).sum(), t.duplicated(KEY).sum())

    mm = m.merge(t, on=KEY, how="outer", suffixes=("_m", "_t"), indicator=True)
    print("align", mm["_merge"].value_counts().to_dict())
    both = mm.loc[mm["_merge"] == "both"]
    diffs = []
    for c in [*feats, tret, label]:
        cm, ct = f"{c}_m", f"{c}_t"
        if cm not in both.columns or ct not in both.columns:
            continue
        a, b = both[cm], both[ct]
        if pd.api.types.is_numeric_dtype(a) or pd.api.types.is_numeric_dtype(b):
            a = pd.to_numeric(a, errors="coerce")
            b = pd.to_numeric(b, errors="coerce")
            neq = ~((a == b) | (a.isna() & b.isna()))
        else:
            neq = a.astype(str) != b.astype(str)
        n = int(neq.sum())
        if n:
            diffs.append((c, n))
    print("n cols with any cell diff", len(diffs), "top", diffs[:15])

    km, Xm, ym = prep_xy(m, feats, tret, thr, label)
    kt, Xt, yt = prep_xy(t, feats, tret, thr, label)
    print("train rows after label mask", len(Xm), len(Xt))
    print("keys equal", km.equals(kt))
    print("y equal", ym.equals(yt), "pos_rate", float(ym.mean()), float(yt.mean()))
    Xa = Xm.to_numpy(dtype=np.float32)
    Xb = Xt.to_numpy(dtype=np.float32)
    eq = (Xa == Xb) | (np.isnan(Xa) & np.isnan(Xb))
    print("X float32 exact", bool(eq.all()), "n_diff_cells", int((~eq).sum()))

    # retrain twice on MAIN matrix: nondet vs det
    print("\n=== retrain stability on MAIN cache matrix ===", flush=True)
    b1 = train_once(Xm, ym, params, cat, deterministic=False)
    b2 = train_once(Xm, ym, params, cat, deterministic=False)
    b3 = train_once(Xm, ym, params, cat, deterministic=True)
    b4 = train_once(Xm, ym, params, cat, deterministic=True)
    print("nondet run1==run2", b1.model_to_string() == b2.model_to_string())
    print("det   run1==run2", b3.model_to_string() == b4.model_to_string())
    print("nondet==MAIN dump", b1.model_to_string() == oa["model"].model_to_string())
    print("det==MAIN dump", b3.model_to_string() == oa["model"].model_to_string())
    print("nondet==TEST dump", b1.model_to_string() == ob["model"].model_to_string())
    print("det==TEST dump", b3.model_to_string() == ob["model"].model_to_string())

    # also train on TEST matrix with det
    bt = train_once(Xt, yt, params, cat, deterministic=True)
    print("det(MAIN_X)==det(TEST_X)", b3.model_to_string() == bt.model_to_string())

    # predict correlation MAIN vs TEST existing boosters
    pa = oa["model"].predict(Xa)
    pb = ob["model"].predict(Xa)
    print(
        "\nexisting MAIN vs TEST preds on MAIN_X: "
        f"exact={(pa == pb).mean():.4f} max_abs={np.abs(pa - pb).max():.6g} "
        f"corr={np.corrcoef(pa, pb)[0, 1]:.6f}"
    )


if __name__ == "__main__":
    main()
