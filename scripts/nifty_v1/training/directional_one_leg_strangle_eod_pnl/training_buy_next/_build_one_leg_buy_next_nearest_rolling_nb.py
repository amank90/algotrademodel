"""Build one-leg BUY next-nearest rolling weekly train notebook (10/15/20/30m).

Walk-forward OOT weeks Jul 2021 -> Aug 2026. Trainer settings from
`train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w1_oot`.
"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).resolve().parent / (
    "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb"
)


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(src)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(src),
    }


def _lines(src: str) -> list[str]:
    lines = src.split("\n")
    if lines and lines[-1] == "":
        return [ln + "\n" for ln in lines[:-1]]
    return [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])


cells: list[dict] = []

cells.append(
    md(
        """# One-leg **BUY next-nearest** — rolling weekly binary (09:45–14:00) · horizons `10m / 15m / 20m / 30m`

Walk-forward weekly OOT from the **first week of July 2021** through the **last week available through Aug 2026**.

Same trainer as `train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w1_oot`, looped over every Mon–Fri OOT week. **One model per (week × horizon)** — all saved under the rolling model group.

| Item | Rule |
|------|------|
| First OOT week | First Monday on/after 2021-07-01 → **2021-07-05 … 2021-07-09** |
| Last OOT week | Last Mon–Fri week present in combine/target (cap `DATA_THROUGH`, ~Aug 2026) |
| Train window | `TRAIN_END` = Friday before OOT Monday; `TRAIN_START` = that − **6 months** |
| Horizons | **`10m` / `15m` / `20m` / `30m`** |
| Label | `y=1` if `return_{h}_pct > POS_THRESHOLD` (premium %; default **2.0**, same as W1) |
| Features | `combine_data_one_leg_directional_eod_0945_1400_next_nearest` |
| Target | `target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400` |
| Universe | next-nearest expiry · CE+PE · bars 09:45–14:00 |
| Fit / Val | random 70/30 by trading day |

### Output layout

`data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/{YYYY-MM-DD}/{10m|15m|20m|30m}/`

- `lgbm_binary_pos.pkl`
- `features.csv`, `importance_binary.csv`, `top20_features.csv`
- `threshold_sweep_val.csv`, `threshold_sweep_oot.csv`
- `summary.json`, `chosen_threshold.json`

**Resume:** `SKIP_EXISTING=True` (default) skips week×horizon folders that already have `lgbm_binary_pos.pkl` + `threshold_sweep_val.csv`. Set `RESTART_FROM_BEGINNING=True` to retrain from the first week.

Master files under the model group root:

- `rolling_index.csv`
- `val_threshold_sweep_all.csv` / `oot_threshold_sweep_all.csv`
- `top20_features_all.csv`
- `run_meta.json`
"""
    )
)

cells.append(
    code(
        """from __future__ import annotations

import gc
import json
import pickle
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
"""
    )
)

cells.append(md("## Config"))

cells.append(
    code(
        '''def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
TARGET_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
SIGNAL_GROUPS_PATH = COMBINE_DIR / "SIGNAL_GROUPS.json"

MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / MODEL_GROUP
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
BAR_TIME_START = dt_time(9, 45)
BAR_TIME_END = dt_time(14, 0)
JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]

HORIZON_SPECS = [
    {"key": "10m", "target_return": "return_10m_pct", "label_col": "y_pos_10m"},
    {"key": "15m", "target_return": "return_15m_pct", "label_col": "y_pos_15m"},
    {"key": "20m", "target_return": "return_20m_pct", "label_col": "y_pos_20m"},
    {"key": "30m", "target_return": "return_30m_pct", "label_col": "y_pos_30m"},
]
TARGET_RETURNS = [h["target_return"] for h in HORIZON_SPECS]
POS_THRESHOLD = 2.0  # premium return % > this => positive (buy); match W1
POS_THRESHOLD_BY_HORIZON = {h["key"]: POS_THRESHOLD for h in HORIZON_SPECS}
PRED_COL = "pred_p_pos"

# Rolling schedule
OOT_FIRST_MONDAY = pd.Timestamp("2021-07-05")  # first Mon on/after 2021-07-01
DATA_THROUGH = pd.Timestamp("2026-08-31")  # cap; actual last day from data
TRAIN_MONTHS = 6
INCLUDE_LAST_WEEK_AS_OOT = True  # last available week is also a primary OOT
FIT_FRAC = 0.7
VAL_SPLIT_MODE = "random"
VAL_SPLIT_SEED = 42

# Resume controls (default = continue from first missing week/horizon)
SKIP_EXISTING = True  # True: do not retrain horizons that already have model files
RESTART_FROM_BEGINNING = False  # True: ignore saved models and retrain everything
MAX_WEEKS = None  # None = all; set int for a short test
QUIET_LGB = True
# Effective skip: skip saved work unless restart is requested
SKIP_SAVED = bool(SKIP_EXISTING) and (not bool(RESTART_FROM_BEGINNING))

NEXT_NEAREST_ONLY = True
NEAREST_ONLY = False  # filter uses next-nearest
RANDOM_SEED = 42
LGBM_NUM_BOOST_ROUND = 3000
LGBM_EARLY_STOPPING = 80
MIN_TREES = 150
LGBM_LOG_PERIOD = 0 if QUIET_LGB else 100
USE_SCALE_POS_WEIGHT = True

DECISION_THRESHOLD = 0.50
TARGET_MIN_WINRATE = 0.55
TARGET_MIN_TRADE_RATE = 0.20
TARGET_MAX_TRADE_RATE = 0.50
WINRATE_TARGETS = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]

USE_RECENCY_WEIGHTS = True
WEIGHT_HALF_LIFE_DAYS = 45.0
WEIGHT_FLOOR = 0.35
WEIGHT_NORMALIZE_MEAN = True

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
    "seed": RANDOM_SEED,
    "n_jobs": -1,
}

catalog = json.loads(SIGNAL_GROUPS_PATH.read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys([c for c in catalog["model_feature_cols"] if c not in ("is_nearest_expiry", "is_next_nearest_expiry")])
)
FEATURE_COLS = [c for c in FEATURE_COLS if c not in TARGET_RETURNS]
CAT_FEATURES = [c for c in ["day_of_week"] if c in FEATURE_COLS]
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]

assert not set(FEATURE_COLS) & set(TARGET_RETURNS)

print("Repo:", REPO_DIR)
print("Combine:", COMBINE_DIR)
print("Target:", TARGET_DIR)
print("Model out:", MODEL_DIR)
print(f"Features: {len(FEATURE_COLS)} | Categorical: {CAT_FEATURES}")
print(
    f"Horizons: {[h['key'] for h in HORIZON_SPECS]} | "
    f"POS_THRESHOLD={POS_THRESHOLD} (premium %)"
)
print(
    f"First OOT Monday: {OOT_FIRST_MONDAY.date()} | "
    f"train lookback={TRAIN_MONTHS}m | "
    f"bar {BAR_TIME_START.strftime('%H:%M')}->{BAR_TIME_END.strftime('%H:%M')}"
)
print(
    f"SKIP_EXISTING={SKIP_EXISTING} RESTART_FROM_BEGINNING={RESTART_FROM_BEGINNING} "
    f"SKIP_SAVED={SKIP_SAVED} MAX_WEEKS={MAX_WEEKS} "
    f"INCLUDE_LAST_WEEK_AS_OOT={INCLUDE_LAST_WEEK_AS_OOT}"
)
'''
    )
)

cells.append(
    md(
        """## Load combine + buy one-leg horizon returns (full span)

Loads quarters once (2021 Q1 → data through); each rolling step only slices this frame.
"""
    )
)

cells.append(
    code(
        '''def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def quarters_spanning(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[int, int]]:
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out: list[tuple[int, int]] = []
    y, q = year_quarter(start)
    ye, qe = year_quarter(end)
    while (y < ye) or (y == ye and q <= qe):
        out.append((y, q))
        q += 1
        if q == 5:
            q = 1
            y += 1
    return out


def combine_path(year: int, quarter: int) -> Path:
    return COMBINE_DIR / f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def target_path(year: int, quarter: int) -> Path:
    return (
        TARGET_DIR
        / f"NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
    )


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["side"] = df["side"].astype(str).str.upper()
    df["wing_k"] = df["wing_k"].astype(int)
    df["strike"] = df["strike"].astype(float)
    return df


def load_joined(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    frames = []
    for y, q in quarters_spanning(start, end):
        cp, tp = combine_path(y, q), target_path(y, q)
        if not cp.exists():
            print(f"  missing combine {cp.name}")
            continue
        if not tp.exists():
            print(f"  missing target {tp.name}")
            continue
        feat = _as_keys(pd.read_parquet(cp, engine="pyarrow"))
        tgt = _as_keys(pd.read_parquet(tp, engine="pyarrow"))
        keep_t = JOIN_KEYS + TARGET_RETURNS
        missing_ret = [c for c in TARGET_RETURNS if c not in tgt.columns]
        if missing_ret:
            raise KeyError(f"{tp.name} missing return cols: {missing_ret}")
        tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep="last")
        drop_feat = [c for c in TARGET_RETURNS if c in feat.columns]
        if drop_feat:
            feat = feat.drop(columns=drop_feat)
        m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
        frames.append(m)
        print(f"  {y} Q{q}: feat={len(feat):,} tgt={len(tgt):,} joined={len(m):,}")
        del feat, tgt, m
        gc.collect()
    if not frames:
        raise FileNotFoundError("No combine/target quarters loaded")
    df = pd.concat(frames, ignore_index=True)
    df = df.loc[(df["Datetime"] >= start) & (df["Datetime"] <= end)].copy()

    _tt = df["Datetime"].dt.time
    n_clock = len(df)
    df = df.loc[(_tt >= BAR_TIME_START) & (_tt <= BAR_TIME_END)].copy()
    print(
        f"  bar window {BAR_TIME_START.strftime('%H:%M')}-{BAR_TIME_END.strftime('%H:%M')}: "
        f"{n_clock:,} -> {len(df):,}"
    )

    if NEXT_NEAREST_ONLY:
        n0 = len(df)
        if "is_next_nearest_expiry" in df.columns:
            df = df.loc[df["is_next_nearest_expiry"].fillna(0).astype(int) == 1].copy()
        elif "is_nearest_expiry" in df.columns:
            df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 0].copy()
        else:
            raise KeyError("is_next_nearest_expiry / is_nearest_expiry missing from combine")
        print(f"  next-nearest filter: {n0:,} -> {len(df):,}")

    have_any = pd.concat(
        [pd.to_numeric(df[c], errors="coerce").notna() for c in TARGET_RETURNS], axis=1
    ).any(axis=1)
    df = df.loc[have_any].copy()

    for h in HORIZON_SPECS:
        thr = float(POS_THRESHOLD_BY_HORIZON[h["key"]])
        h["pos_threshold"] = thr
        ret = pd.to_numeric(df[h["target_return"]], errors="coerce")
        df[h["label_col"]] = (ret > thr).astype("float")
        df.loc[ret.isna(), h["label_col"]] = np.nan

    df["TradeDate"] = df["Datetime"].dt.normalize()
    df = df.sort_values(JOIN_KEYS).drop_duplicates(JOIN_KEYS, keep="last").reset_index(drop=True)
    return df


# Need ~6m history before first OOT → load from early 2021
LOAD_START = pd.Timestamp("2021-01-01")
t0 = perf_counter()
raw = load_joined(LOAD_START, DATA_THROUGH)
missing = [c for c in FEATURE_COLS if c not in raw.columns]
if missing:
    raise KeyError(f"Missing features: {missing[:20]}")
print(
    f"Loaded rows={len(raw):,} | {raw['TradeDate'].min().date()} -> {raw['TradeDate'].max().date()} "
    f"in {perf_counter()-t0:.1f}s"
)
print("Sides:", sorted(raw["side"].unique().tolist()), "wings:", sorted(raw["wing_k"].unique().tolist()))
for h in HORIZON_SPECS:
    y = raw[h["label_col"]]
    print(
        f"  {h['key']}: thr>{h['pos_threshold']} | pos_rate={y.mean():.3f} | "
        f"labelled={y.notna().mean():.1%} | "
        f"{h['target_return']} mean={raw[h['target_return']].mean():+.4f}"
    )
'''
    )
)

cells.append(md("## OOT week calendar"))

cells.append(
    code(
        '''def list_weeks(df: pd.DataFrame) -> pd.DataFrame:
    days = pd.Series(sorted(df["TradeDate"].dropna().unique()))
    monday = days - pd.to_timedelta(pd.to_datetime(days).dt.dayofweek, unit="D")
    weeks = (
        pd.DataFrame({"TradeDate": pd.to_datetime(days), "monday": pd.to_datetime(monday)})
        .groupby("monday", as_index=False)
        .agg(n_days=("TradeDate", "count"), dmin=("TradeDate", "min"), dmax=("TradeDate", "max"))
        .sort_values("monday")
        .reset_index(drop=True)
    )
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks = weeks.loc[
        (weeks["monday"] >= OOT_FIRST_MONDAY) & (weeks["monday"] <= DATA_THROUGH)
    ].reset_index(drop=True)
    return weeks


all_weeks = list_weeks(raw)
if len(all_weeks) < 1:
    raise RuntimeError(f"No weeks after {OOT_FIRST_MONDAY.date()}")

if INCLUDE_LAST_WEEK_AS_OOT:
    primary_weeks = all_weeks.copy()
    held_last = None
else:
    if len(all_weeks) < 2:
        raise RuntimeError("Need >=2 weeks when holding out the last week")
    primary_weeks = all_weeks.iloc[:-1].reset_index(drop=True)
    held_last = all_weeks.iloc[-1]

if MAX_WEEKS is not None:
    primary_weeks = primary_weeks.iloc[: int(MAX_WEEKS)].reset_index(drop=True)

print(
    f"Primary OOT weeks: {len(primary_weeks)} | "
    f"{primary_weeks.iloc[0]['monday'].date()} -> {primary_weeks.iloc[-1]['monday'].date()}"
)
if held_last is not None:
    print(
        f"Held last week (not primary OOT): {held_last['monday'].date()} -> "
        f"{held_last['friday'].date()} days={int(held_last['n_days'])}"
    )
display(pd.concat([primary_weeks.head(3), primary_weeks.tail(3)]))
'''
    )
)

cells.append(md("## Train / eval helpers"))

cells.append(
    code(
        '''def cast_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def features_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df.reindex(columns=FEATURE_COLS).apply(pd.to_numeric, errors="coerce")
    return cast_categoricals(X)


def xy(df: pd.DataFrame, label_col: str) -> tuple[pd.DataFrame, pd.Series]:
    y_raw = pd.to_numeric(df[label_col], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok])
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    return X.reset_index(drop=True), y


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


def xy_w(df: pd.DataFrame, label_col: str, *, anchor: pd.Timestamp):
    y_raw = pd.to_numeric(df[label_col], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = features_X(df.loc[ok])
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    w = recency_weights(df.loc[ok], anchor=anchor)
    return X.reset_index(drop=True), y, w


def split_fit_val(train_df: pd.DataFrame):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    if len(days) < 2:
        raise ValueError("need at least 2 train days")
    n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
    n_fit_days = min(n_fit_days, len(days) - 1)
    mode = str(VAL_SPLIT_MODE).strip().lower()
    if mode == "chrono":
        fit_days = set(days[:n_fit_days])
        val_days = set(days[n_fit_days:])
    elif mode == "random":
        rng = np.random.default_rng(int(VAL_SPLIT_SEED))
        perm = rng.permutation(len(days))
        fit_days = set(days[perm[:n_fit_days]])
        val_days = set(days[perm[n_fit_days:]])
    else:
        raise ValueError(f"VAL_SPLIT_MODE must be chrono|random, got {mode!r}")
    fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
    val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()
    return fit_df, val_df, len(fit_days), len(val_days)


def train_binary(
    X_tr,
    y_tr,
    X_va,
    y_va,
    w_tr=None,
    w_va=None,
    *,
    scale_pos_weight: float | None = None,
) -> lgb.Booster:
    params = dict(LGBM_PARAMS)
    if scale_pos_weight is not None and np.isfinite(scale_pos_weight) and scale_pos_weight > 0:
        params["scale_pos_weight"] = float(scale_pos_weight)
        params["is_unbalance"] = False
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=list(FEATURE_COLS),
        categorical_feature=CAT_FEATURES or "auto",
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va,
        reference=dtrain,
        feature_name=list(FEATURE_COLS),
        categorical_feature=CAT_FEATURES or "auto",
        free_raw_data=False,
    )
    callbacks = [lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=not QUIET_LGB)]
    if LGBM_LOG_PERIOD:
        callbacks.append(lgb.log_evaluation(LGBM_LOG_PERIOD))
    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=callbacks,
    )
    best = int(booster.best_iteration or 0)
    if best < MIN_TREES:
        params_refit = dict(params)
        params_refit["min_data_in_leaf"] = min(int(params_refit.get("min_data_in_leaf", 200)), 80)
        params_refit["num_leaves"] = max(int(params_refit.get("num_leaves", 31)), 63)
        params_refit["learning_rate"] = min(float(params_refit.get("learning_rate", 0.03)), 0.05)
        refit_cb = [lgb.log_evaluation(LGBM_LOG_PERIOD)] if LGBM_LOG_PERIOD else None
        booster = lgb.train(
            params=params_refit,
            train_set=dtrain,
            num_boost_round=MIN_TREES,
            valid_sets=[dtrain, dvalid],
            valid_names=["fit", "val"],
            callbacks=refit_cb,
        )
    return booster


def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    if n_iter <= 0:
        n_iter = -1
    return booster.predict(X.to_numpy(dtype=float), num_iteration=n_iter)


def threshold_sweep(df: pd.DataFrame, p_col: str, y_col: str, ret_col: str) -> pd.DataFrame:
    p = df[p_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=float)
    r = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(dtype=float)
    rows = []
    for thr in np.round(np.arange(0.05, 0.95, 0.01), 2):
        m = np.isfinite(p) & (p >= thr)
        n_tr = int(m.sum())
        if n_tr == 0:
            continue
        rows.append(
            {
                "thr": float(thr),
                "n_rows": int(len(df)),
                "n_trade": n_tr,
                "trade_rate": n_tr / max(len(df), 1),
                "winrate": float(np.nanmean(y[m])),
                "mean_ret": float(np.nanmean(r[m])),
                "median_ret": float(np.nanmedian(r[m])),
            }
        )
    return pd.DataFrame(rows)


def pick_threshold(sweep: pd.DataFrame) -> dict:
    if sweep.empty:
        return {
            "rule": "empty",
            "thr": float(DECISION_THRESHOLD),
            "winrate": np.nan,
            "trade_rate": np.nan,
            "mean_ret": np.nan,
        }
    ok = sweep.loc[
        (sweep["winrate"] >= TARGET_MIN_WINRATE)
        & (sweep["trade_rate"] >= TARGET_MIN_TRADE_RATE)
        & (sweep["trade_rate"] <= TARGET_MAX_TRADE_RATE)
    ]
    if len(ok):
        best = ok.sort_values(
            ["winrate", "mean_ret", "trade_rate"], ascending=[False, False, True]
        ).iloc[0]
        rule = "constraints_met"
    else:
        ok2 = sweep.loc[sweep["trade_rate"] >= TARGET_MIN_TRADE_RATE]
        best = (
            ok2.sort_values(["winrate", "mean_ret"], ascending=False).iloc[0]
            if len(ok2)
            else sweep.sort_values("winrate", ascending=False).iloc[0]
        )
        rule = "fallback_best_winrate"
    return {"rule": rule, **best.to_dict()}


def thr_for_winrate(sweep: pd.DataFrame, target: float) -> dict:
    ok = sweep.loc[sweep["winrate"] >= target] if not sweep.empty else sweep
    if ok.empty:
        return {
            "target_winrate": target,
            "thr": np.nan,
            "trade_rate": np.nan,
            "winrate": np.nan,
            "mean_ret": np.nan,
            "n_trade": 0,
        }
    best = ok.sort_values(["trade_rate", "mean_ret"], ascending=[False, False]).iloc[0]
    return {
        "target_winrate": float(target),
        "thr": float(best["thr"]),
        "trade_rate": float(best["trade_rate"]),
        "winrate": float(best["winrate"]),
        "mean_ret": float(best["mean_ret"]),
        "n_trade": int(best["n_trade"]),
    }


def feature_importance(model: lgb.Booster) -> pd.DataFrame:
    imp = pd.DataFrame(
        {
            "feature": FEATURE_COLS,
            "gain": model.feature_importance(importance_type="gain"),
            "split": model.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / max(float(imp["gain"].sum()), 1e-12)
    imp.insert(0, "rank", range(1, len(imp) + 1))
    return imp.reset_index(drop=True)


print("Helpers ready")
'''
    )
)

cells.append(
    md(
        """## Rolling train loop (10m / 15m / 20m / 30m)

For each OOT Monday: train on the prior 6 months, score Val + that OOT week, save **four** horizon models under `{week}/{horizon}/`.

Default **`SKIP_EXISTING=True`** resumes from the first missing week/horizon. Set **`RESTART_FROM_BEGINNING=True`** to retrain everything.
"""
    )
)

cells.append(
    code(
        '''def week_horizon_dir(monday: pd.Timestamp, horizon: str) -> Path:
    d = MODEL_DIR / pd.Timestamp(monday).strftime("%Y-%m-%d") / horizon
    d.mkdir(parents=True, exist_ok=True)
    return d


def horizon_done(monday: pd.Timestamp, horizon: str) -> bool:
    tag = pd.Timestamp(monday).strftime("%Y-%m-%d")
    hd = MODEL_DIR / tag / horizon
    return (hd / "lgbm_binary_pos.pkl").exists() and (hd / "threshold_sweep_val.csv").exists()


def week_all_done(monday: pd.Timestamp) -> bool:
    return all(horizon_done(monday, h["key"]) for h in HORIZON_SPECS)


def load_summary_if_any(monday: pd.Timestamp, horizon: str) -> dict | None:
    sp = MODEL_DIR / pd.Timestamp(monday).strftime("%Y-%m-%d") / horizon / "summary.json"
    if not sp.exists():
        return None
    return json.loads(sp.read_text(encoding="utf-8"))


def _fmt(v, spec: str) -> str:
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "nan"
        return format(float(v), spec)
    except (TypeError, ValueError):
        return "nan"


def print_horizon_result(i: int, n: int, s: dict) -> None:
    print(
        f"[{i+1}/{n}] {s.get('horizon')} OOT {s.get('oot_monday')} -> {s.get('oot_friday')} | "
        f"train {s.get('train_start')} -> {s.get('train_end')}"
    )
    print(
        f"    pos train/fit/val/oot="
        f"{_fmt(s.get('pos_rate_train'), '.3f')}/"
        f"{_fmt(s.get('pos_rate_fit'), '.3f')}/"
        f"{_fmt(s.get('pos_rate_val'), '.3f')}/"
        f"{_fmt(s.get('pos_rate_oot'), '.3f')}"
    )
    print(
        f"    Val thr={_fmt(s.get('chosen_thr'), '.2f')} "
        f"wr={_fmt(s.get('val_winrate'), '.3f')} "
        f"tr={_fmt(s.get('val_trade_rate'), '.3f')} "
        f"mean={_fmt(s.get('val_mean_ret'), '+.4f')} | "
        f"OOT wr={_fmt(s.get('oot_winrate_at_chosen'), '.3f')} "
        f"tr={_fmt(s.get('oot_trade_rate_at_chosen'), '.3f')} "
        f"mean={_fmt(s.get('oot_mean_ret_at_chosen'), '+.4f')} "
        f"({s.get('seconds')}s)"
    )


index_rows: list[dict] = []
n_skip_week = n_skip_h = n_ok = n_fail = 0
t_all = perf_counter()
n_weeks = len(primary_weeks)

n_done_h = sum(
    1
    for _, r in primary_weeks.iterrows()
    for h in HORIZON_SPECS
    if horizon_done(pd.Timestamp(r["monday"]), h["key"])
)
n_total_h = int(len(primary_weeks) * len(HORIZON_SPECS))
print(
    f"Resume mode: SKIP_SAVED={SKIP_SAVED} "
    f"(SKIP_EXISTING={SKIP_EXISTING}, RESTART_FROM_BEGINNING={RESTART_FROM_BEGINNING})"
)
print(f"Already on disk: {n_done_h}/{n_total_h} week×horizon models")

for i, row in primary_weeks.iterrows():
    oot_mon = pd.Timestamp(row["monday"])
    oot_fri = pd.Timestamp(row["friday"])
    tag = oot_mon.strftime("%Y-%m-%d")

    if SKIP_SAVED and week_all_done(oot_mon):
        n_skip_week += 1
        print(f"[{i+1}/{n_weeks}] SKIP week {tag} (all horizons already saved)")
        for h in HORIZON_SPECS:
            s_prev = load_summary_if_any(oot_mon, h["key"])
            if s_prev is not None:
                index_rows.append(s_prev)
        continue

    train_end = oot_mon - pd.Timedelta(days=3)  # prior Friday
    train_start = train_end - pd.DateOffset(months=TRAIN_MONTHS)
    train_df = raw.loc[
        (raw["TradeDate"] >= pd.Timestamp(train_start).normalize())
        & (raw["TradeDate"] <= train_end.normalize())
    ].copy()
    oot_df = raw.loc[
        (raw["TradeDate"] >= oot_mon.normalize()) & (raw["TradeDate"] <= oot_fri.normalize())
    ].copy()
    if train_df["TradeDate"].nunique() < 2 or oot_df.empty:
        print(
            f"[{i+1}/{n_weeks}] SKIP empty {tag} "
            f"train_days={train_df['TradeDate'].nunique()} oot={len(oot_df)}"
        )
        n_fail += 1
        continue

    try:
        fit_df, val_df, n_fit_days, n_val_days = split_fit_val(train_df)
    except Exception as exc:
        n_fail += 1
        print(f"[{i+1}/{n_weeks}] FAIL split {tag}: {exc}")
        continue

    tdays = pd.to_datetime(train_df["TradeDate"]).dt.normalize()
    train_mondays = (
        tdays - pd.to_timedelta(tdays.dt.dayofweek, unit="D")
    ).drop_duplicates().sort_values()

    for h in HORIZON_SPECS:
        key = h["key"]
        tr = h["target_return"]
        lc = h["label_col"]
        thr_h = float(h.get("pos_threshold", POS_THRESHOLD))
        if SKIP_SAVED and horizon_done(oot_mon, key):
            n_skip_h += 1
            s_prev = load_summary_if_any(oot_mon, key)
            if s_prev is not None:
                index_rows.append(s_prev)
            print(f"[{i+1}/{n_weeks}] SKIP {tag}/{key} (already saved)")
            continue
        t0 = perf_counter()
        try:
            X_fit, y_fit, w_fit = xy_w(fit_df, lc, anchor=train_end)
            X_val, y_val, w_val = xy_w(val_df, lc, anchor=train_end)
            X_oot, y_oot = xy(oot_df, lc)
            if len(y_fit) == 0 or len(y_val) == 0 or len(y_oot) == 0:
                raise ValueError(
                    f"empty labelled set fit={len(y_fit)} val={len(y_val)} oot={len(y_oot)}"
                )
            n_pos_fit = int((y_fit == 1).sum())
            n_neg_fit = int((y_fit == 0).sum())
            spw = (
                (float(n_neg_fit) / float(n_pos_fit))
                if (USE_SCALE_POS_WEIGHT and n_pos_fit > 0)
                else None
            )
            model = train_binary(
                X_fit, y_fit, X_val, y_val, w_fit, w_val, scale_pos_weight=spw
            )
            p_val = predict_proba(model, X_val)
            p_oot = predict_proba(model, X_oot)

            scored_val = (
                val_df.loc[pd.to_numeric(val_df[lc], errors="coerce").notna()]
                .copy()
                .reset_index(drop=True)
            )
            scored_oot = (
                oot_df.loc[pd.to_numeric(oot_df[lc], errors="coerce").notna()]
                .copy()
                .reset_index(drop=True)
            )
            scored_val[PRED_COL] = p_val
            scored_oot[PRED_COL] = p_oot

            sweep_val = threshold_sweep(scored_val, PRED_COL, lc, tr)
            sweep_oot = threshold_sweep(scored_oot, PRED_COL, lc, tr)
            pick = pick_threshold(sweep_val)
            chosen = float(pick.get("thr", DECISION_THRESHOLD))
            oot_at = (
                sweep_oot.loc[(sweep_oot["thr"] - chosen).abs() < 1e-9]
                if not sweep_oot.empty
                else sweep_oot
            )
            oot_row = oot_at.iloc[0].to_dict() if len(oot_at) else {}

            out = week_horizon_dir(oot_mon, key)
            sweep_val.to_csv(out / "threshold_sweep_val.csv", index=False)
            sweep_oot.to_csv(out / "threshold_sweep_oot.csv", index=False)
            with open(out / "lgbm_binary_pos.pkl", "wb") as f:
                pickle.dump(
                    {
                        "model": model,
                        "features": FEATURE_COLS,
                        "categorical_features": CAT_FEATURES,
                        "label": lc,
                        "target_return": tr,
                        "pos_threshold": thr_h,
                        "decision_threshold": float(DECISION_THRESHOLD),
                        "best_iteration": int(model.best_iteration or 0),
                        "lgbm_params": LGBM_PARAMS,
                        "horizon": key,
                        "oot_monday": tag,
                        "train_start": str(pd.Timestamp(train_df["TradeDate"].min()).date()),
                        "train_end": str(train_end.date()),
                        "val_split_mode": VAL_SPLIT_MODE,
                        "fit_frac": FIT_FRAC,
                        "next_nearest_only": NEXT_NEAREST_ONLY,
                        "scale_pos_weight": spw,
                        "side": "BUY",
                    },
                    f,
                )
            pd.Series(FEATURE_COLS, name="feature").to_csv(out / "features.csv", index=False)
            imp = feature_importance(model)
            imp.to_csv(out / "importance_binary.csv", index=False)
            top20 = imp.head(20).copy()
            top20.to_csv(out / "top20_features.csv", index=False)

            summary = {
                "oot_monday": tag,
                "oot_friday": str(oot_fri.date()),
                "horizon": key,
                "target_return": tr,
                "pos_threshold": thr_h,
                "train_start": str(pd.Timestamp(train_df["TradeDate"].min()).date()),
                "train_end": str(train_end.date()),
                "train_week_start": str(pd.Timestamp(train_mondays.iloc[0]).date()),
                "train_week_end": str(pd.Timestamp(train_mondays.iloc[-1]).date()),
                "n_train_weeks": int(len(train_mondays)),
                "pos_rate_train": float(pd.to_numeric(train_df[lc], errors="coerce").mean()),
                "pos_rate_fit": float(pd.to_numeric(fit_df[lc], errors="coerce").mean()),
                "pos_rate_val": float(pd.to_numeric(val_df[lc], errors="coerce").mean()),
                "pos_rate_oot": float(pd.to_numeric(oot_df[lc], errors="coerce").mean()),
                "n_fit_rows": int(len(X_fit)),
                "n_val_rows": int(len(X_val)),
                "n_oot_rows": int(len(X_oot)),
                "n_fit_days": int(n_fit_days),
                "n_val_days": int(n_val_days),
                "best_iteration": int(model.best_iteration or 0),
                "scale_pos_weight": float(spw) if spw is not None else None,
                "chosen_thr": chosen,
                "chosen_rule": pick.get("rule"),
                "val_winrate": float(pick.get("winrate", np.nan)),
                "val_trade_rate": float(pick.get("trade_rate", np.nan)),
                "val_mean_ret": float(pick.get("mean_ret", np.nan)),
                "oot_winrate_at_chosen": float(oot_row.get("winrate", np.nan)) if oot_row else np.nan,
                "oot_trade_rate_at_chosen": float(oot_row.get("trade_rate", np.nan)) if oot_row else np.nan,
                "oot_mean_ret_at_chosen": float(oot_row.get("mean_ret", np.nan)) if oot_row else np.nan,
                "top_feature": str(top20.iloc[0]["feature"]) if len(top20) else None,
                "top1_gain_share": float(top20.iloc[0]["gain_share"]) if len(top20) else None,
                "seconds": round(perf_counter() - t0, 1),
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            (out / "chosen_threshold.json").write_text(
                json.dumps(
                    {
                        "chosen_thr": chosen,
                        "rule": pick.get("rule"),
                        "pos_threshold": thr_h,
                        "horizon": key,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            wr_rows = [
                {"oot_monday": tag, "horizon": key, **thr_for_winrate(sweep_val, t)}
                for t in WINRATE_TARGETS
            ]
            pd.DataFrame(wr_rows).to_csv(out / "val_thr_for_target_winrate.csv", index=False)

            index_rows.append(summary)
            n_ok += 1
            print_horizon_result(i, n_weeks, summary)
            del model, sweep_val, sweep_oot, scored_val, scored_oot, X_fit, X_val, X_oot
        except Exception as exc:
            n_fail += 1
            print(f"[{i+1}/{n_weeks}] FAIL {tag}/{key}: {type(exc).__name__}: {exc}")
        finally:
            gc.collect()

    del fit_df, val_df, train_df, oot_df
    gc.collect()

print(
    f"Done in {(perf_counter()-t_all)/60:.1f} min | "
    f"horizon-models ok={n_ok} week-skips={n_skip_week} "
    f"horizon-skips={n_skip_h} fails={n_fail}"
)
'''
    )
)

cells.append(md("## Aggregate master files"))

cells.append(
    code(
        '''# Rebuild master tables from disk (also merges any prior runs)
val_parts, oot_parts, wr_parts, top_parts, summaries = [], [], [], [], []
for d in sorted(p for p in MODEL_DIR.iterdir() if p.is_dir()):
    tag = d.name
    for h in HORIZON_SPECS:
        hd = d / h["key"]
        if not hd.is_dir():
            continue
        sp = hd / "summary.json"
        if sp.exists():
            summaries.append(json.loads(sp.read_text(encoding="utf-8")))
        vp = hd / "threshold_sweep_val.csv"
        if vp.exists():
            v = pd.read_csv(vp)
            v.insert(0, "horizon", h["key"])
            v.insert(0, "oot_monday", tag)
            val_parts.append(v)
        op = hd / "threshold_sweep_oot.csv"
        if op.exists():
            o = pd.read_csv(op)
            o.insert(0, "horizon", h["key"])
            o.insert(0, "oot_monday", tag)
            oot_parts.append(o)
        wp = hd / "val_thr_for_target_winrate.csv"
        if wp.exists():
            wr_parts.append(pd.read_csv(wp))
        tp = hd / "top20_features.csv"
        if tp.exists():
            t = pd.read_csv(tp)
            t.insert(0, "horizon", h["key"])
            t.insert(0, "oot_monday", tag)
            top_parts.append(t)

index_df = pd.DataFrame(summaries)
if len(index_df):
    index_df = index_df.sort_values(["oot_monday", "horizon"]).reset_index(drop=True)
    index_df.to_csv(MODEL_DIR / "rolling_index.csv", index=False)
    display(Markdown("### Rolling index (tail)"))
    display(index_df.tail(16))

if val_parts:
    pd.concat(val_parts, ignore_index=True).to_csv(
        MODEL_DIR / "val_threshold_sweep_all.csv", index=False
    )
if oot_parts:
    pd.concat(oot_parts, ignore_index=True).to_csv(
        MODEL_DIR / "oot_threshold_sweep_all.csv", index=False
    )
if wr_parts:
    pd.concat(wr_parts, ignore_index=True).to_csv(
        MODEL_DIR / "val_thr_for_target_winrate.csv", index=False
    )
if top_parts:
    pd.concat(top_parts, ignore_index=True).to_csv(
        MODEL_DIR / "top20_features_all.csv", index=False
    )

(MODEL_DIR / "run_meta.json").write_text(
    json.dumps(
        {
            "model_group": MODEL_GROUP,
            "side": "BUY",
            "horizons": HORIZON_SPECS,
            "pos_threshold": POS_THRESHOLD,
            "oot_first_monday": str(OOT_FIRST_MONDAY.date()),
            "data_through": str(DATA_THROUGH.date()),
            "train_months": TRAIN_MONTHS,
            "n_primary_weeks": int(len(primary_weeks)),
            "n_summaries": int(len(index_df)),
            "feature_cols": FEATURE_COLS,
            "next_nearest_only": NEXT_NEAREST_ONLY,
            "bar_window": (
                f"{BAR_TIME_START.strftime('%H:%M')}->{BAR_TIME_END.strftime('%H:%M')}"
            ),
        },
        indent=2,
        default=str,
    ),
    encoding="utf-8",
)
print("Saved master files ->", MODEL_DIR)
print("rolling_index rows:", len(index_df))
if len(index_df):
    display(Markdown("### Counts by horizon"))
    display(index_df.groupby("horizon").size().rename("n_weeks").to_frame())
'''
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

for i, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    compile(src, f"cell_{i}", "exec")

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", OUT)
print("cells", len(cells))
