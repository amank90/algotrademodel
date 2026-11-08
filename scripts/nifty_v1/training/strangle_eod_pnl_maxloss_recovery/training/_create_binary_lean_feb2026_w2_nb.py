"""Create lean binary classifier training notebook for Feb 2026 W2 OOT."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1"
    r"\training\strangle_eod_pnl_maxloss_recovery\training"
    r"\train_strangle_eod_binary_lean_0945_1015_feb2026_w2_oot.ipynb"
)


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in src.strip("\n").split("\n")]}


def code(src: str) -> dict:
    lines = src.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else []),
    }


cells = [
    md(
        """# Strangle EOD — lean binary classifier (09:45–10:15) · Feb 2026 W2 OOT

**Goal:** capture a **trade / skip signal** first (no max-loss head, no recovery, no backtest yet).

| Item | Choice |
|------|--------|
| Features | `combine_data_strangle_eod_explainable_0945_1015_lean` |
| Target | `eod_return_pct` from `target_variable_strangle_pnl_eod_maxloss` |
| Label | `y = 1` if `eod_return_pct > 0.1`, else `0` |
| Universe | **nearest expiry only** · wings 0–10 · bars 09:45–10:15 |
| Train | 2025-11-06 → 2026-02-06 (3m before OOT), chronological 70/30 fit/val by day |
| Primary OOT | **Feb W2** 2026-02-09 → 2026-02-13 |
| Secondary OOT | 2026-02-16 → 2026-02-20 (optional check) |
| Model | LightGBM `objective=binary` · AUC early-stop |

Outputs under `data/models/v1/nifty/strangle_eod_binary_lean_0945_1015_feb2026_w2_oot/{run_tag}/`.
"""
    ),
    code(
        """
from __future__ import annotations

import gc
import json
import pickle
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
"""
    ),
    md("## Config"),
    code(
        """
def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_eod_explainable_0945_1015_lean"
TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss"
SIGNAL_GROUPS_PATH = COMBINE_DIR / "SIGNAL_GROUPS.json"

MODEL_GROUP = "strangle_eod_binary_lean_0945_1015_feb2026_w2_oot"
MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / MODEL_GROUP
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
TARGET_RETURN = "eod_return_pct"
POS_THRESHOLD = 0.1  # eod_return_pct > 0.1 => positive
PRED_COL = "pred_p_pos"
LABEL_COL = "y_pos"

# Feb W2 (2026-02-09–13) is primary OOT; train ends Friday before
OOT_W1_MON = pd.Timestamp("2026-02-09")
OOT_W1_FRI = pd.Timestamp("2026-02-13")
OOT_W2_MON = pd.Timestamp("2026-02-16")
OOT_W2_FRI = pd.Timestamp("2026-02-20")
TRAIN_END = OOT_W1_MON - pd.Timedelta(days=3)  # 2026-02-06
TRAIN_START = TRAIN_END - pd.DateOffset(months=3)  # 2025-11-06
FIT_FRAC = 0.70

NEAREST_ONLY = True
RANDOM_SEED = 42
LGBM_NUM_BOOST_ROUND = 3000
LGBM_EARLY_STOPPING = 80
LGBM_LOG_PERIOD = 100

# Decision threshold for hard class (calibrate later for ~40% negative rate if desired)
DECISION_THRESHOLD = 0.50

LGBM_PARAMS = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.02,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 800,
    "min_gain_to_split": 0.01,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 1,
    "lambda_l1": 2.0,
    "lambda_l2": 5.0,
    "max_bin": 127,
    "is_unbalance": False,
    "verbosity": -1,
    "seed": RANDOM_SEED,
    "n_jobs": -1,
}

catalog = json.loads(SIGNAL_GROUPS_PATH.read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys([c for c in catalog["model_feature_cols"] if c != "is_nearest_expiry"])
)
CAT_FEATURES = [c for c in ["day_of_week"] if c in FEATURE_COLS]
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]

print("Repo:", REPO_DIR)
print("Combine:", COMBINE_DIR)
print("Target:", TARGET_DIR)
print("Model out:", MODEL_DIR)
print(f"Features: {len(FEATURE_COLS)}")
print(f"Categorical: {CAT_FEATURES}")
print(f"Label: {TARGET_RETURN} > {POS_THRESHOLD} -> {LABEL_COL}=1")
print(f"Train: {pd.Timestamp(TRAIN_START).date()} -> {TRAIN_END.date()}")
print(f"Fit/Val: {FIT_FRAC:.0%} / {1 - FIT_FRAC:.0%} by trading day")
print(f"OOT W1 (Feb W2): {OOT_W1_MON.date()} -> {OOT_W1_FRI.date()}")
print(f"OOT W2: {OOT_W2_MON.date()} -> {OOT_W2_FRI.date()}")
print(f"Nearest only: {NEAREST_ONLY}")
"""
    ),
    md("## Load lean features + EOD return target"),
    code(
        """
def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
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
    return COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def target_path(year: int, quarter: int) -> Path:
    return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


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
        feat = pd.read_parquet(cp, engine="pyarrow")
        tgt = pd.read_parquet(tp, engine="pyarrow")
        for df in (feat, tgt):
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
            df["pe_strike"] = df["pe_strike"].astype(float)
            df["ce_strike"] = df["ce_strike"].astype(float)
        keep_t = JOIN_KEYS + [TARGET_RETURN]
        tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep="last")
        if TARGET_RETURN in feat.columns:
            feat = feat.drop(columns=[TARGET_RETURN])
        m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
        frames.append(m)
        print(f"  {y} Q{q}: feat={len(feat):,} tgt={len(tgt):,} joined={len(m):,}")
        del feat, tgt, m
        gc.collect()
    if not frames:
        raise FileNotFoundError("No combine/target quarters loaded")
    df = pd.concat(frames, ignore_index=True)
    df = df.loc[(df["Datetime"] >= start) & (df["Datetime"] <= end)].copy()
    if NEAREST_ONLY:
        if "is_nearest_expiry" not in df.columns:
            raise KeyError("is_nearest_expiry missing from combine")
        n0 = len(df)
        df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()
        print(f"  nearest filter: {n0:,} -> {len(df):,}")
    df = df.dropna(subset=[TARGET_RETURN])
    df[LABEL_COL] = (pd.to_numeric(df[TARGET_RETURN], errors="coerce") > POS_THRESHOLD).astype(int)
    df = df.sort_values(JOIN_KEYS).drop_duplicates(JOIN_KEYS, keep="last").reset_index(drop=True)
    return df


LOAD_START = pd.Timestamp(TRAIN_START)
LOAD_END = OOT_W2_FRI
print(f"Loading {LOAD_START.date()} -> {LOAD_END.date()}")
t0 = perf_counter()
raw = load_joined(LOAD_START, LOAD_END)
print(f"Loaded rows={len(raw):,} in {perf_counter()-t0:.1f}s")
print(f"Positive rate overall: {raw[LABEL_COL].mean():.3f}")
display(raw[[*JOIN_KEYS, "wing_k", TARGET_RETURN, LABEL_COL]].head(3))
print(raw[[TARGET_RETURN, LABEL_COL]].describe().round(4))
"""
    ),
    md("## Fit / Val / OOT splits"),
    code(
        """
def week_mask(df: pd.DataFrame, mon: pd.Timestamp, fri: pd.Timestamp) -> pd.Series:
    d = df["Datetime"].dt.normalize()
    return (d >= pd.Timestamp(mon).normalize()) & (d <= pd.Timestamp(fri).normalize())


train_mask = (raw["Datetime"] >= pd.Timestamp(TRAIN_START)) & (
    raw["Datetime"].dt.normalize() <= TRAIN_END
)
train_df = raw.loc[train_mask].copy()
oot_w1_df = raw.loc[week_mask(raw, OOT_W1_MON, OOT_W1_FRI)].copy()
oot_w2_df = raw.loc[week_mask(raw, OOT_W2_MON, OOT_W2_FRI)].copy()

train_df["TradeDate"] = train_df["Datetime"].dt.normalize()
days = np.array(sorted(train_df["TradeDate"].unique()))
n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
fit_days = set(days[:n_fit_days])
val_days = set(days[n_fit_days:])
fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()

print(
    f"Fit:  {fit_df['Datetime'].min()} -> {fit_df['Datetime'].max()} | "
    f"n={len(fit_df):,} | days={len(fit_days)} | pos={fit_df[LABEL_COL].mean():.3f}"
)
print(
    f"Val:  {val_df['Datetime'].min()} -> {val_df['Datetime'].max()} | "
    f"n={len(val_df):,} | days={len(val_days)} | pos={val_df[LABEL_COL].mean():.3f}"
)
print(
    f"OOT W1 (Feb W2): {OOT_W1_MON.date()} -> {OOT_W1_FRI.date()} | "
    f"n={len(oot_w1_df):,} | pos={oot_w1_df[LABEL_COL].mean():.3f}"
)
print(
    f"OOT W2: {OOT_W2_MON.date()} -> {OOT_W2_FRI.date()} | "
    f"n={len(oot_w2_df):,} | pos={oot_w2_df[LABEL_COL].mean():.3f}"
)

missing = [c for c in FEATURE_COLS if c not in fit_df.columns]
if missing:
    raise KeyError(f"Missing features: {missing[:20]}")


def cast_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    X = df.reindex(columns=FEATURE_COLS).apply(pd.to_numeric, errors="coerce")
    X = cast_categoricals(X)
    y = pd.to_numeric(df[LABEL_COL], errors="coerce").astype(int)
    ok = y.notna()
    return X.loc[ok].reset_index(drop=True), y.loc[ok].reset_index(drop=True)


X_fit, y_fit = xy(fit_df)
X_val, y_val = xy(val_df)
X_oot1, y_oot1 = xy(oot_w1_df)
X_oot2, y_oot2 = xy(oot_w2_df)
print("X shapes:", X_fit.shape, X_val.shape, X_oot1.shape, X_oot2.shape)
"""
    ),
    md("## Train LightGBM binary"),
    code(
        """
def train_binary(
    X_tr: pd.DataFrame,
    y_tr: pd.Series,
    X_va: pd.DataFrame,
    y_va: pd.Series,
) -> lgb.Booster:
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        feature_name=list(FEATURE_COLS),
        categorical_feature=CAT_FEATURES or "auto",
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        reference=dtrain,
        feature_name=list(FEATURE_COLS),
        categorical_feature=CAT_FEATURES or "auto",
        free_raw_data=False,
    )
    callbacks = [
        lgb.early_stopping(LGBM_EARLY_STOPPING, verbose=True),
        lgb.log_evaluation(LGBM_LOG_PERIOD),
    ]
    booster = lgb.train(
        params=dict(LGBM_PARAMS),
        train_set=dtrain,
        num_boost_round=LGBM_NUM_BOOST_ROUND,
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=callbacks,
    )
    return booster


t0 = perf_counter()
model = train_binary(X_fit, y_fit, X_val, y_val)
print(
    f"Trained in {perf_counter()-t0:.1f}s | best_iteration={model.best_iteration} | "
    f"best_score={model.best_score}"
)
"""
    ),
    md("## Evaluate Fit / Val / OOT (signal quality)"),
    code(
        """
def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    return booster.predict(X.to_numpy(dtype=float), num_iteration=booster.best_iteration)


def binary_report(name: str, y_true: pd.Series, p: np.ndarray, thr: float = DECISION_THRESHOLD) -> dict:
    y = y_true.to_numpy(dtype=int)
    pred = (p >= thr).astype(int)
    out: dict = {"split": name, "n": int(len(y)), "pos_rate": float(np.mean(y)), "thr": thr}
    if len(np.unique(y)) < 2:
        out.update({"auc": np.nan, "ap": np.nan, "note": "single-class"})
        return out
    out["auc"] = float(roc_auc_score(y, p))
    out["ap"] = float(average_precision_score(y, p))
    out["accuracy"] = float(accuracy_score(y, pred))
    prec, rec, f1, _ = precision_recall_fscore_support(y, pred, average="binary", zero_division=0)
    out["precision"] = float(prec)
    out["recall"] = float(rec)
    out["f1"] = float(f1)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    # among predicted-positive: actual mean return (if available later)
    out["pred_pos_rate"] = float(np.mean(pred))
    return out


p_fit = predict_proba(model, X_fit)
p_val = predict_proba(model, X_val)
p_oot1 = predict_proba(model, X_oot1)
p_oot2 = predict_proba(model, X_oot2)

metrics_rows = [
    binary_report("fit", y_fit, p_fit),
    binary_report("val", y_val, p_val),
    binary_report("oot_w1_feb_w2", y_oot1, p_oot1),
    binary_report("oot_w2", y_oot2, p_oot2),
]
metrics_df = pd.DataFrame(metrics_rows)
display(Markdown("### Classification metrics (thr=0.50)"))
display(metrics_df.round(4))

# ROC for primary OOT
fig, ax = plt.subplots(figsize=(6, 5))
for name, y, p in [
    ("fit", y_fit, p_fit),
    ("val", y_val, p_val),
    ("OOT Feb W2", y_oot1, p_oot1),
    ("OOT W2", y_oot2, p_oot2),
]:
    if len(np.unique(y)) < 2:
        continue
    fpr, tpr, _ = roc_curve(y, p)
    ax.plot(fpr, tpr, lw=2, label=f"{name} AUC={roc_auc_score(y, p):.3f}")
ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.4)
ax.set_xlabel("FPR")
ax.set_ylabel("TPR")
ax.set_title("ROC — lean binary (nearest expiry)")
ax.legend(loc="lower right")
ax.grid(True, alpha=0.25)
fig.tight_layout()
plt.show()

# Score frames for OOT explainability / by-wing
def attach_preds(df: pd.DataFrame, p: np.ndarray) -> pd.DataFrame:
    out = df.reset_index(drop=True).copy()
    out[PRED_COL] = p
    out["pred_label"] = (out[PRED_COL] >= DECISION_THRESHOLD).astype(int)
    return out


scored_oot1 = attach_preds(oot_w1_df, p_oot1)
scored_oot2 = attach_preds(oot_w2_df, p_oot2)

display(Markdown("### OOT Feb W2 — by wing_k"))
wing_rows = []
for wk, g in scored_oot1.groupby("wing_k"):
    row = {
        "wing_k": int(wk),
        "n": len(g),
        "pos_rate": float(g[LABEL_COL].mean()),
        "mean_p": float(g[PRED_COL].mean()),
        "mean_ret": float(g[TARGET_RETURN].mean()),
    }
    if g[LABEL_COL].nunique() > 1:
        row["auc"] = float(roc_auc_score(g[LABEL_COL], g[PRED_COL]))
    else:
        row["auc"] = np.nan
    mask = g["pred_label"] == 1
    row["mean_ret_if_pred_pos"] = float(g.loc[mask, TARGET_RETURN].mean()) if mask.any() else np.nan
    wing_rows.append(row)
by_wing = pd.DataFrame(wing_rows).sort_values("wing_k")
display(by_wing.round(4))

display(Markdown("### OOT Feb W2 — probability vs actual return (binned)"))
scored_oot1["p_bin"] = pd.qcut(scored_oot1[PRED_COL], q=5, duplicates="drop")
bin_tbl = (
    scored_oot1.groupby("p_bin", observed=True)
    .agg(
        n=(LABEL_COL, "size"),
        pos_rate=(LABEL_COL, "mean"),
        mean_p=(PRED_COL, "mean"),
        mean_ret=(TARGET_RETURN, "mean"),
        median_ret=(TARGET_RETURN, "median"),
    )
    .reset_index()
)
display(bin_tbl.round(4))
"""
    ),
    md("## Save artifacts"),
    code(
        """
run_tag = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
out_sub = MODEL_DIR / run_tag
out_sub.mkdir(parents=True, exist_ok=True)

imp = pd.DataFrame(
    {
        "feature": FEATURE_COLS,
        "gain": model.feature_importance(importance_type="gain"),
        "split": model.feature_importance(importance_type="split"),
    }
).sort_values("gain", ascending=False)
imp["gain_share"] = imp["gain"] / max(imp["gain"].sum(), 1e-12)
imp.to_csv(out_sub / "importance_binary.csv", index=False)

payload = {
    "model": model,
    "features": FEATURE_COLS,
    "categorical_features": CAT_FEATURES,
    "label": LABEL_COL,
    "target_return": TARGET_RETURN,
    "pos_threshold": POS_THRESHOLD,
    "decision_threshold": DECISION_THRESHOLD,
    "best_iteration": int(model.best_iteration or 0),
    "lgbm_params": LGBM_PARAMS,
    "meta": {
        "train_start": str(pd.Timestamp(TRAIN_START).date()),
        "train_end": str(TRAIN_END.date()),
        "oot_w1": f"{OOT_W1_MON.date()}->{OOT_W1_FRI.date()}",
        "oot_w2": f"{OOT_W2_MON.date()}->{OOT_W2_FRI.date()}",
        "nearest_only": NEAREST_ONLY,
        "combine_dir": str(COMBINE_DIR),
        "n_features": len(FEATURE_COLS),
    },
}
with open(out_sub / "lgbm_binary_pos.pkl", "wb") as f:
    pickle.dump(payload, f)

pd.Series(FEATURE_COLS, name="feature").to_csv(out_sub / "features.csv", index=False)
metrics_df.to_csv(out_sub / "metrics.csv", index=False)
(out_sub / "metrics.json").write_text(metrics_df.to_json(orient="records", indent=2), encoding="utf-8")

keep_score = JOIN_KEYS + [
    "wing_k",
    "TradeDate" if "TradeDate" in scored_oot1.columns else None,
    TARGET_RETURN,
    LABEL_COL,
    PRED_COL,
    "pred_label",
]
keep_score = [c for c in keep_score if c and c in scored_oot1.columns]
scored_oot1[keep_score].to_csv(out_sub / "oot_w1_scored.csv", index=False)
scored_oot2[keep_score].to_csv(out_sub / "oot_w2_scored.csv", index=False)
by_wing.to_csv(out_sub / "oot_w1_by_wing.csv", index=False)

print("Saved ->", out_sub)
display(imp.head(15).round(4))
"""
    ),
    md(
        """## Explainability — global (importance + PDP)

Top gain features and 1D partial dependence of **P(positive)** on a fit subsample.
"""
    ),
    code(
        """
EXPLAIN_TOP_N = 20
PDP_GRID = 25
PDP_SAMPLE_N = 4_000
CASE_N = 3

explain_dir = out_sub / "explainability"
explain_dir.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(RANDOM_SEED)


def partial_dependence_1d(
    booster: lgb.Booster,
    X: pd.DataFrame,
    feature: str,
    *,
    n_grid: int = PDP_GRID,
    sample_n: int = PDP_SAMPLE_N,
) -> tuple[np.ndarray, np.ndarray]:
    n = min(sample_n, len(X))
    idx = rng.choice(len(X), size=n, replace=False)
    base = X.iloc[idx].copy()
    xs = base[feature].to_numpy(dtype=float)
    xs = xs[np.isfinite(xs)]
    if len(xs) < 10:
        return np.linspace(0.0, 1.0, n_grid), np.full(n_grid, np.nan)
    qs = np.linspace(0.05, 0.95, n_grid)
    grid = np.unique(np.quantile(xs, qs))
    preds = []
    for v in grid:
        tmp = base.copy()
        tmp[feature] = v
        if "day_of_week" in tmp.columns:
            tmp = cast_categoricals(tmp)
        preds.append(float(np.mean(predict_proba(booster, tmp))))
    return grid, np.asarray(preds, dtype=float)


def plot_importance_and_pdp(
    booster: lgb.Booster,
    X_ref: pd.DataFrame,
    imp_df: pd.DataFrame,
    *,
    title: str,
    out_stem: str,
    top_n: int = EXPLAIN_TOP_N,
) -> list[str]:
    top = imp_df.sort_values("gain", ascending=False).head(top_n)
    feats = top["feature"].tolist()

    fig, ax = plt.subplots(figsize=(9, max(5.0, 0.35 * top_n)))
    ax.barh(top["feature"][::-1], top["gain"][::-1], color="#2c7fb8")
    ax.set_title(f"{title} — top {top_n} gain importance")
    ax.set_xlabel("Gain importance")
    fig.tight_layout()
    fig.savefig(explain_dir / f"{out_stem}_importance.png", dpi=140)
    plt.show()
    plt.close(fig)

    ncols = 2
    nrows = int(np.ceil(len(feats) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 2.8 * nrows), squeeze=False)
    for i, feat in enumerate(feats):
        r, c = divmod(i, ncols)
        ax = axes[r][c]
        grid, pdp = partial_dependence_1d(booster, X_ref, feat)
        ax.plot(grid, pdp, color="#d95f0e", lw=2)
        ax.set_title(feat, fontsize=10)
        ax.set_xlabel(feat)
        ax.set_ylabel("mean P(pos)")
        ax.grid(True, alpha=0.25)
    for j in range(len(feats), nrows * ncols):
        r, c = divmod(j, ncols)
        axes[r][c].axis("off")
    fig.suptitle(f"{title} — 1D PDP (fit subsample)", y=1.01)
    fig.tight_layout()
    fig.savefig(explain_dir / f"{out_stem}_pdp_top{top_n}.png", dpi=140, bbox_inches="tight")
    plt.show()
    plt.close(fig)
    return feats


top_feats = plot_importance_and_pdp(
    model, X_fit, imp, title="Binary P(eod_return>0.1)", out_stem="binary"
)
print("Top features:", top_feats[:10])
"""
    ),
    md(
        """## Explainability — local cases (OOT Feb W2)

High / low predicted P(pos) rows with LightGBM `pred_contrib` drivers.
"""
    ),
    code(
        """
def contrib_frame(booster: lgb.Booster, X: pd.DataFrame, features: list[str]) -> pd.DataFrame:
    Xm = cast_categoricals(X.reindex(columns=features).apply(pd.to_numeric, errors="coerce"))
    raw_c = booster.predict(
        Xm.to_numpy(dtype=float),
        num_iteration=booster.best_iteration,
        pred_contrib=True,
    )
    return pd.DataFrame(raw_c, columns=features + ["bias"], index=X.index)


def explain_case(
    row: pd.Series,
    contrib_row: pd.Series,
    *,
    pred: float,
    actual_y: int,
    actual_ret: float,
    top_k: int = 8,
) -> str:
    feats = [c for c in contrib_row.index if c != "bias"]
    parts = contrib_row[feats].sort_values(key=np.abs, ascending=False).head(top_k)
    lines = [
        f"**P(pos)={pred:.3f}** | y={actual_y} | eod_return_pct={actual_ret:+.4f}",
        f"bias={float(contrib_row['bias']):+.4f}",
        "Top drivers:",
    ]
    for f, v in parts.items():
        direction = "↑ raises P" if v > 0 else "↓ lowers P"
        fval = row.get(f, np.nan)
        try:
            fval_s = f"{float(fval):.4g}"
        except Exception:
            fval_s = str(fval)
        lines.append(f"- `{f}` = {fval_s}: contrib {v:+.4f} ({direction})")
    return "\\n".join(lines)


s = scored_oot1.sort_values(PRED_COL)
cases = {
    "low_pred": s.head(CASE_N).copy(),
    "high_pred": s.tail(CASE_N).iloc[::-1].copy(),
}
case_idx = sorted(set().union(*(d.index.tolist() for d in cases.values())))
X_cases = cast_categoricals(
    scored_oot1.loc[case_idx, FEATURE_COLS].apply(pd.to_numeric, errors="coerce")
)
contrib = contrib_frame(model, X_cases, FEATURE_COLS)

case_reports = []
display(Markdown("### High predicted P(pos)"))
for i, (idx, row) in enumerate(cases["high_pred"].iterrows(), 1):
    txt = explain_case(
        row,
        contrib.loc[idx],
        pred=float(row[PRED_COL]),
        actual_y=int(row[LABEL_COL]),
        actual_ret=float(row[TARGET_RETURN]),
    )
    display(Markdown(f"#### HIGH #{i}\\n{txt}"))
    case_reports.append({"kind": "high", "rank": i, "index": int(idx), "text": txt})

display(Markdown("### Low predicted P(pos)"))
for i, (idx, row) in enumerate(cases["low_pred"].iterrows(), 1):
    txt = explain_case(
        row,
        contrib.loc[idx],
        pred=float(row[PRED_COL]),
        actual_y=int(row[LABEL_COL]),
        actual_ret=float(row[TARGET_RETURN]),
    )
    display(Markdown(f"#### LOW #{i}\\n{txt}"))
    case_reports.append({"kind": "low", "rank": i, "index": int(idx), "text": txt})

(explain_dir / "local_cases.json").write_text(
    json.dumps(case_reports, indent=2), encoding="utf-8"
)
print("Explainability written ->", explain_dir)
"""
    ),
    md(
        """## Summary checklist

1. Confirm **OOT Feb W2 AUC / AP** vs val (large drop ⇒ overfit or regime break).
2. Check **probability bins**: higher `pred_p_pos` should map to higher realized `eod_return_pct`.
3. Inspect **by-wing** table — signal may concentrate on specific wings.
4. Next (not in this nb): threshold for target skip/trade rate, wing selection by `pred_p_pos`, recovery / backtest.
"""
    ),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("Wrote", OUT)
print("cells", len(cells))
