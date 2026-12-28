"""
New-strategy rolling OOT trainers + 3-model backtest.

Heads
-----
1) Entry 90m  — combine_data_strangle_fwd_0945_1315_lean_5m  (y_pos_90m)
2) Entry 120m — same combine                                 (y_pos_120m)
3) Path hold  — combine_data_strangle_path_hourly_0945_1400_lean_5m (y_pos_exit)

Training: TRAIN_MONTHS in {3,6}, 75:25 random day Fit/Val, recency sample weights,
Val threshold sweep (distribution / winrate–trade-rate rules), weekly OOT.

Backtest: enter when BOTH entry probs >= Val-chosen thr; then path model decides
each hour whether next-60m exit return is still positive.
"""
from __future__ import annotations

import gc
import json
import pickle
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, Iterable

import lightgbm as lgb
import numpy as np
import pandas as pd

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
PRED_COL = "pred_p_pos"

DEFAULT_LGBM_PARAMS: dict[str, Any] = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.02,
    "num_leaves": 15,
    "max_depth": 4,
    "min_data_in_leaf": 400,
    "min_gain_to_split": 0.01,
    "feature_fraction": 0.6,
    "bagging_fraction": 0.6,
    "bagging_freq": 1,
    "lambda_l1": 2.0,
    "lambda_l2": 5.0,
    "max_bin": 127,
    # Rare positives otherwise pin mean(p)≈pos_rate. train_binary converts this
    # into scale_pos_weight=neg/pos so predicted probs use more of [0, 1].
    "is_unbalance": True,
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}

# Broader P(pos) + less single-feature dominance:
# - scale_pos_weight via is_unbalance
# - soft enough trees for wider logits
# - strong feature/node subsampling + extra_trees so gain spreads across many cols
BROAD_PROB_LGBM_PARAMS: dict[str, Any] = {
    **DEFAULT_LGBM_PARAMS,
    "is_unbalance": True,
    "num_leaves": 31,
    "max_depth": 6,
    "min_data_in_leaf": 80,
    "min_gain_to_split": 0.0,
    "lambda_l1": 0.1,
    "lambda_l2": 1.0,
    "feature_fraction": 0.35,  # each tree sees ~35% of features
    "feature_fraction_bynode": 0.5,  # each split resamples features
    "bagging_fraction": 0.7,
    "bagging_freq": 1,
    "extra_trees": True,  # random thresholds → less greedy on one col
    "max_bin": 63,
}


@dataclass
class TrainConfig:
    repo: Path
    model_group: str
    combine_subdir: str
    combine_glob: str  # e.g. NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet
    label_col: str
    return_col: str
    pos_threshold: float = 0.0  # y=1 if return_col > pos_threshold
    feature_cols: list[str] | None = None
    time_col: str = "Datetime"  # row clock used for TradeDate / recency
    oot_first_monday: pd.Timestamp = pd.Timestamp("2026-08-24")
    data_through: pd.Timestamp = pd.Timestamp("2026-11-07")
    train_months: int = 6  # 3 or 6
    fit_frac: float = 0.75
    val_split_mode: str = "random"
    val_split_seed: int = 42
    nearest_only: bool = True
    skip_existing: bool = True
    max_weeks: int | None = None
    hold_last_oot_week: bool = True  # if True, last Mon–Fri week in span is not primary OOT
    # Live/backlog: train exactly these OOT Mondays even if that week has no data yet.
    oot_mondays: list[str] | None = None
    quiet_lgb: bool = True
    use_recency_weights: bool = True
    weight_half_life_days: float = 45.0
    weight_floor: float = 0.35
    weight_normalize_mean: bool = True
    target_min_winrate: float = 0.55
    target_min_trade_rate: float = 0.20
    target_max_trade_rate: float = 0.50
    winrate_targets: list[float] = field(
        default_factory=lambda: [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]
    )
    lgbm_params: dict[str, Any] = field(default_factory=lambda: dict(DEFAULT_LGBM_PARAMS))
    lgbm_num_boost_round: int = 3000
    lgbm_early_stopping: int = 80
    min_trees: int = 80

    @property
    def nifty_dir(self) -> Path:
        return self.repo / "data" / "features" / "v1" / "nifty"

    @property
    def combine_dir(self) -> Path:
        return self.nifty_dir / self.combine_subdir

    @property
    def model_dir(self) -> Path:
        d = self.repo / "data" / "models" / "v1" / "nifty" / self.model_group
        d.mkdir(parents=True, exist_ok=True)
        return d


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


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


def apply_pos_label(
    df: pd.DataFrame,
    label_col: str,
    return_col: str,
    pos_threshold: float,
) -> pd.DataFrame:
    """y=1 if return > pos_threshold else 0 (NaN return → NaN label)."""
    out = df.copy()
    ret = pd.to_numeric(out[return_col], errors="coerce")
    y = (ret > float(pos_threshold)).astype(float)
    y = y.where(ret.notna(), np.nan)
    out[label_col] = y
    return out


def load_feature_cols(combine_dir: Path, drop: Iterable[str] = ("is_nearest_expiry",)) -> list[str]:
    sg = combine_dir / "SIGNAL_GROUPS.json"
    if not sg.exists():
        raise FileNotFoundError(sg)
    catalog = json.loads(sg.read_text(encoding="utf-8"))
    drop_set = set(drop)
    return list(dict.fromkeys([c for c in catalog["model_feature_cols"] if c not in drop_set]))


def resolve_feature_cols(
    feature_cols: list[str],
    raw: pd.DataFrame,
    *,
    context: str = "",
) -> list[str]:
    """Keep only features present in ``raw``; warn and drop catalog phantoms."""
    missing = [c for c in feature_cols if c not in raw.columns]
    if not missing:
        return list(feature_cols)
    kept = [c for c in feature_cols if c in raw.columns]
    tag = f" [{context}]" if context else ""
    print(
        f"  dropping {len(missing)} absent feature(s){tag}: {missing[:8]}"
        + (" ..." if len(missing) > 8 else "")
    )
    if not kept:
        raise KeyError(f"No usable features left after dropping absent cols{tag}")
    return kept


def combine_path(cfg: TrainConfig, year: int, quarter: int) -> Path:
    name = cfg.combine_glob.format(y=year, q=quarter)
    return cfg.combine_dir / name


_COMBINE_META_COLS = (
    "Datetime",
    "TradeDate",
    "ExpiryDate",
    "pe_strike",
    "ce_strike",
    "wing_k",
    "entry_datetime",
    "pred_datetime",
    "exit_datetime",
    "horizon_min",
    "is_nearest_expiry",
    "entry__is_nearest_expiry",
    "return_90m_pct",
    "return_120m_pct",
    "return_to_exit_pct",
    "return_to_pred_pct",
    "y_pos_90m",
    "y_pos_120m",
    "y_pos_exit",
)


def _combine_keep_columns(cfg: TrainConfig, available: Iterable[str] | None = None) -> list[str] | None:
    """Lean column set: model features + keys/returns. None → read all columns."""
    avail = set(available) if available is not None else None
    feats = list(cfg.feature_cols) if cfg.feature_cols else []
    if not feats:
        try:
            feats = load_feature_cols(cfg.combine_dir)
            cfg.feature_cols = feats
        except FileNotFoundError:
            return None
    keep: list[str] = []
    seen: set[str] = set()
    for c in (
        list(feats)
        + [cfg.time_col, cfg.return_col, cfg.label_col]
        + list(_COMBINE_META_COLS)
    ):
        if c in seen:
            continue
        if avail is not None and c not in avail:
            continue
        seen.add(c)
        keep.append(c)
    return keep


def _downcast_float32(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    return df


def load_combine_span(cfg: TrainConfig, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Load combine parquets leanly: column prune, filter per quarter, float32."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    frames: list[pd.DataFrame] = []
    n_raw = n_kept = 0
    for y, q in quarters_spanning(start, end):
        fp = combine_path(cfg, y, q)
        if not fp.exists():
            print(f"  skip missing {fp.name}")
            continue
        # schema-aware column prune (avoids loading unused wide path columns)
        try:
            import pyarrow.parquet as pq

            schema_names = list(pq.read_schema(fp).names)
        except Exception:
            schema_names = None
        cols = _combine_keep_columns(cfg, schema_names)
        df = pd.read_parquet(fp, columns=cols, engine="pyarrow") if cols else pd.read_parquet(fp, engine="pyarrow")
        n_raw += len(df)
        df[cfg.time_col] = pd.to_datetime(df[cfg.time_col])
        df = df.loc[(df[cfg.time_col] >= start) & (df[cfg.time_col] <= end)]
        if cfg.nearest_only and "is_nearest_expiry" in df.columns:
            df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 1]
        elif cfg.nearest_only and "entry__is_nearest_expiry" in df.columns:
            df = df.loc[df["entry__is_nearest_expiry"].fillna(0).astype(int) == 1]
        if "ExpiryDate" in df.columns:
            df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        for c in ("pe_strike", "ce_strike"):
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
        df = _downcast_float32(df)
        n_kept += len(df)
        frames.append(df)
        print(f"  {y} Q{q}: kept={len(df):,} cols={df.shape[1]}")
        del df
        gc.collect()
    if not frames:
        raise FileNotFoundError(f"No combine files under {cfg.combine_dir}")
    out = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    if cfg.nearest_only:
        print(f"  nearest+span filter: {n_raw:,} -> {n_kept:,} (concat rows={len(out):,})")
    if cfg.return_col not in out.columns:
        raise KeyError(f"missing return col {cfg.return_col}")
    # Always rebuild binary label from return vs pos_threshold (ignore combine's y_pos_*).
    out = apply_pos_label(out, cfg.label_col, cfg.return_col, cfg.pos_threshold)
    out = out.dropna(subset=[cfg.label_col, cfg.return_col])
    out[cfg.label_col] = pd.to_numeric(out[cfg.label_col], errors="coerce").astype(np.int8)
    out["TradeDate"] = pd.to_datetime(out[cfg.time_col]).dt.normalize()
    if "Datetime" not in out.columns and cfg.time_col != "Datetime":
        out["Datetime"] = pd.to_datetime(out[cfg.time_col])
    else:
        out["Datetime"] = pd.to_datetime(out["Datetime"])
    mem_gb = float(out.memory_usage(deep=True).sum()) / 1e9
    print(f"  loaded rows={len(out):,} cols={out.shape[1]} mem_gb={mem_gb:.2f}")
    return out.reset_index(drop=True)


def mon_fri_weeks(dates: pd.Series) -> pd.DataFrame:
    days = pd.Series(sorted(pd.to_datetime(dates).dt.normalize().unique()))
    rows = []
    for d in days:
        if d.weekday() != 0:
            continue
        fri = d + pd.Timedelta(days=4)
        in_week = days[(days >= d) & (days <= fri)]
        if len(in_week) == 0:
            continue
        rows.append(
            {
                "monday": d,
                "friday": fri,
                "n_days": int(len(in_week)),
                "first_day": pd.Timestamp(in_week.iloc[0]),
                "last_day": pd.Timestamp(in_week.iloc[-1]),
            }
        )
    return pd.DataFrame(rows)


def primary_oot_weeks(raw: pd.DataFrame, cfg: TrainConfig) -> pd.DataFrame:
    explicit = getattr(cfg, "oot_mondays", None)
    if explicit:
        days = pd.Series(sorted(pd.to_datetime(raw["TradeDate"]).dt.normalize().unique()))
        rows = []
        for m in explicit:
            mon = pd.Timestamp(m).normalize()
            fri = mon + pd.Timedelta(days=4)
            in_week = days[(days >= mon) & (days <= fri)]
            rows.append(
                {
                    "monday": mon,
                    "friday": fri,
                    "n_days": int(len(in_week)),
                    "first_day": pd.Timestamp(in_week.iloc[0]) if len(in_week) else pd.NaT,
                    "last_day": pd.Timestamp(in_week.iloc[-1]) if len(in_week) else pd.NaT,
                }
            )
        weeks = pd.DataFrame(rows)
        print(
            f"Requested OOT weeks: {len(weeks)} | "
            f"{weeks['monday'].iloc[0].date()} -> {weeks['monday'].iloc[-1].date()}"
        )
        return weeks
    weeks = mon_fri_weeks(raw["TradeDate"])
    weeks = weeks.loc[
        (weeks["monday"] >= pd.Timestamp(cfg.oot_first_monday))
        & (weeks["last_day"] <= pd.Timestamp(cfg.data_through))
    ].reset_index(drop=True)
    if bool(getattr(cfg, "hold_last_oot_week", True)) and len(weeks) >= 2:
        # hold last week out of primary OOT (same convention as lean trainers)
        held = weeks.iloc[[-1]].copy()
        primary = weeks.iloc[:-1].copy()
        print(
            f"Primary OOT weeks: {len(primary)} | "
            f"{primary['monday'].iloc[0].date()} -> {primary['monday'].iloc[-1].date()}"
        )
        print(
            f"Held last week (not primary OOT): "
            f"{held['monday'].iloc[0].date()} -> {held['last_day'].iloc[0].date()} "
            f"days={int(held['n_days'].iloc[0])}"
        )
        return primary.reset_index(drop=True)
    if len(weeks):
        print(
            f"Primary OOT weeks: {len(weeks)} | "
            f"{weeks['monday'].iloc[0].date()} -> {weeks['monday'].iloc[-1].date()} "
            f"(hold_last_oot_week=False)"
        )
    return weeks


def cast_categoricals(X: pd.DataFrame, cat_features: list[str]) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns and "day_of_week" in cat_features:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    # path may have entry__/pred__ day_of_week
    for c in cat_features:
        if c == "day_of_week" or c not in X.columns:
            continue
        if "day_of_week" in c:
            codes = pd.to_numeric(X[c], errors="coerce").round()
            codes = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1)
            X[c] = codes.fillna(-1).astype(int)
    return X


def xy(
    df: pd.DataFrame, feature_cols: list[str], label_col: str, cat_features: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    X = df.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    X = cast_categoricals(X, cat_features)
    y = pd.to_numeric(df[label_col], errors="coerce").astype(int)
    ok = y.notna()
    return X.loc[ok].reset_index(drop=True), y.loc[ok].reset_index(drop=True)


def recency_weights(df: pd.DataFrame, *, anchor: pd.Timestamp, cfg: TrainConfig) -> np.ndarray:
    if not cfg.use_recency_weights:
        return np.ones(len(df), dtype=float)
    age_days = (
        pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()
    ).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, 0, None)
    w = np.exp(-np.log(2.0) * age_days / float(cfg.weight_half_life_days))
    w = np.clip(w, float(cfg.weight_floor), 1.0)
    if cfg.weight_normalize_mean and len(w):
        w = w * (len(w) / w.sum())
    return w.astype(float)


def xy_w(df: pd.DataFrame, *, anchor: pd.Timestamp, cfg: TrainConfig, feature_cols: list[str], cat_features: list[str]):
    X, y = xy(df, feature_cols, cfg.label_col, cat_features)
    w_full = recency_weights(df, anchor=anchor, cfg=cfg)
    ok = pd.to_numeric(df[cfg.label_col], errors="coerce").notna().to_numpy()
    return X, y, w_full[ok]


def split_fit_val(train_df: pd.DataFrame, cfg: TrainConfig):
    days = np.array(sorted(train_df["TradeDate"].unique()))
    if len(days) < 2:
        raise ValueError("need at least 2 train days")
    n_fit_days = max(1, int(np.floor(len(days) * cfg.fit_frac)))
    n_fit_days = min(n_fit_days, len(days) - 1)
    mode = str(cfg.val_split_mode).strip().lower()
    if mode == "chrono":
        fit_days = set(days[:n_fit_days])
        val_days = set(days[n_fit_days:])
    elif mode == "random":
        rng = np.random.default_rng(int(cfg.val_split_seed))
        perm = rng.permutation(len(days))
        fit_days = set(days[perm[:n_fit_days]])
        val_days = set(days[perm[n_fit_days:]])
    else:
        raise ValueError(f"val_split_mode must be chrono|random, got {mode!r}")
    fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
    val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()
    return fit_df, val_df, len(fit_days), len(val_days)


def _lgbm_params_for_fit(cfg: TrainConfig, y_tr) -> dict[str, Any]:
    """Resolve train params; map is_unbalance → scale_pos_weight for broader P(pos)."""
    params = dict(cfg.lgbm_params)
    use_spw = bool(params.pop("is_unbalance", False)) or bool(params.pop("auto_scale_pos_weight", False))
    if "scale_pos_weight" in params and params["scale_pos_weight"] is not None:
        use_spw = False
    if use_spw:
        y = np.asarray(y_tr, dtype=float)
        n_pos = float(np.nansum(y == 1.0))
        n_neg = float(np.nansum(y == 0.0))
        spw = n_neg / max(n_pos, 1.0)
        params["scale_pos_weight"] = float(spw)
        print(f"  scale_pos_weight={spw:.2f} (neg={n_neg:.0f}/pos={n_pos:.0f})")
    return params


def train_binary(
    X_tr,
    y_tr,
    X_va,
    y_va,
    feature_cols: list[str],
    cat_features: list[str],
    cfg: TrainConfig,
    w_tr=None,
    w_va=None,
) -> lgb.Booster:
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=list(feature_cols),
        categorical_feature=cat_features or "auto",
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va,
        reference=dtrain,
        feature_name=list(feature_cols),
        categorical_feature=cat_features or "auto",
        free_raw_data=False,
    )
    log_period = 0 if cfg.quiet_lgb else 100
    callbacks = [lgb.early_stopping(cfg.lgbm_early_stopping, verbose=not cfg.quiet_lgb)]
    if log_period:
        callbacks.append(lgb.log_evaluation(log_period))
    params = _lgbm_params_for_fit(cfg, y_tr)
    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=cfg.lgbm_num_boost_round,
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=callbacks,
    )
    best = int(booster.best_iteration or 0)
    if best < cfg.min_trees:
        params_refit = dict(params)
        params_refit["min_data_in_leaf"] = min(int(params_refit.get("min_data_in_leaf", 800)), 400)
        params_refit["num_leaves"] = max(int(params_refit.get("num_leaves", 15)), 31)
        refit_cb = [lgb.log_evaluation(log_period)] if log_period else None
        booster = lgb.train(
            params=params_refit,
            train_set=dtrain,
            num_boost_round=cfg.min_trees,
            valid_sets=[dtrain, dvalid],
            valid_names=["fit", "val"],
            callbacks=refit_cb,
        )
    return booster


def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    return booster.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def threshold_sweep(df: pd.DataFrame, p_col: str, y_col: str, ret_col: str) -> pd.DataFrame:
    p = df[p_col].to_numpy(dtype=float)
    y = df[y_col].to_numpy(dtype=int)
    r = pd.to_numeric(df[ret_col], errors="coerce").to_numpy(dtype=float)
    rows = []
    for thr in np.round(np.arange(0.05, 0.95, 0.01), 2):
        m = p >= thr
        n_tr = int(m.sum())
        if n_tr == 0:
            continue
        rows.append(
            {
                "thr": float(thr),
                "n_rows": int(len(df)),
                "n_trade": n_tr,
                "trade_rate": n_tr / len(df),
                "winrate": float(y[m].mean()),
                "mean_ret": float(np.nanmean(r[m])),
                "median_ret": float(np.nanmedian(r[m])),
                "precision": float(y[m].mean()),
                "recall": float(y[m].sum() / max(int(y.sum()), 1)),
            }
        )
    return pd.DataFrame(rows)


def pick_threshold(sweep: pd.DataFrame, cfg: TrainConfig) -> dict:
    ok = sweep.loc[
        (sweep["winrate"] >= cfg.target_min_winrate)
        & (sweep["trade_rate"] >= cfg.target_min_trade_rate)
        & (sweep["trade_rate"] <= cfg.target_max_trade_rate)
    ]
    if len(ok):
        best = ok.sort_values(
            ["winrate", "mean_ret", "trade_rate"], ascending=[False, False, True]
        ).iloc[0]
        rule = "constraints_met"
    else:
        ok2 = sweep.loc[sweep["trade_rate"] >= cfg.target_min_trade_rate]
        best = (
            ok2.sort_values(["winrate", "mean_ret"], ascending=False).iloc[0]
            if len(ok2)
            else sweep.sort_values("winrate", ascending=False).iloc[0]
        )
        rule = "fallback_best_winrate"
    return {"rule": rule, **best.to_dict()}


def thr_for_winrate(sweep: pd.DataFrame, target: float) -> dict:
    ok = sweep.loc[sweep["winrate"] >= target]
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


def week_dir(cfg: TrainConfig, monday: pd.Timestamp) -> Path:
    d = cfg.model_dir / pd.Timestamp(monday).strftime("%Y-%m-%d")
    d.mkdir(parents=True, exist_ok=True)
    return d


def already_done(cfg: TrainConfig, monday: pd.Timestamp) -> bool:
    d = cfg.model_dir / pd.Timestamp(monday).strftime("%Y-%m-%d")
    return (d / "lgbm_binary_pos.pkl").exists() and (d / "threshold_sweep_val.csv").exists()


def feature_importance(model: lgb.Booster, feature_cols: list[str]) -> pd.DataFrame:
    imp = pd.DataFrame(
        {
            "feature": feature_cols,
            "gain": model.feature_importance(importance_type="gain"),
            "split": model.feature_importance(importance_type="split"),
        }
    ).sort_values("gain", ascending=False)
    imp["gain_share"] = imp["gain"] / max(float(imp["gain"].sum()), 1e-12)
    imp.insert(0, "rank", range(1, len(imp) + 1))
    return imp.reset_index(drop=True)


def summarize_pred_distribution(p: pd.Series | np.ndarray, *, name: str) -> dict[str, float]:
    """Summarize P(pos) mass — useful to spot low-probability bias."""
    x = pd.to_numeric(pd.Series(p), errors="coerce").dropna().to_numpy(dtype=float)
    if len(x) == 0:
        print(f"  {name}: empty")
        return {}
    qs = np.quantile(x, [0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    out = {
        "n": float(len(x)),
        "mean": float(x.mean()),
        "std": float(x.std()),
        "min": float(x.min()),
        "max": float(x.max()),
        "p01": float(qs[0]),
        "p05": float(qs[1]),
        "p10": float(qs[2]),
        "p25": float(qs[3]),
        "p50": float(qs[4]),
        "p75": float(qs[5]),
        "p90": float(qs[6]),
        "p95": float(qs[7]),
        "p99": float(qs[8]),
        "frac_lt_0.20": float((x < 0.20).mean()),
        "frac_lt_0.30": float((x < 0.30).mean()),
        "frac_lt_0.40": float((x < 0.40).mean()),
        "frac_ge_0.50": float((x >= 0.50).mean()),
        "frac_ge_0.60": float((x >= 0.60).mean()),
        "frac_ge_chosen_placeholder": np.nan,
    }
    print(
        f"  {name}: n={len(x):,} mean={out['mean']:.3f} median={out['p50']:.3f} "
        f"p10={out['p10']:.3f} p90={out['p90']:.3f} "
        f"%<0.3={100*out['frac_lt_0.30']:.1f} %>=0.5={100*out['frac_ge_0.50']:.1f}"
    )
    return out


def diagnose_pack(name: str, pack: dict[str, Any], *, top_n: int = 20) -> dict[str, Any]:
    """Top feature importance + Val/OOT probability distribution for one trained head."""
    imp = feature_importance(pack["model"], pack["feature_cols"])
    thr = float(pack.get("thr", np.nan))
    print(f"\n===== {name} | Val-chosen thr={thr:.3f} | label>{pack['summary'].get('pos_threshold')} =====")
    print(f"Top {top_n} features (gain):")
    display_df = imp.head(top_n)[["rank", "feature", "gain", "gain_share", "split"]]
    print(display_df.to_string(index=False))

    rows = []
    for split_name, key in (("val", "scored_val"), ("oot", "scored_oot")):
        df = pack.get(key)
        if df is None or PRED_COL not in df.columns:
            continue
        stats = summarize_pred_distribution(df[PRED_COL], name=f"{name}/{split_name}")
        stats["split"] = split_name
        stats["head"] = name
        stats["chosen_thr"] = thr
        if np.isfinite(thr):
            p = pd.to_numeric(df[PRED_COL], errors="coerce").dropna()
            stats["frac_ge_chosen_thr"] = float((p >= thr).mean())
            print(f"    %{name}/{split_name} >= chosen_thr {thr:.2f}: {100*stats['frac_ge_chosen_thr']:.1f}%")
        rows.append(stats)
    return {"importance": imp, "prob_stats": pd.DataFrame(rows), "top": display_df}


def train_fixed_oot_week(
    cfg: TrainConfig,
    *,
    train_start: pd.Timestamp,
    train_end: pd.Timestamp,
    oot_mon: pd.Timestamp,
    oot_fri: pd.Timestamp,
    raw: pd.DataFrame | None = None,
    out_name: str = "oot_aug2023_w2",
) -> dict[str, Any]:
    """Train one head on a fixed window (Aug-W2 style) and score primary OOT week."""
    if cfg.feature_cols is None:
        cfg.feature_cols = load_feature_cols(cfg.combine_dir)
    feature_cols = list(cfg.feature_cols)

    if raw is None:
        print(f"Loading {cfg.combine_subdir} | {train_start.date()} -> {oot_fri.date()}")
        raw = load_combine_span(cfg, train_start, oot_fri)
    else:
        # Shared frames (e.g. FWD for 90m+120m): re-label for this head's threshold.
        raw = apply_pos_label(raw, cfg.label_col, cfg.return_col, cfg.pos_threshold)
        raw = raw.dropna(subset=[cfg.label_col, cfg.return_col]).copy()
        raw[cfg.label_col] = pd.to_numeric(raw[cfg.label_col], errors="coerce").astype(int)
    feature_cols = resolve_feature_cols(feature_cols, raw, context=cfg.model_group)
    cfg.feature_cols = feature_cols
    cat_features = [c for c in feature_cols if c == "day_of_week" or c.endswith("__day_of_week")]
    print(
        f"  label {cfg.label_col}=1 if {cfg.return_col} > {cfg.pos_threshold} | "
        f"pos_rate={raw[cfg.label_col].mean():.3f}"
    )

    train_df = raw.loc[
        (raw["TradeDate"] >= pd.Timestamp(train_start).normalize())
        & (raw["TradeDate"] <= pd.Timestamp(train_end).normalize())
    ].copy()
    oot_df = raw.loc[
        (raw["TradeDate"] >= pd.Timestamp(oot_mon).normalize())
        & (raw["TradeDate"] <= pd.Timestamp(oot_fri).normalize())
    ].copy()
    if train_df.empty or oot_df.empty:
        raise ValueError(f"empty train/oot train={len(train_df)} oot={len(oot_df)}")

    fit_df, val_df, n_fit_days, n_val_days = split_fit_val(train_df, cfg)
    X_tr, y_tr, w_tr = xy_w(
        fit_df, anchor=train_end, cfg=cfg, feature_cols=feature_cols, cat_features=cat_features
    )
    X_va, y_va, w_va = xy_w(
        val_df, anchor=train_end, cfg=cfg, feature_cols=feature_cols, cat_features=cat_features
    )
    t0 = perf_counter()
    model = train_binary(
        X_tr, y_tr, X_va, y_va, feature_cols, cat_features, cfg, w_tr=w_tr, w_va=w_va
    )

    scored_val = val_df.copy()
    scored_oot = oot_df.copy()
    Xv, _ = xy(scored_val, feature_cols, cfg.label_col, cat_features)
    Xo, _ = xy(scored_oot, feature_cols, cfg.label_col, cat_features)
    scored_val[PRED_COL] = predict_proba(model, Xv)
    scored_oot[PRED_COL] = predict_proba(model, Xo)

    sweep_val = threshold_sweep(scored_val, PRED_COL, cfg.label_col, cfg.return_col)
    sweep_oot = threshold_sweep(scored_oot, PRED_COL, cfg.label_col, cfg.return_col)
    chosen = pick_threshold(sweep_val, cfg)
    thr = float(chosen["thr"])
    oot_at = sweep_oot.loc[np.isclose(sweep_oot["thr"], thr)]
    oot_row = oot_at.iloc[0].to_dict() if len(oot_at) else {}

    out = cfg.model_dir / out_name
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "lgbm_binary_pos.pkl", "wb") as f:
        pickle.dump(model, f)
    pd.Series(feature_cols, name="feature").to_csv(out / "features.csv", index=False)
    feature_importance(model, feature_cols).to_csv(out / "importance_binary.csv", index=False)
    sweep_val.to_csv(out / "threshold_sweep_val.csv", index=False)
    sweep_oot.to_csv(out / "threshold_sweep_oot.csv", index=False)
    (out / "chosen_threshold.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    summary = {
        "out_name": out_name,
        "train_start": pd.Timestamp(train_start).strftime("%Y-%m-%d"),
        "train_end": pd.Timestamp(train_end).strftime("%Y-%m-%d"),
        "oot_monday": pd.Timestamp(oot_mon).strftime("%Y-%m-%d"),
        "oot_friday": pd.Timestamp(oot_fri).strftime("%Y-%m-%d"),
        "train_months": int(cfg.train_months),
        "n_fit_days": int(n_fit_days),
        "n_val_days": int(n_val_days),
        "n_train_rows": int(len(train_df)),
        "n_oot_rows": int(len(oot_df)),
        "pos_rate_train": float(train_df[cfg.label_col].mean()),
        "pos_rate_oot": float(oot_df[cfg.label_col].mean()),
        "chosen_thr": thr,
        "chosen_rule": chosen.get("rule"),
        "val_winrate": float(chosen.get("winrate", np.nan)),
        "val_trade_rate": float(chosen.get("trade_rate", np.nan)),
        "val_mean_ret": float(chosen.get("mean_ret", np.nan)),
        "oot_winrate_at_chosen": float(oot_row.get("winrate", np.nan)),
        "oot_trade_rate_at_chosen": float(oot_row.get("trade_rate", np.nan)),
        "oot_mean_ret_at_chosen": float(oot_row.get("mean_ret", np.nan)),
        "best_iteration": int(model.best_iteration or 0),
        "seconds": round(perf_counter() - t0, 1),
        "model_group": cfg.model_group,
        "label_col": cfg.label_col,
        "return_col": cfg.return_col,
        "pos_threshold": float(cfg.pos_threshold),
        "model_dir": str(out),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[{cfg.model_group}/{out_name}] thr={thr:.2f} "
        f"val_wr={summary['val_winrate']:.3f} oot_wr={summary['oot_winrate_at_chosen']:.3f} "
        f"oot_mean={summary['oot_mean_ret_at_chosen']:+.4f} {summary['seconds']}s"
    )
    return {
        "summary": summary,
        "model": model,
        "feature_cols": feature_cols,
        "chosen": chosen,
        "thr": thr,
        "scored_val": scored_val,
        "scored_oot": scored_oot,
        "sweep_val": sweep_val,
        "sweep_oot": sweep_oot,
        "out_dir": out,
        "raw": raw,
    }


def backtest_fixed_week(
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry90: dict[str, Any],
    entry120: dict[str, Any],
    path_hold: dict[str, Any],
    oot_mon: pd.Timestamp,
    oot_fri: pd.Timestamp,
    path_exit_thr_floor: float = 0.50,
    thr90: float | None = None,
    thr120: float | None = None,
    thr_path: float | None = None,
    entry_clocks: tuple[str, ...] | list[str] | None = ("09:45",),
) -> pd.DataFrame:
    """Single-week backtest using packs returned by train_fixed_oot_week.

    Prob thresholds default to Val-chosen (`pack["thr"]`). Pass `thr90` /
    `thr120` / `thr_path` to override for backtest knobs.

    `entry_clocks`: HH:MM strings allowed for entry (default **09:45 only**).
    Pass `None` to allow any clock in the fwd window (first pass that day).
    """
    mon = pd.Timestamp(oot_mon)
    fri = pd.Timestamp(oot_fri)
    tag = mon.strftime("%Y-%m-%d")

    m90, f90 = entry90["model"], entry90["feature_cols"]
    m120, f120 = entry120["model"], entry120["feature_cols"]
    mp, fp = path_hold["model"], path_hold["feature_cols"]
    # None → Val-chosen; else manual backtest override
    thr90 = float(entry90["thr"] if thr90 is None else thr90)
    thr120 = float(entry120["thr"] if thr120 is None else thr120)
    if thr_path is None:
        thr_path = max(float(path_hold["thr"]), float(path_exit_thr_floor))
    else:
        thr_path = float(thr_path)
    print(
        f"  backtest thr90={thr90:.3f} thr120={thr120:.3f} thr_path={thr_path:.3f} "
        f"entry_clocks={entry_clocks if entry_clocks is not None else 'ANY'}"
    )

    fwd = fwd_raw.loc[
        (fwd_raw["TradeDate"] >= mon.normalize()) & (fwd_raw["TradeDate"] <= fri.normalize())
    ].copy()
    path = path_raw.loc[
        (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
        & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
    ].copy()
    if fwd.empty:
        return pd.DataFrame()

    if entry_clocks is not None:
        allow = {str(t).strip() for t in entry_clocks}
        hm = pd.to_datetime(fwd["Datetime"]).dt.strftime("%H:%M")
        fwd = fwd.loc[hm.isin(allow)].copy()
        if fwd.empty:
            print("  no rows at entry_clocks", sorted(allow))
            return pd.DataFrame()

    ok = (
        pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
        & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
    )
    sub = fwd.loc[ok].copy()
    if sub.empty:
        return pd.DataFrame()

    cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
    cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
    Xs90, _ = xy(sub, f90, "y_pos_90m", cat90)
    Xs120, _ = xy(sub, f120, "y_pos_120m", cat120)
    sub["_p90"] = predict_proba(m90, Xs90)
    sub["_p120"] = predict_proba(m120, Xs120)
    sub["_both"] = (sub["_p90"] >= thr90) & (sub["_p120"] >= thr120)
    sub["_score"] = np.minimum(sub["_p90"], sub["_p120"])

    trades: list[dict] = []
    for day, gday in sub.groupby("TradeDate", sort=True):
        gpass = gday.loc[gday["_both"]]
        if gpass.empty:
            continue
        # At allowed clock(s): pick max score wing (not later clocks)
        t0 = gpass["Datetime"].min()
        cand = gpass.loc[gpass["Datetime"] == t0]
        row = cand.sort_values("_score", ascending=False).iloc[0]
        pe, ce = float(row["pe_strike"]), float(row["ce_strike"])
        exp = pd.Timestamp(row["ExpiryDate"]).normalize()
        entry_ts = pd.Timestamp(row["Datetime"])

        steps = path.loc[
            (pd.to_datetime(path["entry_datetime"]) == entry_ts)
            & (path["pe_strike"].astype(float) == pe)
            & (path["ce_strike"].astype(float) == ce)
            & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
        ].sort_values(["pred_datetime", "horizon_min"])

        if steps.empty:
            trades.append(
                {
                    "oot_monday": tag,
                    "TradeDate": pd.Timestamp(day),
                    "entry_datetime": entry_ts,
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                    "pe_strike": pe,
                    "ce_strike": ce,
                    "ExpiryDate": exp,
                    "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                    "p90": float(row["_p90"]),
                    "p120": float(row["_p120"]),
                    "thr90": thr90,
                    "thr120": thr120,
                    "thr_path": thr_path,
                    "exit_reason": "no_path_fallback_120m",
                    "return_pct": float(row.get("return_120m_pct", np.nan)),
                    "n_path_checks": 0,
                }
            )
            continue

        steps = steps.copy()
        if "y_pos_exit" not in steps.columns:
            steps["y_pos_exit"] = 0
        catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
        Xp, _ = xy(steps, fp, "y_pos_exit", catp)
        steps["_p_path"] = predict_proba(mp, Xp)

        exit_reason = "hold_to_last_path"
        exit_row = steps.iloc[-1]
        n_checks = 0
        for _, st in steps.iterrows():
            n_checks += 1
            if float(st["_p_path"]) < thr_path:
                exit_row = st
                exit_reason = "path_exit"
                break
            exit_row = st

        trades.append(
            {
                "oot_monday": tag,
                "TradeDate": pd.Timestamp(day),
                "entry_datetime": entry_ts,
                "exit_datetime": pd.Timestamp(exit_row["exit_datetime"]),
                "pred_datetime_exit_decision": pd.Timestamp(exit_row["pred_datetime"]),
                "horizon_min": int(exit_row.get("horizon_min", -1)),
                "pe_strike": pe,
                "ce_strike": ce,
                "ExpiryDate": exp,
                "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                "p90": float(row["_p90"]),
                "p120": float(row["_p120"]),
                "p_path_at_exit": float(exit_row["_p_path"]),
                "thr90": thr90,
                "thr120": thr120,
                "thr_path": thr_path,
                "exit_reason": exit_reason,
                "return_pct": float(exit_row.get("return_to_exit_pct", np.nan)),
                "n_path_checks": n_checks,
            }
        )

    return pd.DataFrame(trades)


def run_rolling_oot(cfg: TrainConfig, raw: pd.DataFrame | None = None) -> pd.DataFrame:
    """Train one binary head over primary OOT weeks. Returns rolling_index DataFrame."""
    if cfg.feature_cols is None:
        cfg.feature_cols = load_feature_cols(cfg.combine_dir)
    feature_cols = list(cfg.feature_cols)

    load_start = pd.Timestamp(cfg.oot_first_monday) - pd.DateOffset(months=cfg.train_months + 1)
    if raw is None:
        print(f"Loading {cfg.combine_subdir} | {load_start.date()} -> {cfg.data_through.date()}")
        raw = load_combine_span(cfg, load_start, cfg.data_through)
    else:
        raw = apply_pos_label(raw, cfg.label_col, cfg.return_col, cfg.pos_threshold)
        raw = raw.dropna(subset=[cfg.label_col, cfg.return_col]).copy()
        raw[cfg.label_col] = pd.to_numeric(raw[cfg.label_col], errors="coerce").astype(int)
    feature_cols = resolve_feature_cols(feature_cols, raw, context=cfg.model_group)
    cfg.feature_cols = feature_cols
    cat_features = [c for c in feature_cols if c == "day_of_week" or c.endswith("__day_of_week")]
    print(
        f"[{cfg.model_group}] rows={len(raw):,} | "
        f"{raw['TradeDate'].min().date()} -> {raw['TradeDate'].max().date()} | "
        f"pos={raw[cfg.label_col].mean():.3f} | X={len(feature_cols)} | TRAIN_MONTHS={cfg.train_months}"
    )

    weeks = primary_oot_weeks(raw, cfg)
    if cfg.max_weeks is not None:
        weeks = weeks.head(int(cfg.max_weeks)).copy()
    if weeks.empty:
        raise ValueError("No primary OOT weeks")

    index_rows: list[dict] = []
    n_ok = n_skip = n_fail = 0
    t_all = perf_counter()
    for i, (_, w) in enumerate(weeks.iterrows()):
        oot_mon = pd.Timestamp(w["monday"])
        oot_fri = pd.Timestamp(w["friday"])
        tag = oot_mon.strftime("%Y-%m-%d")
        try:
            if cfg.skip_existing and already_done(cfg, oot_mon):
                n_skip += 1
                chosen = json.loads((week_dir(cfg, oot_mon) / "chosen_threshold.json").read_text(encoding="utf-8"))
                summary = json.loads((week_dir(cfg, oot_mon) / "summary.json").read_text(encoding="utf-8"))
                index_rows.append(summary)
                print(f"[{i+1}/{len(weeks)}] SKIP {tag} thr={chosen.get('thr')}")
                continue

            train_end = oot_mon - pd.Timedelta(days=3)
            train_start = train_end - pd.DateOffset(months=int(cfg.train_months))
            train_df = raw.loc[
                (raw["TradeDate"] >= pd.Timestamp(train_start).normalize())
                & (raw["TradeDate"] <= pd.Timestamp(train_end).normalize())
            ].copy()
            oot_df = raw.loc[
                (raw["TradeDate"] >= oot_mon.normalize())
                & (raw["TradeDate"] <= oot_fri.normalize())
            ].copy()
            allow_empty_oot = bool(getattr(cfg, "oot_mondays", None))
            if train_df.empty or (oot_df.empty and not allow_empty_oot):
                raise ValueError(f"empty train/oot train={len(train_df)} oot={len(oot_df)}")

            fit_df, val_df, n_fit_days, n_val_days = split_fit_val(train_df, cfg)
            pos_rate_train = float(train_df[cfg.label_col].mean())
            pos_rate_fit = float(fit_df[cfg.label_col].mean())
            pos_rate_val = float(val_df[cfg.label_col].mean())
            pos_rate_oot = float(oot_df[cfg.label_col].mean()) if len(oot_df) else float("nan")
            n_train_rows = int(len(train_df))
            n_fit_rows = int(len(fit_df))
            n_val_rows = int(len(val_df))
            n_oot_rows = int(len(oot_df))
            del train_df
            gc.collect()

            X_tr, y_tr, w_tr = xy_w(
                fit_df, anchor=train_end, cfg=cfg, feature_cols=feature_cols, cat_features=cat_features
            )
            X_va, y_va, w_va = xy_w(
                val_df, anchor=train_end, cfg=cfg, feature_cols=feature_cols, cat_features=cat_features
            )
            t0 = perf_counter()
            model = train_binary(
                X_tr, y_tr, X_va, y_va, feature_cols, cat_features, cfg, w_tr=w_tr, w_va=w_va
            )
            del X_tr, y_tr, w_tr, X_va, y_va, w_va
            gc.collect()

            Xv, _ = xy(val_df, feature_cols, cfg.label_col, cat_features)
            # slim frames for threshold sweep only
            scored_val = val_df[[cfg.label_col, cfg.return_col]].copy()
            scored_val[PRED_COL] = predict_proba(model, Xv)
            sweep_val = threshold_sweep(scored_val, PRED_COL, cfg.label_col, cfg.return_col)
            if len(oot_df):
                Xo, _ = xy(oot_df, feature_cols, cfg.label_col, cat_features)
                scored_oot = oot_df[[cfg.label_col, cfg.return_col]].copy()
                scored_oot[PRED_COL] = predict_proba(model, Xo)
                sweep_oot = threshold_sweep(scored_oot, PRED_COL, cfg.label_col, cfg.return_col)
                del Xo, scored_oot
            else:
                sweep_oot = sweep_val.iloc[0:0].copy()
            del Xv, scored_val, fit_df, val_df, oot_df
            gc.collect()

            chosen = pick_threshold(sweep_val, cfg)
            thr = float(chosen["thr"])
            oot_at = sweep_oot.loc[np.isclose(sweep_oot["thr"], thr)] if len(sweep_oot) else sweep_oot
            oot_row = oot_at.iloc[0].to_dict() if len(oot_at) else {}

            out = week_dir(cfg, oot_mon)
            with open(out / "lgbm_binary_pos.pkl", "wb") as f:
                pickle.dump(model, f)
            pd.Series(feature_cols, name="feature").to_csv(out / "features.csv", index=False)
            imp = feature_importance(model, feature_cols)
            imp.to_csv(out / "importance_binary.csv", index=False)
            imp.head(20).to_csv(out / "top20_features.csv", index=False)
            sweep_val.to_csv(out / "threshold_sweep_val.csv", index=False)
            sweep_oot.to_csv(out / "threshold_sweep_oot.csv", index=False)
            (out / "chosen_threshold.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
            wr_rows = [{"oot_monday": tag, **thr_for_winrate(sweep_val, t)} for t in cfg.winrate_targets]
            pd.DataFrame(wr_rows).to_csv(out / "val_thr_for_target_winrate.csv", index=False)

            summary = {
                "oot_monday": tag,
                "oot_friday": oot_fri.strftime("%Y-%m-%d"),
                "train_start": pd.Timestamp(train_start).strftime("%Y-%m-%d"),
                "train_end": pd.Timestamp(train_end).strftime("%Y-%m-%d"),
                "train_months": int(cfg.train_months),
                "n_fit_days": int(n_fit_days),
                "n_val_days": int(n_val_days),
                "n_train_rows": n_train_rows,
                "n_fit_rows": n_fit_rows,
                "n_val_rows": n_val_rows,
                "n_oot_rows": n_oot_rows,
                "pos_rate_train": pos_rate_train,
                "pos_rate_fit": pos_rate_fit,
                "pos_rate_val": pos_rate_val,
                "pos_rate_oot": pos_rate_oot,
                "chosen_thr": thr,
                "chosen_rule": chosen.get("rule"),
                "val_winrate": float(chosen.get("winrate", np.nan)),
                "val_trade_rate": float(chosen.get("trade_rate", np.nan)),
                "val_mean_ret": float(chosen.get("mean_ret", np.nan)),
                "oot_winrate_at_chosen": float(oot_row.get("winrate", np.nan)),
                "oot_trade_rate_at_chosen": float(oot_row.get("trade_rate", np.nan)),
                "oot_mean_ret_at_chosen": float(oot_row.get("mean_ret", np.nan)),
                "best_iteration": int(model.best_iteration or 0),
                "seconds": round(perf_counter() - t0, 1),
                "model_group": cfg.model_group,
                "label_col": cfg.label_col,
                "return_col": cfg.return_col,
            }
            (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            index_rows.append(summary)
            n_ok += 1
            print(
                f"[{i+1}/{len(weeks)}] {tag} thr={thr:.2f} "
                f"val_wr={summary['val_winrate']:.3f} oot_wr={summary['oot_winrate_at_chosen']:.3f} "
                f"oot_mean={summary['oot_mean_ret_at_chosen']:+.4f} {summary['seconds']}s"
            )
            del model, sweep_val, sweep_oot, imp
        except Exception as exc:
            n_fail += 1
            print(f"[{i+1}/{len(weeks)}] FAIL {tag}: {type(exc).__name__}: {exc}")
        finally:
            gc.collect()

    idx = pd.DataFrame(index_rows)
    if len(idx):
        idx.to_csv(cfg.model_dir / "rolling_index.csv", index=False)
    print(
        f"Done {cfg.model_group} in {(perf_counter()-t_all)/60:.1f} min | "
        f"trained={n_ok} skipped={n_skip} failed={n_fail}"
    )
    return idx


# ── presets ──────────────────────────────────────────────────────────


def cfg_entry_90m(repo: Path, **kw) -> TrainConfig:
    return TrainConfig(
        repo=repo,
        model_group=kw.pop(
            "model_group",
            f"strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_{kw.get('train_months', 6)}m",
        ),
        combine_subdir="combine_data_strangle_fwd_0945_1315_lean_5m",
        combine_glob="NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        label_col="y_pos_90m",
        return_col="return_90m_pct",
        pos_threshold=float(kw.pop("pos_threshold", 0.1)),
        time_col="Datetime",
        **kw,
    )


def cfg_entry_120m(repo: Path, **kw) -> TrainConfig:
    return TrainConfig(
        repo=repo,
        model_group=kw.pop(
            "model_group",
            f"strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_{kw.get('train_months', 6)}m",
        ),
        combine_subdir="combine_data_strangle_fwd_0945_1315_lean_5m",
        combine_glob="NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        label_col="y_pos_120m",
        return_col="return_120m_pct",
        pos_threshold=float(kw.pop("pos_threshold", 0.15)),
        time_col="Datetime",
        **kw,
    )


def cfg_path_hold(repo: Path, **kw) -> TrainConfig:
    return TrainConfig(
        repo=repo,
        model_group=kw.pop(
            "model_group",
            f"strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_{kw.get('train_months', 6)}m",
        ),
        combine_subdir="combine_data_strangle_path_hourly_0945_1400_lean_5m",
        combine_glob="NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{y}_Q{q}_5m.parquet",
        label_col="y_pos_exit",
        return_col="return_to_exit_pct",
        pos_threshold=float(kw.pop("pos_threshold", 0.2)),
        time_col="pred_datetime",  # score/train on prediction clock
        **kw,
    )


def cfg_entry_180m(repo: Path, **kw) -> TrainConfig:
    """FWD entry on 180m/EOD lean combine (single entry head)."""
    return TrainConfig(
        repo=repo,
        model_group=kw.pop(
            "model_group",
            f"strangle_fwd_binary_lean_180m_0945_1315_5m_y180_rolling_{kw.get('train_months', 6)}m",
        ),
        combine_subdir="combine_data_strangle_fwd_180m_0945_1315_lean_5m",
        combine_glob="NIFTY_COMBINED_STRANGLE_FWD_180M_0945_1315_{y}_Q{q}_5m.parquet",
        label_col="y_pos_180m",
        return_col="return_180m_pct",
        pos_threshold=float(kw.pop("pos_threshold", 0.1)),
        time_col="Datetime",
        **kw,
    )


def cfg_path_60m_check_120m(repo: Path, **kw) -> TrainConfig:
    """Path hold: check every 60m after entry; label = entry→(check+120m / EOD)."""
    return TrainConfig(
        repo=repo,
        model_group=kw.pop(
            "model_group",
            f"strangle_path_binary_lean_60m_check_120m_fwd_0945_1315_5m_y_exit_rolling_{kw.get('train_months', 6)}m",
        ),
        combine_subdir="combine_data_strangle_path_60m_check_120m_fwd_0945_1315_lean_5m",
        combine_glob="NIFTY_COMBINED_STRANGLE_PATH_60M_CHECK_120M_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        label_col="y_pos_exit",
        return_col="return_to_exit_pct",
        pos_threshold=float(kw.pop("pos_threshold", 0.2)),
        time_col="pred_datetime",
        **kw,
    )


# ── backtest ─────────────────────────────────────────────────────────


def _load_week_model(model_dir: Path, monday: pd.Timestamp):
    d = model_dir / pd.Timestamp(monday).strftime("%Y-%m-%d")
    with open(d / "lgbm_binary_pos.pkl", "rb") as f:
        model = pickle.load(f)
    feats = pd.read_csv(d / "features.csv")["feature"].tolist()
    chosen = json.loads((d / "chosen_threshold.json").read_text(encoding="utf-8"))
    return model, feats, float(chosen["thr"]), d


def score_frame(
    df: pd.DataFrame,
    model: lgb.Booster,
    feature_cols: list[str],
    label_col: str,
) -> np.ndarray:
    cat = [c for c in feature_cols if c == "day_of_week" or c.endswith("__day_of_week")]
    X, _ = xy(df, feature_cols, label_col if label_col in df.columns else feature_cols[0], cat)
    # if label missing, fabricate for xy filter
    if label_col not in df.columns:
        tmp = df.copy()
        tmp[label_col] = 0
        X, _ = xy(tmp, feature_cols, label_col, cat)
    return predict_proba(model, X)


def backtest_three_models(
    repo: Path,
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry90_dir: Path,
    entry120_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    path_exit_thr_floor: float = 0.50,
) -> pd.DataFrame:
    """
    Enter when BOTH entry90 and entry120 probs >= their Val-chosen thresholds
    (same wing / clock / expiry). Then walk path hourly checkpoints: at each
    pred_datetime, if path p < thr → exit at that step's exit_datetime; else continue.
    Realized PnL = return_to_exit_pct of the exit step (or last available).
    """
    trades: list[dict] = []
    for _, w in oot_weeks.iterrows():
        mon = pd.Timestamp(w["monday"])
        fri = pd.Timestamp(w["friday"])
        tag = mon.strftime("%Y-%m-%d")
        try:
            m90, f90, thr90, _ = _load_week_model(entry90_dir, mon)
            m120, f120, thr120, _ = _load_week_model(entry120_dir, mon)
            mp, fp, thr_p, _ = _load_week_model(path_dir, mon)
        except FileNotFoundError as exc:
            print(f"  skip week {tag}: missing model ({exc})")
            continue

        thr_path = max(float(thr_p), float(path_exit_thr_floor))

        fwd = fwd_raw.loc[
            (fwd_raw["TradeDate"] >= mon.normalize())
            & (fwd_raw["TradeDate"] <= fri.normalize())
        ].copy()
        path = path_raw.loc[
            (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
            & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
        ].copy()
        if fwd.empty:
            continue

        # score entry models
        fwd = fwd.copy()
        fwd["_p90"] = np.nan
        fwd["_p120"] = np.nan
        # score in one shot
        cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
        cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        X90, _ = xy(fwd, f90, "y_pos_90m" if "y_pos_90m" in fwd.columns else "y_pos_120m", cat90)
        X120, _ = xy(fwd, f120, "y_pos_120m" if "y_pos_120m" in fwd.columns else "y_pos_90m", cat120)
        # align lengths — xy drops na labels; reindex via mask
        ok90 = pd.to_numeric(fwd.get("y_pos_90m", fwd.get("return_90m_pct")), errors="coerce").notna()
        ok120 = pd.to_numeric(fwd.get("y_pos_120m", fwd.get("return_120m_pct")), errors="coerce").notna()
        # simpler: require both labels
        ok = (
            pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
            & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
        )
        sub = fwd.loc[ok].copy()
        if sub.empty:
            continue
        Xs90, _ = xy(sub, f90, "y_pos_90m", cat90)
        Xs120, _ = xy(sub, f120, "y_pos_120m", cat120)
        sub["_p90"] = predict_proba(m90, Xs90)
        sub["_p120"] = predict_proba(m120, Xs120)
        sub["_both"] = (sub["_p90"] >= thr90) & (sub["_p120"] >= thr120)
        sub["_score"] = np.minimum(sub["_p90"], sub["_p120"])

        # one entry per TradeDate: first clock with any wing both-pass, pick max score wing
        for day, gday in sub.groupby("TradeDate", sort=True):
            gpass = gday.loc[gday["_both"]]
            if gpass.empty:
                continue
            # earliest Datetime among passers, then max score
            t0 = gpass["Datetime"].min()
            cand = gpass.loc[gpass["Datetime"] == t0]
            row = cand.sort_values("_score", ascending=False).iloc[0]

            pe, ce, exp = float(row["pe_strike"]), float(row["ce_strike"]), pd.Timestamp(row["ExpiryDate"]).normalize()
            entry_ts = pd.Timestamp(row["Datetime"])

            # path steps for this entry contract
            steps = path.loc[
                (pd.to_datetime(path["entry_datetime"]) == entry_ts)
                & (path["pe_strike"].astype(float) == pe)
                & (path["ce_strike"].astype(float) == ce)
                & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
            ].sort_values(["pred_datetime", "horizon_min"])
            if steps.empty:
                # no path — hold to 120m label return as fallback
                trades.append(
                    {
                        "oot_monday": tag,
                        "TradeDate": pd.Timestamp(day),
                        "entry_datetime": entry_ts,
                        "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                        "pe_strike": pe,
                        "ce_strike": ce,
                        "ExpiryDate": exp,
                        "wing_k": int(row.get("wing_k", -1)) if pd.notna(row.get("wing_k", np.nan)) else -1,
                        "p90": float(row["_p90"]),
                        "p120": float(row["_p120"]),
                        "thr90": thr90,
                        "thr120": thr120,
                        "thr_path": thr_path,
                        "exit_reason": "no_path_fallback_120m",
                        "return_pct": float(row.get("return_120m_pct", np.nan)),
                        "n_path_checks": 0,
                    }
                )
                continue

            # score path model on steps
            steps = steps.copy()
            # ensure label col for xy
            if "y_pos_exit" not in steps.columns:
                steps["y_pos_exit"] = 0
            catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
            Xp, _ = xy(steps, fp, "y_pos_exit", catp)
            steps["_p_path"] = predict_proba(mp, Xp)

            exit_reason = "hold_to_last_path"
            exit_row = steps.iloc[-1]
            n_checks = 0
            for _, st in steps.iterrows():
                n_checks += 1
                if float(st["_p_path"]) < thr_path:
                    exit_row = st
                    exit_reason = "path_exit"
                    break
                exit_row = st

            trades.append(
                {
                    "oot_monday": tag,
                    "TradeDate": pd.Timestamp(day),
                    "entry_datetime": entry_ts,
                    "exit_datetime": pd.Timestamp(exit_row["exit_datetime"]),
                    "pred_datetime_exit_decision": pd.Timestamp(exit_row["pred_datetime"]),
                    "horizon_min": int(exit_row.get("horizon_min", -1)),
                    "pe_strike": pe,
                    "ce_strike": ce,
                    "ExpiryDate": exp,
                    "wing_k": int(row.get("wing_k", -1)) if pd.notna(row.get("wing_k", np.nan)) else -1,
                    "p90": float(row["_p90"]),
                    "p120": float(row["_p120"]),
                    "p_path_at_exit": float(exit_row["_p_path"]),
                    "thr90": thr90,
                    "thr120": thr120,
                    "thr_path": thr_path,
                    "exit_reason": exit_reason,
                    "return_pct": float(exit_row.get("return_to_exit_pct", np.nan)),
                    "n_path_checks": n_checks,
                }
            )
        print(f"  week {tag}: trades so far {len(trades)}")

    return pd.DataFrame(trades)


def backtest_two_models(
    repo: Path,
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    path_exit_thr_floor: float = 0.50,
    entry_label_col: str = "y_pos_180m",
    entry_return_fallback: str = "return_180m_pct",
    path_min_delay_min: float | int = 120,
) -> pd.DataFrame:
    """
    Enter when entry model p >= Val-chosen thr. Walk path checkpoints;
    first path decision only at/after ``path_min_delay_min`` after entry
    (default 120m → entry 09:50 first check 11:50). Exit if path p < thr.
    """
    trades: list[dict] = []
    for _, w in oot_weeks.iterrows():
        mon = pd.Timestamp(w["monday"])
        fri = pd.Timestamp(w["friday"])
        tag = mon.strftime("%Y-%m-%d")
        try:
            me, fe, thr_e, _ = _load_week_model(entry_dir, mon)
            mp, fp, thr_p, _ = _load_week_model(path_dir, mon)
        except FileNotFoundError as exc:
            print(f"  skip week {tag}: missing model ({exc})")
            continue

        thr_path = max(float(thr_p), float(path_exit_thr_floor))

        fwd = fwd_raw.loc[
            (fwd_raw["TradeDate"] >= mon.normalize())
            & (fwd_raw["TradeDate"] <= fri.normalize())
        ].copy()
        path = path_raw.loc[
            (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
            & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
        ].copy()
        if fwd.empty:
            continue

        if entry_label_col not in fwd.columns:
            raise KeyError(f"missing {entry_label_col} on fwd for week {tag}")
        ok = pd.to_numeric(fwd[entry_label_col], errors="coerce").notna()
        sub = fwd.loc[ok].copy()
        if sub.empty:
            continue
        cate = [c for c in fe if c == "day_of_week" or c.endswith("__day_of_week")]
        Xe, _ = xy(sub, fe, entry_label_col, cate)
        sub["_p_entry"] = predict_proba(me, Xe)
        sub["_pass"] = sub["_p_entry"] >= float(thr_e)

        for day, gday in sub.groupby("TradeDate", sort=True):
            gpass = gday.loc[gday["_pass"]]
            if gpass.empty:
                continue
            t0 = gpass["Datetime"].min()
            cand = gpass.loc[gpass["Datetime"] == t0]
            row = cand.sort_values("_p_entry", ascending=False).iloc[0]

            pe = float(row["pe_strike"])
            ce = float(row["ce_strike"])
            exp = pd.Timestamp(row["ExpiryDate"]).normalize()
            entry_ts = pd.Timestamp(row["Datetime"])

            steps = path.loc[
                (pd.to_datetime(path["entry_datetime"]) == entry_ts)
                & (path["pe_strike"].astype(float) == pe)
                & (path["ce_strike"].astype(float) == ce)
                & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
            ].sort_values(["pred_datetime", "horizon_min"] if "horizon_min" in path.columns else ["pred_datetime"])
            if steps.empty:
                trades.append(
                    {
                        "oot_monday": tag,
                        "TradeDate": pd.Timestamp(day),
                        "entry_datetime": entry_ts,
                        "exit_datetime": entry_ts + pd.Timedelta(minutes=180),
                        "pe_strike": pe,
                        "ce_strike": ce,
                        "ExpiryDate": exp,
                        "wing_k": int(row.get("wing_k", -1)) if pd.notna(row.get("wing_k", np.nan)) else -1,
                        "p_entry": float(row["_p_entry"]),
                        "thr_entry": float(thr_e),
                        "thr_path": thr_path,
                        "exit_reason": "no_path_fallback_180m",
                        "return_pct": float(row.get(entry_return_fallback, np.nan)),
                        "n_path_checks": 0,
                    }
                )
                continue

            steps = steps.copy()
            if "y_pos_exit" not in steps.columns:
                steps["y_pos_exit"] = 0
            catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
            Xp, _ = xy(steps, fp, "y_pos_exit", catp)
            steps["_p_path"] = predict_proba(mp, Xp)

            exit_reason = "hold_to_last_path"
            exit_row = steps.iloc[-1]
            n_checks = 0
            min_delay = float(path_min_delay_min) if path_min_delay_min is not None else 0.0
            for _, st in steps.iterrows():
                pred_ts = pd.Timestamp(st["pred_datetime"])
                delay_m = (pred_ts - entry_ts).total_seconds() / 60.0
                if delay_m < min_delay:
                    continue
                n_checks += 1
                if float(st["_p_path"]) < thr_path:
                    exit_row = st
                    exit_reason = "path_exit"
                    break
                exit_row = st
            if n_checks == 0:
                exit_reason = "hold_to_last_path_no_delay_check"

            trades.append(
                {
                    "oot_monday": tag,
                    "TradeDate": pd.Timestamp(day),
                    "entry_datetime": entry_ts,
                    "exit_datetime": pd.Timestamp(exit_row["exit_datetime"]),
                    "pred_datetime_exit_decision": pd.Timestamp(exit_row["pred_datetime"]),
                    "horizon_min": int(exit_row.get("horizon_min", -1))
                    if "horizon_min" in exit_row.index and pd.notna(exit_row.get("horizon_min", np.nan))
                    else -1,
                    "pe_strike": pe,
                    "ce_strike": ce,
                    "ExpiryDate": exp,
                    "wing_k": int(row.get("wing_k", -1)) if pd.notna(row.get("wing_k", np.nan)) else -1,
                    "p_entry": float(row["_p_entry"]),
                    "p_path_at_exit": float(exit_row["_p_path"]),
                    "thr_entry": float(thr_e),
                    "thr_path": thr_path,
                    "exit_reason": exit_reason,
                    "return_pct": float(exit_row.get("return_to_exit_pct", np.nan)),
                    "n_path_checks": n_checks,
                    "path_min_delay_min": float(min_delay),
                }
            )
        print(f"  week {tag}: trades so far {len(trades)}")

    return pd.DataFrame(trades)


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["win"] = pd.to_numeric(t["return_pct"], errors="coerce") > 0
    g = t.groupby("oot_monday", sort=True).agg(
        n_trades=("return_pct", "size"),
        winrate=("win", "mean"),
        mean_ret=("return_pct", "mean"),
        median_ret=("return_pct", "median"),
        sum_ret=("return_pct", "sum"),
        path_exits=("exit_reason", lambda s: float((s == "path_exit").mean())),
    )
    return g.reset_index()
