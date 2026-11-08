"""Process-pool worker for one-leg sell rolling OOT (one horizon per task).

Used by train_one_leg_sell_binary_0945_1200_10_15_20_30m_1h_rolling_oot.ipynb.
Must live in a real .py module so ProcessPoolExecutor can pickle callables on Windows.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path
from time import perf_counter
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

_STATE: dict[str, Any] = {}


def init_worker(fit_path: str, val_path: str, oot_path: str, meta: dict) -> None:
    """Load per-week frames once per process; meta holds notebook Config/constants."""
    _STATE["fit"] = pd.read_pickle(fit_path)
    _STATE["val"] = pd.read_pickle(val_path)
    _STATE["oot"] = pd.read_pickle(oot_path)
    _STATE["meta"] = meta


def _cast_categoricals(X: pd.DataFrame, cat_features: list[str], dow_cats: list[int]) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns and "day_of_week" in cat_features:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(dow_cats), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def _features_X(df: pd.DataFrame, meta: dict) -> pd.DataFrame:
    feature_cols = meta["feature_cols"]
    X = df.reindex(columns=feature_cols).apply(pd.to_numeric, errors="coerce")
    return _cast_categoricals(X, meta["cat_features"], meta["dow_categories"])


def _xy(df: pd.DataFrame, label_col: str, meta: dict):
    y_raw = pd.to_numeric(df[label_col], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = _features_X(df.loc[ok], meta)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    return X.reset_index(drop=True), y


def _recency_weights(df: pd.DataFrame, *, anchor: pd.Timestamp, meta: dict) -> np.ndarray:
    if not meta["use_recency_weights"]:
        return np.ones(len(df), dtype=float)
    age_days = (
        pd.Timestamp(anchor).normalize() - df["Datetime"].dt.normalize()
    ).dt.days.to_numpy(dtype=float)
    age_days = np.clip(age_days, 0, None)
    w = np.exp(-np.log(2.0) * age_days / float(meta["weight_half_life_days"]))
    w = np.clip(w, float(meta["weight_floor"]), 1.0)
    if meta["weight_normalize_mean"] and len(w):
        w = w * (len(w) / w.sum())
    return w.astype(float)


def _xy_w(df: pd.DataFrame, label_col: str, *, anchor: pd.Timestamp, meta: dict):
    y_raw = pd.to_numeric(df[label_col], errors="coerce")
    ok = y_raw.notna().to_numpy()
    X = _features_X(df.loc[ok], meta)
    y = y_raw.loc[ok].astype(int).reset_index(drop=True)
    w = _recency_weights(df.loc[ok], anchor=anchor, meta=meta)
    return X.reset_index(drop=True), y, w


def _train_binary(X_tr, y_tr, X_va, y_va, w_tr, w_va, *, scale_pos_weight, meta: dict) -> lgb.Booster:
    params = dict(meta["lgbm_params"])
    if scale_pos_weight is not None and np.isfinite(scale_pos_weight) and scale_pos_weight > 0:
        params["scale_pos_weight"] = float(scale_pos_weight)
        params["is_unbalance"] = False
    feature_cols = list(meta["feature_cols"])
    cat_features = meta["cat_features"] or "auto"
    dtrain = lgb.Dataset(
        X_tr,
        label=y_tr,
        weight=w_tr,
        feature_name=feature_cols,
        categorical_feature=cat_features,
        free_raw_data=False,
    )
    dvalid = lgb.Dataset(
        X_va,
        label=y_va,
        weight=w_va,
        reference=dtrain,
        feature_name=feature_cols,
        categorical_feature=cat_features,
        free_raw_data=False,
    )
    quiet = bool(meta["quiet_lgb"])
    callbacks = [lgb.early_stopping(int(meta["lgbm_early_stopping"]), verbose=not quiet)]
    log_period = int(meta["lgbm_log_period"])
    if log_period:
        callbacks.append(lgb.log_evaluation(log_period))
    booster = lgb.train(
        params=params,
        train_set=dtrain,
        num_boost_round=int(meta["lgbm_num_boost_round"]),
        valid_sets=[dtrain, dvalid],
        valid_names=["fit", "val"],
        callbacks=callbacks,
    )
    best = int(booster.best_iteration or 0)
    min_trees = int(meta["min_trees"])
    if best < min_trees:
        params_refit = dict(params)
        params_refit["min_data_in_leaf"] = min(int(params_refit.get("min_data_in_leaf", 200)), 80)
        params_refit["num_leaves"] = max(int(params_refit.get("num_leaves", 31)), 63)
        params_refit["learning_rate"] = min(float(params_refit.get("learning_rate", 0.03)), 0.05)
        refit_cb = [lgb.log_evaluation(log_period)] if log_period else None
        booster = lgb.train(
            params=params_refit,
            train_set=dtrain,
            num_boost_round=min_trees,
            valid_sets=[dtrain, dvalid],
            valid_names=["fit", "val"],
            callbacks=refit_cb,
        )
    return booster


def _predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    if n_iter <= 0:
        n_iter = -1
    return booster.predict(X.to_numpy(dtype=float), num_iteration=n_iter)


def _threshold_sweep(df: pd.DataFrame, p_col: str, y_col: str, ret_col: str) -> pd.DataFrame:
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


def _pick_threshold(sweep: pd.DataFrame, meta: dict) -> dict:
    decision_thr = float(meta["decision_threshold"])
    if sweep.empty:
        return {
            "rule": "empty",
            "thr": decision_thr,
            "winrate": np.nan,
            "trade_rate": np.nan,
            "mean_ret": np.nan,
        }
    ok = sweep.loc[
        (sweep["winrate"] >= float(meta["target_min_winrate"]))
        & (sweep["trade_rate"] >= float(meta["target_min_trade_rate"]))
        & (sweep["trade_rate"] <= float(meta["target_max_trade_rate"]))
    ]
    if len(ok):
        best = ok.sort_values(
            ["winrate", "mean_ret", "trade_rate"], ascending=[False, False, True]
        ).iloc[0]
        rule = "constraints_met"
    else:
        ok2 = sweep.loc[sweep["trade_rate"] >= float(meta["target_min_trade_rate"])]
        best = (
            ok2.sort_values(["winrate", "mean_ret"], ascending=False).iloc[0]
            if len(ok2)
            else sweep.sort_values("winrate", ascending=False).iloc[0]
        )
        rule = "fallback_best_winrate"
    return {"rule": rule, **best.to_dict()}


def _thr_for_winrate(sweep: pd.DataFrame, target: float) -> dict:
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


def _feature_importance(model: lgb.Booster, feature_cols: list[str]) -> pd.DataFrame:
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


def train_one_horizon(job: dict) -> dict:
    """Train / score / save one horizon. Returns {ok: True, ...summary} or {ok: False, error}."""
    t0 = perf_counter()
    meta = _STATE["meta"]
    fit_df = _STATE["fit"]
    val_df = _STATE["val"]
    oot_df = _STATE["oot"]

    key = job["key"]
    tr = job["target_return"]
    lc = job["label_col"]
    thr_h = float(job.get("pos_threshold", meta["pos_threshold"]))
    tag = job["oot_monday"]
    oot_fri = job["oot_friday"]
    train_end = pd.Timestamp(job["train_end"])
    pred_col = meta["pred_col"]
    feature_cols = list(meta["feature_cols"])

    try:
        X_fit, y_fit, w_fit = _xy_w(fit_df, lc, anchor=train_end, meta=meta)
        X_val, y_val, w_val = _xy_w(val_df, lc, anchor=train_end, meta=meta)
        X_oot, y_oot = _xy(oot_df, lc, meta)
        if len(y_fit) == 0 or len(y_val) == 0 or len(y_oot) == 0:
            raise ValueError(
                f"empty labelled set fit={len(y_fit)} val={len(y_val)} oot={len(y_oot)}"
            )
        n_pos_fit = int((y_fit == 1).sum())
        n_neg_fit = int((y_fit == 0).sum())
        spw = (
            (float(n_neg_fit) / float(n_pos_fit))
            if (meta["use_scale_pos_weight"] and n_pos_fit > 0)
            else None
        )
        model = _train_binary(
            X_fit, y_fit, X_val, y_val, w_fit, w_val, scale_pos_weight=spw, meta=meta
        )
        p_val = _predict_proba(model, X_val)
        p_oot = _predict_proba(model, X_oot)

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
        scored_val[pred_col] = p_val
        scored_oot[pred_col] = p_oot

        sweep_val = _threshold_sweep(scored_val, pred_col, lc, tr)
        sweep_oot = _threshold_sweep(scored_oot, pred_col, lc, tr)
        pick = _pick_threshold(sweep_val, meta)
        chosen = float(pick.get("thr", meta["decision_threshold"]))
        oot_at = (
            sweep_oot.loc[(sweep_oot["thr"] - chosen).abs() < 1e-9]
            if not sweep_oot.empty
            else sweep_oot
        )
        oot_row = oot_at.iloc[0].to_dict() if len(oot_at) else {}

        out = Path(meta["model_dir"]) / tag / key
        out.mkdir(parents=True, exist_ok=True)
        sweep_val.to_csv(out / "threshold_sweep_val.csv", index=False)
        sweep_oot.to_csv(out / "threshold_sweep_oot.csv", index=False)
        with open(out / "lgbm_binary_pos.pkl", "wb") as f:
            pickle.dump(
                {
                    "model": model,
                    "features": feature_cols,
                    "categorical_features": meta["cat_features"],
                    "label": lc,
                    "target_return": tr,
                    "pos_threshold": thr_h,
                    "decision_threshold": float(meta["decision_threshold"]),
                    "best_iteration": int(model.best_iteration or 0),
                    "lgbm_params": meta["lgbm_params"],
                    "horizon": key,
                    "oot_monday": tag,
                    "train_start": job["train_start_actual"],
                    "train_end": str(train_end.date()),
                    "val_split_mode": meta["val_split_mode"],
                    "fit_frac": meta["fit_frac"],
                    "nearest_only": meta["nearest_only"],
                    "scale_pos_weight": spw,
                    "side": "SELL",
                },
                f,
            )
        pd.Series(feature_cols, name="feature").to_csv(out / "features.csv", index=False)
        imp = _feature_importance(model, feature_cols)
        imp.to_csv(out / "importance_binary.csv", index=False)
        top20 = imp.head(20).copy()
        top20.to_csv(out / "top20_features.csv", index=False)

        summary = {
            "oot_monday": tag,
            "oot_friday": oot_fri,
            "horizon": key,
            "target_return": tr,
            "pos_threshold": thr_h,
            "train_start": job["train_start_actual"],
            "train_end": str(train_end.date()),
            "train_week_start": job["train_week_start"],
            "train_week_end": job["train_week_end"],
            "n_train_weeks": int(job["n_train_weeks"]),
            "pos_rate_train": float(job["pos_rate_train"]),
            "pos_rate_fit": float(pd.to_numeric(fit_df[lc], errors="coerce").mean()),
            "pos_rate_val": float(pd.to_numeric(val_df[lc], errors="coerce").mean()),
            "pos_rate_oot": float(pd.to_numeric(oot_df[lc], errors="coerce").mean()),
            "n_fit_rows": int(len(X_fit)),
            "n_val_rows": int(len(X_val)),
            "n_oot_rows": int(len(X_oot)),
            "n_fit_days": int(job["n_fit_days"]),
            "n_val_days": int(job["n_val_days"]),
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
            {"oot_monday": tag, "horizon": key, **_thr_for_winrate(sweep_val, t)}
            for t in meta["winrate_targets"]
        ]
        pd.DataFrame(wr_rows).to_csv(out / "val_thr_for_target_winrate.csv", index=False)
        return {"ok": True, **summary}
    except Exception as exc:
        return {
            "ok": False,
            "horizon": key,
            "oot_monday": tag,
            "error": f"{type(exc).__name__}: {exc}",
            "seconds": round(perf_counter() - t0, 1),
        }
