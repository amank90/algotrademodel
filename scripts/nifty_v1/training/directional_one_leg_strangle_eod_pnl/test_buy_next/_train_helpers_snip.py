def cast_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def features_X(df: pd.DataFrame) -> pd.DataFrame:
    # Keep float32 — apply(to_numeric) would inflate a 6m train slice to float64.
    X = df.reindex(columns=FEATURE_COLS)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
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
