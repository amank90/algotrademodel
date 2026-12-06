def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def load_bundle(week_dir: Path) -> dict:
    with open(week_dir / "lgbm_binary_pos.pkl", "rb") as f:
        bundle = pickle.load(f)
    if "model" not in bundle:
        raise KeyError(f"pickle has no model: {week_dir}")
    return bundle


def predict_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = list(bundle["features"])
    X = df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        X["day_of_week"] = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(getattr(model, "best_iteration", 0) or 0)
    return model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def ret_to_pts(ret: float | pd.Series) -> float | pd.Series:
    return ret * PT_MULT


def summarize_returns(r: pd.Series) -> dict:
    r = pd.to_numeric(r, errors="coerce").dropna()
    pts = ret_to_pts(r)
    return {
        "n": int(len(r)),
        "sum_ret": float(r.sum()) if len(r) else 0.0,
        "mean_pts": float(pts.mean()) if len(r) else float("nan"),
        "winrate": float((r > 0).mean()) if len(r) else float("nan"),
    }


def load_joined_quarter(year: int, quarter: int) -> pd.DataFrame | None:
    cp = COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_1m.parquet"
    tp = TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{year}_Q{quarter}_1m.parquet"
    if not cp.exists() or not tp.exists():
        print(f"  skip missing {year} Q{quarter}")
        return None
    feat = pd.read_parquet(cp, engine="pyarrow")
    tgt = pd.read_parquet(tp, engine="pyarrow")
    for df in (feat, tgt):
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df["pe_strike"] = df["pe_strike"].astype(float)
        df["ce_strike"] = df["ce_strike"].astype(float)
    keep_t = JOIN_KEYS + ["eod_return_pct"]
    tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep="last")
    if "eod_return_pct" in feat.columns:
        feat = feat.drop(columns=["eod_return_pct"])
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    if "is_nearest_expiry" in m.columns:
        m = m.loc[m["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()
    m = m.dropna(subset=["eod_return_pct"])
    m["TradeDate"] = m["Datetime"].dt.normalize()
    print(f"  {year} Q{quarter}: {len(m):,}")
    del feat, tgt
    gc.collect()
    return m