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


def list_oot_weeks() -> pd.DataFrame:
    entry_weeks = sorted(p.name for p in ENTRY_MODEL_DIR.iterdir() if (p / "lgbm_binary_pos.pkl").exists())
    if not entry_weeks:
        raise FileNotFoundError("No entry-model weeks")
    mondays = pd.to_datetime(entry_weeks)
    weeks = pd.DataFrame({"monday": mondays, "oot_monday": entry_weeks})
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks["year"] = weeks["monday"].dt.year
    weeks = weeks.loc[~((weeks["year"] == 2021) & (weeks["monday"] < START_2021))].reset_index(drop=True)
    return weeks


def parse_run_years(weeks: pd.DataFrame) -> list[int]:
    if RUN_YEARS is None:
        return sorted(int(y) for y in weeks["year"].unique())
    if isinstance(RUN_YEARS, (int, np.integer)):
        return [int(RUN_YEARS)]
    return [int(y) for y in RUN_YEARS]


def pick_exit_threshold(oot_monday: str) -> dict:
    fp = RECOVERY_MODEL_DIR / oot_monday / "val_winrate_at_probs.csv"
    if not fp.exists():
        return {
            "exit_thr": float(EXIT_PROB_CANDIDATES[-1]),
            "exit_val_winrate": np.nan,
            "exit_thr_rule": "missing_val_file_use_last",
        }
    sweep = pd.read_csv(fp)
    for thr in EXIT_PROB_CANDIDATES:
        hit = sweep.loc[(sweep["thr"] - float(thr)).abs() < 1e-6]
        wr = float(hit.iloc[0]["winrate"]) if len(hit) else np.nan
        if np.isfinite(wr) and wr > float(EXIT_WINRATE_MIN):
            return {"exit_thr": float(thr), "exit_val_winrate": wr, "exit_thr_rule": "val_winrate_gt_min"}
    last = float(EXIT_PROB_CANDIDATES[-1])
    hit = sweep.loc[(sweep["thr"] - last).abs() < 1e-6]
    wr = float(hit.iloc[0]["winrate"]) if len(hit) else np.nan
    return {"exit_thr": last, "exit_val_winrate": wr, "exit_thr_rule": "fallback_last_candidate"}


def load_vix_0945() -> dict[pd.Timestamp, float]:
    frames = []
    vix_dir = REPO_DIR / "data" / "raw_data" / "india_vix"
    for fp in sorted(vix_dir.glob("INDIA_VIX_1m_*.parquet")):
        raw = pd.read_parquet(fp, columns=["Datetime", "Close"])
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw = raw.loc[raw["Datetime"].dt.time == dt_time(9, 45)]
        if not raw.empty:
            frames.append(raw)
    if not frames:
        raise FileNotFoundError(f"No 09:45 India VIX rows in {vix_dir}")
    vix = pd.concat(frames, ignore_index=True)
    vix["day"] = vix["Datetime"].dt.normalize()
    series = vix.groupby("day")["Close"].mean()
    return {pd.Timestamp(day): float(value) for day, value in series.items()}


weeks = list_oot_weeks()
run_years = parse_run_years(weeks)
print(
    f"OOT weeks with an entry model: {len(weeks)} | "
    f"{weeks.iloc[0]['oot_monday']} -> {weeks.iloc[-1]['oot_monday']}"
)
print("Years to run:", run_years)
