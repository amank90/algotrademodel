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
    entry_weeks = {p.name for p in ENTRY_MODEL_DIR.iterdir() if (p / "lgbm_binary_pos.pkl").exists()}
    rec_weeks = {p.name for p in RECOVERY_MODEL_DIR.iterdir() if (p / "lgbm_binary_pos.pkl").exists()}
    both = sorted(entry_weeks & rec_weeks)
    if not both:
        raise FileNotFoundError("No weeks with both entry and recovery models")
    mondays = pd.to_datetime(both)
    weeks = pd.DataFrame({"monday": mondays, "oot_monday": both})
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks["year"] = weeks["monday"].dt.year
    return weeks


def parse_run_years(weeks: pd.DataFrame) -> list[int]:
    if RUN_YEARS is None:
        return sorted(int(y) for y in weeks["year"].unique())
    if isinstance(RUN_YEARS, (int, np.integer)):
        return [int(RUN_YEARS)]
    return [int(y) for y in RUN_YEARS]


def pick_exit_threshold(oot_monday: str) -> dict:
    return {
        "exit_thr": float(EXIT_PROB_THR),
        "exit_val_winrate": np.nan,
        "exit_thr_rule": "fixed",
    }


weeks = list_oot_weeks()
run_years = parse_run_years(weeks)
print(
    f"OOT weeks with both models: {len(weeks)} | "
    f"{weeks.iloc[0]['oot_monday']} -> {weeks.iloc[-1]['oot_monday']}"
)
print("Years to run:", run_years)
