"""Fast ATM prob_0/1/2 distribution — seen vs unseen (month batches)."""
from __future__ import annotations

import calendar
import gc
import pickle
import warnings
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq

warnings.filterwarnings("ignore")

REPO = Path(__file__).resolve().parents[3]
COMBINE_DIR = REPO / "data" / "features" / "v1" / "nifty" / "combine_data_1m"
MODEL_ROOT = REPO / "data" / "saved_model" / "v1" / "nifty" / "6m_rolling"
OUT_DIR = REPO / "data" / "backtest" / "v1" / "nifty" / "model_prob0_seen_unseen_1m_6m_rolling"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEEN_MONTHS = [str(p) for p in pd.period_range("2024-10", "2025-03", freq="M")]
UNSEEN_MONTHS = [str(p) for p in pd.period_range("2025-04", "2025-06", freq="M")]
ENTRY_START = dt_time(9, 40)
ENTRY_END = dt_time(11, 30)
BATCH = 2000
PREDICT_CHUNK = 50_000
DOW_LABELS = ("Mon", "Tues", "Wed", "Thurs", "Friday", "Sat", "Sun")
DROP = ["Datetime", "ExpiryDate", "Spot_Close_Rounded", "TTE_Minutes"]
LEAK = ["RV_over_IV_TillExpiry", "RealisedVolatility", "ImpliedVolatilityTillExpiry", "TargetClass"]
META = ["Datetime", "Option_Type", "ExpiryDate", "ATM_Offset", "TTE_Minutes"]


def combined_path(y: int, q: int) -> Path:
    return COMBINE_DIR / f"NIFTY_COMBINED_{y}_Q{q}_1m.parquet"


def model_dir(month: str) -> Path:
    te = pd.Period(month, freq="M") - 1
    return MODEL_ROOT / f"{calendar.month_abbr[te.month].lower()}_{te.year}"


def resolve_cols(path: Path, want: list[str]) -> list[str]:
    avail = set(pq.ParquetFile(path).schema_arrow.names)
    out = []
    for c in want:
        if c in avail:
            out.append(c)
        elif c == "CE_PE" and "Option_Type" in avail:
            out.append("Option_Type")
    return list(dict.fromkeys(out))


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    if "CE_PE" in df.columns:
        df = df.rename(columns={"CE_PE": "Option_Type"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Option_Type"] = df["Option_Type"].astype(str).str.upper()
    df["Week"] = np.take(DOW_LABELS, df["Datetime"].dt.dayofweek.to_numpy(dtype=np.int8))
    if "TTE_Minutes" in df.columns:
        df["Log_TTE_Minutes"] = np.log1p(df["TTE_Minutes"].astype(float)).astype(np.float32)
    drop = set(DROP + LEAK)
    df.drop(columns=[c for c in df.columns if c in drop], inplace=True, errors="ignore")
    for c in ["Option_Type", "Week"]:
        if c in df.columns:
            df[c] = df[c].astype("category")
    return df


def apply_null_fill(X: pd.DataFrame, st: dict, cats: list[str]) -> None:
    const = st["constants"]
    for col in X.columns:
        m = st["methods"].get(col, "median")
        fv = const["zero"] if m == "zero" else const["half"] if m == "half" else st["modes"].get(col, st["medians"].get(col, 0.0))
        if X[col].isna().any():
            X[col] = X[col].fillna(fv)
    for col in cats:
        if col in X.columns:
            X[col] = X[col].astype("category")


def predict_chunked(booster, X: pd.DataFrame, nt: int) -> np.ndarray:
    n = len(X)
    if n <= PREDICT_CHUNK:
        return booster.predict(X, num_iteration=nt)
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, PREDICT_CHUNK):
        j = min(i + PREDICT_CHUNK, n)
        out[i:j] = booster.predict(X.iloc[i:j], num_iteration=nt)
    return out


def atm_probs(mdf: pd.DataFrame) -> tuple[float, float, float]:
    near = mdf.loc[mdf["ATM_Offset"].between(-3, 3)]
    if near.empty:
        near = mdf
    return float(near["prob_0"].mean()), float(near["prob_1"].mean()), float(near["prob_2"].mean())


def score_month(split: str, month: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    period = pd.Period(month, freq="M")
    path = combined_path(period.year, (period.month - 1) // 3 + 1)
    if not path.exists():
        return pd.DataFrame(), pd.DataFrame()
    with open(model_dir(month) / "model.pkl", "rb") as f:
        art = pickle.load(f)
    fc = art["feature_cols"]
    cols = resolve_cols(path, list(dict.fromkeys(META + ["Spot_Close_Rounded"] + fc)))
    start = period.start_time.normalize()
    end = period.end_time.normalize() + pd.Timedelta(days=1)
    filt = (pc.field("Datetime") >= pc.scalar(start.to_datetime64())) & (
        pc.field("Datetime") < pc.scalar(end.to_datetime64())
    )
    scanner = ds.dataset(path, format="parquet").scanner(filter=filt, columns=cols, batch_size=BATCH)
    minute_rows: list[dict] = []
    for rb in scanner.to_batches():
        raw = rb.to_pandas()
        if raw.empty:
            continue
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw["t"] = raw["Datetime"].dt.time
        raw = raw[(raw["t"] >= ENTRY_START) & (raw["t"] < ENTRY_END)]
        if raw.empty:
            continue
        if "CE_PE" in raw.columns:
            raw = raw.rename(columns={"CE_PE": "Option_Type"})
        raw["ATM_Offset"] = pd.to_numeric(raw["ATM_Offset"], downcast="integer")
        meta = raw[[c for c in META if c in raw.columns]].copy()
        X = build_features(raw.copy())
        for c in fc:
            if c not in X.columns:
                X[c] = np.nan
        X = X[fc]
        apply_null_fill(X, art["null_fill_strategy"], art["categorical_features"])
        proba = predict_chunked(art["booster"], X, art["num_trees"])
        meta["prob_0"] = proba[:, 0]
        meta["prob_1"] = proba[:, 1]
        meta["prob_2"] = proba[:, 2]
        for minute, mdf in meta.groupby("Datetime", sort=False):
            p0, p1, p2 = atm_probs(mdf)
            minute_rows.append({
                "split": split, "month": month,
                "trade_date": pd.Timestamp(minute).normalize().date(),
                "minute": minute, "prob_0": p0, "prob_1": p1, "prob_2": p2,
            })
        del raw, meta, X, proba, rb
        gc.collect()
    if not minute_rows:
        return pd.DataFrame(), pd.DataFrame()
    minutes = pd.DataFrame(minute_rows)
    minutes = minutes.groupby(
        ["split", "month", "trade_date", "minute"], as_index=False
    )[["prob_0", "prob_1", "prob_2"]].mean()
    days = minutes.groupby(["split", "month", "trade_date"], as_index=False).agg(
        max_prob_0=("prob_0", "max"), max_prob_1=("prob_1", "max"), max_prob_2=("prob_2", "max"),
        mean_prob_0=("prob_0", "mean"), mean_prob_1=("prob_1", "mean"), mean_prob_2=("prob_2", "mean"),
        n_minutes=("prob_0", "count"),
    )
    return minutes, days


def summarize(df: pd.DataFrame, cols: list[str], label: str, split: str) -> pd.DataFrame:
    rows = []
    for col in cols:
        s = df[col].dropna()
        rows.append({
            "split": split, "level": label, "metric": col, "n": len(s),
            "mean": s.mean(), "std": s.std(),
            "p10": s.quantile(0.10), "p25": s.quantile(0.25), "p50": s.quantile(0.50),
            "p75": s.quantile(0.75), "p90": s.quantile(0.90), "min": s.min(), "max": s.max(),
        })
    return pd.DataFrame(rows)


def main() -> None:
    all_min, all_day = [], []
    for split, months in [("seen", SEEN_MONTHS), ("unseen", UNSEEN_MONTHS)]:
        for m in months:
            print(f"  {split} {m}...", flush=True)
            mi, da = score_month(split, m)
            if not mi.empty:
                all_min.append(mi)
                all_day.append(da)
    minutes = pd.concat(all_min, ignore_index=True)
    days = pd.concat(all_day, ignore_index=True)
    tag = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")

    summaries = []
    bins = [0, 0.20, 0.25, 0.28, 0.30, 0.32, 0.35, 0.38, 0.40, 0.45, 0.50, 1.0]
    hist_rows = []
    for split in ("seen", "unseen"):
        sm = minutes[minutes["split"] == split]
        sd = days[days["split"] == split]
        summaries.append(summarize(sm, ["prob_0", "prob_1", "prob_2"], "minute", split))
        summaries.append(summarize(sd, ["max_prob_0", "max_prob_1", "max_prob_2"], "day_max", split))
        for col in ["prob_0", "prob_1", "prob_2"]:
            cats = pd.cut(sm[col], bins=bins, include_lowest=True)
            for b, cnt in cats.value_counts(sort=False).items():
                hist_rows.append({"split": split, "level": "minute", "metric": col, "bin": str(b), "count": int(cnt)})
        for col in ["max_prob_0"]:
            cats = pd.cut(sd[col], bins=bins, include_lowest=True)
            for b, cnt in cats.value_counts(sort=False).items():
                hist_rows.append({"split": split, "level": "day_max", "metric": col, "bin": str(b), "count": int(cnt)})

    summary_df = pd.concat(summaries, ignore_index=True)
    hist_df = pd.DataFrame(hist_rows)
    if not hist_df.empty:
        hist_df["pct"] = hist_df.groupby(["split", "level", "metric"])["count"].transform(lambda x: 100 * x / x.sum())

    minutes.to_csv(OUT_DIR / f"prob012_minutes_{tag}.csv", index=False)
    days.to_csv(OUT_DIR / f"prob012_day_{tag}.csv", index=False)
    summary_df.to_csv(OUT_DIR / f"prob012_summary_{tag}.csv", index=False)
    hist_df.to_csv(OUT_DIR / f"prob012_hist_{tag}.csv", index=False)

    print("\n=== SESSION DAYS (with entry-window data) ===")
    print(days.groupby("split").size())
    print("\n=== MINUTE-LEVEL (ATM±3, 09:40–11:30) ===")
    print(summary_df[summary_df["level"] == "minute"].round(4).to_string(index=False))
    print("\n=== DAY MAX prob (best minute each session) ===")
    print(summary_df[summary_df["level"] == "day_max"].round(4).to_string(index=False))
    print("\n=== prob_0 HISTOGRAM (minute-level) ===")
    h0 = hist_df[(hist_df["metric"] == "prob_0") & (hist_df["level"] == "minute")]
    for split in ("seen", "unseen"):
        print(f"\n-- {split} --")
        sub = h0[h0["split"] == split]
        print(sub[["bin", "count", "pct"]].round(2).to_string(index=False))
    print(f"\nSaved → {OUT_DIR}")


if __name__ == "__main__":
    main()
