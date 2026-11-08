"""Nifty spot minute features (from spot_features_nifty.ipynb)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START_YEAR = 2023
ANN_FACTOR = np.sqrt(375 * 252)

WINDOWS: dict[str, int] = {
    "1m":  1,
    "5m":  5,
    "15m": 15,
    "1h":  60,
    "1d":  375,
    "1w":  375 * 5,
    "1mo": 375 * 22,
}

def bars(label: str) -> int:
    return WINDOWS[label]


# ── Horizons per feature (labels → WINDOWS) ───────────────────────
FEATURE_CONFIG = {
    "RV":              ["5m", "15m", "1h", "1d"],
    "RV_Momentum":     ["5m", "15m", "1h"],
    "RV_ZScore":       ["15m", "1h", "1d"],
    "RV_Percentile":   ["1h", "1d", "1w"],
    "EWMA_Vol":        ["15m", "1d"],
    "NormRange":       ["5m", "15m"],          # default where not specified
    "Slope":           ["15m", "1h"],
    "VWAP_Dist":       ["1m", "5m"],
    "ATR":             ["5m", "15m", "1h"],
    "RVarAccel":       ["5m", "15m"],
}

RV_PERCENTILES = [0.1, 0.5, 0.9]

# Ratio features: (short_label, long_label)
VOL_EXP_COMP_PAIRS = [("5m", "1h"), ("15m", "1d"), ("1h", "1w")]
RANGE_EXP_COMP_PAIRS = [("15m", "1h"), ("15m", "1d")]
ATR_REL_PAIRS = [("5m", "1h"), ("15m", "1d")]


def _rv_labels_needed() -> set[str]:
    labels: set[str] = set()
    for key in ("RV", "RV_Momentum", "RV_ZScore", "RV_Percentile"):
        labels.update(FEATURE_CONFIG[key])
    for short, long in VOL_EXP_COMP_PAIRS:
        labels.update([short, long])
    return labels


def _atr_labels_needed() -> set[str]:
    """ATR horizons to compute (includes labels only used in ATR_Rel pairs)."""
    labels = set(FEATURE_CONFIG["ATR"])
    for short, long in ATR_REL_PAIRS:
        labels.update([short, long])
    return labels


# --- cell 3 ---
# ── Load spot ─────────────────────────────────────────────────────
def load_spot(path: Path, start_year: int) -> pd.DataFrame:
    df = pd.read_csv(path, parse_dates=["Date"])
    df = df.rename(columns={"Date": "Datetime"})
    df = df.loc[df["Datetime"].dt.year >= start_year].copy()
    df = df.sort_values("Datetime").reset_index(drop=True)

    df["LogReturn"] = np.log(df["Close"] / df["Close"].shift(1))
    df["Range"] = df["High"] - df["Low"]
    df["TypicalPrice"] = (df["High"] + df["Low"] + df["Close"]) / 3.0
    df["PrevClose"] = df["Close"].shift(1)
    df["TrueRange"] = np.maximum(
        df["Range"],
        np.maximum(
            np.abs(df["High"] - df["PrevClose"]),
            np.abs(df["Low"] - df["PrevClose"]),
        ),
    )
    return df


# --- cell 5 ---
# ── Realised volatility (mean r², annualised) ─────────────────────
def realised_volatility(df: pd.DataFrame, w: int) -> pd.Series:
    mean_r2 = (df["LogReturn"] ** 2).rolling(w, min_periods=w).mean()
    return np.sqrt(mean_r2) * ANN_FACTOR

# --- cell 6 ---
# ── Momentum on RV (change in RV level) ─────────────────────────────
def rv_momentum(rv: pd.Series) -> pd.Series:
    return rv.diff()

# --- cell 7 ---
# ── Z-score on RV (same lookback as RV horizon) ───────────────────
def rv_zscore(rv: pd.Series, w: int) -> pd.Series:
    mu = rv.rolling(w, min_periods=w).mean()
    sd = rv.rolling(w, min_periods=w).std()
    return (rv - mu) / sd

# --- cell 8 ---
# ── Rolling percentiles of RV ─────────────────────────────────────
def rv_rolling_percentile(rv: pd.Series, w: int, q: float) -> pd.Series:
    return rv.rolling(w, min_periods=w).quantile(q)

# --- cell 9 ---
# ── EWMA volatility ─────────────────────────────────────────────────
def ewma_volatility(df: pd.DataFrame, w: int) -> pd.Series:
    ewma_var = (df["LogReturn"] ** 2).ewm(span=w, min_periods=w).mean() * w
    return np.sqrt(ewma_var) * ANN_FACTOR

# --- cell 10 ---
# ── Normalised range ────────────────────────────────────────────────
def normalised_range(df: pd.DataFrame, w: int) -> pd.Series:
    roll_hi = df["High"].rolling(w, min_periods=w).max()
    roll_lo = df["Low"].rolling(w, min_periods=w).min()
    return (roll_hi - roll_lo) / df["Close"]

# --- cell 11 ---
# ── Slope of close ──────────────────────────────────────────────────
def slope_close(df: pd.DataFrame, w: int) -> pd.Series:
    x = np.arange(w, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    def _slope(arr: np.ndarray) -> float:
        if len(arr) < w or np.isnan(arr).any():
            return np.nan
        y_mean = arr.mean()
        return float(((x - x_mean) * (arr - y_mean)).sum() / x_var)

    raw_slope = df["Close"].rolling(w, min_periods=w).apply(_slope, raw=True)
    return raw_slope / df["Close"]

# --- cell 12 ---
# ── Range expansion: short vs long rolling mean range ─────────────
def range_expansion_ratio(df: pd.DataFrame, w_short: int, w_long: int) -> pd.Series:
    short_avg = df["Range"].rolling(w_short, min_periods=w_short).mean()
    long_avg = df["Range"].rolling(w_long, min_periods=w_long).mean()
    return short_avg / long_avg

# --- cell 13 ---
# ── ATR ─────────────────────────────────────────────────────────────
def atr(df: pd.DataFrame, w: int) -> pd.Series:
    return df["TrueRange"].rolling(w, min_periods=w).mean()

# --- cell 14 ---
# ── Realised variance acceleration ──────────────────────────────────
def realised_variance_accel(df: pd.DataFrame, w: int) -> pd.Series:
    rvar = (df["LogReturn"] ** 2).rolling(w, min_periods=w).mean()
    return rvar.diff()

# --- cell 15 ---
# ── Distance from VWAP ────────────────────────────────────────────
def distance_from_vwap(df: pd.DataFrame, w: int) -> pd.Series:
    vwap = df["TypicalPrice"].rolling(w, min_periods=w).mean()
    return (df["Close"] - vwap) / df["Close"]

# --- cell 16 ---
# ── Orchestrator ──────────────────────────────────────────────────
def build_feature_columns() -> list[str]:
    """Ordered feature column names (excludes OHLC)."""
    cols: list[str] = []
    for label in FEATURE_CONFIG["RV"]:
        cols.append(f"RV_{label}")
    for label in FEATURE_CONFIG["RV_Momentum"]:
        cols.append(f"RV_Mom_{label}")
    for label in FEATURE_CONFIG["RV_ZScore"]:
        cols.append(f"RV_Z_{label}")
    for label in FEATURE_CONFIG["RV_Percentile"]:
        for q in RV_PERCENTILES:
            cols.append(f"RV_p{int(q * 100)}_{label}")
    for short, long in VOL_EXP_COMP_PAIRS:
        cols.append(f"VolExpComp_{short}_{long}")
    for label in FEATURE_CONFIG["EWMA_Vol"]:
        cols.append(f"EWMA_Vol_{label}")
    for label in FEATURE_CONFIG["NormRange"]:
        cols.append(f"NormRange_{label}")
    for label in FEATURE_CONFIG["Slope"]:
        cols.append(f"Slope_{label}")
    for short, long in RANGE_EXP_COMP_PAIRS:
        cols.append(f"RangeExpComp_{short}_{long}")
    for label in sorted(_atr_labels_needed(), key=lambda x: WINDOWS[x]):
        cols.append(f"ATR_{label}")
    for short, long in ATR_REL_PAIRS:
        cols.append(f"ATR_Rel_{short}_{long}")
    for label in FEATURE_CONFIG["RVarAccel"]:
        cols.append(f"RVarAccel_{label}")
    for label in FEATURE_CONFIG["VWAP_Dist"]:
        cols.append(f"VWAP_Dist_{label}")
    return cols


def compute_all_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    # ── Phase 1: base RV (all labels needed downstream) ─────────────
    print("Phase 1: realised volatility …")
    for label in sorted(_rv_labels_needed(), key=lambda x: WINDOWS[x]):
        out[f"RV_{label}"] = realised_volatility(df, bars(label))
        print(f"  RV_{label}")

    # ── Phase 2: RV-derived ───────────────────────────────────────
    print("Phase 2: RV momentum / z-score / percentiles …")
    for label in FEATURE_CONFIG["RV_Momentum"]:
        out[f"RV_Mom_{label}"] = rv_momentum(out[f"RV_{label}"])
        print(f"  RV_Mom_{label}")
    for label in FEATURE_CONFIG["RV_ZScore"]:
        out[f"RV_Z_{label}"] = rv_zscore(out[f"RV_{label}"], bars(label))
        print(f"  RV_Z_{label}")
    for label in FEATURE_CONFIG["RV_Percentile"]:
        rv = out[f"RV_{label}"]
        w = bars(label)
        for q in RV_PERCENTILES:
            col = f"RV_p{int(q * 100)}_{label}"
            out[col] = rv_rolling_percentile(rv, w, q)
            print(f"  {col}")

    # ── Phase 3: vol expansion (RV ratios) ────────────────────────
    print("Phase 3: vol expansion / compression …")
    for short, long in VOL_EXP_COMP_PAIRS:
        out[f"VolExpComp_{short}_{long}"] = out[f"RV_{short}"] / out[f"RV_{long}"]
        print(f"  VolExpComp_{short}_{long}")

    # ── Phase 4: single-horizon features ──────────────────────────
    print("Phase 4: EWMA, range, slope, ATR, variance accel, VWAP …")
    for label in FEATURE_CONFIG["EWMA_Vol"]:
        out[f"EWMA_Vol_{label}"] = ewma_volatility(df, bars(label))
    for label in FEATURE_CONFIG["NormRange"]:
        out[f"NormRange_{label}"] = normalised_range(df, bars(label))
    for label in FEATURE_CONFIG["Slope"]:
        out[f"Slope_{label}"] = slope_close(df, bars(label))
    for label in sorted(_atr_labels_needed(), key=lambda x: WINDOWS[x]):
        out[f"ATR_{label}"] = atr(df, bars(label))
        print(f"  ATR_{label}")
    for label in FEATURE_CONFIG["RVarAccel"]:
        out[f"RVarAccel_{label}"] = realised_variance_accel(df, bars(label))
    for label in FEATURE_CONFIG["VWAP_Dist"]:
        out[f"VWAP_Dist_{label}"] = distance_from_vwap(df, bars(label))

    # ── Phase 5: ratio pairs (range, ATR) ─────────────────────────
    print("Phase 5: range & ATR ratios …")
    for short, long in RANGE_EXP_COMP_PAIRS:
        out[f"RangeExpComp_{short}_{long}"] = range_expansion_ratio(
            df, bars(short), bars(long)
        )
        print(f"  RangeExpComp_{short}_{long}")
    for short, long in ATR_REL_PAIRS:
        out[f"ATR_Rel_{short}_{long}"] = out[f"ATR_{short}"] / out[f"ATR_{long}"]
        print(f"  ATR_Rel_{short}_{long}")

    return out


def spot_features_paths(repo_dir: Path) -> tuple[Path, Path, Path]:
    """Return (raw_spot_csv, out_parquet, out_csv)."""
    raw = repo_dir / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
    out_dir = repo_dir / "data" / "features" / "v1" / "nifty"
    out_dir.mkdir(parents=True, exist_ok=True)
    return raw, out_dir / "NIFTY_SPOT_FEATURES.parquet", out_dir / "NIFTY_SPOT_FEATURES.csv"


def build_spot_features(
    repo_dir: Path,
    *,
    start_year: int | None = None,
    rebuild: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Load raw spot, compute features, optionally save parquet/csv."""
    sy = START_YEAR if start_year is None else start_year
    raw, out_pq, out_csv = spot_features_paths(repo_dir)
    if out_pq.exists() and not rebuild:
        print(f"[spot] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow")
    print(f"[spot] building from {raw} (start_year={sy})")
    spot = load_spot(raw, sy)
    featured = compute_all_features(spot)
    keep = ["Datetime"] + [c for c in build_feature_columns() if c in featured.columns]
    featured = featured[keep]
    if save:
        featured.to_parquet(out_pq, index=False)
        featured.to_csv(out_csv, index=False)
        print(f"[spot] saved {out_pq}")
    return featured
