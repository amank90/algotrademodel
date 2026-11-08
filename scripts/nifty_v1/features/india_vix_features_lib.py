"""India VIX minute features (from india_vix_features.ipynb)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

START_YEAR = 2021

# 1-minute bars (kept for consistency; not used now)
ANN_FACTOR = np.sqrt(375 * 252)

WINDOWS: dict[str, int] = {
    "1m": 1,
    "5m": 5,
    "15m": 15,
    "1h": 60,
    "1d": 375,
    "1w": 375 * 5,
}

def bars(label: str) -> int:
    return WINDOWS[label]


# Requested horizons
MOMENTUM_HORIZONS = ["5m", "15m", "1h"]
EWMA_CLOSE_HORIZONS = ["15m", "1d"]
MA_HORIZONS = ["5m", "15m", "1h", "1d", "1w"]
ZSCORE_HORIZONS = ["1h", "1d"]
PERCENTILE_HORIZONS = ["1d", "1w"]
PERCENTILES = [0.1, 0.5, 0.9]
SLOPE_HORIZONS = ["5m","15m", "1h", "1d"]

# Expansion ratios on Close moving averages
EXPANSION_PAIRS = [("5m", "1h"), ("15m", "1d"), ("1h", "1w")]


# --- cell 3 ---
# ── Load VIX ───────────────────────────────────────────────────
def load_vix(path: Path, start_year: int) -> pd.DataFrame:
    if path.suffix == ".parquet":
        df = pd.read_parquet(path, engine="pyarrow")
    else:
        df = pd.read_csv(path, parse_dates=["Datetime"])
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df = df.loc[df["Datetime"].dt.year >= start_year].copy()
    df = df.sort_values("Datetime").reset_index(drop=True)
    return df

# --- cell 5 ---
def ewma_close(df: pd.DataFrame, w: int) -> pd.Series:
    """EWMA of VIX Close (level)."""
    return df["Close"].ewm(span=w, min_periods=w).mean()

# --- cell 6 ---
def momentum_close(df: pd.DataFrame, w: int) -> pd.Series:
    """Momentum on VIX Close: Close[t] - Close[t-w]."""
    return df["Close"] - df["Close"].shift(w)

# --- cell 7 ---
def rolling_mean(series: pd.Series, w: int) -> pd.Series:
    return series.rolling(w, min_periods=w).mean()


def zscore(series: pd.Series, w: int) -> pd.Series:
    mu = series.rolling(w, min_periods=w).mean()
    sd = series.rolling(w, min_periods=w).std()
    return (series - mu) / sd


def rolling_percentile(series: pd.Series, w: int, q: float) -> pd.Series:
    return series.rolling(w, min_periods=w).quantile(q)


def slope_series(series: pd.Series, w: int) -> pd.Series:
    x = np.arange(w, dtype=float)
    x_mean = x.mean()
    x_var = ((x - x_mean) ** 2).sum()

    def _slope(arr: np.ndarray) -> float:
        if len(arr) < w or np.isnan(arr).any():
            return np.nan
        y_mean = arr.mean()
        return float(((x - x_mean) * (arr - y_mean)).sum() / x_var)

    return series.rolling(w, min_periods=w).apply(_slope, raw=True)

# --- cell 8 ---
# ── Orchestrator ───────────────────────────────────────────────
def compute_vix_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df[["Datetime"]].copy()

    # Close moving averages
    for h in MA_HORIZONS:
        out[f"VIX_MA_{h}"] = rolling_mean(df["Close"], bars(h))

    # Momentum on VIX Close
    for h in MOMENTUM_HORIZONS:
        out[f"VIX_Mom_{h}"] = momentum_close(df, bars(h))

    # EWMA on VIX Close
    for h in EWMA_CLOSE_HORIZONS:
        out[f"VIX_EWMA_Close_{h}"] = ewma_close(df, bars(h))

    # Z-score on Close
    for h in ZSCORE_HORIZONS:
        out[f"VIX_Close_Z_{h}"] = zscore(df["Close"], bars(h))

    # Percentiles on Close
    for h in PERCENTILE_HORIZONS:
        w = bars(h)
        for q in PERCENTILES:
            out[f"VIX_Close_p{int(q*100)}_{h}"] = rolling_percentile(df["Close"], w, q)

    # Expansion (short MA / long MA)
    for short, long in EXPANSION_PAIRS:
        out[f"VIX_Exp_{short}_{long}"] = out[f"VIX_MA_{short}"] / out[f"VIX_MA_{long}"]

    # Slope on VIX Close
    for h in SLOPE_HORIZONS:
        out[f"VIX_Slope_{h}"] = slope_series(df["Close"], bars(h))

    return out


def resolve_vix_input_paths(repo_dir: Path) -> list[Path]:
    """Collect all India VIX raw shards (2021–2022 + 2023–present, etc.)."""
    vix_dir = repo_dir / "data" / "raw_data" / "india_vix"
    stems = [
        "INDIA_VIX_1m_2021_2022",
        "INDIA_VIX_1m_2023_present",
        "INDIA_VIX_1m_2026_present",
    ]
    found: list[Path] = []
    for stem in stems:
        parquet = vix_dir / f"{stem}.parquet"
        csv = vix_dir / f"{stem}.csv"
        if parquet.exists():
            found.append(parquet)
        elif csv.exists():
            found.append(csv)
    if not found:
        raise FileNotFoundError(
            f"No VIX input found in {vix_dir}. Expected INDIA_VIX_1m_2021_2022 and/or "
            "INDIA_VIX_1m_2023_present. Run fetch_india_vix_breeze.ipynb first."
        )
    return found


def resolve_vix_input_path(repo_dir: Path) -> Path:
    """Backward-compatible: primary/latest shard (prefer 2023_present)."""
    paths = resolve_vix_input_paths(repo_dir)
    for p in paths:
        if "2023_present" in p.name:
            return p
    return paths[-1]


def load_all_vix(repo_dir: Path, start_year: int) -> pd.DataFrame:
    """Load and concatenate all VIX raw shards, then filter by start_year."""
    parts: list[pd.DataFrame] = []
    for path in resolve_vix_input_paths(repo_dir):
        part = load_vix(path, start_year=start_year)
        print(f"[vix] loaded {path.name}: {len(part):,} rows "
              f"({part['Datetime'].min()} -> {part['Datetime'].max()})")
        parts.append(part)
    out = pd.concat(parts, ignore_index=True)
    out = out.drop_duplicates(subset=["Datetime"], keep="last").sort_values("Datetime")
    out = out.reset_index(drop=True)
    print(f"[vix] combined raw: {len(out):,} rows "
          f"({out['Datetime'].min()} -> {out['Datetime'].max()})")
    return out


def vix_features_paths(repo_dir: Path) -> tuple[list[Path], Path, Path]:
    """Return (raw_vix_paths, out_parquet, out_csv)."""
    raws = resolve_vix_input_paths(repo_dir)
    out_dir = repo_dir / "data" / "features" / "v1" / "india_vix"
    out_dir.mkdir(parents=True, exist_ok=True)
    return raws, out_dir / "INDIA_VIX_FEATURES.parquet", out_dir / "INDIA_VIX_FEATURES.csv"


def build_vix_features(
    repo_dir: Path,
    *,
    start_year: int | None = None,
    rebuild: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Load raw India VIX (all shards), compute features, optionally save."""
    sy = START_YEAR if start_year is None else start_year
    raws, out_pq, out_csv = vix_features_paths(repo_dir)
    if out_pq.exists() and not rebuild:
        print(f"[vix] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow")
    print(f"[vix] building from {len(raws)} shard(s) (start_year={sy})")
    for p in raws:
        print(f"  - {p.name}")
    vix = load_all_vix(repo_dir, sy)
    featured = compute_vix_features(vix)
    if save:
        featured.to_parquet(out_pq, index=False)
        featured.to_csv(out_csv, index=False)
        print(f"[vix] saved {out_pq}")
    return featured
