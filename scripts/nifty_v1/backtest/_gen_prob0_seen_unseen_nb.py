"""Generate backtest_strategy_nifty_1m_prob0_seen_unseen.ipynb"""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name("backtest_strategy_nifty_1m_prob0_seen_unseen.ipynb")

cells: list[dict] = []


def md(text: str, cell_id: str = "") -> None:
    c = {"cell_type": "markdown", "metadata": {}, "source": [l + "\n" for l in text.strip().split("\n")]}
    if cell_id:
        c["id"] = cell_id
    cells.append(c)


def code(text: str, cell_id: str = "") -> None:
    c = {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [l + "\n" for l in text.strip().split("\n")],
    }
    if cell_id:
        c["id"] = cell_id
    cells.append(c)


md(
    """
# Nifty — prob_0-only sell strategy (seen / unseen split)

**Goal:** design a short-vol sell strategy using **only `prob_0`** (sell-regime probability), tune on **seen** data, report returns on **unseen** OOT.

| Split | Months | Role |
|-------|--------|------|
| **Seen** | 2024-10 … 2025-03 | Threshold / parameter search |
| **Unseen** | 2025-04 … 2025-06 | Out-of-sample evaluation |

- **Cost:** 2.25% of trade allocation per round trip
- **Capital:** ₹1,00,000 book, ₹25,000 max per trade
- **Target trade rate:** 75%–90% of session days (on seen data when picking configs)
- **Entry:** short strangle; wings = max `prob_0` per side (ATM±2…±10)
- **No `prob_1` / `prob_2` filters** — routing uses mean ATM `prob_0` only

Outputs → `data/backtest/v1/nifty/model_prob0_seen_unseen_1m_6m_rolling/`
""",
    "hdr",
)

code(
    """
from __future__ import annotations

import calendar
import gc
import pickle
import warnings
from dataclasses import dataclass
from datetime import time as dt_time
from pathlib import Path

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds
import pyarrow.parquet as pq
from IPython.display import display

warnings.filterwarnings("ignore", category=UserWarning)
""",
    "imports",
)

code(
    """
# ── Config ────────────────────────────────────────────────────────

def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("Could not find repo root")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_1m"
OPTION_PRICE_DIR = NIFTY_DIR / "option_features_nifty_v1_1m"

ROLLING_MODEL_GROUP = "6m_rolling"
TRAIN_NOTEBOOK = "train_lgbm_nifty_rolling_6m_monthly.ipynb"
TRAIN_MONTHS = 6
FIRST_OOT_MONTH = "2023-07"
LAST_OOT_MONTH = "2026-04"

MODEL_ROOT = REPO_DIR / "data" / "saved_model" / "v1" / "nifty" / ROLLING_MODEL_GROUP
BACKTEST_OUT_DIR = REPO_DIR / "data" / "backtest" / "v1" / "nifty" / "model_prob0_seen_unseen_1m_6m_rolling"
BACKTEST_OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
SEEN_START_MONTH = "2024-10"
SEEN_END_MONTH = "2025-03"
UNSEEN_START_MONTH = "2025-04"
UNSEEN_END_MONTH = "2025-06"
ALL_START_MONTH = SEEN_START_MONTH
ALL_END_MONTH = UNSEEN_END_MONTH

INITIAL_CAPITAL = 100_000.0
TRADE_ALLOCATION = 25_000.0
TRADE_COST_PCT = 2.25
NIFTY_LOT_SIZE = 25
NUM_LOTS = 1

SCORE_BATCH_DAYS = 1
PREDICT_CHUNK_SIZE = 50_000
PARQUET_READ_BATCH_SIZE = 5_000

ENTRY_TIME = dt_time(9, 40)
FORCE_ENTRY_TIME = dt_time(10, 30)
ENTRY_LAST_CHANCE = dt_time(11, 30)
SESSION_END = dt_time(15, 20)

WING_MIN_OFFSET = 2
WING_MAX_OFFSET = 10

TRADE_RATE_MIN_PCT = 75.0
TRADE_RATE_MAX_PCT = 90.0

# Grids (seen-data search)
PROB_0_THRESHOLDS = [round(x, 2) for x in np.arange(0.28, 0.405, 0.02)]
FORCE_RELAX_GRID = [0.03, 0.05, 0.07]
TP_SL_GRID = [(8.0, 10.0), (10.0, 10.0), (10.0, 12.0), (12.0, 8.0), (12.0, 10.0)]

DROP_FROM_FEATURES = ["Datetime", "ExpiryDate", "Spot_Close_Rounded", "TTE_Minutes"]
LEAKAGE_COLS = [
    "RV_over_IV_TillExpiry", "RealisedVolatility",
    "ImpliedVolatilityTillExpiry", "TargetClass",
]
CATEGORICAL_FEATURES = ["Option_Type", "Week"]
DOW_LABELS = ("Mon", "Tues", "Wed", "Thurs", "Friday", "Sat", "Sun")
META_COLS = ["Datetime", "Option_Type", "ExpiryDate", "ATM_Offset", "TTE_Minutes"]

RUN_TAG = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")


def combined_path(year: int, quarter: int) -> Path:
    return COMBINE_DIR / f"NIFTY_COMBINED_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def option_price_path(year: int, quarter: int) -> Path:
    return OPTION_PRICE_DIR / f"NIFTY_OPTION_FEATURES_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def model_name_from_month(month: str) -> str:
    period = pd.Period(month, freq="M")
    return f"{calendar.month_abbr[period.month].lower()}_{period.year}"


def train_window_for_oot(oot_month: str, n_months: int = TRAIN_MONTHS) -> tuple[str, str]:
    oot = pd.Period(oot_month, freq="M")
    train_end = oot - 1
    train_start = train_end - (n_months - 1)
    return str(train_start), str(train_end)


def model_dir_for_oot_month(oot_month: str) -> Path:
    oot = pd.Period(oot_month, freq="M")
    last_oot = pd.Period(LAST_OOT_MONTH, freq="M")
    if oot > last_oot:
        _, train_end = train_window_for_oot(LAST_OOT_MONTH)
        return MODEL_ROOT / model_name_from_month(train_end)
    _, train_end = train_window_for_oot(oot_month)
    return MODEL_ROOT / model_name_from_month(train_end)


def months_in_range(start: str, end: str) -> list[str]:
    return [str(p) for p in pd.period_range(start, end, freq="M")]


seen_months = months_in_range(SEEN_START_MONTH, SEEN_END_MONTH)
unseen_months = months_in_range(UNSEEN_START_MONTH, UNSEEN_END_MONTH)
all_months = months_in_range(ALL_START_MONTH, ALL_END_MONTH)

print("Repo:", REPO_DIR)
print("Seen:", seen_months[0], "…", seen_months[-1], f"({len(seen_months)} mo)")
print("Unseen:", unseen_months[0], "…", unseen_months[-1], f"({len(unseen_months)} mo)")
print("Cost:", TRADE_COST_PCT, "% | capital", INITIAL_CAPITAL, "| alloc", TRADE_ALLOCATION)
print("Trade-rate band on seen:", TRADE_RATE_MIN_PCT, "–", TRADE_RATE_MAX_PCT, "%")
print("prob_0 grid:", PROB_0_THRESHOLDS)
""",
    "config",
)

md("## Helpers — features, null-fill, model load", "md-helpers")

code(
    """
def verify_null_fill_artifact(artifact: dict, oot_month: str) -> None:
    nfs = artifact.get("null_fill_strategy")
    if not nfs or "methods" not in nfs:
        raise ValueError(f"null_fill_strategy missing in model.pkl for OOT {oot_month}")


def classify_fill_method(col: str, cat_cols: list[str]) -> str:
    if col in cat_cols:
        return "mode"
    if any(tok in col for tok in ("_Mom_", "_Chg_", "RVarAccel")) or "Slope" in col:
        return "zero"
    return "median"


def apply_null_fill(X: pd.DataFrame, strategy: dict, cat_cols: list[str]) -> None:
    constants = strategy["constants"]
    for col in X.columns:
        method = strategy["methods"].get(col, "median")
        if method == "zero":
            fill_val = constants["zero"]
        elif method == "half":
            fill_val = constants["half"]
        elif method == "mode":
            fill_val = strategy["modes"][col]
        else:
            fill_val = strategy["medians"].get(col, 0.0)
        if X[col].isna().any():
            X[col] = X[col].fillna(fill_val)
    for col in cat_cols:
        if col in X.columns and not isinstance(X[col].dtype, pd.CategoricalDtype):
            X[col] = X[col].astype("category")


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    if "CE_PE" in df.columns and "Option_Type" not in df.columns:
        df = df.rename(columns={"CE_PE": "Option_Type"})
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["Option_Type"] = df["Option_Type"].astype(str).str.upper()
    dow = df["Datetime"].dt.dayofweek.to_numpy(dtype=np.int8)
    df["Week"] = np.take(DOW_LABELS, dow)
    if "TTE_Minutes" in df.columns:
        df["Log_TTE_Minutes"] = np.log1p(df["TTE_Minutes"].to_numpy(dtype=np.float64)).astype(np.float32)
    exclude = set(DROP_FROM_FEATURES + LEAKAGE_COLS)
    drop_cols = [c for c in df.columns if c in exclude]
    if drop_cols:
        df.drop(columns=drop_cols, inplace=True)
    for legacy in ("Is_Monday", "Is_Tuesday", "Is_Wednesday"):
        if legacy in df.columns:
            df.drop(columns=[legacy], inplace=True)
    cat_cols = [c for c in CATEGORICAL_FEATURES if c in df.columns]
    for col in df.columns:
        if col in cat_cols:
            continue
        if df[col].dtype == np.float64:
            df[col] = df[col].astype(np.float32)
        elif df[col].dtype == np.int64:
            df[col] = pd.to_numeric(df[col], downcast="integer")
    for col in cat_cols:
        df[col] = df[col].astype("category")
    return df, cat_cols


def align_to_training_features(X: pd.DataFrame, feature_cols: list[str]) -> None:
    extra = [c for c in X.columns if c not in feature_cols]
    if extra:
        X.drop(columns=extra, inplace=True)
    for col in feature_cols:
        if col not in X.columns:
            X[col] = np.nan


def predict_proba_chunked(booster, X: pd.DataFrame, num_trees: int, chunk_size: int = PREDICT_CHUNK_SIZE) -> np.ndarray:
    n = len(X)
    if n == 0:
        return np.empty((0, 3), dtype=np.float32)
    if n <= chunk_size:
        return booster.predict(X, num_iteration=num_trees)
    out = np.empty((n, 3), dtype=np.float32)
    for i in range(0, n, chunk_size):
        j = min(i + chunk_size, n)
        out[i:j] = booster.predict(X.iloc[i:j], num_iteration=num_trees)
    return out


def load_model_artifact(oot_month: str) -> dict:
    model_dir = model_dir_for_oot_month(oot_month)
    pkl_path = model_dir / "model.pkl"
    if not pkl_path.exists():
        raise FileNotFoundError(f"Missing model.pkl for OOT {oot_month} in {model_dir}")
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


_MODEL_CACHE: dict[str, dict] = {}


def get_model_artifact(oot_month: str) -> dict:
    if oot_month not in _MODEL_CACHE:
        _MODEL_CACHE[oot_month] = load_model_artifact(oot_month)
    return _MODEL_CACHE[oot_month]
""",
    "helpers",
)

md("## Score features + prices (memory-safe, one day per batch)", "md-score")

code(
    """
PRICE_COLS = [
    "Datetime", "CE_PE", "ExpiryDate",
    "ATM_Offset", "StrikePrice", "Option_Close", "TTE_Minutes",
]


def _month_day_range(month: str) -> pd.DatetimeIndex:
    period = pd.Period(month, freq="M")
    return pd.date_range(period.start_time.normalize(), period.end_time.normalize(), freq="D")


def _parquet_path_for_month(month: str, kind: str) -> Path:
    period = pd.Period(month, freq="M")
    y, q = period.year, (period.month - 1) // 3 + 1
    return combined_path(y, q) if kind == "combine" else option_price_path(y, q)


def _resolve_parquet_columns(path: Path, columns: list[str] | None) -> list[str] | None:
    if columns is None:
        return None
    available = set(pq.ParquetFile(path).schema_arrow.names)
    resolved: list[str] = []
    for col in columns:
        if col in available:
            resolved.append(col)
        elif col == "CE_PE" and "Option_Type" in available:
            resolved.append("Option_Type")
        elif col == "Option_Type" and "CE_PE" in available:
            resolved.append("CE_PE")
    return list(dict.fromkeys(resolved)) or None


def combine_read_columns(artifact: dict) -> list[str]:
    base = ["Datetime", "CE_PE", "Option_Type", "ExpiryDate", "ATM_Offset", "TTE_Minutes", "Spot_Close_Rounded"]
    return list(dict.fromkeys(base + artifact["feature_cols"]))


def _parquet_date_filter(start: pd.Timestamp, end: pd.Timestamp):
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    filt = (
        (pc.field("Datetime") >= pc.scalar(start.to_datetime64()))
        & (pc.field("Datetime") < pc.scalar(end.to_datetime64()))
    )
    return filt, start, end


def iter_parquet_date_batches(path, start, end, columns=None, batch_size=PARQUET_READ_BATCH_SIZE):
    if not path.exists():
        return
    filt, start, end = _parquet_date_filter(start, end)
    if end <= start:
        return
    cols = _resolve_parquet_columns(path, columns)
    scanner = ds.dataset(path, format="parquet").scanner(filter=filt, columns=cols, batch_size=batch_size)
    for record_batch in scanner.to_batches():
        df = record_batch.to_pandas()
        del record_batch
        if not df.empty:
            yield df
        else:
            del df


def read_parquet_date_range(path, start, end, columns=None, batch_size=PARQUET_READ_BATCH_SIZE) -> pd.DataFrame:
    parts = []
    for df in iter_parquet_date_batches(path, start, end, columns, batch_size):
        parts.append(df)
    if not parts:
        return pd.DataFrame()
    out = pd.concat(parts, ignore_index=True)
    del parts
    if "Datetime" in out.columns and not pd.api.types.is_datetime64_any_dtype(out["Datetime"]):
        out["Datetime"] = pd.to_datetime(out["Datetime"])
    return out


def _normalize_option_df(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if "CE_PE" in df.columns and "Option_Type" not in df.columns:
        df = df.rename(columns={"CE_PE": "Option_Type"})
    df["Option_Type"] = df["Option_Type"].astype(str).str.upper()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
    if "ATM_Offset" in df.columns:
        df["ATM_Offset"] = pd.to_numeric(df["ATM_Offset"], downcast="integer")
    return df


def predict_feature_batch(raw: pd.DataFrame, artifact: dict, month: str, model_name: str) -> pd.DataFrame:
    if raw.empty:
        return pd.DataFrame()
    raw = _normalize_option_df(raw)
    meta_cols = [c for c in META_COLS if c in raw.columns]
    meta = raw[meta_cols].copy()
    feature_cols = artifact["feature_cols"]
    cat_cols = artifact["categorical_features"]
    null_fill = artifact["null_fill_strategy"]
    booster = artifact["booster"]
    num_trees = artifact["num_trees"]
    X, _ = build_features(raw.copy())
    align_to_training_features(X, feature_cols)
    X = X[feature_cols]
    apply_null_fill(X, null_fill, cat_cols)
    proba = predict_proba_chunked(booster, X, num_trees)
    meta["prob_0"] = proba[:, 0].astype(np.float32)
    meta["oot_month"] = month
    meta["model_name"] = model_name
    return meta


def score_one_day(month: str, day: pd.Timestamp, artifact: dict, model_name: str) -> pd.DataFrame:
    start = pd.Timestamp(day).normalize()
    end = start + pd.Timedelta(days=1)
    combine_path_month = _parquet_path_for_month(month, "combine")
    price_path_month = _parquet_path_for_month(month, "price")
    scored_parts = []
    for raw in iter_parquet_date_batches(combine_path_month, start, end, columns=combine_read_columns(artifact)):
        part = predict_feature_batch(raw, artifact, month, model_name)
        del raw
        if not part.empty:
            scored_parts.append(part)
        del part
        gc.collect()
    if not scored_parts:
        return pd.DataFrame()
    scored = pd.concat(scored_parts, ignore_index=True)
    del scored_parts
    gc.collect()
    prices = read_parquet_date_range(price_path_month, start, end, columns=PRICE_COLS)
    prices = _normalize_option_df(prices)
    if prices.empty:
        del scored
        return pd.DataFrame()
    merged = scored.merge(prices, on=["Datetime", "Option_Type", "ExpiryDate", "ATM_Offset"], how="left")
    del scored, prices
    merged = merged.dropna(subset=["Option_Close", "StrikePrice"])
    if merged.empty:
        return pd.DataFrame()
    return merged.sort_values(["Datetime", "Option_Type", "ATM_Offset"]).reset_index(drop=True)


def prepare_month_scoring(month: str) -> tuple[dict, str]:
    _MODEL_CACHE.clear()
    gc.collect()
    model_dir = model_dir_for_oot_month(month)
    eff = month if pd.Period(month, freq="M") <= pd.Period(LAST_OOT_MONTH, freq="M") else LAST_OOT_MONTH
    ts, te = train_window_for_oot(eff)
    print(f"  model {model_dir.name} (train {ts}…{te}, OOT {month})")
    artifact = get_model_artifact(month)
    verify_null_fill_artifact(artifact, month)
    return artifact, model_dir.name


def build_scored_cache(months: list[str]) -> dict[pd.Timestamp, pd.DataFrame]:
    cache: dict[pd.Timestamp, pd.DataFrame] = {}
    for month in months:
        print(f"\\n=== Scoring {month} ===")
        artifact, model_name = prepare_month_scoring(month)
        for day in _month_day_range(month):
            day_df = score_one_day(month, day, artifact, model_name)
            if day_df.empty:
                continue
            cache[pd.Timestamp(day).normalize()] = day_df
        del artifact
        gc.collect()
    print(f"\\nCached {len(cache)} session days across {len(months)} months")
    return cache
""",
    "score",
)

md("## prob_0-only strategy engine + backtest runner", "md-strategy")

code(
    """
@dataclass(frozen=True)
class StrategyParams:
    prob_0_min: float
    take_profit_pct: float
    stop_loss_pct: float
    force_relax: float = 0.05
    wing_min: int = WING_MIN_OFFSET
    wing_max: int = WING_MAX_OFFSET


def _time_ge(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() >= t


def _time_le(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() <= t


def atm_prob_0(minute_df: pd.DataFrame) -> float:
    near = minute_df.loc[minute_df["ATM_Offset"].between(-3, 3)]
    if near.empty:
        near = minute_df
    return float(near["prob_0"].mean())


def _contract_key(option_type: str, expiry, strike: float) -> tuple:
    return (str(option_type).upper(), pd.Timestamp(expiry).normalize(), float(strike))


def _pick_leg(minute_df: pd.DataFrame, option_type: str, offset: int) -> pd.Series | None:
    sub = minute_df.loc[(minute_df["Option_Type"] == option_type) & (minute_df["ATM_Offset"] == offset)]
    if sub.empty:
        return None
    return sub.sort_values("prob_0", ascending=False).iloc[0]


def _pick_best_wing(minute_df: pd.DataFrame, option_type: str, offsets: range) -> pd.Series | None:
    best, best_p = None, -1.0
    for off in offsets:
        row = _pick_leg(minute_df, option_type, off)
        if row is not None and float(row["prob_0"]) > best_p:
            best, best_p = row, float(row["prob_0"])
    return best


def _legs_for_strangle(minute_df: pd.DataFrame, wing_min: int, wing_max: int) -> list[dict] | None:
    pe_row = _pick_best_wing(minute_df, "PE", range(-wing_max, -wing_min + 1))
    ce_row = _pick_best_wing(minute_df, "CE", range(wing_min, wing_max + 1))
    if pe_row is None or ce_row is None:
        return None
    return [
        {
            "Option_Type": "PE", "ExpiryDate": pe_row["ExpiryDate"],
            "ATM_Offset": int(pe_row["ATM_Offset"]), "StrikePrice": float(pe_row["StrikePrice"]),
            "entry_price": float(pe_row["Option_Close"]),
        },
        {
            "Option_Type": "CE", "ExpiryDate": ce_row["ExpiryDate"],
            "ATM_Offset": int(ce_row["ATM_Offset"]), "StrikePrice": float(ce_row["StrikePrice"]),
            "entry_price": float(ce_row["Option_Close"]),
        },
    ]


def _entry_prob_floor(ts: pd.Timestamp, params: StrategyParams) -> float:
    if _time_ge(ts, ENTRY_LAST_CHANCE):
        return params.prob_0_min - 2 * params.force_relax
    if _time_ge(ts, FORCE_ENTRY_TIME):
        return params.prob_0_min - params.force_relax
    return params.prob_0_min


def _portfolio_pnl_rupees(legs: list[dict], price_lookup: dict) -> float:
    scale = NIFTY_LOT_SIZE * NUM_LOTS
    total = 0.0
    for leg in legs:
        key = _contract_key(leg["Option_Type"], leg["ExpiryDate"], leg["StrikePrice"])
        exit_px = price_lookup.get(key)
        if exit_px is None or exit_px <= 0:
            return np.nan
        total += (leg["entry_price"] - exit_px) * scale
    return float(total)


def _credit_rupees(legs: list[dict]) -> float:
    return float(sum(leg["entry_price"] for leg in legs) * NIFTY_LOT_SIZE * NUM_LOTS)


def _premium_pnl_pct(legs: list[dict], price_lookup: dict) -> float:
    credit = _credit_rupees(legs)
    if credit <= 0:
        return np.nan
    gross = _portfolio_pnl_rupees(legs, price_lookup)
    if not np.isfinite(gross):
        return np.nan
    return 100.0 * gross / credit


def _net_pnl_from_gross(
    capital: float, legs: list[dict], price_lookup: dict,
    hit_tp: bool, hit_sl: bool, trade_allocation: float,
    take_profit_pct: float, stop_loss_pct: float,
) -> tuple[float, float, float]:
    credit = _credit_rupees(legs)
    gross_1lot = _portfolio_pnl_rupees(legs, price_lookup)
    prem_pct = _premium_pnl_pct(legs, price_lookup)
    if not np.isfinite(prem_pct) or credit <= 0:
        return np.nan, 0.0, 0.0
    scale = trade_allocation / credit
    gross_rupees = gross_1lot * scale
    if hit_tp:
        tp_cap = trade_allocation * take_profit_pct / 100.0
        gross_rupees = min(gross_rupees, tp_cap)
        prem_pct = min(prem_pct, take_profit_pct)
    if hit_sl:
        sl_floor = -trade_allocation * stop_loss_pct / 100.0
        gross_rupees = max(gross_rupees, sl_floor)
        prem_pct = max(prem_pct, -stop_loss_pct)
    cost_rupees = trade_allocation * TRADE_COST_PCT / 100.0
    net_rupees = gross_rupees - cost_rupees
    net_pct = 100.0 * net_rupees / capital if capital > 0 else 0.0
    return prem_pct, net_pct, net_rupees


def simulate_day_prob0(
    day_df: pd.DataFrame,
    capital: float,
    params: StrategyParams,
    trade_allocation: float = TRADE_ALLOCATION,
) -> dict:
    trade_date = day_df["Datetime"].dt.normalize().iloc[0]
    oot_month = str(day_df["oot_month"].iloc[0]) if "oot_month" in day_df.columns else ""
    model_name = str(day_df["model_name"].iloc[0]) if "model_name" in day_df.columns else ""
    minutes = sorted(day_df["Datetime"].unique())

    position = False
    entry_time = None
    entry_prob0 = np.nan
    legs: list[dict] = []

    for minute in minutes:
        ts = pd.Timestamp(minute)
        if not _time_le(ts, SESSION_END):
            continue
        minute_df = day_df.loc[day_df["Datetime"] == minute]
        price_lookup = {
            _contract_key(r.Option_Type, r.ExpiryDate, r.StrikePrice): float(r.Option_Close)
            for r in minute_df.itertuples(index=False)
        }

        if not position:
            if not _time_ge(ts, ENTRY_TIME) or _time_ge(ts, ENTRY_LAST_CHANCE):
                continue
            p0 = atm_prob_0(minute_df)
            if p0 < _entry_prob_floor(ts, params):
                continue
            new_legs = _legs_for_strangle(minute_df, params.wing_min, params.wing_max)
            if new_legs is None:
                continue
            legs, position, entry_time, entry_prob0 = new_legs, True, ts, p0
            continue

        prem_pct = _premium_pnl_pct(legs, price_lookup)
        if not np.isfinite(prem_pct):
            continue
        hit_tp = prem_pct >= params.take_profit_pct
        hit_sl = prem_pct <= -params.stop_loss_pct
        is_last = minute == minutes[-1]
        force_exit = _time_ge(ts, SESSION_END) or (is_last and ts.time() >= dt_time(15, 15))
        if hit_tp or hit_sl or force_exit:
            raw_pct, net_pct, net_amt = _net_pnl_from_gross(
                capital, legs, price_lookup, hit_tp, hit_sl, trade_allocation,
                params.take_profit_pct, params.stop_loss_pct,
            )
            reason = "take_profit" if hit_tp else "stop_loss" if hit_sl else "session_end"
            return {
                "trade_date": trade_date.date(), "oot_month": oot_month, "model_name": model_name,
                "traded": True, "prob_0_entry": entry_prob0,
                "exit_reason": reason, "raw_pnl_pct": raw_pct,
                "pnl_pct": net_pct, "pnl_amount": net_amt,
                "capital_before": capital, "capital_after": capital + net_amt,
            }

    if position:
        return {
            "trade_date": trade_date.date(), "oot_month": oot_month, "traded": True,
            "prob_0_entry": entry_prob0, "exit_reason": "no_exit",
            "pnl_pct": 0.0, "pnl_amount": 0.0,
            "capital_before": capital, "capital_after": capital,
        }
    return {
        "trade_date": trade_date.date(), "oot_month": oot_month, "traded": False,
        "prob_0_entry": np.nan, "exit_reason": "prob_0_skip",
        "pnl_pct": 0.0, "pnl_amount": 0.0,
        "capital_before": capital, "capital_after": capital,
    }


def run_backtest(cache: dict[pd.Timestamp, pd.DataFrame], params: StrategyParams, initial_capital: float = INITIAL_CAPITAL) -> dict:
    capital = float(initial_capital)
    rows = []
    for day in sorted(cache.keys()):
        res = simulate_day_prob0(cache[day], capital, params)
        rows.append(res)
        if res.get("traded"):
            capital = float(res["capital_after"])
    df = pd.DataFrame(rows)
    n_sess = len(df)
    traded = df[df["traded"] == True]
    n_traded = len(traded)
    wins = traded[traded["pnl_amount"] > 0]
    total_return = 100.0 * (capital - initial_capital) / initial_capital
    return {
        "final_capital": capital,
        "total_return_pct": total_return,
        "session_days": n_sess,
        "days_traded": n_traded,
        "trade_rate_pct": 100.0 * n_traded / n_sess if n_sess else 0.0,
        "win_rate_pct": 100.0 * len(wins) / n_traded if n_traded else 0.0,
        "trades_df": df,
    }


def split_cache(cache: dict[pd.Timestamp, pd.DataFrame], months: list[str]) -> dict[pd.Timestamp, pd.DataFrame]:
    month_set = set(months)
    return {d: df for d, df in cache.items() if str(pd.Period(d, freq="M")) in month_set}
""",
    "strategy",
)

md(
    """
## 1 — Build scored-day cache (2024-10 … 2025-06)

**Slow cell** (~one day at a time). Re-run only when features/models change.
""",
    "md-cache",
)

code(
    """
# Set False to reuse in-memory cache on re-run within same kernel
REBUILD_SCORE_CACHE = True

if REBUILD_SCORE_CACHE or "SCORED_CACHE" not in globals():
    SCORED_CACHE = build_scored_cache(all_months)
else:
    print(f"Reusing SCORED_CACHE ({len(SCORED_CACHE)} days)")

SEEN_CACHE = split_cache(SCORED_CACHE, seen_months)
UNSEEN_CACHE = split_cache(SCORED_CACHE, unseen_months)
print(f"Seen days: {len(SEEN_CACHE)} | Unseen days: {len(UNSEEN_CACHE)}")
""",
    "cache",
)

md("## 2 — Grid search on **seen** data (prob_0 threshold × TP/SL × force relax)", "md-grid")

code(
    """
grid_rows = []
for prob_min in PROB_0_THRESHOLDS:
    for force_relax in FORCE_RELAX_GRID:
        for tp, sl in TP_SL_GRID:
            params = StrategyParams(
                prob_0_min=prob_min,
                take_profit_pct=tp,
                stop_loss_pct=sl,
                force_relax=force_relax,
            )
            seen = run_backtest(SEEN_CACHE, params)
            unseen = run_backtest(UNSEEN_CACHE, params)
            grid_rows.append({
                "prob_0_min": prob_min,
                "force_relax": force_relax,
                "take_profit_pct": tp,
                "stop_loss_pct": sl,
                "seen_return_pct": seen["total_return_pct"],
                "seen_trade_rate_pct": seen["trade_rate_pct"],
                "seen_win_rate_pct": seen["win_rate_pct"],
                "seen_days_traded": seen["days_traded"],
                "seen_session_days": seen["session_days"],
                "unseen_return_pct": unseen["total_return_pct"],
                "unseen_trade_rate_pct": unseen["trade_rate_pct"],
                "unseen_win_rate_pct": unseen["win_rate_pct"],
                "unseen_days_traded": unseen["days_traded"],
                "unseen_session_days": unseen["session_days"],
            })

grid_df = pd.DataFrame(grid_rows)
grid_path = BACKTEST_OUT_DIR / f"prob0_grid_seen_unseen_{RUN_TAG}.csv"
grid_df.to_csv(grid_path, index=False)
print(f"Grid rows: {len(grid_df)} → {grid_path}")

in_band = grid_df[
    (grid_df["seen_trade_rate_pct"] >= TRADE_RATE_MIN_PCT)
    & (grid_df["seen_trade_rate_pct"] <= TRADE_RATE_MAX_PCT)
].copy()
in_band = in_band.sort_values(["seen_return_pct", "unseen_return_pct"], ascending=False)
print(f"Configs with seen trade rate {TRADE_RATE_MIN_PCT:.0f}–{TRADE_RATE_MAX_PCT:.0f}%: {len(in_band)}")
display(in_band.head(20))
""",
    "grid",
)

md(
    """
## 3 — Return by **prob_0 threshold** (seen vs unseen)

For each `prob_0_min`, pick the **best TP/SL** on seen data among configs in the 75–90% trade-rate band.
Also show a fixed **TP 10% / SL 10%** slice for apples-to-apples threshold comparison.
""",
    "md-threshold-table",
)

code(
    """
# Best TP/SL per prob_0 threshold (seen trade rate in band)
best_per_threshold = []
for prob_min in PROB_0_THRESHOLDS:
    sub = in_band[in_band["prob_0_min"] == prob_min]
    if sub.empty:
        # relax: best seen return regardless of trade rate
        sub = grid_df[grid_df["prob_0_min"] == prob_min].sort_values("seen_return_pct", ascending=False)
    if sub.empty:
        continue
    row = sub.iloc[0]
    best_per_threshold.append(row)

threshold_best_df = pd.DataFrame(best_per_threshold)
threshold_best_df = threshold_best_df.sort_values("prob_0_min").reset_index(drop=True)

cols_show = [
    "prob_0_min", "force_relax", "take_profit_pct", "stop_loss_pct",
    "seen_return_pct", "seen_trade_rate_pct", "seen_win_rate_pct",
    "unseen_return_pct", "unseen_trade_rate_pct", "unseen_win_rate_pct",
]
print("=== Best TP/SL per prob_0 (seen trade rate 75–90% when available) ===")
display(threshold_best_df[cols_show].round(2))

# Fixed TP/SL reference slice
fixed_tp, fixed_sl, fixed_relax = 10.0, 10.0, 0.05
fixed_slice = grid_df[
    (grid_df["take_profit_pct"] == fixed_tp)
    & (grid_df["stop_loss_pct"] == fixed_sl)
    & (grid_df["force_relax"] == fixed_relax)
].sort_values("prob_0_min")

print(f"\\n=== Fixed TP {fixed_tp}% / SL {fixed_sl}% / relax {fixed_relax} — returns by prob_0 threshold ===")
display(fixed_slice[cols_show].round(2))

thresh_path = BACKTEST_OUT_DIR / f"prob0_threshold_returns_{RUN_TAG}.csv"
threshold_best_df[cols_show].to_csv(thresh_path, index=False)
print(f"Saved → {thresh_path}")
""",
    "threshold-table",
)

md("## 4 — Chart: seen vs unseen return by prob_0 threshold (fixed TP 10 / SL 10)", "md-chart")

code(
    """
if len(fixed_slice):
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(fixed_slice["prob_0_min"], fixed_slice["seen_return_pct"], marker="o", label="Seen return %")
    ax.plot(fixed_slice["prob_0_min"], fixed_slice["unseen_return_pct"], marker="s", label="Unseen return %")
    ax.axhline(0, color="gray", lw=0.8)
    ax.set_xlabel("prob_0_min threshold")
    ax.set_ylabel("Total return %")
    ax.set_title("prob_0-only sell strategy — fixed TP 10% / SL 10%")
    ax.legend()
    plt.tight_layout()
    plt.show()
""",
    "chart",
)

md("## 5 — Selected strategy (best seen return in trade-rate band)", "md-best")

code(
    """
if len(in_band):
    best = in_band.iloc[0]
else:
    best = grid_df.sort_values("seen_return_pct", ascending=False).iloc[0]
    print("WARNING: no config in 75–90% seen trade-rate band; using top seen return.")

BEST_PARAMS = StrategyParams(
    prob_0_min=float(best["prob_0_min"]),
    take_profit_pct=float(best["take_profit_pct"]),
    stop_loss_pct=float(best["stop_loss_pct"]),
    force_relax=float(best["force_relax"]),
)
print("Selected params:", BEST_PARAMS)

seen_detail = run_backtest(SEEN_CACHE, BEST_PARAMS)
unseen_detail = run_backtest(UNSEEN_CACHE, BEST_PARAMS)

summary = pd.DataFrame([
    {
        "split": "seen",
        "months": f"{SEEN_START_MONTH}..{SEEN_END_MONTH}",
        "prob_0_min": BEST_PARAMS.prob_0_min,
        "force_relax": BEST_PARAMS.force_relax,
        "take_profit_pct": BEST_PARAMS.take_profit_pct,
        "stop_loss_pct": BEST_PARAMS.stop_loss_pct,
        "trade_cost_pct": TRADE_COST_PCT,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": seen_detail["final_capital"],
        "total_return_pct": seen_detail["total_return_pct"],
        "trade_rate_pct": seen_detail["trade_rate_pct"],
        "win_rate_pct": seen_detail["win_rate_pct"],
        "session_days": seen_detail["session_days"],
        "days_traded": seen_detail["days_traded"],
    },
    {
        "split": "unseen",
        "months": f"{UNSEEN_START_MONTH}..{UNSEEN_END_MONTH}",
        "prob_0_min": BEST_PARAMS.prob_0_min,
        "force_relax": BEST_PARAMS.force_relax,
        "take_profit_pct": BEST_PARAMS.take_profit_pct,
        "stop_loss_pct": BEST_PARAMS.stop_loss_pct,
        "trade_cost_pct": TRADE_COST_PCT,
        "initial_capital": INITIAL_CAPITAL,
        "final_capital": unseen_detail["final_capital"],
        "total_return_pct": unseen_detail["total_return_pct"],
        "trade_rate_pct": unseen_detail["trade_rate_pct"],
        "win_rate_pct": unseen_detail["win_rate_pct"],
        "session_days": unseen_detail["session_days"],
        "days_traded": unseen_detail["days_traded"],
    },
])
display(summary.round(2))

detail_path = BACKTEST_OUT_DIR / f"prob0_best_trades_seen_{RUN_TAG}.csv"
seen_detail["trades_df"].to_csv(detail_path, index=False)
unseen_detail["trades_df"].to_csv(
    BACKTEST_OUT_DIR / f"prob0_best_trades_unseen_{RUN_TAG}.csv", index=False
)
summary.to_csv(BACKTEST_OUT_DIR / f"prob0_best_summary_{RUN_TAG}.csv", index=False)
print(f"Trades + summary saved under {BACKTEST_OUT_DIR}")
""",
    "best",
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11.0"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Wrote {OUT}")
