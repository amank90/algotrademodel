"""Build buy-next rolling AND-gate backtest notebook (W4 gate + stop + thr sweep)."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name(
    "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026.ipynb"
)


def md(s: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": [line + "\n" for line in s.strip("\n").split("\n")]}


def code(s: str) -> dict:
    # Keep trailing newline on each line like Jupyter
    lines = s.strip("\n").split("\n")
    src = [ln + "\n" for ln in lines[:-1]] + ([lines[-1] + "\n"] if lines else [])
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


cells = []

cells.append(
    md(
        """# Backtest — one-leg **BUY next-nearest** AND-gate · rolling models · 2022–2026

Same strategy shape as the end of `train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w4_oot`:

| Rule | Value |
|---|---|
| Models | `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling` (week × horizon) |
| Gate | AND across enabled horizons (`pred_p_h ≥ thr_h` on **lag-1** signal bar) |
| Baseline thr | **0.70** each on `10m/15m/20m/30m` (W4) |
| Rank | `mean_enabled` (alt: `primary` = 15m) |
| Entry | Once/day, first clock `09:46–14:00` that passes |
| Hold | **15 minutes** (`return_15m_pct` feat fallback) |
| Hard stop | Optional capital-% stop on option tape within the 15m window |
| Sweep | Common entry thr × rank × stop (stage1 feat / stage2 tape) |

Outputs under `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026/`."""
    )
)

cells.append(
    code(
        """from __future__ import annotations

import gc
import itertools
import json
import pickle
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd
from IPython.display import Markdown, display"""
    )
)

cells.append(md("## Config"))

cells.append(
    code(
        '''def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
TARGET_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
SIGNAL_GROUPS_PATH = COMBINE_DIR / "SIGNAL_GROUPS.json"

MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / MODEL_GROUP
OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
BAR_TIME_START = dt_time(9, 45)
BAR_TIME_END = dt_time(14, 0)
JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]
NEXT_NEAREST_ONLY = True

HORIZON_KEYS = ["10m", "15m", "20m", "30m"]
HORIZON_SPECS = [
    {"key": "10m", "target_return": "return_10m_pct", "label_col": "y_pos_10m"},
    {"key": "15m", "target_return": "return_15m_pct", "label_col": "y_pos_15m"},
    {"key": "20m", "target_return": "return_20m_pct", "label_col": "y_pos_20m"},
    {"key": "30m", "target_return": "return_30m_pct", "label_col": "y_pos_30m"},
]
TARGET_RETURNS = [h["target_return"] for h in HORIZON_SPECS]
# Capital % floor for booked win label (tape PnL). Training used premium%>2; capital book uses 0.25.
POS_THRESHOLD = 0.25
POS_THRESHOLD_BY_HORIZON = {h["key"]: POS_THRESHOLD for h in HORIZON_SPECS}

BT_START = pd.Timestamp("2022-01-01")
BT_END = pd.Timestamp("2026-08-31")
RUN_YEARS = [2022, 2023, 2024, 2025, 2026]

# ---------------------------------------------------------------------------
# AND-gate knobs — W4 baseline (all four @ 0.70)
# ---------------------------------------------------------------------------
USE_MODEL_BY_HORIZON: dict[str, bool] = {
    "10m": True,
    "15m": True,
    "20m": True,
    "30m": True,
}
ENTRY_PROB_THR_BY_HORIZON: dict[str, float] = {
    "10m": 0.70,
    "15m": 0.70,
    "20m": 0.70,
    "30m": 0.70,
}
RANK_MODE = "mean_enabled"  # "mean_enabled" | "primary"
PRIMARY_RANK_HORIZON = "15m"

EXIT_RETURN_COL = "return_15m_pct"
EXIT_LABEL_COL = "y_pos_15m"

ENTRY_CLOCK_START = dt_time(9, 46)  # lag-1 uses 09:45 signal
ENTRY_CLOCK_END = dt_time(14, 0)

# Exit: hard stop on tape, else forced exit at entry + HOLD_MINUTES (15m = W4).
HOLD_MINUTES = 15
LOOKUP_LEG_PRICES = True
HARD_STOP_SWITCH_T = dt_time(11, 0)
STOP_LOSS_BEFORE = -0.7  # capital return %; None disables
STOP_LOSS_AFTER = -0.7
HARD_STOP_START_T = dt_time(9, 45)
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0

RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
CAPITAL_BASE = 225_000.0
LOT_SIZE = 65

# ---------------------------------------------------------------------------
# Optimize / sweep
# ---------------------------------------------------------------------------
RUN_SWEEP = True
SWEEP_HORIZON_SETS = [
    ("10m", "15m", "20m", "30m"),
]
SWEEP_COMMON_THR = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
SWEEP_RANK_MODES = ["mean_enabled", "primary"]
SWEEP_STOP_LOSS = [None, -0.5, -0.7, -1.0, -1.2]
SWEEP_STAGE1_TOP_K = 12

MIN_PPT = 1.0
MIN_WINRATE = 0.50
MIN_TRADE_RATE = 0.05
MAX_TRADE_RATE = 0.60
MIN_RET_2026 = 0.0
W_RET_2026 = 0.75
W_MIN_YEAR = 0.50

REBUILD_JOINED_CACHE = False
REBUILD_SCORE_CACHE = False

catalog = json.loads(SIGNAL_GROUPS_PATH.read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys(
        [
            c
            for c in catalog["model_feature_cols"]
            if c not in ("is_nearest_expiry", "is_next_nearest_expiry")
        ]
    )
)
FEATURE_COLS = [c for c in FEATURE_COLS if c not in TARGET_RETURNS]
CAT_FEATURES = [c for c in ["day_of_week"] if c in FEATURE_COLS]
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]
assert not set(FEATURE_COLS) & set(TARGET_RETURNS)

print("Repo:", REPO_DIR)
print("Models:", MODEL_DIR)
print("Out:", OUT_DIR)
print(f"Features: {len(FEATURE_COLS)} | BT {BT_START.date()} -> {BT_END.date()}")
print("Baseline USE:", USE_MODEL_BY_HORIZON)
print("Baseline THR:", ENTRY_PROB_THR_BY_HORIZON)
print(f"RANK_MODE={RANK_MODE} | RUN_SWEEP={RUN_SWEEP}")
print(
    f"Exit: hold={HOLD_MINUTES}m | hard stop before {HARD_STOP_SWITCH_T.strftime('%H:%M')} "
    f"<{STOP_LOSS_BEFORE}, after <{STOP_LOSS_AFTER} | LOOKUP_LEG_PRICES={LOOKUP_LEG_PRICES}"
)'''
    )
)

cells.append(md("## Helpers — load / features / models"))

cells.append(
    code(
        '''def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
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


def combine_path(year: int, quarter: int) -> Path:
    return (
        COMBINE_DIR
        / f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
    )


def target_path(year: int, quarter: int) -> Path:
    return (
        TARGET_DIR
        / f"NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
    )


def _parquet_names(path: Path) -> set[str]:
    import pyarrow.parquet as pq

    return set(pq.ParquetFile(str(path)).schema_arrow.names)


def _arrow_table_to_f32_df(table) -> pd.DataFrame:
    import pyarrow as pa

    new_cols = []
    for i, field in enumerate(table.schema):
        col = table.column(i)
        if pa.types.is_floating(field.type) and field.type != pa.float32():
            col = col.cast(pa.float32())
        new_cols.append(col)
    table = pa.table(new_cols, names=table.column_names)
    df = table.to_pandas()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]) and df[c].dtype != np.float32:
            df[c] = df[c].astype(np.float32)
    return df


def _read_parquet_f32(path: Path, columns: list[str] | None = None) -> pd.DataFrame:
    import pyarrow.parquet as pq

    return _arrow_table_to_f32_df(pq.read_table(str(path), columns=columns))


def _read_parquet_f32_rowgroups(path: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(str(path))
    parts: list[pd.DataFrame] = []
    for i in range(pf.num_row_groups):
        part = _arrow_table_to_f32_df(pf.read_row_group(i))
        if "side" in part.columns:
            part["side"] = part["side"].astype(str).str.upper().astype("category")
        parts.append(part)
        gc.collect()
    df = pd.concat(parts, ignore_index=True, copy=False)
    del parts
    gc.collect()
    return df


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["side"] = df["side"].astype(str).str.upper()
    df["wing_k"] = df["wing_k"].astype(np.int16)
    df["strike"] = df["strike"].astype(np.float32)
    return df


def _downcast_frame(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        s = df[c]
        if pd.api.types.is_float_dtype(s) and s.dtype != np.float32:
            df[c] = s.astype(np.float32)
        elif c.startswith("is_") or c == "day_of_week":
            if pd.api.types.is_numeric_dtype(s):
                df[c] = s.fillna(0).astype(np.int8)
    if "side" in df.columns and not isinstance(df["side"].dtype, pd.CategoricalDtype):
        df["side"] = df["side"].astype(str).str.upper().astype("category")
    return df


def load_joined(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    import pyarrow as pa
    import pyarrow.parquet as pq

    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize() + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
    cache_path = OUT_DIR / "_cache_joined_buy_next_bt_f32.parquet"
    rebuild = bool(REBUILD_JOINED_CACHE) or (not cache_path.exists())
    writer = None
    n_written = 0

    if not rebuild:
        print(f"  reusing joined cache {cache_path.name}")
    else:
        if cache_path.exists():
            cache_path.unlink()
        print("  building joined cache ...")

    try:
        if rebuild:
            for y, q in quarters_spanning(start, end):
                cp, tp = combine_path(y, q), target_path(y, q)
                if not cp.exists() or not tp.exists():
                    print(f"  skip missing {y} Q{q}")
                    continue
                feat_names = _parquet_names(cp)
                feat_keep = list(
                    dict.fromkeys(
                        c
                        for c in (
                            *JOIN_KEYS,
                            "is_nearest_expiry",
                            "is_next_nearest_expiry",
                            *FEATURE_COLS,
                        )
                        if c in feat_names and c not in TARGET_RETURNS
                    )
                )
                feat = _as_keys(_read_parquet_f32(cp, feat_keep))
                tgt_names = _parquet_names(tp)
                missing_ret = [c for c in TARGET_RETURNS if c not in tgt_names]
                if missing_ret:
                    raise KeyError(f"{tp.name} missing {missing_ret}")
                tgt_keep = list(dict.fromkeys(c for c in (*JOIN_KEYS, *TARGET_RETURNS) if c in tgt_names))
                tgt = _as_keys(_read_parquet_f32(tp, tgt_keep))
                tgt = tgt[JOIN_KEYS + TARGET_RETURNS].drop_duplicates(JOIN_KEYS, keep="last")
                m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
                del feat, tgt
                m = m.loc[(m["Datetime"] >= start) & (m["Datetime"] <= end)]
                _tt = m["Datetime"].dt.time
                m = m.loc[(_tt >= BAR_TIME_START) & (_tt <= BAR_TIME_END)]
                if NEXT_NEAREST_ONLY:
                    if "is_next_nearest_expiry" in m.columns:
                        m = m.loc[m["is_next_nearest_expiry"].fillna(0).astype(np.int8) == 1]
                    elif "is_nearest_expiry" in m.columns:
                        m = m.loc[m["is_nearest_expiry"].fillna(0).astype(np.int8) == 0]
                drop_meta = [
                    c
                    for c in ("is_nearest_expiry", "is_next_nearest_expiry")
                    if c in m.columns and c not in FEATURE_COLS
                ]
                if drop_meta:
                    m = m.drop(columns=drop_meta)
                m = _downcast_frame(m).reset_index(drop=True)
                table = pa.Table.from_pandas(m, preserve_index=False)
                if writer is None:
                    writer = pq.ParquetWriter(str(cache_path), table.schema, compression="zstd")
                writer.write_table(table)
                n_written += len(m)
                print(f"  {y} Q{q}: kept={len(m):,} | cache_rows={n_written:,}")
                del m, table
                gc.collect()
    finally:
        if writer is not None:
            writer.close()

    if not cache_path.exists() or (rebuild and n_written == 0):
        raise FileNotFoundError("No combine/target quarters loaded")

    df = _read_parquet_f32_rowgroups(cache_path)
    df = _as_keys(_downcast_frame(df))
    have_any = np.zeros(len(df), dtype=bool)
    for c in TARGET_RETURNS:
        have_any |= df[c].notna().to_numpy()
    df = df.loc[have_any]
    for h in HORIZON_SPECS:
        ret = df[h["target_return"]]
        # Feature-side label only (premium thr not used for capital winrate).
        df[h["label_col"]] = np.where(ret.notna().to_numpy(), (ret.to_numpy() > 2.0).astype(np.float32), np.nan)
    df["TradeDate"] = df["Datetime"].dt.normalize()
    df = df.drop_duplicates(JOIN_KEYS, keep="last").reset_index(drop=True)
    print(f"  final rows={len(df):,} mem~{df.memory_usage(deep=True).sum()/1e9:.2f} GB")
    return df


def cast_categoricals(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def features_X(df: pd.DataFrame) -> pd.DataFrame:
    X = df.reindex(columns=FEATURE_COLS)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    return cast_categoricals(X)


def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    return booster.predict(
        X.to_numpy(dtype=np.float32),
        num_iteration=None if n_iter <= 0 else n_iter,
    )


def monday_of(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    return day - pd.Timedelta(days=int(day.dayofweek))


def week_dir(monday: pd.Timestamp) -> Path:
    return MODEL_DIR / pd.Timestamp(monday).strftime("%Y-%m-%d")


def horizon_pkl(monday: pd.Timestamp, horizon: str) -> Path:
    return week_dir(monday) / horizon / "lgbm_binary_pos.pkl"


def load_booster(path: Path) -> lgb.Booster:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    return obj


def ret_to_points(ret_pct: float | pd.Series):
    scale = CAPITAL_BASE / (LOT_SIZE * 100.0)
    return ret_pct * scale


def list_model_weeks() -> pd.DataFrame:
    rows = []
    for p in sorted(MODEL_DIR.iterdir()):
        if not (p.is_dir() and len(p.name) == 10 and p.name[4] == "-"):
            continue
        have = [h for h in HORIZON_KEYS if (p / h / "lgbm_binary_pos.pkl").exists()]
        rows.append({"oot_monday": pd.Timestamp(p.name), "horizons": ",".join(have), "n_h": len(have)})
    return pd.DataFrame(rows)


print("Helpers ready")'''
    )
)

cells.append(md("## Load features + targets"))

cells.append(
    code(
        '''print(f"Loading {BT_START.date()} -> {BT_END.date()}")
t0 = perf_counter()
raw = load_joined(BT_START, BT_END)
raw["oot_monday"] = raw["TradeDate"].map(monday_of)
print(f"Loaded rows={len(raw):,} days={raw['TradeDate'].nunique()} in {perf_counter()-t0:.1f}s")

model_weeks = list_model_weeks()
display(Markdown("### Rolling model weeks (tail)"))
display(model_weeks.tail(8))
print(model_weeks["n_h"].value_counts().sort_index())'''
    )
)

cells.append(md("## Score with rolling models"))

cells.append(
    code(
        '''def score_rolling(raw_df: pd.DataFrame, enabled: list[str]) -> pd.DataFrame:
    """Add pred_p_{h} using each TradeDate's oot_monday models."""
    out = raw_df.copy()
    for h in enabled:
        if f"pred_p_{h}" not in out.columns:
            out[f"pred_p_{h}"] = np.nan

    mondays = sorted(out["oot_monday"].dropna().unique())
    n_ok = n_skip = 0
    t0 = perf_counter()
    for i, mon in enumerate(mondays):
        mon = pd.Timestamp(mon)
        missing = [h for h in enabled if not horizon_pkl(mon, h).exists()]
        if missing:
            n_skip += 1
            if n_skip <= 5 or (i + 1) % 25 == 0:
                print(f"  skip week {mon.date()} missing={missing}")
            continue
        mask = out["oot_monday"] == mon
        sub = out.loc[mask]
        if sub.empty:
            continue
        X = features_X(sub)
        for h in enabled:
            booster = load_booster(horizon_pkl(mon, h))
            out.loc[mask, f"pred_p_{h}"] = predict_proba(booster, X)
            del booster
        n_ok += 1
        if (i + 1) % 20 == 0 or i == 0:
            print(f"  scored {i+1}/{len(mondays)} weeks | ok={n_ok} skip={n_skip}")
        gc.collect()
    print(f"Score done in {(perf_counter()-t0)/60:.1f} min | weeks_ok={n_ok} weeks_skip={n_skip}")
    return out


enabled_baseline = [h for h in HORIZON_KEYS if USE_MODEL_BY_HORIZON.get(h, False)]
if not enabled_baseline:
    raise ValueError("Enable at least one horizon in USE_MODEL_BY_HORIZON")

SCORE_CACHE = OUT_DIR / "scored_preds_10_15_20_30m_2022_2026.parquet"
need_cols = [f"pred_p_{h}" for h in enabled_baseline]
if (not REBUILD_SCORE_CACHE) and SCORE_CACHE.exists():
    print("Loading score cache:", SCORE_CACHE.name)
    scored = pd.read_parquet(SCORE_CACHE)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored["ExpiryDate"] = pd.to_datetime(scored["ExpiryDate"])
    if "oot_monday" not in scored.columns:
        scored["oot_monday"] = scored["TradeDate"].map(monday_of)
    miss = [c for c in need_cols if c not in scored.columns]
    if miss:
        print("Cache missing", miss, "— rescoring")
        scored = score_rolling(raw, enabled_baseline)
        scored.to_parquet(SCORE_CACHE, index=False)
else:
    print("Scoring enabled horizons:", enabled_baseline)
    scored = score_rolling(raw, enabled_baseline)
    keep_save = [
        c
        for c in [
            *JOIN_KEYS,
            "TradeDate",
            "oot_monday",
            "side",
            "wing_k",
            "strike",
            EXIT_RETURN_COL,
            EXIT_LABEL_COL,
            *TARGET_RETURNS,
            *[h["label_col"] for h in HORIZON_SPECS],
            *need_cols,
        ]
        if c in scored.columns
    ]
    # dedupe column list
    keep_save = list(dict.fromkeys(keep_save))
    scored[keep_save].to_parquet(SCORE_CACHE, index=False)
    print("Saved score cache", SCORE_CACHE)

pred_ok = scored[[f"pred_p_{h}" for h in enabled_baseline]].notna().all(axis=1)
scored_ok = scored.loc[pred_ok & scored[EXIT_RETURN_COL].notna()].copy()
print(
    f"Scored rows with full preds+exit: {len(scored_ok):,} | "
    f"days={scored_ok['TradeDate'].nunique()}"
)'''
    )
)

cells.append(md("## AND-gate simulator + hard stop / 15m exit"))

cells.append(
    code(
        '''def signal_time_for_clock(clock_t: dt_time) -> dt_time:
    base_ts = pd.Timestamp.combine(pd.Timestamp("1990-01-01").date(), clock_t)
    return (base_ts - pd.Timedelta(minutes=1)).time()


CLOCK_TIMES = [
    t.time()
    for t in pd.date_range(
        f"1990-01-01 {ENTRY_CLOCK_START.strftime('%H:%M:%S')}",
        f"1990-01-01 {ENTRY_CLOCK_END.strftime('%H:%M:%S')}",
        freq="1min",
    )
]

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def clear_leg_cache() -> None:
    _LEG_CACHE.clear()
    gc.collect()


def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(pd.Timestamp(day).year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw_o = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", pd.Timestamp(day).normalize()),
                ("Datetime", "<", pd.Timestamp(day).normalize() + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw_o = pd.read_parquet(fp, columns=cols)
        day0 = pd.Timestamp(day).normalize()
        raw_o = raw_o.loc[
            (pd.to_datetime(raw_o["Datetime"]) >= day0)
            & (pd.to_datetime(raw_o["Datetime"]) < day0 + pd.Timedelta(days=1))
            & (raw_o["StrikePrice"].isin(strike_ints))
        ]
    if raw_o.empty:
        return empty
    raw_o = raw_o.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw_o["Datetime"] = pd.to_datetime(raw_o["Datetime"])
    raw_o["ExpiryDate"] = pd.to_datetime(raw_o["ExpiryDate"]).dt.normalize()
    raw_o["CE_PE"] = raw_o["CE_PE"].astype(str).str.upper()
    return raw_o.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    strike_ints = sorted({int(round(float(s))) for s in strikes if np.isfinite(s)})
    if day in _LEG_CACHE:
        tape = _LEG_CACHE[day]
        return tape.loc[tape["StrikePrice"].isin(strike_ints)].copy() if not tape.empty else tape
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    fp = option_path(int(day.year))
    if not fp.exists() or not strike_ints:
        _LEG_CACHE[day] = empty
        return empty
    try:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
        )
        tape = tape.loc[
            (pd.to_datetime(tape["Datetime"]) >= day)
            & (pd.to_datetime(tape["Datetime"]) < day + pd.Timedelta(days=1))
            & (tape["StrikePrice"].isin(strike_ints))
        ]
    if tape.empty:
        _LEG_CACHE[day] = empty
        return empty
    tape = tape.copy()
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
    tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
    opens = _load_option_open(day, strike_ints)
    if not opens.empty:
        tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left")
    else:
        tape["Option_Open"] = np.nan
    _LEG_CACHE[day] = tape
    return tape.loc[tape["StrikePrice"].isin(strike_ints)].copy()


def leg_quote(day, when, expiry, strike, side: str) -> tuple[float, float]:
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return float("nan"), float("nan")
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["CE_PE"] == str(side).upper())
        & (np.isclose(tape["StrikePrice"], float(strike)))
        & (tape["ExpiryDate"] == exp)
        & (tape["Datetime"] <= when)
    ]
    if sub.empty:
        return float("nan"), float("nan")
    row = sub.sort_values("Datetime").iloc[-1]
    if pd.Timestamp(row["Datetime"]).floor("min") != when.floor("min"):
        return float("nan"), float("nan")
    return float(row["Option_Close"]), float(row["Spot_Close"])


def fill_quote(day, when, expiry, strike, side) -> dict:
    px, spot = leg_quote(day, when, expiry, strike, side)
    return {"debit": px, "spot": spot}


def capital_return(entry_debit: float, exit_credit: float) -> float:
    """Long premium: buy at entry, sell at exit. Return as capital % on CAPITAL_BASE."""
    if not np.isfinite(entry_debit) or not np.isfinite(exit_credit):
        return float("nan")
    points = exit_credit * (1.0 - SLIP_EXIT) - entry_debit * (1.0 + SLIP_ENTRY)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def hard_stop_limit(ts: pd.Timestamp):
    if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
        return STOP_LOSS_BEFORE
    return STOP_LOSS_AFTER


def hard_stop_scan(entry_fill_dt, expiry, strike, side, *, hold_minutes: int) -> dict | None:
    if (STOP_LOSS_BEFORE is None and STOP_LOSS_AFTER is None) or not LOOKUP_LEG_PRICES:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, strike, side)
    if not np.isfinite(entry_q["debit"]):
        return None
    start = max(
        pd.Timestamp(entry_fill_dt).floor("min"),
        pd.Timestamp.combine(day.date(), HARD_STOP_START_T),
    )
    end = pd.Timestamp(entry_fill_dt).floor("min") + pd.Timedelta(minutes=int(hold_minutes))
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["ExpiryDate"] == exp)
        & (tape["CE_PE"] == str(side).upper())
        & np.isclose(tape["StrikePrice"], float(strike))
    ].copy()
    if sub.empty:
        return None
    sub["minute"] = sub["Datetime"].dt.floor("min")
    sub = sub.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = sub.index[(sub.index >= start) & (sub.index <= end)].sort_values()
    for m in minutes:
        limit = hard_stop_limit(pd.Timestamp(m))
        if limit is None:
            continue
        hit = None
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in sub.columns:
                continue
            px = float(sub.at[m, px_col])
            if not np.isfinite(px):
                continue
            ret = capital_return(float(entry_q["debit"]), px)
            if np.isfinite(ret) and ret < float(limit):
                hit = (px, ret)
                break
        if hit is None:
            continue
        px, ret = hit
        ts = pd.Timestamp(m)
        return {
            "return_pct": ret,
            "exit_premium": px,
            "exit_spot": float(sub.at[m, "Spot_Close"]) if "Spot_Close" in sub.columns else np.nan,
            "entry_premium": float(entry_q["debit"]),
            "entry_spot": entry_q["spot"],
            "exit_clock": ts.strftime("%H:%M"),
            "exit_datetime": ts,
            "exit_reason": "stop_loss",
            "held_to_max": False,
        }
    return None


def exit_at_hold(entry_fill_dt, expiry, strike, side, feat_ret: float, *, hold_minutes: int) -> dict:
    day = pd.Timestamp(entry_fill_dt).normalize()
    exit_dt = pd.Timestamp(entry_fill_dt).floor("min") + pd.Timedelta(minutes=int(hold_minutes))
    entry_q = fill_quote(day, entry_fill_dt, expiry, strike, side) if LOOKUP_LEG_PRICES else {"debit": np.nan, "spot": np.nan}
    exit_q = fill_quote(day, exit_dt, expiry, strike, side) if LOOKUP_LEG_PRICES else {"debit": np.nan, "spot": np.nan}
    if np.isfinite(entry_q.get("debit", np.nan)) and np.isfinite(exit_q.get("debit", np.nan)):
        ret = capital_return(float(entry_q["debit"]), float(exit_q["debit"]))
        return {
            "return_pct": ret,
            "exit_premium": float(exit_q["debit"]),
            "exit_spot": exit_q.get("spot", np.nan),
            "entry_premium": float(entry_q["debit"]),
            "entry_spot": entry_q.get("spot", np.nan),
            "exit_clock": exit_dt.strftime("%H:%M"),
            "exit_datetime": exit_dt,
            "exit_reason": f"hold_{hold_minutes}m",
            "held_to_max": True,
            "feat_ret": float(feat_ret) if np.isfinite(feat_ret) else np.nan,
        }
    return {
        "return_pct": float(feat_ret) if np.isfinite(feat_ret) else np.nan,
        "exit_premium": np.nan,
        "exit_spot": np.nan,
        "entry_premium": np.nan,
        "entry_spot": np.nan,
        "exit_clock": exit_dt.strftime("%H:%M"),
        "exit_datetime": exit_dt,
        "exit_reason": f"hold_{hold_minutes}m_feat",
        "held_to_max": True,
        "feat_ret": float(feat_ret) if np.isfinite(feat_ret) else np.nan,
    }


def resolve_exit(entry_fill_dt, expiry, strike, side, feat_ret: float) -> dict:
    hard = hard_stop_scan(
        entry_fill_dt, expiry, strike, side, hold_minutes=int(HOLD_MINUTES)
    )
    if hard is not None:
        hard["feat_ret"] = float(feat_ret) if np.isfinite(feat_ret) else np.nan
        return hard
    return exit_at_hold(
        entry_fill_dt, expiry, strike, side, feat_ret, hold_minutes=int(HOLD_MINUTES)
    )


def run_andgate(
    df: pd.DataFrame,
    *,
    enabled: list[str],
    thr_by_h: dict[str, float],
    rank_mode: str = "mean_enabled",
    primary_rank_horizon: str = "15m",
    apply_stop: bool = True,
) -> pd.DataFrame:
    need_p = [f"pred_p_{h}" for h in enabled]
    miss = [c for c in need_p + [EXIT_RETURN_COL, EXIT_LABEL_COL] if c not in df.columns]
    if miss:
        raise KeyError(f"run_andgate missing cols: {miss}")

    sim = df.dropna(subset=need_p + [EXIT_RETURN_COL]).copy()
    sim["bar_time"] = sim["Datetime"].dt.time
    keep = [
        c
        for c in [
            "Datetime",
            "TradeDate",
            "bar_time",
            "side",
            "wing_k",
            "strike",
            "ExpiryDate",
            EXIT_RETURN_COL,
            EXIT_LABEL_COL,
            *need_p,
        ]
        if c in sim.columns
    ]
    sim = sim[keep].sort_values(["TradeDate", "Datetime", "side", "wing_k"])

    rows = []
    for day, gday in sim.groupby("TradeDate", sort=True):
        by_time = {t: sub for t, sub in gday.groupby("bar_time", sort=True)}
        entered = False
        for clock_t in CLOCK_TIMES:
            sig_t = signal_time_for_clock(clock_t)
            if sig_t not in by_time:
                continue
            cand = by_time[sig_t]
            m = np.ones(len(cand), dtype=bool)
            for h in enabled:
                m &= cand[f"pred_p_{h}"].to_numpy(dtype=float) >= float(thr_by_h[h])
            qual = cand.loc[m]
            if qual.empty:
                continue
            if rank_mode == "primary":
                ranks = qual[f"pred_p_{primary_rank_horizon}"].to_numpy(dtype=float)
            else:
                ranks = np.mean(
                    [qual[f"pred_p_{h}"].to_numpy(dtype=float) for h in enabled], axis=0
                )
            best_i = int(np.nanargmax(ranks))
            best_sig = qual.iloc[best_i]
            side = str(best_sig["side"])
            wing = int(best_sig["wing_k"])
            best = best_sig
            if clock_t in by_time:
                ent = by_time[clock_t]
                ent_hit = ent.loc[
                    (ent["side"].astype(str) == side) & (ent["wing_k"].astype(int) == wing)
                ]
                if not ent_hit.empty:
                    best = ent_hit.iloc[0]

            entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), clock_t)
            expiry = best_sig["ExpiryDate"] if "ExpiryDate" in best_sig.index else best.get("ExpiryDate")
            strike = float(best_sig["strike"])
            feat_ret = float(best[EXIT_RETURN_COL]) if pd.notna(best[EXIT_RETURN_COL]) else np.nan

            if apply_stop and LOOKUP_LEG_PRICES and pd.notna(expiry):
                ex = resolve_exit(entry_fill_dt, expiry, strike, side, feat_ret)
            else:
                ex = {
                    "return_pct": feat_ret,
                    "exit_premium": np.nan,
                    "exit_spot": np.nan,
                    "entry_premium": np.nan,
                    "entry_spot": np.nan,
                    "exit_clock": (
                        entry_fill_dt + pd.Timedelta(minutes=int(HOLD_MINUTES))
                    ).strftime("%H:%M"),
                    "exit_datetime": entry_fill_dt + pd.Timedelta(minutes=int(HOLD_MINUTES)),
                    "exit_reason": f"hold_{HOLD_MINUTES}m_feat",
                    "held_to_max": True,
                    "feat_ret": feat_ret,
                }

            y_feat = int(best[EXIT_LABEL_COL]) if pd.notna(best[EXIT_LABEL_COL]) else np.nan
            booked = float(ex["return_pct"]) if np.isfinite(ex.get("return_pct", np.nan)) else np.nan
            y_booked = int(booked > float(POS_THRESHOLD)) if np.isfinite(booked) else np.nan

            row = {
                "TradeDate": pd.Timestamp(day).normalize(),
                "year": int(pd.Timestamp(day).year),
                "weekday": pd.Timestamp(day).day_name(),
                "entry_clock": clock_t.strftime("%H:%M"),
                "signal_bar": sig_t.strftime("%H:%M"),
                "side": side,
                "wing_k": wing,
                "strike": strike,
                "rank_score": float(ranks[best_i]),
                "exit_clock": ex.get("exit_clock"),
                "exit_reason": ex.get("exit_reason"),
                "held_to_max": bool(ex.get("held_to_max", False)),
                "exit_return_pct": booked,
                "feat_15m_ret": ex.get("feat_ret", feat_ret),
                "y_pos_15m": y_feat,
                "y_booked": y_booked,
                "entry_premium": ex.get("entry_premium", np.nan),
                "exit_premium": ex.get("exit_premium", np.nan),
                "ExpiryDate": str(pd.Timestamp(expiry).date()) if pd.notna(expiry) else None,
                "enabled_models": ",".join(enabled),
            }
            for h in enabled:
                row[f"pred_p_{h}"] = float(best_sig[f"pred_p_{h}"])
                row[f"thr_{h}"] = float(thr_by_h[h])
            rows.append(row)
            entered = True
            break
        if not entered:
            blank = {
                "TradeDate": pd.Timestamp(day).normalize(),
                "year": int(pd.Timestamp(day).year),
                "weekday": pd.Timestamp(day).day_name(),
                "entry_clock": None,
                "signal_bar": None,
                "side": None,
                "wing_k": np.nan,
                "strike": np.nan,
                "rank_score": np.nan,
                "exit_clock": None,
                "exit_reason": None,
                "held_to_max": False,
                "exit_return_pct": np.nan,
                "feat_15m_ret": np.nan,
                "y_pos_15m": np.nan,
                "y_booked": np.nan,
                "entry_premium": np.nan,
                "exit_premium": np.nan,
                "ExpiryDate": None,
                "enabled_models": ",".join(enabled),
            }
            for h in enabled:
                blank[f"pred_p_{h}"] = np.nan
                blank[f"thr_{h}"] = float(thr_by_h[h])
            rows.append(blank)
    return pd.DataFrame(rows)


def summarize_book(entry_log: pd.DataFrame, *, n_session_days: int | None = None) -> dict:
    taken = entry_log.dropna(subset=["entry_clock"]).copy()
    if n_session_days is None:
        n_session_days = int(entry_log["TradeDate"].nunique())
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    pts = ret_to_points(ret)
    n_stop = int((taken["exit_reason"] == "stop_loss").sum()) if "exit_reason" in taken.columns else 0
    return {
        "n_session_days": int(n_session_days),
        "n_trade_days": int(len(taken)),
        "n_skip_days": int(entry_log["entry_clock"].isna().sum()),
        "n_stop_loss": n_stop,
        "stop_rate": float(n_stop / max(len(taken), 1)),
        "trade_rate": float(len(taken) / max(n_session_days, 1)),
        "winrate": float(pd.to_numeric(taken["y_booked"], errors="coerce").mean()) if len(taken) else np.nan,
        "sum_ret_pct": float(ret.sum()) if len(taken) else 0.0,
        "mean_ret_pct": float(ret.mean()) if len(taken) else np.nan,
        "median_ret_pct": float(ret.median()) if len(taken) else np.nan,
        "points_per_trade": float(pts.mean()) if len(taken) else np.nan,
        "sum_points": float(pts.sum()) if len(taken) else 0.0,
    }


print("AND-gate + hard-stop / 15m exit ready")'''
    )
)

cells.append(md("## Baseline backtest (W4 knobs + stop)"))

cells.append(
    code(
        '''thr_baseline = {h: float(ENTRY_PROB_THR_BY_HORIZON[h]) for h in enabled_baseline}
print("[AND gate] enabled:", enabled_baseline)
print("[AND gate] thr:", thr_baseline)
print(f"[AND gate] rank={RANK_MODE} primary={PRIMARY_RANK_HORIZON}")
print(f"[AND gate] hold={HOLD_MINUTES}m stop=<{STOP_LOSS_BEFORE}/{STOP_LOSS_AFTER}")

clear_leg_cache()
t0 = perf_counter()
and_entry_log = run_andgate(
    scored_ok,
    enabled=enabled_baseline,
    thr_by_h=thr_baseline,
    rank_mode=RANK_MODE,
    primary_rank_horizon=PRIMARY_RANK_HORIZON,
    apply_stop=True,
)
print(f"Simulated in {perf_counter()-t0:.1f}s")

base_summary = summarize_book(and_entry_log)
display(Markdown("### Baseline summary"))
display(pd.Series(base_summary).to_frame("value"))

taken = and_entry_log.dropna(subset=["entry_clock"])
display(Markdown(f"### Entry log (taken={len(taken)} / {len(and_entry_log)})"))
if len(taken) and "exit_reason" in taken.columns:
    display(taken["exit_reason"].value_counts().rename("n").to_frame())
display(and_entry_log.head(20))

if len(taken):
    by_year = (
        taken.groupby("year")
        .agg(
            n=("TradeDate", "size"),
            winrate=("y_booked", "mean"),
            sum_ret=("exit_return_pct", "sum"),
            mean_ret=("exit_return_pct", "mean"),
            n_stop=("exit_reason", lambda s: int((s == "stop_loss").sum())),
            ppt=("exit_return_pct", lambda s: float(ret_to_points(s).mean())),
        )
        .reset_index()
    )
    sess = and_entry_log.groupby("year")["TradeDate"].nunique().rename("n_session")
    by_year = by_year.merge(sess, on="year", how="left")
    by_year["trade_rate"] = by_year["n"] / by_year["n_session"]
    display(Markdown("### By year"))
    display(by_year)
    display(
        taken.groupby("side").agg(
            n=("side", "size"),
            mean_ret=("exit_return_pct", "mean"),
            sum_ret=("exit_return_pct", "sum"),
            winrate=("y_booked", "mean"),
        )
    )

tag = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
bt_out = OUT_DIR / f"baseline_{tag}"
bt_out.mkdir(parents=True, exist_ok=True)
and_entry_log.to_csv(bt_out / "andgate_entry_lag1.csv", index=False)
meta = {
    "use_model_by_horizon": USE_MODEL_BY_HORIZON,
    "enabled": enabled_baseline,
    "entry_prob_thr_by_horizon": thr_baseline,
    "rank_mode": RANK_MODE,
    "primary_rank_horizon": PRIMARY_RANK_HORIZON,
    "exit_return_col": EXIT_RETURN_COL,
    "hold_minutes": int(HOLD_MINUTES),
    "stop_loss_before": STOP_LOSS_BEFORE,
    "stop_loss_after": STOP_LOSS_AFTER,
    "lookup_leg_prices": LOOKUP_LEG_PRICES,
    "entry_clock_start": ENTRY_CLOCK_START.strftime("%H:%M"),
    "entry_clock_end": ENTRY_CLOCK_END.strftime("%H:%M"),
    "bt_start": str(BT_START.date()),
    "bt_end": str(BT_END.date()),
    "model_group": MODEL_GROUP,
    **base_summary,
}
(bt_out / "andgate_meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
if len(taken):
    by_year.to_csv(bt_out / "by_year.csv", index=False)
print("Saved", bt_out)'''
    )
)

cells.append(
    md(
        """## Optimize — entry thr × stop loss (15m exit)

Stage1: common thr × rank on **feature** `return_15m_pct` (fast).  
Stage2: top seeds × stop grid with **tape** capital PnL + hard stop."""
    )
)

cells.append(
    code(
        '''sweep_horizons_needed = sorted({h for hs in SWEEP_HORIZON_SETS for h in hs})
need_score = [h for h in sweep_horizons_needed if f"pred_p_{h}" not in scored.columns or scored[f"pred_p_{h}"].isna().all()]
if need_score:
    print("Scoring extra horizons for sweep:", need_score)
    scored = score_rolling(scored, need_score)

scored_sweep_base = scored.loc[scored[EXIT_RETURN_COL].notna()].copy()


def config_frame(enabled: list[str]) -> pd.DataFrame:
    cols = [f"pred_p_{h}" for h in enabled]
    m = scored_sweep_base[cols].notna().all(axis=1)
    return scored_sweep_base.loc[m].copy()


def year_return_map(entry_log: pd.DataFrame) -> dict[str, float]:
    taken = entry_log.dropna(subset=["entry_clock"]).copy()
    out = {f"ret_{y}": 0.0 for y in RUN_YEARS}
    if taken.empty:
        out["min_year_ret"] = float("nan")
        return out
    g = (
        taken.assign(_ret=pd.to_numeric(taken["exit_return_pct"], errors="coerce"))
        .groupby("year")["_ret"]
        .sum()
    )
    for y in RUN_YEARS:
        out[f"ret_{y}"] = float(g.get(y, 0.0) or 0.0)
    yrs_present = [out[f"ret_{y}"] for y in RUN_YEARS]
    out["min_year_ret"] = float(min(yrs_present)) if yrs_present else float("nan")
    return out


def eval_config(
    *,
    enabled: list[str],
    thr: float,
    rmode: str,
    stop_loss,
    apply_stop: bool,
    frame: pd.DataFrame,
) -> dict:
    global STOP_LOSS_BEFORE, STOP_LOSS_AFTER
    thr_map = {h: float(thr) for h in enabled}
    old_b, old_a = STOP_LOSS_BEFORE, STOP_LOSS_AFTER
    try:
        # apply_stop=True uses tape (hold and optional hard stop). stop_loss=None disables hard stop.
        STOP_LOSS_BEFORE = stop_loss if apply_stop else old_b
        STOP_LOSS_AFTER = stop_loss if apply_stop else old_a
        log = run_andgate(
            frame,
            enabled=enabled,
            thr_by_h=thr_map,
            rank_mode=rmode,
            primary_rank_horizon=PRIMARY_RANK_HORIZON,
            apply_stop=bool(apply_stop and LOOKUP_LEG_PRICES),
        )
    finally:
        STOP_LOSS_BEFORE, STOP_LOSS_AFTER = old_b, old_a
    summ = summarize_book(log)
    ymap = year_return_map(log)
    row = {
        "enabled": ",".join(enabled),
        "common_thr": float(thr),
        "rank_mode": rmode,
        "stop_loss": (None if stop_loss is None else float(stop_loss)),
        "apply_stop": bool(apply_stop),
        "n_session_days": summ["n_session_days"],
        "n_trade_days": summ["n_trade_days"],
        "n_stop_loss": summ.get("n_stop_loss", 0),
        "trade_rate": summ["trade_rate"],
        "winrate": summ["winrate"],
        "sum_ret_pct": summ["sum_ret_pct"],
        "mean_ret_pct": summ["mean_ret_pct"],
        "points_per_trade": summ["points_per_trade"],
        "sum_points": summ["sum_points"],
        **ymap,
    }
    row["score"] = (
        float(row["sum_ret_pct"])
        + float(W_RET_2026) * float(row.get("ret_2026", 0.0))
        + float(W_MIN_YEAR) * float(row["min_year_ret"] if np.isfinite(row["min_year_ret"]) else 0.0)
    )
    return row


def is_feasible(df: pd.DataFrame) -> pd.Series:
    return (
        (df["points_per_trade"] >= float(MIN_PPT))
        & (df["winrate"] >= float(MIN_WINRATE))
        & (df["trade_rate"] >= float(MIN_TRADE_RATE))
        & (df["trade_rate"] <= float(MAX_TRADE_RATE))
        & (df["n_trade_days"] >= 20)
    )


sweep_rows_s1: list[dict] = []
sweep_rows: list[dict] = []

if RUN_SWEEP:
    enabled = list(SWEEP_HORIZON_SETS[0])
    frame = config_frame(enabled)
    print(
        f"Gate={enabled} | days={frame['TradeDate'].nunique()} | "
        f"thr={SWEEP_COMMON_THR} | stops={SWEEP_STOP_LOSS}"
    )

    stage1 = list(itertools.product(SWEEP_COMMON_THR, SWEEP_RANK_MODES))
    print(f"Stage1 configs: {len(stage1)} (feat 15m, no tape)")
    t1 = perf_counter()
    for i, (thr, rmode) in enumerate(stage1):
        if rmode == "primary" and PRIMARY_RANK_HORIZON not in enabled:
            continue
        row = eval_config(
            enabled=enabled,
            thr=thr,
            rmode=rmode,
            stop_loss=None,
            apply_stop=False,
            frame=frame,
        )
        row["stage"] = 1
        sweep_rows_s1.append(row)
        if (i + 1) % 10 == 0:
            print(f"  stage1 {i+1}/{len(stage1)}")
    print(f"Stage1 done in {(perf_counter()-t1)/60:.1f} min")

    s1 = pd.DataFrame(sweep_rows_s1)
    if len(s1):
        s1 = s1.sort_values(
            ["score", "sum_ret_pct", "ret_2026", "points_per_trade"],
            ascending=[False, False, False, False],
        ).reset_index(drop=True)
        display(Markdown("### Stage1 (feat 15m, no stop) — top 15"))
        display(
            s1[
                [
                    "common_thr",
                    "rank_mode",
                    "n_trade_days",
                    "trade_rate",
                    "winrate",
                    "points_per_trade",
                    "sum_ret_pct",
                    "ret_2026",
                    "min_year_ret",
                    "score",
                ]
            ].head(15)
        )
        s1_ok = s1.loc[is_feasible(s1)]
        seeds = (s1_ok if len(s1_ok) else s1).head(int(SWEEP_STAGE1_TOP_K))
        print(f"Stage2 seeds: {len(seeds)} (from {'feasible' if len(s1_ok) else 'unconstrained'} stage1)")
    else:
        seeds = pd.DataFrame()

    if len(seeds):
        clear_leg_cache()
        stage2 = []
        for _, seed in seeds.iterrows():
            for sl in SWEEP_STOP_LOSS:
                stage2.append((float(seed["common_thr"]), str(seed["rank_mode"]), sl))
        print(f"Stage2 configs: {len(stage2)} (tape stop + 15m)")
        t2 = perf_counter()
        for i, (thr, rmode, sl) in enumerate(stage2):
            row = eval_config(
                enabled=enabled,
                thr=thr,
                rmode=rmode,
                stop_loss=sl,
                apply_stop=True,
                frame=frame,
            )
            row["stage"] = 2
            sweep_rows.append(row)
            if (i + 1) % 5 == 0 or i == 0:
                print(
                    f"  stage2 {i+1}/{len(stage2)} thr={thr:.2f} rank={rmode} sl={sl} "
                    f"sum={row['sum_ret_pct']:+.1f} 2026={row['ret_2026']:+.1f} ppt={row['points_per_trade']:.1f}"
                )
        print(f"Stage2 done in {(perf_counter()-t2)/60:.1f} min")

sweep_df = pd.DataFrame(sweep_rows)
s1_path = OUT_DIR / "andgate_param_sweep_stage1_feat15m.csv"
if sweep_rows_s1:
    pd.DataFrame(sweep_rows_s1).to_csv(s1_path, index=False)
    print("Saved", s1_path)

if len(sweep_df):
    year_cols = [f"ret_{y}" for y in RUN_YEARS]
    show_cols = [
        "common_thr",
        "rank_mode",
        "stop_loss",
        "n_trade_days",
        "n_stop_loss",
        "trade_rate",
        "winrate",
        "points_per_trade",
        "sum_ret_pct",
        *year_cols,
        "min_year_ret",
        "score",
    ]
    sweep_df = sweep_df.sort_values(
        ["score", "sum_ret_pct", "ret_2026", "points_per_trade"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    sweep_path = OUT_DIR / "andgate_param_sweep.csv"
    sweep_df.to_csv(sweep_path, index=False)
    print("Saved", sweep_path)

    display(Markdown("### Stage2 leaderboard — top 20"))
    display(sweep_df[show_cols].head(20))

    display(Markdown("### Top 10 by overall sum_ret (PPT floor)"))
    by_sum = sweep_df.loc[sweep_df["points_per_trade"] >= float(MIN_PPT)].sort_values(
        "sum_ret_pct", ascending=False
    )
    display(by_sum[show_cols].head(10) if len(by_sum) else Markdown("_none clear PPT floor_"))

    display(Markdown("### Top 10 by 2026 (PPT floor)"))
    by_26 = sweep_df.loc[sweep_df["points_per_trade"] >= float(MIN_PPT)].sort_values(
        "ret_2026", ascending=False
    )
    display(by_26[show_cols].head(10) if len(by_26) else Markdown("_none clear PPT floor_"))

    feasible = sweep_df.loc[is_feasible(sweep_df)].copy()
    feas_nn = feasible.loc[feasible["ret_2026"] >= float(MIN_RET_2026)]
    pick_from = feas_nn if len(feas_nn) else feasible
    display(
        Markdown(
            f"### Feasible (ppt≥{MIN_PPT}, wr≥{MIN_WINRATE}, "
            f"tr∈[{MIN_TRADE_RATE},{MAX_TRADE_RATE}]) — top 15"
        )
    )
    if len(pick_from):
        pick_from = pick_from.sort_values(
            ["score", "sum_ret_pct", "ret_2026"], ascending=False
        ).reset_index(drop=True)
        display(pick_from[show_cols].head(15))
        best = pick_from.iloc[0].to_dict()
        if best.get("stop_loss") is not None and isinstance(best["stop_loss"], float) and np.isnan(best["stop_loss"]):
            best["stop_loss"] = None
        (OUT_DIR / "andgate_best_feasible.json").write_text(
            json.dumps(best, indent=2, default=str), encoding="utf-8"
        )
        print("Best feasible:", {k: best[k] for k in show_cols if k in best})
    else:
        display(Markdown("_no feasible rows — loosen MIN_PPT / trade_rate_"))
        best = sweep_df.iloc[0].to_dict()
        (OUT_DIR / "andgate_best_unconstrained.json").write_text(
            json.dumps(best, indent=2, default=str), encoding="utf-8"
        )
        print("Best unconstrained saved")
else:
    print("Sweep empty or RUN_SWEEP=False")'''
    )
)

cells.append(md("## Re-run best (chosen thr + stop, 15m exit)"))

cells.append(
    code(
        '''best_path = OUT_DIR / "andgate_best_feasible.json"
if not best_path.exists():
    best_path = OUT_DIR / "andgate_best_unconstrained.json"

if best_path.exists():
    best = json.loads(best_path.read_text(encoding="utf-8"))
    enabled_best = [h.strip() for h in str(best["enabled"]).split(",") if h.strip()]
    thr_best = {h: float(best["common_thr"]) for h in enabled_best}
    rmode_best = str(best["rank_mode"])
    sl = best.get("stop_loss")
    sl = None if sl is None or (isinstance(sl, float) and np.isnan(sl)) else float(sl)

    print("Re-run best:", best_path.name)
    print("  enabled=", enabled_best, "thr=", thr_best, "rank=", rmode_best, "stop=", sl)

    global STOP_LOSS_BEFORE, STOP_LOSS_AFTER
    old_b, old_a = STOP_LOSS_BEFORE, STOP_LOSS_AFTER
    STOP_LOSS_BEFORE = sl
    STOP_LOSS_AFTER = sl
    clear_leg_cache()
    frame = config_frame(enabled_best)
    try:
        best_log = run_andgate(
            frame,
            enabled=enabled_best,
            thr_by_h=thr_best,
            rank_mode=rmode_best,
            primary_rank_horizon=PRIMARY_RANK_HORIZON,
            apply_stop=True,
        )
    finally:
        STOP_LOSS_BEFORE, STOP_LOSS_AFTER = old_b, old_a

    summ = summarize_book(best_log)
    display(Markdown("### Best re-run summary"))
    display(pd.Series(summ).to_frame("value"))
    taken_b = best_log.dropna(subset=["entry_clock"])
    if len(taken_b):
        display(taken_b["exit_reason"].value_counts().rename("n").to_frame())
        by_y = (
            taken_b.groupby("year")
            .agg(
                n=("TradeDate", "size"),
                winrate=("y_booked", "mean"),
                sum_ret=("exit_return_pct", "sum"),
                ppt=("exit_return_pct", lambda s: float(ret_to_points(s).mean())),
                n_stop=("exit_reason", lambda s: int((s == "stop_loss").sum())),
            )
            .reset_index()
        )
        display(by_y)

    tag = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    out_b = OUT_DIR / f"best_{tag}"
    out_b.mkdir(parents=True, exist_ok=True)
    best_log.to_csv(out_b / "andgate_entry_lag1.csv", index=False)
    (out_b / "chosen.json").write_text(json.dumps(best, indent=2, default=str), encoding="utf-8")
    (out_b / "summary.json").write_text(json.dumps(summ, indent=2, default=str), encoding="utf-8")
    print("Saved", out_b)
else:
    print("No best json yet — run sweep first")'''
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}

OUT.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("Wrote", OUT)
print("cells", len(cells))

