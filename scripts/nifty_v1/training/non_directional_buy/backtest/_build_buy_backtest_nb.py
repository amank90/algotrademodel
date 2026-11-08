"""Build buy-strangle dual-horizon rolling backtest notebook."""
from __future__ import annotations

import json
from pathlib import Path

OUT = Path(__file__).with_name(
    "backtest_buy_strangle_0945_1200_30m_1h_rolling_rec075_sl1pct.ipynb"
)


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


cells = []

cells.append(
    md(
        """# Backtest — buy strangle · rolling 30m + 1h · thr=0.75 · SL=1%

Long CE+PE (debit). Uses weekly OOT models from rolling train:

| Horizon | Model group | Hold |
|---------|-------------|------|
| `30m` | `buy_strangle_binary_lean_0945_1200_15m_30m_rolling` | **30 min** |
| `1h` | `buy_strangle_binary_lean_0945_1200_15m_1h_rolling` | **60 min** |

### Rules
1. Entry clock **09:46 → 12:00** (**lag-1**: signal at t−1).
2. Enter when `pred_p_pos ≥ ENTRY_PROB_THR` (default **0.75**); among wings that clear thr, pick **max** prob.
3. Once per day. If **both** 30m and 1h clear at the **same** clock minute → prefer `CLASH_PREFER_HORIZON` (default **`1h`**, tunable).
4. Exit at hold end, or earlier on **hard SL** when premium return % < `STOP_LOSS_PCT` (default **−1.0**).
5. **No** recovery model, **no** trend gate / trend exit.

Premium return % = `(exit_debit − entry_debit) / entry_debit × 100` (same as target labels).

Outputs under `data/backtests/v1/nifty/...`: `trades_all.csv`, `trades_{year}.csv`, `by_year.csv`, `by_month.csv`, `by_week.csv`, `by_horizon.csv`, `trade_sheet.csv`, `summary.csv`, `config.json`.
"""
    )
)

cells.append(
    code(
        """from __future__ import annotations

import gc
import json
import pickle
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from IPython.display import Markdown, display
"""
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
RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_buy_strangle_pnl_0945_1200_lean_15m"
TARGET_DIR = NIFTY_DIR / "target_variable_buy_strangle_pnl_30m_1h_2h_0945_1200"

MODEL_GROUP_BY_HORIZON = {
    "30m": "buy_strangle_binary_lean_0945_1200_15m_30m_rolling",
    "1h": "buy_strangle_binary_lean_0945_1200_15m_1h_rolling",
}
MODEL_DIR_BY_HORIZON = {
    k: REPO_DIR / "data" / "models" / "v1" / "nifty" / g
    for k, g in MODEL_GROUP_BY_HORIZON.items()
}

# --- knobs ---
ENTRY_PROB_THR = 0.75
STOP_LOSS_PCT = -1.0  # premium return %; None to disable hard SL
HOLD_MINUTES = {"30m": 30, "1h": 60}
HORIZON_ORDER = ["30m", "1h"]  # scan order when building candidates
CLASH_PREFER_HORIZON = "1h"  # when both clear at same clock minute
ENTRY_CLOCK_START = "09:46"
ENTRY_CLOCK_END = "12:00"
RUN_YEARS = [2022, 2023, 2024, 2025, 2026]
NEAREST_ONLY = True
EXCLUDE_WINGS: list[int] = []
LOOKUP_LEG_PRICES = True
# Check open then close within each minute (same as sell hard-SL notebooks)
HARD_SL_CHECK_OPEN = True

LOT_SIZE = 65
SLIP_ENTRY = 0.05 / 100.0  # buy: pay more
SLIP_EXIT = 0.05 / 100.0  # sell legs: receive less
SESSION_EOD_T = dt_time(15, 15)
PRED_COL = "pred_p_pos"
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
COMBINE_STEM = "NIFTY_COMBINED_BUY_STRANGLE_0945_1200"
TARGET_STEM = "NIFTY_TARGET_BUY_STRANGLE_PNL_30M_1H_2H_0945_1200"
ENTRY_INTERVAL_MIN = 1

OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "buy_strangle_0945_1200_30m_1h_rolling_rec075_sl1pct"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

assert CLASH_PREFER_HORIZON in HOLD_MINUTES
assert set(HOLD_MINUTES) == set(MODEL_DIR_BY_HORIZON)

print("Repo:", REPO_DIR)
print("Combine:", COMBINE_DIR)
print("Target:", TARGET_DIR)
for k, d in MODEL_DIR_BY_HORIZON.items():
    print(f"  model {k}: {d}")
print(
    f"Entry thr p>={ENTRY_PROB_THR:.2f} clock {ENTRY_CLOCK_START}-{ENTRY_CLOCK_END} | "
    f"SL={STOP_LOSS_PCT} | hold={HOLD_MINUTES} | clash_prefer={CLASH_PREFER_HORIZON}"
)
print("Years:", RUN_YEARS)
print("Out:", OUT_DIR)
'''
    )
)

cells.append(md("## Models, weeks"))

cells.append(
    code(
        '''def load_bundle(week_dir: Path) -> dict:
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
    """Weeks that have *both* horizon models."""
    sets = {}
    for key, model_dir in MODEL_DIR_BY_HORIZON.items():
        sets[key] = {
            p.name
            for p in model_dir.iterdir()
            if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists()
        }
    common = sorted(set.intersection(*sets.values())) if sets else []
    if not common:
        raise FileNotFoundError("No overlapping OOT weeks with both 30m and 1h models")
    mondays = pd.to_datetime(common)
    weeks = pd.DataFrame({"monday": mondays, "oot_monday": common})
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks["year"] = weeks["monday"].dt.year
    return weeks.reset_index(drop=True)


def parse_run_years(weeks: pd.DataFrame) -> list[int]:
    if RUN_YEARS is None:
        return sorted(int(y) for y in weeks["year"].unique())
    if isinstance(RUN_YEARS, (int, np.integer)):
        return [int(RUN_YEARS)]
    return [int(y) for y in RUN_YEARS]


weeks_all = list_oot_weeks()
run_years = parse_run_years(weeks_all)
weeks = weeks_all.loc[weeks_all["year"].isin(run_years)].reset_index(drop=True)
print(
    f"OOT weeks with both models: {len(weeks_all)} total | "
    f"in RUN_YEARS: {len(weeks)} | {weeks.iloc[0]['oot_monday']} -> {weeks.iloc[-1]['oot_monday']}"
)
print("Years to run:", run_years)
'''
    )
)

cells.append(md("## Load combine + target (quarter cache)"))

cells.append(
    code(
        '''def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def quarters_spanning(start, end) -> list[tuple[int, int]]:
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    y, q = year_quarter(start)
    ye, qe = year_quarter(end)
    while (y < ye) or (y == ye and q <= qe):
        out.append((y, q))
        q += 1
        if q == 5:
            q, y = 1, y + 1
    return out


def _names(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["pe_strike"] = df["pe_strike"].astype("float64")
    df["ce_strike"] = df["ce_strike"].astype("float64")
    return df


TARGET_KEEP = [
    "premium_pnl_30m_pct",
    "premium_pnl_1h_pct",
    "entry_debit",
    "pe_entry",
    "ce_entry",
]


def load_entry_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame | None:
    cp = COMBINE_DIR / f"{COMBINE_STEM}_{year}_Q{quarter}_{ENTRY_INTERVAL_MIN}m.parquet"
    tp = TARGET_DIR / f"{TARGET_STEM}_{year}_Q{quarter}_{ENTRY_INTERVAL_MIN}m.parquet"
    if not cp.exists() or not tp.exists():
        print(f"  skip {year} Q{quarter}")
        return None
    names = _names(cp)
    base_cols = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate", "wing_k", "is_nearest_expiry", "Spot_Close"]
    cols = [c for c in dict.fromkeys([*base_cols, *features]) if c in names]
    feat = _as_keys(pd.read_parquet(cp, columns=cols))
    if NEAREST_ONLY and "is_nearest_expiry" in feat.columns:
        feat = feat.loc[feat["is_nearest_expiry"].fillna(0).astype(int) == 1]
    if "is_nearest_expiry" in feat.columns:
        feat = feat.drop(columns=["is_nearest_expiry"])
    tnames = _names(tp)
    tcols = [c for c in dict.fromkeys([*JOIN_KEYS, *TARGET_KEEP]) if c in tnames]
    tgt = _as_keys(pd.read_parquet(tp, columns=tcols)).drop_duplicates(JOIN_KEYS, keep="last")
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    del feat, tgt
    m = m.dropna(subset=["premium_pnl_30m_pct", "premium_pnl_1h_pct"], how="all")
    m["TradeDate"] = m["Datetime"].dt.normalize()
    if "wing_k" in m.columns:
        m["wing_k"] = pd.to_numeric(m["wing_k"], errors="coerce")
    num = [c for c in features if c != "day_of_week" and c in m.columns]
    if num:
        m[num] = m[num].apply(pd.to_numeric, errors="coerce").astype("float32")
    print(f"  buy {year} Q{quarter}: {len(m):,} rows")
    gc.collect()
    return m.reset_index(drop=True)


class QuarterCache:
    def __init__(self, loader):
        self.loader = loader
        self.cache: dict[tuple[int, int], pd.DataFrame] = {}
        self.features: list[str] | None = None

    def clear(self) -> None:
        self.cache.clear()
        gc.collect()

    def rows_between(self, start, end) -> pd.DataFrame:
        start = pd.Timestamp(start).normalize()
        end = pd.Timestamp(end).normalize()
        need = quarters_spanning(start, end)
        need_set = set(need)
        for key in list(self.cache):
            if key not in need_set:
                del self.cache[key]
        gc.collect()
        parts = []
        for y, q in need:
            if (y, q) not in self.cache:
                loaded = self.loader(y, q, self.features or [])
                if loaded is None:
                    continue
                self.cache[(y, q)] = loaded
            part = self.cache[(y, q)]
            mask = (part["TradeDate"] >= start) & (part["TradeDate"] <= end)
            if bool(mask.any()):
                parts.append(part.loc[mask])
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)


entry_cache = QuarterCache(load_entry_quarter)
'''
    )
)

cells.append(md("## Entry pick (dual horizon + clash) · hold / hard SL on debit path"))

cells.append(
    code(
        '''def signal_time_for_clock(clock_t: dt_time) -> dt_time:
    base = pd.Timestamp.combine(pd.Timestamp("1990-01-01").date(), clock_t)
    return (base - pd.Timedelta(minutes=1)).time()


_entry_start = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_START}")
_entry_end = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_END}")
if _entry_end < _entry_start:
    raise ValueError(f"ENTRY_CLOCK_END {ENTRY_CLOCK_END} before ENTRY_CLOCK_START {ENTRY_CLOCK_START}")
CLOCK_TIMES = [t.time() for t in pd.date_range(_entry_start, _entry_end, freq="1min")]
print(
    f"Entry clocks: {CLOCK_TIMES[0].strftime('%H:%M')} -> {CLOCK_TIMES[-1].strftime('%H:%M')} "
    f"({len(CLOCK_TIMES)} minutes)"
)


def first_entry_dual(day_rows: pd.DataFrame) -> dict | None:
    """First clock with any horizon clear; same-minute clash -> CLASH_PREFER_HORIZON."""
    day_rows = day_rows.copy()
    day_rows["bar_time"] = day_rows["Datetime"].dt.time
    excluded = {int(w) for w in EXCLUDE_WINGS}
    if excluded and "wing_k" in day_rows.columns:
        wing = pd.to_numeric(day_rows["wing_k"], errors="coerce")
        day_rows = day_rows.loc[~wing.isin(excluded)]
    by_time = {t: sub for t, sub in day_rows.groupby("bar_time", sort=True)}

    for clock_t in CLOCK_TIMES:
        sig_t = signal_time_for_clock(clock_t)
        cand = by_time.get(sig_t)
        if cand is None or cand.empty:
            continue
        picked: dict[str, pd.Series] = {}
        for h in HORIZON_ORDER:
            pcol = f"{PRED_COL}_{h}"
            if pcol not in cand.columns:
                continue
            qual = cand.loc[cand[pcol] >= float(ENTRY_PROB_THR)]
            if qual.empty:
                continue
            picked[h] = qual.loc[qual[pcol].idxmax()]
        if not picked:
            continue
        if len(picked) == 1:
            horizon = next(iter(picked))
            clash = False
        else:
            horizon = CLASH_PREFER_HORIZON if CLASH_PREFER_HORIZON in picked else sorted(picked)[0]
            clash = True
        best = picked[horizon]
        pcol = f"{PRED_COL}_{horizon}"
        wing = int(best["wing_k"])
        # structure / debit from entry clock bar when available
        fill_row = best
        if clock_t in by_time:
            ent = by_time[clock_t]
            ent_wing = ent.loc[ent["wing_k"].astype(int) == wing]
            if not ent_wing.empty:
                fill_row = ent_wing.iloc[0]
        ret_col = f"premium_pnl_{horizon}_pct"
        return {
            "horizon": horizon,
            "hold_minutes": int(HOLD_MINUTES[horizon]),
            "clash_same_minute": clash,
            "clash_prefer": CLASH_PREFER_HORIZON if clash else None,
            "alt_horizons": ",".join(sorted(picked)) if clash else "",
            "entry_clock": clock_t.strftime("%H:%M"),
            "signal_bar": sig_t.strftime("%H:%M"),
            "wing_k": wing,
            "entry_prob": float(best[pcol]),
            "pe_strike": float(fill_row["pe_strike"]),
            "ce_strike": float(fill_row["ce_strike"]),
            "ExpiryDate": pd.Timestamp(fill_row["ExpiryDate"]).normalize(),
            "signal_premium_pnl_pct": float(fill_row[ret_col])
            if ret_col in fill_row.index and pd.notna(fill_row[ret_col])
            else np.nan,
            "target_entry_debit": float(fill_row["entry_debit"])
            if "entry_debit" in fill_row.index and pd.notna(fill_row["entry_debit"])
            else np.nan,
            "Spot_Close": float(fill_row["Spot_Close"])
            if "Spot_Close" in fill_row.index and pd.notna(fill_row["Spot_Close"])
            else np.nan,
        }
    return None
'''
    )
)

cells.append(md("## Option tape · buy debit return · hold / stop_loss exit"))

cells.append(
    code(
        '''def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def clear_leg_cache() -> None:
    _LEG_CACHE.clear()
    gc.collect()


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(pd.Timestamp(day).year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
    if raw.empty:
        return empty
    raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["StrikePrice"] = raw["StrikePrice"].astype("float64")
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    raw["Option_Open"] = pd.to_numeric(raw["Option_Open"], errors="coerce")
    return raw.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    fp = option_path(int(day.year))
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    if not fp.exists():
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need - have)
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
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        tape = tape.loc[tape["StrikePrice"].round().astype(int).isin(strike_ints)]
    if len(tape):
        tape["Datetime"] = pd.to_datetime(tape["Datetime"])
        tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
        tape["StrikePrice"] = tape["StrikePrice"].astype("float64")
        tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
        opens = _load_option_open(day, strike_ints) if HARD_SL_CHECK_OPEN else pd.DataFrame()
        if len(opens):
            tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left")
        else:
            tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    _LEG_CACHE[day] = tape
    return tape


def leg_quote(day, when, expiry, strike, side: str) -> tuple[float, float]:
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return float("nan"), float("nan")
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["CE_PE"] == side)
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


def fill_quote(day, when, expiry, pe_strike, ce_strike) -> dict:
    pe, spot_pe = leg_quote(day, when, expiry, pe_strike, "PE")
    ce, spot_ce = leg_quote(day, when, expiry, ce_strike, "CE")
    debit_raw = pe + ce if np.isfinite(pe) and np.isfinite(ce) else float("nan")
    spot = spot_pe if np.isfinite(spot_pe) else spot_ce
    return {"pe": pe, "ce": ce, "debit_raw": debit_raw, "spot": spot}


def entry_debit_from_raw(raw: float) -> float:
    if not np.isfinite(raw) or raw <= 0:
        return float("nan")
    return float(raw) * (1.0 + SLIP_ENTRY)


def exit_debit_from_raw(raw: float) -> float:
    if not np.isfinite(raw) or raw <= 0:
        return float("nan")
    return float(raw) * (1.0 - SLIP_EXIT)


def premium_return_pct(entry_debit: float, exit_debit: float) -> float:
    if not np.isfinite(entry_debit) or not np.isfinite(exit_debit) or entry_debit <= 0:
        return float("nan")
    return float((exit_debit - entry_debit) / entry_debit * 100.0)


def _book_from_quotes(entry_q: dict, exit_q: dict, fallback_ret: float) -> dict:
    e_deb = entry_debit_from_raw(entry_q["debit_raw"])
    x_deb = exit_debit_from_raw(exit_q["debit_raw"])
    ret = premium_return_pct(e_deb, x_deb)
    if not np.isfinite(ret):
        ret = float(fallback_ret) if np.isfinite(fallback_ret) else float("nan")
    points = (x_deb - e_deb) if np.isfinite(e_deb) and np.isfinite(x_deb) else float("nan")
    return {
        "return_pct": ret,
        "premium_points": points,
        "pnl_rupees": points * LOT_SIZE if np.isfinite(points) else float("nan"),
        "entry_pe": entry_q["pe"],
        "entry_ce": entry_q["ce"],
        "entry_spot": entry_q["spot"],
        "entry_debit": e_deb,
        "exit_pe": exit_q["pe"],
        "exit_ce": exit_q["ce"],
        "exit_spot": exit_q["spot"],
        "exit_debit": x_deb,
    }


def hold_or_stop(
    entry_fill_dt,
    expiry,
    pe_strike,
    ce_strike,
    hold_minutes: int,
    fallback_ret: float,
) -> dict:
    """Walk 1m tape from entry to entry+hold; SL on premium % else exit at hold end."""
    day = pd.Timestamp(entry_fill_dt).normalize()
    hold_end = pd.Timestamp(entry_fill_dt) + pd.Timedelta(minutes=int(hold_minutes))
    session_end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    if hold_end > session_end:
        hold_end = session_end

    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike) if LOOKUP_LEG_PRICES else {
        "pe": np.nan, "ce": np.nan, "debit_raw": np.nan, "spot": np.nan
    }
    e_deb = entry_debit_from_raw(entry_q["debit_raw"])

    # default: hold to horizon
    exit_q = fill_quote(day, hold_end, expiry, pe_strike, ce_strike) if LOOKUP_LEG_PRICES else entry_q
    hold_book = _book_from_quotes(entry_q, exit_q, fallback_ret)
    hold = {
        "exit_clock": hold_end.strftime("%H:%M"),
        "exit_price_time": hold_end.strftime("%H:%M"),
        "exit_datetime": hold_end,
        "exit_reason": "hold_horizon",
        "held_to_horizon": True,
        **hold_book,
    }

    if STOP_LOSS_PCT is None or not LOOKUP_LEG_PRICES or not np.isfinite(e_deb):
        return hold

    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return hold
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return hold
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    start = pd.Timestamp(entry_fill_dt).floor("min")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes > start) & (minutes <= hold_end)].sort_values()

    px_cols = ("Option_Open", "Option_Close") if HARD_SL_CHECK_OPEN else ("Option_Close",)
    for m in minutes:
        hit = None
        for px_col in px_cols:
            if px_col not in pe.columns or px_col not in ce.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            raw = pe_px + ce_px
            x_deb = exit_debit_from_raw(raw)
            ret = premium_return_pct(e_deb, x_deb)
            if np.isfinite(ret) and ret < float(STOP_LOSS_PCT):
                hit = (pe_px, ce_px, x_deb, ret, px_col)
                break
        if hit is None:
            continue
        pe_px, ce_px, x_deb, ret, px_col = hit
        spot_pe = float(pe.at[m, "Spot_Close"])
        spot_ce = float(ce.at[m, "Spot_Close"])
        ts = pd.Timestamp(m)
        points = x_deb - e_deb
        return {
            "return_pct": ret,
            "premium_points": points,
            "pnl_rupees": points * LOT_SIZE,
            "entry_pe": entry_q["pe"],
            "entry_ce": entry_q["ce"],
            "entry_spot": entry_q["spot"],
            "entry_debit": e_deb,
            "exit_pe": pe_px,
            "exit_ce": ce_px,
            "exit_spot": spot_pe if np.isfinite(spot_pe) else spot_ce,
            "exit_debit": x_deb,
            "exit_clock": ts.strftime("%H:%M"),
            "exit_price_time": ts.strftime("%H:%M"),
            "exit_datetime": ts,
            "exit_reason": "stop_loss",
            "held_to_horizon": False,
            "sl_fill_px": px_col,
        }
    return hold
'''
    )
)

cells.append(md("## Run week-by-week"))

cells.append(
    code(
        '''def run_week(monday: pd.Timestamp, friday: pd.Timestamp, oot_monday: str) -> list[dict]:
    bundles = {}
    feat_union: list[str] = []
    for h in HORIZON_ORDER:
        b = load_bundle(MODEL_DIR_BY_HORIZON[h] / oot_monday)
        bundles[h] = b
        for f in b["features"]:
            if f not in feat_union:
                feat_union.append(f)
    entry_cache.features = feat_union
    rows = entry_cache.rows_between(monday, friday)
    if rows.empty:
        print(f"  {oot_monday}: no rows")
        return []
    scored = rows.copy()
    for h, b in bundles.items():
        scored[f"{PRED_COL}_{h}"] = predict_proba(b, scored)

    trades = []
    excluded_wings = ",".join(str(w) for w in sorted({int(w) for w in EXCLUDE_WINGS}))
    for day, gday in scored.groupby("TradeDate", sort=True):
        chosen = first_entry_dual(gday)
        base = {
            "oot_monday": oot_monday,
            "TradeDate": pd.Timestamp(day).date(),
            "weekday": pd.Timestamp(day).day_name(),
            "entry_thr": float(ENTRY_PROB_THR),
            "stop_loss_pct": STOP_LOSS_PCT,
            "clash_prefer_param": CLASH_PREFER_HORIZON,
            "excluded_wings": excluded_wings,
        }
        if chosen is None:
            trades.append({**base, "exit_reason": "no_entry", "return_pct": np.nan})
            continue
        hh, mm = chosen["entry_clock"].split(":")
        entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), dt_time(int(hh), int(mm)))
        trade = {
            **base,
            "horizon": chosen["horizon"],
            "hold_minutes": chosen["hold_minutes"],
            "clash_same_minute": chosen["clash_same_minute"],
            "clash_prefer": chosen["clash_prefer"],
            "alt_horizons": chosen["alt_horizons"],
            "wing_k": chosen["wing_k"],
            "pe_strike": chosen["pe_strike"],
            "ce_strike": chosen["ce_strike"],
            "ExpiryDate": str(chosen["ExpiryDate"].date()),
            "entry_clock": chosen["entry_clock"],
            "signal_bar": chosen["signal_bar"],
            "entry_datetime": entry_fill_dt,
            "entry_price_time": entry_fill_dt.strftime("%H:%M"),
            "entry_prob": chosen["entry_prob"],
            "signal_premium_pnl_pct": chosen["signal_premium_pnl_pct"],
            "target_entry_debit": chosen["target_entry_debit"],
        }
        trade.update(
            hold_or_stop(
                entry_fill_dt,
                chosen["ExpiryDate"],
                chosen["pe_strike"],
                chosen["ce_strike"],
                chosen["hold_minutes"],
                float(chosen["signal_premium_pnl_pct"])
                if np.isfinite(chosen["signal_premium_pnl_pct"])
                else float("nan"),
            )
        )
        trades.append(trade)
    del bundles, scored, rows
    gc.collect()
    return trades
'''
    )
)

cells.append(md("## Run years · print · aggregate · save"))

cells.append(
    code(
        '''TAKEN_REASONS = ["hold_horizon", "stop_loss"]


def print_trade(row: pd.Series) -> None:
    if row.get("exit_reason") == "no_entry":
        print(f"{row['TradeDate']} {str(row['weekday'])[:3]} no entry")
        return
    ret = row.get("return_pct")
    ret_s = f"{float(ret):+.3f}" if pd.notna(ret) else "nan"
    clash = " clash->%s" % row.get("clash_prefer") if row.get("clash_same_minute") else ""
    print(
        f"{row['TradeDate']} {str(row['weekday'])[:3]} h={row.get('horizon')} hold={row.get('hold_minutes')}m"
        f"{clash} wing={row.get('wing_k')} "
        f"PE {row.get('pe_strike')} CE {row.get('ce_strike')} exp={row.get('ExpiryDate')} "
        f"entry {row.get('entry_clock')} (sig {row.get('signal_bar')}) p={row.get('entry_prob'):.3f} | "
        f"exit {row.get('exit_clock')} {row.get('exit_reason')} ret={ret_s}"
    )


def _taken(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "exit_reason" not in frame.columns:
        return frame.iloc[0:0]
    t = frame.loc[frame["exit_reason"].isin(TAKEN_REASONS)].copy()
    if "return_pct" in t.columns:
        t = t.dropna(subset=["return_pct"])
    return t


def print_week_block(rows: list[dict], cum_ret: float) -> float:
    if not rows:
        print(f"  WEEK: no session days | cum_ret={cum_ret:+.3f}", flush=True)
        return cum_ret
    frame = pd.DataFrame(rows)
    for _, row in frame.iterrows():
        print_trade(row)
    n_days = int(len(frame))
    taken = _taken(frame)
    n_tr = int(len(taken))
    skipped = n_days - int(frame["exit_reason"].isin(TAKEN_REASONS).sum()) if "exit_reason" in frame.columns else n_days
    week_sum = float(taken["return_pct"].sum()) if n_tr else 0.0
    cum_ret = cum_ret + week_sum
    if n_tr == 0:
        print(
            f"  WEEK: trade_rate=0.0% (0/{n_days}) | sum_ret=+0.000 cum_ret={cum_ret:+.3f}",
            flush=True,
        )
        return cum_ret
    wins = int((taken["return_pct"] > 0).sum())
    by_h = taken.groupby("horizon").size().to_dict() if "horizon" in taken.columns else {}
    print(
        f"  WEEK: trade_rate={100.0 * n_tr / n_days:.1f}% ({n_tr}/{n_days}, {skipped} skip) | "
        f"winrate={100.0 * wins / n_tr:.1f}% ({wins}W/{n_tr - wins}L) | "
        f"horizons={by_h} | "
        f"sum_ret={week_sum:+.3f} mean={taken['return_pct'].mean():+.3f} cum={cum_ret:+.3f} | "
        f"sl={int((taken['exit_reason'] == 'stop_loss').sum())} "
        f"hold={int((taken['exit_reason'] == 'hold_horizon').sum())}",
        flush=True,
    )
    return cum_ret


def max_drawdown_pct(returns: pd.Series) -> float:
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    equity = np.concatenate([[0.0], np.cumsum(values)])
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def summarize_returns(r: pd.Series) -> dict:
    r = pd.to_numeric(r, errors="coerce").dropna()
    return {
        "n": int(len(r)),
        "sum_return_pct": float(r.sum()) if len(r) else 0.0,
        "mean_return_pct": float(r.mean()) if len(r) else float("nan"),
        "median_return_pct": float(r.median()) if len(r) else float("nan"),
        "winrate": float((r > 0).mean()) if len(r) else float("nan"),
        "max_drawdown_pct": max_drawdown_pct(r),
    }


def aggregate(trades: pd.DataFrame, freq: str) -> pd.DataFrame:
    taken = _taken(trades)
    if taken.empty:
        return pd.DataFrame()
    taken = taken.copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"])
    if freq == "week":
        taken["bucket"] = (taken["TradeDate"] - pd.to_timedelta(taken["TradeDate"].dt.dayofweek, unit="D")).dt.date
    elif freq == "month":
        taken["bucket"] = taken["TradeDate"].dt.to_period("M").astype(str)
    elif freq == "year":
        taken["bucket"] = taken["TradeDate"].dt.year
    elif freq == "horizon":
        taken["bucket"] = taken["horizon"].astype(str)
    else:
        raise ValueError(freq)
    rows = []
    for bucket, g in taken.groupby("bucket", sort=True):
        g = g.sort_values("TradeDate")
        s = summarize_returns(g["return_pct"])
        rows.append(
            {
                freq: bucket,
                **s,
                "n_stop_loss": int((g["exit_reason"] == "stop_loss").sum()),
                "n_hold_horizon": int((g["exit_reason"] == "hold_horizon").sum()),
                "n_clash": int(g["clash_same_minute"].fillna(False).astype(bool).sum())
                if "clash_same_minute" in g.columns
                else 0,
            }
        )
    return pd.DataFrame(rows)


def build_trade_sheet(trades: pd.DataFrame) -> pd.DataFrame:
    taken = _taken(trades)
    if taken.empty:
        return pd.DataFrame()
    rows = []
    for _, tr in taken.sort_values(["TradeDate", "entry_datetime"]).iterrows():
        day = pd.Timestamp(tr["TradeDate"]).normalize()
        ret = float(tr["return_pct"]) if pd.notna(tr.get("return_pct")) else np.nan
        rows.append(
            {
                "TradeDate": day,
                "weekday": tr.get("weekday", day.day_name()),
                "oot_monday": tr.get("oot_monday"),
                "horizon": tr.get("horizon"),
                "hold_minutes": tr.get("hold_minutes"),
                "clash_same_minute": tr.get("clash_same_minute"),
                "entry_datetime": tr.get("entry_datetime"),
                "exit_datetime": tr.get("exit_datetime"),
                "entry_clock": tr.get("entry_clock"),
                "signal_bar": tr.get("signal_bar"),
                "exit_clock": tr.get("exit_clock"),
                "exit_reason": tr.get("exit_reason"),
                "stop_loss_hit_time": tr.get("exit_datetime")
                if tr.get("exit_reason") == "stop_loss"
                else pd.NaT,
                "wing_k": tr.get("wing_k"),
                "put_strike": tr.get("pe_strike"),
                "call_strike": tr.get("ce_strike"),
                "expiry_date": tr.get("ExpiryDate"),
                "put_entry": tr.get("entry_pe"),
                "call_entry": tr.get("entry_ce"),
                "put_exit": tr.get("exit_pe"),
                "call_exit": tr.get("exit_ce"),
                "entry_debit": tr.get("entry_debit"),
                "exit_debit": tr.get("exit_debit"),
                "nifty_at_entry": tr.get("entry_spot"),
                "nifty_at_exit": tr.get("exit_spot"),
                "entry_prob": tr.get("entry_prob"),
                "entry_prob_threshold": tr.get("entry_thr", ENTRY_PROB_THR),
                "param_stop_loss_pct": STOP_LOSS_PCT,
                "param_clash_prefer": CLASH_PREFER_HORIZON,
                "pnl_pct": ret,
                "premium_points": tr.get("premium_points"),
                "pnl_rupees": tr.get("pnl_rupees"),
                "signal_premium_pnl_pct": tr.get("signal_premium_pnl_pct"),
            }
        )
    return pd.DataFrame(rows)


all_trades: list[pd.DataFrame] = []
running_rows: list[dict] = []
cum_ret = 0.0
t_all = perf_counter()

for year in run_years:
    entry_cache.clear()
    clear_leg_cache()
    year_weeks = weeks.loc[weeks["year"] == year]
    print(f"\\n==== {year} | {len(year_weeks)} OOT weeks ====")
    year_rows: list[dict] = []
    for _, w in year_weeks.iterrows():
        print(f"-- OOT {w['oot_monday']} -> {pd.Timestamp(w['friday']).date()}", flush=True)
        week_rows = run_week(w["monday"], w["friday"], w["oot_monday"])
        cum_ret = print_week_block(week_rows, cum_ret)
        running_rows.extend(week_rows)
        year_rows.extend(week_rows)
    year_trades = pd.DataFrame(year_rows)
    if year_trades.empty:
        print(f"{year}: no rows")
        continue
    clear_leg_cache()
    taken = _taken(year_trades)
    year_dd = max_drawdown_pct(taken["return_pct"]) if len(taken) else float("nan")
    print(
        f"{year} trades={len(taken)} "
        f"sum_ret={taken['return_pct'].sum() if len(taken) else float('nan'):+.2f} "
        f"winrate={(taken['return_pct'] > 0).mean() if len(taken) else float('nan'):.3f} "
        f"max_dd={year_dd:+.2f}"
    )
    year_trades.to_csv(OUT_DIR / f"trades_{year}.csv", index=False)
    all_trades.append(year_trades)
    gc.collect()

trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
if trades.empty:
    raise RuntimeError("No trades produced")

trades.to_csv(OUT_DIR / "trades_all.csv", index=False)
trade_sheet = build_trade_sheet(trades)
trade_sheet.to_csv(OUT_DIR / "trade_sheet.csv", index=False)

by_week = aggregate(trades, "week")
by_month = aggregate(trades, "month")
by_year = aggregate(trades, "year")
by_horizon = aggregate(trades, "horizon")
by_week.to_csv(OUT_DIR / "by_week.csv", index=False)
by_month.to_csv(OUT_DIR / "by_month.csv", index=False)
by_year.to_csv(OUT_DIR / "by_year.csv", index=False)
by_horizon.to_csv(OUT_DIR / "by_horizon.csv", index=False)

taken_all = _taken(trades)
n_session = int(trades["TradeDate"].nunique()) if "TradeDate" in trades.columns else 0
n_trade_days = int(pd.to_datetime(taken_all["TradeDate"]).nunique()) if len(taken_all) else 0
summary = {
    **summarize_returns(taken_all["return_pct"] if len(taken_all) else pd.Series(dtype=float)),
    "n_session_days": n_session,
    "n_trade_days": n_trade_days,
    "trade_rate": (n_trade_days / n_session) if n_session else float("nan"),
    "n_no_entry": int((trades["exit_reason"] == "no_entry").sum()),
    "n_stop_loss": int((taken_all["exit_reason"] == "stop_loss").sum()) if len(taken_all) else 0,
    "n_hold_horizon": int((taken_all["exit_reason"] == "hold_horizon").sum()) if len(taken_all) else 0,
    "n_clash": int(taken_all["clash_same_minute"].fillna(False).astype(bool).sum())
    if len(taken_all) and "clash_same_minute" in taken_all.columns
    else 0,
    "sum_pnl_rupees": float(taken_all["pnl_rupees"].sum())
    if len(taken_all) and "pnl_rupees" in taken_all.columns
    else float("nan"),
}
summary_df = pd.DataFrame([summary])
summary_df.to_csv(OUT_DIR / "summary.csv", index=False)

meta = {
    "side": "buy",
    "entry_prob_thr": ENTRY_PROB_THR,
    "stop_loss_pct": STOP_LOSS_PCT,
    "hold_minutes": HOLD_MINUTES,
    "clash_prefer_horizon": CLASH_PREFER_HORIZON,
    "entry_clock_start": ENTRY_CLOCK_START,
    "entry_clock_end": ENTRY_CLOCK_END,
    "run_years": run_years,
    "nearest_only": NEAREST_ONLY,
    "exclude_wings": EXCLUDE_WINGS,
    "lot_size": LOT_SIZE,
    "slip_entry": SLIP_ENTRY,
    "slip_exit": SLIP_EXIT,
    "hard_sl_check_open": HARD_SL_CHECK_OPEN,
    "combine": str(COMBINE_DIR),
    "target": str(TARGET_DIR),
    "models": {k: str(v) for k, v in MODEL_DIR_BY_HORIZON.items()},
    "out_dir": str(OUT_DIR),
    "no_recovery": True,
    "no_trend": True,
    "return_def": "(exit_debit - entry_debit) / entry_debit * 100",
}
(OUT_DIR / "config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

print(f"\\nSaved under {OUT_DIR} in {(perf_counter() - t_all) / 60:.1f} min")
display(Markdown("### Summary"))
display(summary_df.round(4))
display(Markdown("### By year"))
display(by_year.round(4))
display(Markdown("### By horizon"))
display(by_horizon.round(4))
display(Markdown("### By month (tail 12)"))
display(by_month.tail(12).round(4))
display(Markdown("### Trade sheet (head 20)"))
display(trade_sheet.head(20))
'''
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
