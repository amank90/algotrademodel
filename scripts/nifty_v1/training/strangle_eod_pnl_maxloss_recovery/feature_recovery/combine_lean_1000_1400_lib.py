"""
Lean recovery combine helpers for strangle features in 10:00–14:00.

CRITICAL: strikes are frozen at trade entry, not re-picked by wing_k at t.

Entry grid (5m): 09:45, 09:50, …, 10:15.
For each entry timestamp, freeze that bar’s pe/ce strikes (and wing_k), then
MTM those same strikes on every recovery bar t >= entry (within 10:00–14:00).

Example
-------
Enter at 09:50 with wing_k=3 → PE 24200 / CE 24500.
At 11:00 those same strikes are marked even if spot moved to a different wing.
Deltas are always same-contract:
  - t vs t-5m / t-15m / t-1h
  - t vs that entry timestamp
  - t vs 09:16 / prior EOD 15:15
Spot % changes are included on every horizon.

Sample control: emit on MONITOR_STEP_MIN (default 5) from MONITOR_START to MONITOR_END,
only bars after entry. When KEEP_NEGATIVE_RETURN_ONLY is set, keep a bar only if
the short-strangle capital return from entry to that bar is negative.
Wings 0..10 at **entry**; nearest + next-nearest expiry only.
Win-rate: wing_winrate_3d / 7d from prior-day EOD @ 09:45 targets.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOCUS_WINGS = tuple(range(0, 11))  # wing_k 0..10 at ENTRY

# Trade entry defines / freezes strikes (5m grid across this window)
TRADE_ENTRY_START = dt_time(9, 45)
TRADE_ENTRY_END = dt_time(10, 15)

# Recovery monitor window (feature emit). The notebook overwrites these.
MONITOR_START = dt_time(10, 0)
MONITOR_END = dt_time(14, 0)
MONITOR_STEP_MIN = 5
# Keep a monitor minute only when capital return from entry to that minute is < 0.
KEEP_NEGATIVE_RETURN_ONLY = True
# Same capital return as the recovery backtest.
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0
# Back-compat aliases used by the notebook
ENTRY_START = MONITOR_START
ENTRY_END = MONITOR_END

OUTPUT_STEP_MIN = 5  # entry freeze grid only; monitor uses MONITOR_STEP_MIN
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0945 = dt_time(9, 45)  # winrate target snapshot only
ANCHOR_0916 = dt_time(9, 16)
# Back-compat name: first entry-grid slot (not the only freeze time)
ENTRY_ANCHOR = TRADE_ENTRY_START

LOOKBACK_5M = pd.Timedelta(minutes=5)
LOOKBACK_15M = pd.Timedelta(minutes=15)
LOOKBACK_1H = pd.Timedelta(hours=1)

# Tape: 09:16 + continuous 09:30..14:00 (5m at 10:00 needs 09:55; entry from 09:45)
TAPE_START = dt_time(9, 16)
TAPE_CONTINUOUS_START = dt_time(9, 30)
TAPE_END = MONITOR_END

# Tape / level joins are strike-path only (entry_datetime is an overlay on same strikes)
TAPE_KEYS = ["TradeDate", "ExpiryDate", "pe_strike", "ce_strike"]
CONTRACT_KEYS = TAPE_KEYS  # used by tape builders
ENTRY_KEYS = ["TradeDate", "entry_datetime", "wing_k", "ExpiryDate", "pe_strike", "ce_strike"]
JOIN_KEYS = ["Datetime", "entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"]


def entry_grid_times() -> list[dt_time]:
    """09:45, 09:50, …, 10:15."""
    return [
        t.time()
        for t in pd.date_range(
            f"1990-01-01 {TRADE_ENTRY_START.strftime('%H:%M:%S')}",
            f"1990-01-01 {TRADE_ENTRY_END.strftime('%H:%M:%S')}",
            freq=f"{OUTPUT_STEP_MIN}min",
        )
    ]


def monitor_grid_times() -> list[dt_time]:
    """MONITOR_START, then every MONITOR_STEP_MIN, through MONITOR_END."""
    step = int(MONITOR_STEP_MIN)
    if step < 1:
        raise ValueError("MONITOR_STEP_MIN must be >= 1")
    return [
        t.time()
        for t in pd.date_range(
            f"1990-01-01 {MONITOR_START.strftime('%H:%M:%S')}",
            f"1990-01-01 {MONITOR_END.strftime('%H:%M:%S')}",
            freq=f"{step}min",
        )
    ]

PAIR_KEEP = [
    "Datetime",
    "TradeDate",
    "pe_strike",
    "ce_strike",
    "ExpiryDate",
    "pe_offset",
    "ce_offset",
    "Spot_Close",
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "pe_TTE_Minutes",
    "ce_TTE_Minutes",
    "pair_iv_mean",
    "pair_iv_spread",
    "pe_IV",
    "ce_IV",
    "pe_Delta",
    "ce_Delta",
    "pe_Gamma",
    "ce_Gamma",
    "pe_Vega",
    "ce_Vega",
    "pe_Vega_Chg_15m",
    "ce_Vega_Chg_15m",
    "pe_Gamma_Chg_15m",
    "ce_Gamma_Chg_15m",
    "pair_credit",
    "pair_credit_pct_spot",
]

# Metrics used for multi-horizon deltas (spot uses % change)
DELTA_METRICS = [
    ("vix_close", "vix", False),
    ("Spot_Close", "spot", True),
    ("pair_iv_mean", "pair_iv", False),
    ("pe_IV", "pe_iv", False),
    ("ce_IV", "ce_iv", False),
    ("abs_delta_sum", "abs_delta_sum", False),
    ("pe_Vega", "pe_vega", False),
    ("ce_Vega", "ce_vega", False),
    ("pe_Gamma", "pe_gamma", False),
    ("pair_credit_pct_spot", "pair_credit_pct", False),
]

HORIZONS = [
    ("5m", "t_minus_5m"),  # e.g. 10:55 vs 11:00 on entry strikes
    ("15m", "t_minus_15m"),
    ("1h", "t_minus_1h"),  # if missing, fall back to 09:16
    ("entry", "anchor_entry"),  # vs that row's entry_datetime on same strikes
    ("0916", "anchor_0916"),
    ("prior_eod", "prior_eod"),
]

MODEL_STRUCTURE = [
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "is_next_nearest_expiry",
    "day_of_week",
    "is_expiry_day",
]

MODEL_LEVELS = [
    "vix_close",
    "pair_iv_mean",
    "pe_IV",
    "ce_IV",
    "abs_delta_sum",
    "pe_Vega",
    "ce_Vega",
    "pe_Gamma",
    "ce_Gamma",
    "pe_Vega_Chg_15m",
    "pe_Gamma_Chg_15m",
    "pair_credit_pct_spot",
    "Spot_Close",
    "entry_spot",
]

MODEL_DELTAS: list[str] = []
for _src, short, _is_pct in DELTA_METRICS:
    for tag, _ in HORIZONS:
        if short == "spot":
            MODEL_DELTAS.append(f"d_spot_pct_{tag}")
        else:
            MODEL_DELTAS.append(f"d_{short}_{tag}")

MODEL_WINRATE = ["wing_winrate_3d", "wing_winrate_7d"]

MODEL_FEATURE_COLS = MODEL_STRUCTURE + MODEL_LEVELS + MODEL_DELTAS + MODEL_WINRATE

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m") and not c.endswith("_15m")],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m")],
    "delta_1h": [c for c in MODEL_DELTAS if c.endswith("_1h")],
    "delta_since_entry": [c for c in MODEL_DELTAS if c.endswith("_entry")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {
        "group": "structure",
        "why": "Entry OTM wing 0..10 at entry_datetime; strikes frozen (not re-ranked at t)",
    },
    "tte_days": {"group": "structure", "why": "Calendar days to expiry at bar"},
    "is_nearest_expiry": {"group": "structure", "why": "1 if weekly/nearest expiry at entry"},
    "is_next_nearest_expiry": {"group": "structure", "why": "1 if next expiry (only two kept)"},
    "day_of_week": {"group": "structure", "why": "Mon=0..Fri=4"},
    "is_expiry_day": {"group": "structure", "why": "TradeDate == ExpiryDate"},
    "vix_close": {"group": "levels", "why": "India VIX at t"},
    "pair_iv_mean": {"group": "levels", "why": "Mean PE/CE IV of entry strikes at t"},
    "pe_IV": {"group": "levels", "why": "Entry PE strike IV at t"},
    "ce_IV": {"group": "levels", "why": "Entry CE strike IV at t"},
    "abs_delta_sum": {"group": "levels", "why": "|dPE|+|dCE| of entry strikes at t"},
    "pe_Vega": {"group": "levels", "why": "Entry PE strike vega at t"},
    "ce_Vega": {"group": "levels", "why": "Entry CE strike vega at t"},
    "pe_Gamma": {"group": "levels", "why": "Entry PE strike gamma at t"},
    "ce_Gamma": {"group": "levels", "why": "Entry CE strike gamma at t"},
    "pe_Vega_Chg_15m": {"group": "levels", "why": "Entry PE vega(t) - vega(t-15m)"},
    "pe_Gamma_Chg_15m": {"group": "levels", "why": "Entry PE gamma(t) - gamma(t-15m)"},
    "pair_credit_pct_spot": {
        "group": "levels",
        "why": "Entry-strike credit / spot at t",
    },
    "Spot_Close": {"group": "levels", "why": "Spot at recovery bar t"},
    "entry_spot": {"group": "levels", "why": "Spot at entry_datetime (5m grid 09:45–10:15)"},
    "wing_winrate_3d": {"group": "winrate", "why": "Prior 3d hit-rate for entry wing_k"},
    "wing_winrate_7d": {"group": "winrate", "why": "Prior 7d hit-rate for entry wing_k"},
}
for c in MODEL_DELTAS:
    if c.endswith("_15m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_15m",
            "why": "Entry-strike value at t minus t-15m",
        }
    elif c.endswith("_5m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_5m",
            "why": "Entry-strike value at t minus t-5m",
        }
    elif c.endswith("_1h"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_1h",
            "why": "Entry-strike value at t minus t-1h; if missing, use 09:16",
        }
    elif c.endswith("_entry"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_entry",
            "why": "Entry-strike value at t minus same strikes at entry_datetime",
        }
    elif c.endswith("_0916"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0916",
            "why": "Entry-strike value at t minus 09:16",
        }
    elif c.endswith("_prior_eod"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_prior_eod",
            "why": "Entry-strike value at t minus prior day 15:15",
        }


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


def out_dir(repo: Path) -> Path:
    d = (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def pair_path(repo: Path, year: int, quarter: int) -> Path:
    return (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "option_features_strangle_pair_1m"
        / f"NIFTY_STRANGLE_PAIR_FEATURES_{year}_Q{quarter}_1m.parquet"
    )


def spot_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "NIFTY_SPOT_FEATURES.parquet"


def vix_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"


def target_eod_dir(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "target_variable_strangle_pnl_eod_maxloss_0945_1400"


def option_processed_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def filter_monitor_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["Datetime"].dt.time
    out = df.loc[(t >= MONITOR_START) & (t <= MONITOR_END)].copy()
    step = int(MONITOR_STEP_MIN)
    if step > 1 and not out.empty:
        mins = out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute
        out = out.loc[(mins % step) == 0].copy()
    return out


def keep_nearest_two_expiries(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only nearest + next-nearest expiry per TradeDate (and minute)."""
    out = df.copy()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["_exp_rank"] = (
        out.groupby(["TradeDate", "Datetime"])["ExpiryDate"]
        .rank(method="dense", ascending=True)
        .astype(int)
    )
    out = out.loc[out["_exp_rank"] <= 2].copy()
    out["is_nearest_expiry"] = (out["_exp_rank"] == 1).astype(float)
    out["is_next_nearest_expiry"] = (out["_exp_rank"] == 2).astype(float)
    return out.drop(columns=["_exp_rank"])


def load_spot_vix(repo: Path) -> pd.DataFrame:
    spot = pd.read_parquet(spot_path(repo))
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    keep_spot = ["Datetime"] + [c for c in ("RV_1d", "RV_1h", "RV_15m", "RV_5m") if c in spot.columns]
    spot = spot[keep_spot]

    vix_dir = repo / "data" / "raw_data" / "india_vix"
    # Prefer every INDIA_VIX*.parquet (oldest→newest by mtime); later files win on overlap.
    # Also keep known stems + CSV fallbacks for older layouts.
    candidates: list[Path] = []
    if vix_dir.is_dir():
        candidates.extend(sorted(vix_dir.glob("INDIA_VIX*.parquet"), key=lambda p: p.stat().st_mtime))
    for stem in ("INDIA_VIX_1m_2021_2022", "INDIA_VIX_1m_2023_present", "INDIA_VIX_1m_2026_present"):
        pq = vix_dir / f"{stem}.parquet"
        csv = vix_dir / f"{stem}.csv"
        if pq.exists() and pq not in candidates:
            candidates.append(pq)
        if (not pq.exists()) and csv.exists() and csv not in candidates:
            candidates.append(csv)
    if not any(p.exists() for p in candidates):
        candidates.append(vix_feat_path(repo))

    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for fp in candidates:
        if not fp.exists():
            continue
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = (
            cols.get("close")
            or cols.get("vix_close")
            or cols.get("vix")
            or cols.get("vix_ma_15m")
            or cols.get("vix_ewma_close_15m")
        )
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        frames.append(tmp)
        used.append(fp.name)

    if not frames:
        raise FileNotFoundError(f"India VIX not found under {vix_dir}")

    # Later files win on overlapping timestamps (newest path order / name order)
    vix = (
        pd.concat(frames, ignore_index=True)
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    print(f"  VIX merged from {used} rows={len(vix)} range={vix['Datetime'].min()} -> {vix['Datetime'].max()}")
    spot["Datetime"] = spot["Datetime"].astype("datetime64[ns]")
    return spot.merge(vix, on="Datetime", how="outer").sort_values("Datetime").drop_duplicates(
        "Datetime", keep="last"
    )

def load_wing_daily_eod(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    frames = []
    tdir = target_eod_dir(repo)
    for y in years:
        for q in (1, 2, 3, 4):
            fp = tdir / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{y}_Q{q}_1m.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(fp, columns=["Datetime", "TradeDate", "wing_k", "eod_return_pct"])
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].dt.time == ANCHOR_0945]
            if df.empty:
                continue
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
            df["wing_k"] = df["wing_k"].astype(int)
            frames.append(df[["TradeDate", "wing_k", "eod_return_pct"]])
    if not frames:
        raise FileNotFoundError("no EOD target files for winrate")
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["TradeDate", "wing_k"])
        .drop_duplicates(["TradeDate", "wing_k"], keep="last")
    )


def build_winrate_table(daily: pd.DataFrame, windows: tuple[int, ...] = (3, 7)) -> pd.DataFrame:
    rows = []
    for _, g in daily.groupby("wing_k"):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (g["eod_return_pct"] > 0).astype(float)
        for w in windows:
            g[f"wing_winrate_{w}d"] = g["win"].shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _prior_trade_date_map(trade_dates: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, pd.Timestamp | None]:
    days = sorted({pd.Timestamp(d).normalize() for d in trade_dates})
    return {d: (days[i - 1] if i else None) for i, d in enumerate(days)}


def _in_session_tape(t: dt_time) -> bool:
    return (t == SESSION_EOD) or (TAPE_START <= t <= TAPE_END)


def extract_entry_contracts(pair: pd.DataFrame, wings: Iterable[int]) -> pd.DataFrame:
    """
    Freeze pe/ce strikes at every 5m bar in 09:45–10:15.
    wing_k / expiry ranking are those at that entry_datetime — never recomputed later.
    """
    t = pair["Datetime"].dt.time
    mins = pair["Datetime"].dt.hour * 60 + pair["Datetime"].dt.minute
    entry = pair.loc[
        (t >= TRADE_ENTRY_START)
        & (t <= TRADE_ENTRY_END)
        & ((mins % OUTPUT_STEP_MIN) == 0)
    ].copy()
    if entry.empty:
        return entry

    entry["wing_k"] = entry["wing_k"].astype(int)
    entry = entry.loc[entry["wing_k"].isin(list(wings))]
    if entry.empty:
        return entry

    entry = keep_nearest_two_expiries(entry)
    if "pe_IV" in entry.columns and "ce_IV" in entry.columns:
        entry = entry.loc[(entry["pe_IV"] > 0.01) & (entry["ce_IV"] > 0.01)]

    entry = entry.rename(
        columns={
            "Datetime": "entry_datetime",
            "Spot_Close": "entry_spot",
        }
    )
    keep = [
        "TradeDate",
        "wing_k",
        "ExpiryDate",
        "pe_strike",
        "ce_strike",
        "pe_offset",
        "ce_offset",
        "entry_datetime",
        "entry_spot",
        "tte_days",
        "is_nearest_expiry",
        "is_next_nearest_expiry",
    ]
    keep = [c for c in keep if c in entry.columns]
    out = (
        entry[keep]
        .sort_values(["TradeDate", "entry_datetime", "wing_k", "ExpiryDate"])
        .drop_duplicates(ENTRY_KEYS, keep="last")
        .reset_index(drop=True)
    )
    return out


def build_monitor_skeleton(entry_contracts: pd.DataFrame) -> pd.DataFrame:
    """
    For each entry contract, emit recovery bars on the monitor grid
    with Datetime >= entry_datetime (no pre-entry recovery rows).
    """
    if entry_contracts.empty:
        return entry_contracts.copy()

    grid_times = monitor_grid_times()
    rows: list[pd.DataFrame] = []
    for day, g in entry_contracts.groupby("TradeDate", sort=False):
        day = pd.Timestamp(day).normalize()
        day_dts = [pd.Timestamp.combine(day.date(), tm) for tm in grid_times]
        for entry_dt, eg in g.groupby("entry_datetime", sort=False):
            entry_ts = pd.Timestamp(entry_dt)
            valid_dts = [d for d in day_dts if d >= entry_ts]
            if not valid_dts:
                continue
            base = eg.reset_index(drop=True)
            rep = pd.concat([base] * len(valid_dts), ignore_index=True)
            rep["Datetime"] = np.repeat(valid_dts, len(base))
            rows.append(rep)
    if not rows:
        return entry_contracts.iloc[0:0].copy()
    out = pd.concat(rows, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["entry_datetime"] = pd.to_datetime(out["entry_datetime"])
    return out


def load_option_tape_for_contracts(
    repo: Path,
    days: list[pd.Timestamp],
    contracts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Load PE/CE Option_Close/IV/Delta/Gamma/Vega/Spot for **entry** strikes/expiries
    at prior EOD + 09:16 and 09:30..14:00 (lookbacks + recovery levels).
    """
    days = [pd.Timestamp(d).normalize() for d in days]
    prev_map = _prior_trade_date_map(days)
    need_days = set(days)
    for d in days:
        p = prev_map.get(d)
        if p is not None:
            need_days.add(p)

    strikes = sorted(set(contracts["pe_strike"].astype(int)) | set(contracts["ce_strike"].astype(int)))
    expiries = sorted(set(pd.to_datetime(contracts["ExpiryDate"]).dt.normalize()))
    day_min = min(need_days)
    day_max = max(need_days) + pd.Timedelta(hours=16)
    years = sorted({d.year for d in need_days})

    opt_cols = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "CE_PE",
        "Option_Close",
        "IV",
        "Delta",
        "Gamma",
        "Vega",
        "Spot_Close",
    ]
    frames = []
    for y in years:
        fp = option_processed_path(repo, y)
        if not fp.exists():
            continue
        schema = set(pq.read_schema(fp).names)
        cols = [c for c in opt_cols if c in schema]
        if "Option_Close" not in cols:
            for alt in ("Close", "LTP", "OptionClose"):
                if alt in schema:
                    cols.append(alt)
                    break
        # Push filters into parquet scan when possible
        filters = [
            ("Datetime", ">=", pd.Timestamp(day_min)),
            ("Datetime", "<=", pd.Timestamp(day_max)),
            ("StrikePrice", "in", strikes),
            ("ExpiryDate", "in", [pd.Timestamp(e) for e in expiries]),
        ]
        try:
            df = pd.read_parquet(fp, columns=cols, filters=filters)
        except Exception:
            df = pd.read_parquet(fp, columns=cols)
        if "Option_Close" not in df.columns:
            for alt in ("Close", "LTP", "OptionClose"):
                if alt in df.columns:
                    df = df.rename(columns={alt: "Option_Close"})
                    break
        if "Option_Close" not in df.columns:
            df["Option_Close"] = np.nan
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = df["Datetime"].dt.normalize()
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df = df.loc[
            df["TradeDate"].isin(need_days)
            & df["StrikePrice"].isin(strikes)
            & df["ExpiryDate"].isin(expiries)
        ]
        if df.empty:
            continue
        t = df["Datetime"].dt.time
        tape_end = MONITOR_END if MONITOR_END >= TAPE_END else TAPE_END
        tape_start = TRADE_ENTRY_START if TRADE_ENTRY_START <= TAPE_START else TAPE_START
        df = df.loc[(t == SESSION_EOD) | ((t >= tape_start) & (t <= tape_end))]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    opt = pd.concat(frames, ignore_index=True)
    return opt.sort_values("Datetime").drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )


def _pair_levels_from_legs(pe: pd.DataFrame, ce: pd.DataFrame, how: str = "outer") -> pd.DataFrame:
    """Join PE/CE legs on tape keys + Datetime into pair-level metrics."""
    pe = pe.rename(
        columns={
            "IV": "pe_IV",
            "Delta": "pe_Delta",
            "Gamma": "pe_Gamma",
            "Vega": "pe_Vega",
            "Option_Close": "pe_px",
            "Spot_Close": "Spot_Close_pe",
        }
    )
    ce = ce.rename(
        columns={
            "IV": "ce_IV",
            "Delta": "ce_Delta",
            "Gamma": "ce_Gamma",
            "Vega": "ce_Vega",
            "Option_Close": "ce_px",
            "Spot_Close": "Spot_Close_ce",
        }
    )
    keys = TAPE_KEYS + ["Datetime"]
    pe_cols = keys + ["pe_IV", "pe_Delta", "pe_Gamma", "pe_Vega", "pe_px", "Spot_Close_pe"]
    ce_cols = keys + ["ce_IV", "ce_Delta", "ce_Gamma", "ce_Vega", "ce_px", "Spot_Close_ce"]
    out = pe[pe_cols].merge(ce[ce_cols], on=keys, how=how)
    out["pair_iv_mean"] = out[["pe_IV", "ce_IV"]].mean(axis=1, skipna=True)
    out["abs_delta_sum"] = out["pe_Delta"].abs() + out["ce_Delta"].abs()
    out["Spot_Close"] = out["Spot_Close_pe"].combine_first(out["Spot_Close_ce"])
    out["pair_credit"] = out["pe_px"] + out["ce_px"]
    out["pair_credit_pct_spot"] = np.where(
        out["Spot_Close"].notna() & (out["Spot_Close"] != 0) & out["pair_credit"].notna(),
        out["pair_credit"] / out["Spot_Close"],
        np.nan,
    )
    return out


LEVEL_COLS = [
    "pair_iv_mean",
    "pe_IV",
    "ce_IV",
    "abs_delta_sum",
    "pe_Vega",
    "ce_Vega",
    "pe_Gamma",
    "ce_Gamma",
    "Spot_Close",
    "vix_close",
    "pair_credit",
    "pair_credit_pct_spot",
]


def build_contract_level_tape(
    contracts: pd.DataFrame,
    opt: pd.DataFrame,
    spot_vix: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per (entry contract, Datetime) with levels on **frozen** strikes.
    Vectorized join (no per-contract Python loop).
    Includes prior-EOD rows keyed by current TradeDate.
    """
    if opt.empty or contracts.empty:
        return pd.DataFrame()

    contracts = (
        contracts[TAPE_KEYS]
        .drop_duplicates()
        .assign(
            TradeDate=lambda d: pd.to_datetime(d["TradeDate"]).dt.normalize(),
            ExpiryDate=lambda d: pd.to_datetime(d["ExpiryDate"]).dt.normalize(),
            pe_strike=lambda d: d["pe_strike"].astype(int),
            ce_strike=lambda d: d["ce_strike"].astype(int),
        )
    )

    opt = opt.copy()
    opt["Datetime"] = pd.to_datetime(opt["Datetime"])
    opt["TradeDate"] = pd.to_datetime(opt["TradeDate"]).dt.normalize()
    opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"]).dt.normalize()
    opt["StrikePrice"] = opt["StrikePrice"].astype(int)

    pe_opt = opt.loc[opt["CE_PE"] == "PE"].copy()
    ce_opt = opt.loc[opt["CE_PE"] == "CE"].copy()

    # --- session tape (same TradeDate) ---
    pe_s = contracts.merge(
        pe_opt,
        left_on=["TradeDate", "ExpiryDate", "pe_strike"],
        right_on=["TradeDate", "ExpiryDate", "StrikePrice"],
        how="inner",
    )
    ce_s = contracts.merge(
        ce_opt,
        left_on=["TradeDate", "ExpiryDate", "ce_strike"],
        right_on=["TradeDate", "ExpiryDate", "StrikePrice"],
        how="inner",
    )
    # Keep intraday tape only (prior EOD is handled separately)
    pe_s = pe_s.loc[pe_s["Datetime"].dt.time != SESSION_EOD]
    ce_s = ce_s.loc[ce_s["Datetime"].dt.time != SESSION_EOD]
    session = _pair_levels_from_legs(pe_s, ce_s, how="outer")
    entry_times = set(entry_grid_times())
    session["anchor"] = np.where(
        session["Datetime"].dt.time.isin(entry_times), "entry", "session"
    )

    # --- prior EOD: legs on previous trade date, keyed by current TradeDate ---
    parts = [session]
    prev_map = _prior_trade_date_map(contracts["TradeDate"].unique())
    cmap = pd.DataFrame(
        {
            "TradeDate": list(prev_map.keys()),
            "PrevTradeDate": [prev_map[k] for k in prev_map.keys()],
        }
    ).dropna(subset=["PrevTradeDate"])
    if not cmap.empty:
        cmap["PrevTradeDate"] = pd.to_datetime(cmap["PrevTradeDate"]).dt.normalize()
        c_prev = contracts.merge(cmap, on="TradeDate", how="inner")
        pe_eod = pe_opt.loc[pe_opt["Datetime"].dt.time == SESSION_EOD].rename(
            columns={"TradeDate": "PrevTradeDate"}
        )
        ce_eod = ce_opt.loc[ce_opt["Datetime"].dt.time == SESSION_EOD].rename(
            columns={"TradeDate": "PrevTradeDate"}
        )
        pe_p = c_prev.merge(
            pe_eod,
            left_on=["PrevTradeDate", "ExpiryDate", "pe_strike"],
            right_on=["PrevTradeDate", "ExpiryDate", "StrikePrice"],
            how="inner",
        )
        ce_p = c_prev.merge(
            ce_eod,
            left_on=["PrevTradeDate", "ExpiryDate", "ce_strike"],
            right_on=["PrevTradeDate", "ExpiryDate", "StrikePrice"],
            how="inner",
        )
        if not pe_p.empty and not ce_p.empty:
            prior = _pair_levels_from_legs(pe_p, ce_p, how="inner")
            prior["anchor"] = "prior_eod"
            parts.append(prior)

    tape = pd.concat(parts, ignore_index=True)
    vix = spot_vix[["Datetime", "vix_close"]].dropna().copy()
    vix["Datetime"] = pd.to_datetime(vix["Datetime"])
    tape = tape.merge(vix, on="Datetime", how="left")

    keep = TAPE_KEYS + ["Datetime", "anchor"] + LEVEL_COLS
    for c in keep:
        if c not in tape.columns:
            tape[c] = np.nan
    tape = tape[keep].drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
    return tape.reset_index(drop=True)


def attach_levels_from_tape(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """Overwrite / fill current-bar levels from locked-strike tape at Datetime."""
    df = out.copy()
    if tape.empty:
        for c in LEVEL_COLS:
            if c not in df.columns:
                df[c] = np.nan
        return df

    session = tape.loc[tape["anchor"] != "prior_eod", TAPE_KEYS + ["Datetime"] + LEVEL_COLS]
    session = session.drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
    df = df.drop(columns=[c for c in LEVEL_COLS if c in df.columns], errors="ignore")
    df = df.merge(session, on=TAPE_KEYS + ["Datetime"], how="left")
    return df


def attach_return_since_entry(df: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """Capital return of the short strangle from entry_datetime to this bar."""
    out = df.copy()
    if tape.empty or out.empty or "pair_credit" not in out.columns:
        out["entry_pair_credit"] = np.nan
        out["return_since_entry_pct"] = np.nan
        return out
    entry_px = (
        tape.loc[tape["anchor"] != "prior_eod", TAPE_KEYS + ["Datetime", "pair_credit"]]
        .copy()
    )
    entry_px["Datetime"] = pd.to_datetime(entry_px["Datetime"]).dt.floor("min")
    entry_px = (
        entry_px.drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
        .rename(columns={"Datetime": "_entry_min", "pair_credit": "entry_pair_credit"})
    )
    out = out.drop(columns=["entry_pair_credit", "_entry_min"], errors="ignore")
    out["_entry_min"] = pd.to_datetime(out["entry_datetime"]).dt.floor("min")
    out = out.merge(entry_px, on=TAPE_KEYS + ["_entry_min"], how="left")
    out = out.drop(columns=["_entry_min"])
    entry_c = out["entry_pair_credit"].to_numpy(dtype=float)
    now_c = out["pair_credit"].to_numpy(dtype=float)
    points = entry_c * (1.0 - SLIP_ENTRY) - now_c * (1.0 + SLIP_EXIT)
    ret = points * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0
    out["return_since_entry_pct"] = np.where(
        np.isfinite(entry_c) & np.isfinite(now_c) & (entry_c > 0),
        ret,
        np.nan,
    )
    return out


def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """
    Vectorized deltas on entry strikes:
      d_*_5m, d_*_15m, d_*_1h, d_*_entry, d_*_0916, d_*_prior_eod
    entry lookback uses each row's entry_datetime (09:45…10:15 grid).
    1h: if t-1h absent, fall back to 09:16.
    Spot uses percent change (d_spot_pct_*).
    """
    df = out.sort_values(ENTRY_KEYS + ["Datetime"]).reset_index(drop=True).copy()
    value_cols = [m[0] for m in DELTA_METRICS]

    if tape.empty:
        for _, short, is_pct in DELTA_METRICS:
            for tag, _ in HORIZONS:
                name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
                df[name] = np.nan
        df["pe_Vega_Chg_15m"] = np.nan
        df["pe_Gamma_Chg_15m"] = np.nan
        return df

    tape_lv = (
        tape[TAPE_KEYS + ["Datetime", "anchor"] + value_cols]
        .drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
        .copy()
    )
    tape_lv["Datetime"] = pd.to_datetime(tape_lv["Datetime"])

    def merge_lag(tag: str, lb_ts: pd.Series) -> None:
        nonlocal df
        tmp = df[TAPE_KEYS].copy()
        tmp["_lb_ts"] = pd.to_datetime(lb_ts)
        base = tape_lv.rename(columns={"Datetime": "_lb_ts"})
        ren = {c: f"_b_{c}" for c in value_cols}
        base = base.rename(columns=ren)
        joined = tmp.merge(
            base[TAPE_KEYS + ["_lb_ts"] + list(ren.values())],
            on=TAPE_KEYS + ["_lb_ts"],
            how="left",
        )
        for src, short, is_pct in DELTA_METRICS:
            name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
            now = df[src].to_numpy(dtype=float)
            base_v = joined[f"_b_{src}"].to_numpy(dtype=float)
            if is_pct:
                with np.errstate(divide="ignore", invalid="ignore"):
                    out_v = np.where(
                        np.isfinite(now) & np.isfinite(base_v) & (base_v != 0),
                        (now / base_v - 1.0) * 100.0,
                        np.nan,
                    )
            else:
                out_v = np.where(np.isfinite(now) & np.isfinite(base_v), now - base_v, np.nan)
            df[name] = out_v
        if tag == "15m":
            now_v = df["pe_Vega"].to_numpy(dtype=float)
            now_g = df["pe_Gamma"].to_numpy(dtype=float)
            b_v = joined["_b_pe_Vega"].to_numpy(dtype=float)
            b_g = joined["_b_pe_Gamma"].to_numpy(dtype=float)
            df["pe_Vega_Chg_15m"] = np.where(np.isfinite(now_v) & np.isfinite(b_v), now_v - b_v, np.nan)
            df["pe_Gamma_Chg_15m"] = np.where(np.isfinite(now_g) & np.isfinite(b_g), now_g - b_g, np.nan)

    merge_lag("5m", df["Datetime"] - LOOKBACK_5M)
    merge_lag("15m", df["Datetime"] - LOOKBACK_15M)
    merge_lag("1h", df["Datetime"] - LOOKBACK_1H)

    # Per-row entry freeze + fixed 09:16
    merge_lag("entry", df["entry_datetime"])
    open_ts = df["TradeDate"].map(
        lambda d: pd.Timestamp.combine(pd.Timestamp(d).date(), ANCHOR_0916)
    )
    merge_lag("0916", open_ts)

    prior = tape_lv.loc[
        tape_lv["anchor"] == "prior_eod", TAPE_KEYS + value_cols
    ].drop_duplicates(TAPE_KEYS, keep="last")
    if prior.empty:
        for src, short, is_pct in DELTA_METRICS:
            name = f"d_spot_pct_prior_eod" if is_pct else f"d_{short}_prior_eod"
            df[name] = np.nan
    else:
        ren = {c: f"_b_{c}" for c in value_cols}
        base = prior.rename(columns=ren)
        joined = df[TAPE_KEYS].merge(base, on=TAPE_KEYS, how="left")
        for src, short, is_pct in DELTA_METRICS:
            name = f"d_spot_pct_prior_eod" if is_pct else f"d_{short}_prior_eod"
            now = df[src].to_numpy(dtype=float)
            base_v = joined[f"_b_{src}"].to_numpy(dtype=float)
            if is_pct:
                with np.errstate(divide="ignore", invalid="ignore"):
                    df[name] = np.where(
                        np.isfinite(now) & np.isfinite(base_v) & (base_v != 0),
                        (now / base_v - 1.0) * 100.0,
                        np.nan,
                    )
            else:
                df[name] = np.where(np.isfinite(now) & np.isfinite(base_v), now - base_v, np.nan)

    # 1h fallback to 0916 when t-1h missing
    for src, short, is_pct in DELTA_METRICS:
        name_1h = f"d_spot_pct_1h" if is_pct else f"d_{short}_1h"
        name_0916 = f"d_spot_pct_0916" if is_pct else f"d_{short}_0916"
        if name_1h in df.columns and name_0916 in df.columns:
            df[name_1h] = df[name_1h].combine_first(df[name_0916])

    if "pe_Vega_Chg_15m" not in df.columns:
        df["pe_Vega_Chg_15m"] = np.nan
    if "pe_Gamma_Chg_15m" not in df.columns:
        df["pe_Gamma_Chg_15m"] = np.nan
    return df


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    spot_vix: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = FOCUS_WINGS,
) -> pd.DataFrame | None:
    pp = pair_path(repo, year, quarter)
    if not pp.exists():
        print(f"  SKIP missing {pp.name}")
        return None

    schema_cols = set(pq.read_schema(pp).names)
    cols = [c for c in PAIR_KEEP if c in schema_cols]
    pair = pd.read_parquet(pp, columns=cols)
    pair["Datetime"] = pd.to_datetime(pair["Datetime"])
    pair["ExpiryDate"] = pd.to_datetime(pair["ExpiryDate"]).dt.normalize()
    if "TradeDate" not in pair.columns:
        pair["TradeDate"] = pair["Datetime"].dt.normalize()
    else:
        pair["TradeDate"] = pd.to_datetime(pair["TradeDate"]).dt.normalize()
    pair["wing_k"] = pair["wing_k"].astype(int)

    # 1) Freeze entry contracts at each 5m bar in 09:45–10:15
    entry = extract_entry_contracts(pair, wings)
    if entry.empty:
        print("  empty entry contracts in 09:45–10:15 grid")
        return None
    n_entry_times = entry["entry_datetime"].dt.time.nunique()
    print(
        f"  entry contracts={len(entry):,} "
        f"(frozen strikes @ {n_entry_times} entry times in "
        f"{TRADE_ENTRY_START}-{TRADE_ENTRY_END} / {OUTPUT_STEP_MIN}m)"
    )

    # 2) Recovery skeleton on those strikes (Datetime >= entry_datetime)
    out = build_monitor_skeleton(entry)
    if out.empty:
        print("  empty monitor skeleton")
        return None

    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    if "tte_days" not in out.columns or out["tte_days"].isna().all():
        out["tte_days"] = (out["ExpiryDate"] - out["TradeDate"]).dt.days.astype(float)

    # 3) Option tape for locked strikes → levels + lookbacks
    days = sorted(out["TradeDate"].unique())
    contracts = out[TAPE_KEYS].drop_duplicates()
    print(f"  loading option tape for locked strikes ({len(contracts)} unique strike-paths)...")
    opt = load_option_tape_for_contracts(repo, days, contracts)
    tape = build_contract_level_tape(contracts, opt, spot_vix)
    out = attach_levels_from_tape(out, tape)
    out = attach_return_since_entry(out, tape)
    if KEEP_NEGATIVE_RETURN_ONLY:
        n0 = len(out)
        out = out.loc[out["return_since_entry_pct"] < 0].copy()
        print(f"  keep return since entry < 0: {len(out):,} / {n0:,}")
        if out.empty:
            print("  no negative-return monitor rows")
            return None

    # Fill VIX gaps from spot_vix if tape missed a minute
    out = out.drop(columns=["vix_close"], errors="ignore").merge(
        spot_vix[["Datetime", "vix_close"]], on="Datetime", how="left"
    )

    out = add_multi_horizon_deltas(out, tape)

    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    out = out.merge(
        wr[["TradeDate", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]],
        on=["TradeDate", "wing_k"],
        how="left",
    )

    keep: list[str] = []
    extra = [
        "TradeDate",
        "wing_k",
        "pe_offset",
        "ce_offset",
        "entry_datetime",
        "entry_spot",
        "pair_credit",
        "entry_pair_credit",
        "return_since_entry_pct",
    ]
    for c in JOIN_KEYS + extra + list(MODEL_FEATURE_COLS):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: rows={len(out):,} | "
        f"{out['Datetime'].min()} -> {out['Datetime'].max()} | "
        f"X={sum(c in out.columns for c in MODEL_FEATURE_COLS)} | "
        f"entry_times={sorted(out['entry_datetime'].dt.time.unique())} | "
        f"unique entry wings={out['wing_k'].nunique()} | "
        f"expiries/day~{out.groupby('TradeDate')['ExpiryDate'].nunique().median():.0f}"
    )
    return out


def list_years(repo: Path) -> list[int]:
    d = repo / "data" / "features" / "v1" / "nifty" / "option_features_strangle_pair_1m"
    years: set[int] = set()
    for p in d.glob("NIFTY_STRANGLE_PAIR_FEATURES_*_Q*_1m.parquet"):
        for part in p.stem.split("_"):
            if part.isdigit() and len(part) == 4:
                years.add(int(part))
                break
    return sorted(years)


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = FOCUS_WINGS,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Wings (at entry):", list(wings))
    print(
        "Entry freeze grid:",
        TRADE_ENTRY_START,
        "->",
        TRADE_ENTRY_END,
        f"every {OUTPUT_STEP_MIN}m",
        list(entry_grid_times()),
    )
    print(
        "Monitor:",
        MONITOR_START,
        "->",
        MONITOR_END,
        f"(emit every {MONITOR_STEP_MIN}m, only t >= entry_datetime)",
    )
    print(
        "Row filter:",
        "return since entry < 0" if KEEP_NEGATIVE_RETURN_ONLY else "none (keep every monitor bar)",
    )
    print("Horizons: 5m | 15m | 1h (fallback 09:16) | since entry_datetime | since 09:16 | prior EOD -> t")
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading spot+VIX...")
    spot_vix = load_spot_vix(repo)
    print("spot_vix", spot_vix.shape)

    wr_years = sorted(set(years) | {min(years) - 1, 2023, 2024, 2025, 2026})
    print("Loading wing daily EOD for winrate...")
    daily = load_wing_daily_eod(repo, wr_years)
    winrate = build_winrate_table(daily, windows=(3, 7))
    print("winrate", winrate.shape)

    written = []
    for y in years:
        for q in (1, 2, 3, 4):
            print(f"Building {y} Q{q}...")
            df = build_quarter(repo, y, q, spot_vix=spot_vix, winrate=winrate, wings=wings)
            if df is None or df.empty:
                continue
            fp = odir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{y}_Q{q}_{int(MONITOR_STEP_MIN)}m.parquet"
            df.to_parquet(fp, index=False)
            written.append(fp)
            print("  wrote", fp.name, "rows", len(df))

    catalog = {
        "trade_entry": {
            "window_start": str(TRADE_ENTRY_START),
            "window_end": str(TRADE_ENTRY_END),
            "step_minutes": OUTPUT_STEP_MIN,
            "grid": [str(t) for t in entry_grid_times()],
            "note": (
                "pe_strike/ce_strike/wing_k frozen at each entry_datetime on the 5m grid; "
                "not re-ranked at recovery t; since-entry deltas use that entry_datetime"
            ),
        },
        "monitor_window": {
            "start": str(MONITOR_START),
            "end": str(MONITOR_END),
            "emit_step_minutes": int(MONITOR_STEP_MIN),
            "keep_negative_return_only": bool(KEEP_NEGATIVE_RETURN_ONLY),
            "note": (
                "rows only for Datetime >= entry_datetime; "
                "if keep_negative_return_only, capital return from entry to t must be < 0"
            ),
        },
        # back-compat key
        "entry_window": {
            "start": str(MONITOR_START),
            "end": str(MONITOR_END),
            "emit_step_minutes": int(MONITOR_STEP_MIN),
        },
        "focus_wings": list(wings),
        "expiries": "nearest + next-nearest at entry only",
        "horizons": {
            "5m": "t vs t-5m on entry strikes",
            "15m": "t vs t-15m on entry strikes",
            "1h": "t vs t-1h on entry strikes; if missing, fall back to 09:16",
            "entry": "t vs entry_datetime on same strikes",
            "0916": "t vs 09:16 on entry strikes",
            "prior_eod": "t vs prior day 15:15 on entry strikes",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Entry freeze on 5m grid 09:45–10:15 (not 09:45-only)",
            "Strikes locked at entry_datetime; recovery MTM uses those strikes even if wing_k vs spot changed",
            "Recovery monitor window is MONITOR_START-MONITOR_END; emit every MONITOR_STEP_MIN; only bars at/after entry",
            "Optional row filter: keep a bar only when short-strangle capital return from entry to t is negative",
            "Horizons: 5m | 15m | 1h | since entry_datetime | 09:16 | prior EOD",
            "Spot % change features: d_spot_pct_{5m,15m,1h,entry,0916,prior_eod}",
            "1h lookback falls back to 09:16 when t-1h is not on tape",
            "Levels come from option tape on locked strikes (not pair wing_k at t)",
            "No yesterday winrate; wing_winrate_3d and wing_winrate_7d on entry wing_k",
            "No underwater/MTM target baked in — join at training time",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print("Wrote", len(written), "quarter files + catalog")
    return odir
