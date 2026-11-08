"""
Lean combine helpers for **buy** (long) strangle features in 09:45–12:00.

Two-sided PE+CE pairs (wings 0..10, nearest + next expiry). Same rolling
lookbacks as the sell lean-15m combine:

  - t vs t-5m
  - t vs t-15m
  - t vs t-30m
  - t vs 09:16
  - t vs prior EOD 15:15

Trend (spot path from 09:15):
  - path_eff — signed path efficiency
  - move_vs_r5 — signed overnight move in R5 units

Labels (joined when target parquets exist):
  return_30m_pct, return_1h_pct, return_2h_pct

Win-rate: prior 3d/7d hit-rate of return_1h_pct > 0 at 09:45 snapshot.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOCUS_WINGS = tuple(range(0, 11))  # wing_k 0..10
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(12, 0)
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0945 = dt_time(9, 45)  # winrate target snapshot only
ANCHOR_0916 = dt_time(9, 16)
LOOKBACK_5M = pd.Timedelta(minutes=5)
LOOKBACK_15M = pd.Timedelta(minutes=15)
LOOKBACK_30M = pd.Timedelta(minutes=30)
TREND_ANCHOR_MIN = 9 * 60 + 15  # 09:15 for path_eff
EOD_MIN = 15 * 60 + 15

# Extended tape times needed for lookbacks into the output window
TAPE_START = dt_time(9, 16)  # include 09:16
TAPE_END = ENTRY_END

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
CONTRACT_KEYS = ["TradeDate", "wing_k", "ExpiryDate", "pe_strike", "ce_strike"]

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
    ("5m", "t_minus_5m"),       # e.g. 09:55 vs 10:00
    ("15m", "t_minus_15m"),     # e.g. 09:45 vs 10:00 (rolling)
    ("30m", "t_minus_30m"),     # e.g. 09:45 vs 10:15 (rolling)
    ("0916", "anchor_0916"),    # 09:16 vs t
    ("prior_eod", "prior_eod"), # prior 15:15 vs t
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
]

MODEL_DELTAS: list[str] = []
for _src, short, _is_pct in DELTA_METRICS:
    for tag, _ in HORIZONS:
        if short == "spot":
            MODEL_DELTAS.append(f"d_spot_pct_{tag}")
        else:
            MODEL_DELTAS.append(f"d_{short}_{tag}")

MODEL_TREND = [
    "path_eff",      # signed path efficiency from 09:15 → t
    "move_vs_r5",    # signed overnight move in R5 day-range units
]

MODEL_WINRATE = ["wing_winrate_3d", "wing_winrate_7d"]

MODEL_FEATURE_COLS = (
    MODEL_STRUCTURE + MODEL_LEVELS + MODEL_DELTAS + MODEL_TREND + MODEL_WINRATE
)

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m") and not c.endswith(("_15m", "_30m"))],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m")],
    "delta_30m": [c for c in MODEL_DELTAS if c.endswith("_30m")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "trend_spot": MODEL_TREND,
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "OTM wing distance 0..10"},
    "tte_days": {"group": "structure", "why": "Calendar days to expiry at bar"},
    "is_nearest_expiry": {"group": "structure", "why": "1 if weekly/nearest expiry wing"},
    "is_next_nearest_expiry": {"group": "structure", "why": "1 if next expiry (only two kept)"},
    "day_of_week": {"group": "structure", "why": "Mon=0..Fri=4"},
    "is_expiry_day": {"group": "structure", "why": "TradeDate == ExpiryDate"},
    "vix_close": {"group": "levels", "why": "India VIX at t"},
    "pair_iv_mean": {"group": "levels", "why": "Mean PE/CE IV at t"},
    "pe_IV": {"group": "levels", "why": "PE IV at t"},
    "ce_IV": {"group": "levels", "why": "CE IV at t"},
    "abs_delta_sum": {"group": "levels", "why": "|dPE|+|dCE| at t"},
    "pe_Vega": {"group": "levels", "why": "PE vega at t"},
    "ce_Vega": {"group": "levels", "why": "CE vega at t"},
    "pe_Gamma": {"group": "levels", "why": "PE gamma at t"},
    "ce_Gamma": {"group": "levels", "why": "CE gamma at t"},
    "pe_Vega_Chg_15m": {"group": "levels", "why": "Pair-lib 15m PE vega chg"},
    "pe_Gamma_Chg_15m": {"group": "levels", "why": "Pair-lib 15m PE gamma chg"},
    "pair_credit_pct_spot": {"group": "levels", "why": "Pair premium / spot at t (debit for buy)"},
    "wing_winrate_3d": {"group": "winrate", "why": "Prior 3d hit-rate for wing (buy 1h>0)"},
    "wing_winrate_7d": {"group": "winrate", "why": "Prior 7d hit-rate for wing (buy 1h>0)"},
}
FEATURE_EXPLAINABILITY["path_eff"] = {
    "group": "trend",
    "why": "Signed path efficiency from 09:15→t: (S_t-S_0915)/sum|dS|",
}
FEATURE_EXPLAINABILITY["move_vs_r5"] = {
    "group": "trend",
    "why": "Signed overnight move (S_t - prior_EOD) / (prior_EOD * R5)",
}
for c in MODEL_DELTAS:
    if c.endswith("_30m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_30m",
            "why": "Value at t minus value at t-30m",
        }
    elif c.endswith("_15m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_15m",
            "why": "Value at t minus value at t-15m (e.g. 09:45 vs 10:00)",
        }
    elif c.endswith("_5m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_5m",
            "why": "Value at t minus value at t-5m (e.g. 09:55 vs 10:00)",
        }
    elif c.endswith("_0916"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0916",
            "why": "Value at t minus same-contract value at 09:16",
        }
    elif c.endswith("_prior_eod"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_prior_eod",
            "why": "Value at t minus prior trading-day 15:15 (overnight into t)",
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
        / "combine_data_buy_strangle_pnl_0945_1200_lean_15m"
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


def spot_raw_path(repo: Path) -> Path:
    return repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"


def vix_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"


LABEL_COLS = ["return_30m_pct", "return_1h_pct", "return_2h_pct"]
WINRATE_LABEL = "return_1h_pct"  # buy win = 1h return > 0
TARGET_STEM = "NIFTY_TARGET_BUY_STRANGLE_PNL_30M_1H_2H_0945_1200"
COMBINE_STEM = "NIFTY_COMBINED_BUY_STRANGLE_0945_1200"

def target_buy_dir(repo: Path) -> Path:
    return (
        repo / "data" / "features" / "v1" / "nifty"
        / "target_variable_buy_strangle_pnl_30m_1h_2h_0945_1200"
    )

def target_eod_dir(repo: Path) -> Path:
    """Alias — buy target dir (kept name for minimal call-site churn)."""
    return target_buy_dir(repo)


def option_processed_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"



def build_spot_trend_context(repo: Path) -> pd.DataFrame:
    """Minute path_eff + move_vs_r5 (and helper spot %) for the entry window.

    path_eff: signed (S_t - S_0915) / sum|dS| from 09:15→t
    move_vs_r5: signed (S_t - prior_EOD) / (prior_EOD * mean recent day-range%)
    """
    fp = spot_raw_path(repo)
    if not fp.exists():
        raise FileNotFoundError(fp)
    spot = pd.read_csv(fp, parse_dates=["Date"])
    spot = spot.rename(columns={"Date": "Datetime"})
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    spot["day"] = spot["Datetime"].dt.normalize()
    spot["minute"] = spot["Datetime"].dt.hour * 60 + spot["Datetime"].dt.minute
    spot["Close"] = pd.to_numeric(spot["Close"], errors="coerce")
    spot["High"] = pd.to_numeric(spot["High"], errors="coerce")
    spot["Low"] = pd.to_numeric(spot["Low"], errors="coerce")
    spot = spot.sort_values("Datetime").drop_duplicates(["day", "minute"], keep="last")

    eod = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in sorted(spot["day"].unique())]
    c_map = {pd.Timestamp(d): float(eod.loc[d]) for d in eod.index}
    high = spot.groupby("day")["High"].max()
    low = spot.groupby("day")["Low"].min()
    r_map: dict[pd.Timestamp, float] = {}
    for i, day in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[day] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan

    entry_lo = ENTRY_START.hour * 60 + ENTRY_START.minute
    entry_hi = ENTRY_END.hour * 60 + ENTRY_END.minute
    rows: list[dict] = []
    for day, g in spot.groupby("day", sort=True):
        day = pd.Timestamp(day)
        g = g.sort_values("minute")
        mins = g["minute"].to_numpy(dtype=int)
        closes = g["Close"].to_numpy(dtype=float)
        by_m = {int(m): float(c) for m, c in zip(mins, closes) if np.isfinite(c)}
        if TREND_ANCHOR_MIN not in by_m:
            continue
        p0 = by_m[TREND_ANCHOR_MIN]
        i_day = days.index(day) if day in days else -1
        prior = days[i_day - 1] if i_day > 0 else None
        prior_eod = c_map.get(prior, np.nan) if prior is not None else np.nan
        r5 = r_map.get(day, np.nan)

        acc = 0.0
        prev = p0
        for i, minute in enumerate(mins):
            minute = int(minute)
            px = float(closes[i])
            if not np.isfinite(px):
                continue
            if minute >= TREND_ANCHOR_MIN:
                if i > 0 and int(mins[i - 1]) >= TREND_ANCHOR_MIN:
                    acc += abs(px - prev)
                prev = px
            if minute < entry_lo or minute > entry_hi:
                continue
            er = (px - p0) / acc if acc > 0 else np.nan
            mval = np.nan
            if np.isfinite(prior_eod) and prior_eod > 0 and np.isfinite(r5) and r5 > 0:
                mval = (px - float(prior_eod)) / (float(prior_eod) * float(r5))
            rows.append(
                {
                    "Datetime": day + pd.Timedelta(minutes=minute),
                    "path_eff": float(er) if np.isfinite(er) else np.nan,
                    "move_vs_r5": float(mval) if np.isfinite(mval) else np.nan,
                }
            )
    out = pd.DataFrame(rows)
    if not out.empty:
        out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    print(f"Spot trend minutes={len(out):,}")
    return out


def filter_output_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["Datetime"].dt.time
    return df.loc[(t >= ENTRY_START) & (t <= ENTRY_END)].copy()


def keep_nearest_two_expiries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only nearest + next-nearest expiry per TradeDate (and minute).
    Pair store already builds N_ENTRY_EXPIRIES=2; this enforces it.
    """
    out = df.copy()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    # rank expiries within each minute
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

    candidates = [
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2021_2022.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2023_present.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2026_present.parquet",
    ]
    # CSV only when matching parquet is missing
    for stem in ("INDIA_VIX_1m_2021_2022", "INDIA_VIX_1m_2023_present", "INDIA_VIX_1m_2026_present"):
        pq = repo / "data" / "raw_data" / "india_vix" / f"{stem}.parquet"
        csv = repo / "data" / "raw_data" / "india_vix" / f"{stem}.csv"
        if not pq.exists() and csv.exists():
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
        raise FileNotFoundError("India VIX not found")

    # Later files win on overlapping timestamps (e.g. 2026_present over 2023_present)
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
            fp = tdir / f"{TARGET_STEM}_{y}_Q{q}_1m.parquet"
            if not fp.exists():
                continue
            need = ["Datetime", "TradeDate", "wing_k", WINRATE_LABEL]
            df = pd.read_parquet(fp, columns=need)
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].dt.time == ANCHOR_0945]
            if df.empty:
                continue
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
            df["wing_k"] = df["wing_k"].astype(int)
            frames.append(df[["TradeDate", "wing_k", WINRATE_LABEL]])
    if not frames:
        raise FileNotFoundError(
            f"no buy target files for winrate under {tdir} ({TARGET_STEM}_*). "
            "Run the buy target notebook first."
        )
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["TradeDate", "wing_k"])
        .drop_duplicates(["TradeDate", "wing_k"], keep="last")
    )


def build_winrate_table(daily: pd.DataFrame, windows: tuple[int, ...] = (3, 7)) -> pd.DataFrame:
    rows = []
    for _, g in daily.groupby("wing_k"):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (g[WINRATE_LABEL] > 0).astype(float)
        for w in windows:
            g[f"wing_winrate_{w}d"] = g["win"].shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _prior_trade_date_map(trade_dates: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, pd.Timestamp | None]:
    days = sorted({pd.Timestamp(d).normalize() for d in trade_dates})
    return {d: (days[i - 1] if i else None) for i, d in enumerate(days)}


def _in_session_tape(t: dt_time) -> bool:
    return (t == SESSION_EOD) or (TAPE_START <= t <= TAPE_END)


def load_option_tape_for_contracts(
    repo: Path,
    days: list[pd.Timestamp],
    contracts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Load PE/CE IV/Delta/Gamma/Vega/Spot for contract strikes/expiries
    at prior EOD + 09:16..12:00 (for lookbacks).
    """
    days = [pd.Timestamp(d).normalize() for d in days]
    prev_map = _prior_trade_date_map(days)
    need_days = set(days)
    for d in days:
        p = prev_map.get(d)
        if p is not None:
            need_days.add(p)

    strikes = set(contracts["pe_strike"].astype(int)) | set(contracts["ce_strike"].astype(int))
    expiries = set(pd.to_datetime(contracts["ExpiryDate"]).dt.normalize())
    years = sorted({d.year for d in need_days})

    opt_cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "IV", "Delta", "Gamma", "Vega", "Spot_Close"]
    frames = []
    for y in years:
        fp = option_processed_path(repo, y)
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=opt_cols)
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
        df = df.loc[df["Datetime"].dt.time.map(_in_session_tape)]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    opt = pd.concat(frames, ignore_index=True)
    return opt.sort_values("Datetime").drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )


def build_contract_level_tape(
    out_bars: pd.DataFrame,
    opt: pd.DataFrame,
    spot_vix: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per (contract, Datetime) with levels needed for lookbacks.
    Includes prior-EOD rows keyed by *current* TradeDate via merge later.
    """
    if opt.empty:
        return pd.DataFrame()

    opt = opt.copy()
    opt["t"] = opt["Datetime"].dt.time
    lu = opt.set_index(["TradeDate", "ExpiryDate", "StrikePrice", "CE_PE", "t"])

    vix = spot_vix[["Datetime", "vix_close"]].dropna().copy()
    vix["Datetime"] = pd.to_datetime(vix["Datetime"])
    vix_map = dict(zip(vix["Datetime"], vix["vix_close"].astype(float)))

    def leg_at(day, exp, strike, leg, t):
        key = (pd.Timestamp(day).normalize(), pd.Timestamp(exp).normalize(), int(strike), leg, t)
        try:
            row = lu.loc[key]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        return row

    def g(row, col):
        if row is None:
            return np.nan
        val = row[col] if col in row.index else np.nan
        return float(val) if pd.notna(val) else np.nan

    def pair_mean(a, b):
        a_ok, b_ok = np.isfinite(a), np.isfinite(b)
        if a_ok and b_ok:
            return 0.5 * (a + b)
        if a_ok:
            return a
        if b_ok:
            return b
        return np.nan

    # Unique contracts from output bars
    contracts = (
        out_bars[CONTRACT_KEYS]
        .drop_duplicates()
        .assign(
            TradeDate=lambda d: pd.to_datetime(d["TradeDate"]).dt.normalize(),
            ExpiryDate=lambda d: pd.to_datetime(d["ExpiryDate"]).dt.normalize(),
        )
    )
    prev_map = _prior_trade_date_map(contracts["TradeDate"].unique())

    # Timestamps to materialize per trade day: 09:16 and every minute 09:30..10:15
    # (09:30 needed for 15m lookback at 09:45; 09:40 also covers 5m)
    session_times = [ANCHOR_0916] + [
        t.time()
        for t in pd.date_range("1990-01-01 09:30:00", "1990-01-01 10:15:00", freq="1min")
    ]

    rows: list[dict] = []
    for _, c in contracts.iterrows():
        day = pd.Timestamp(c["TradeDate"]).normalize()
        exp = pd.Timestamp(c["ExpiryDate"]).normalize()
        pe_k, ce_k = int(c["pe_strike"]), int(c["ce_strike"])
        wk = int(c["wing_k"])
        prev = prev_map.get(day)

        # prior EOD snapshot (stored under TradeDate=day for easy join)
        if prev is not None:
            pe = leg_at(prev, exp, pe_k, "PE", SESSION_EOD)
            ce = leg_at(prev, exp, ce_k, "CE", SESSION_EOD)
            spot = g(pe, "Spot_Close") if np.isfinite(g(pe, "Spot_Close")) else g(ce, "Spot_Close")
            ts_prev = pd.Timestamp.combine(prev.date(), SESSION_EOD)
            rows.append(
                {
                    "TradeDate": day,
                    "wing_k": wk,
                    "ExpiryDate": exp,
                    "pe_strike": pe_k,
                    "ce_strike": ce_k,
                    "Datetime": ts_prev,  # actual prior timestamp
                    "anchor": "prior_eod",
                    "pair_iv_mean": pair_mean(g(pe, "IV"), g(ce, "IV")),
                    "pe_IV": g(pe, "IV"),
                    "ce_IV": g(ce, "IV"),
                    "abs_delta_sum": (
                        abs(g(pe, "Delta")) + abs(g(ce, "Delta"))
                        if np.isfinite(g(pe, "Delta")) and np.isfinite(g(ce, "Delta"))
                        else np.nan
                    ),
                    "pe_Vega": g(pe, "Vega"),
                    "ce_Vega": g(ce, "Vega"),
                    "pe_Gamma": g(pe, "Gamma"),
                    "Spot_Close": spot,
                    "vix_close": float(vix_map[ts_prev]) if ts_prev in vix_map else np.nan,
                    "pair_credit_pct_spot": np.nan,  # not from option tape
                }
            )

        for t in session_times:
            pe = leg_at(day, exp, pe_k, "PE", t)
            ce = leg_at(day, exp, ce_k, "CE", t)
            if pe is None and ce is None:
                continue
            spot = g(pe, "Spot_Close") if np.isfinite(g(pe, "Spot_Close")) else g(ce, "Spot_Close")
            ts = pd.Timestamp.combine(day.date(), t)
            rows.append(
                {
                    "TradeDate": day,
                    "wing_k": wk,
                    "ExpiryDate": exp,
                    "pe_strike": pe_k,
                    "ce_strike": ce_k,
                    "Datetime": ts,
                    "anchor": "session",
                    "pair_iv_mean": pair_mean(g(pe, "IV"), g(ce, "IV")),
                    "pe_IV": g(pe, "IV"),
                    "ce_IV": g(ce, "IV"),
                    "abs_delta_sum": (
                        abs(g(pe, "Delta")) + abs(g(ce, "Delta"))
                        if np.isfinite(g(pe, "Delta")) and np.isfinite(g(ce, "Delta"))
                        else np.nan
                    ),
                    "pe_Vega": g(pe, "Vega"),
                    "ce_Vega": g(ce, "Vega"),
                    "pe_Gamma": g(pe, "Gamma"),
                    "Spot_Close": spot,
                    "vix_close": float(vix_map[ts]) if ts in vix_map else np.nan,
                    "pair_credit_pct_spot": np.nan,
                }
            )

    return pd.DataFrame(rows)


def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """
    For each output bar at t, attach:
      d_*_5m, d_*_15m, d_*_0916, d_*_prior_eod
    Prefer pair-bar levels for current; lookbacks from tape (and pair for credit/5m/15m inside window).
    """
    df = out.sort_values(CONTRACT_KEYS + ["Datetime"]).copy()

    # Prefer current-bar credit from pair; fill tape credit from pair via merge on exact Datetime
    tape_use = tape.copy()
    if not tape_use.empty:
        credit_map = df.set_index(CONTRACT_KEYS + ["Datetime"])["pair_credit_pct_spot"]
        # update tape credit where we have pair bars
        idx = list(zip(
            tape_use["TradeDate"],
            tape_use["wing_k"],
            tape_use["ExpiryDate"],
            tape_use["pe_strike"],
            tape_use["ce_strike"],
            tape_use["Datetime"],
        ))
        # slower but clear: merge pair levels onto tape for overlapping timestamps
        pair_levels = df[
            CONTRACT_KEYS
            + [
                "Datetime",
                "pair_iv_mean",
                "pe_IV",
                "ce_IV",
                "abs_delta_sum",
                "pe_Vega",
                "ce_Vega",
                "pe_Gamma",
                "Spot_Close",
                "vix_close",
                "pair_credit_pct_spot",
            ]
        ].copy()
        tape_use = tape_use.merge(
            pair_levels,
            on=CONTRACT_KEYS + ["Datetime"],
            how="left",
            suffixes=("", "_pair"),
        )
        for col in [
            "pair_iv_mean",
            "pe_IV",
            "ce_IV",
            "abs_delta_sum",
            "pe_Vega",
            "ce_Vega",
            "pe_Gamma",
            "Spot_Close",
            "vix_close",
            "pair_credit_pct_spot",
        ]:
            pair_col = f"{col}_pair"
            if pair_col in tape_use.columns:
                tape_use[col] = tape_use[pair_col].combine_first(tape_use[col])
                tape_use.drop(columns=[pair_col], inplace=True)

    # Build lookup: contract + Datetime -> metrics
    value_cols = [m[0] for m in DELTA_METRICS]
    if tape_use.empty:
        for _, short, is_pct in DELTA_METRICS:
            for tag, _ in HORIZONS:
                name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
                df[name] = np.nan
        return df

    lu = tape_use.set_index(CONTRACT_KEYS + ["Datetime"])[value_cols]

    def lookup_row(keys_tuple, ts):
        key = keys_tuple + (ts,)
        try:
            row = lu.loc[key]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        return row

    # Precompute anchors per contract (fixed clock + prior EOD only)
    anchors = {}
    for keys, g in tape_use.groupby(CONTRACT_KEYS, sort=False):
        day = pd.Timestamp(keys[0]).normalize()
        g = g.sort_values("Datetime")
        ts_0916 = pd.Timestamp.combine(day.date(), ANCHOR_0916)
        # prior eod: tape rows with anchor==prior_eod (Datetime is previous day 15:15)
        prior_rows = g.loc[g["anchor"] == "prior_eod"] if "anchor" in g.columns else g.iloc[0:0]
        prior_ts = prior_rows["Datetime"].iloc[-1] if len(prior_rows) else None
        anchors[keys] = {"0916": ts_0916, "prior_eod": prior_ts}

    # Vectorized-ish loop over output bars
    records = {c: [] for c in MODEL_DELTAS}
    for _, r in df.iterrows():
        keys = (
            pd.Timestamp(r["TradeDate"]).normalize(),
            int(r["wing_k"]),
            pd.Timestamp(r["ExpiryDate"]).normalize(),
            int(r["pe_strike"]),
            int(r["ce_strike"]),
        )
        t_now = pd.Timestamp(r["Datetime"])
        cur = {src: r.get(src, np.nan) for src, _, _ in DELTA_METRICS}
        a = anchors.get(keys, {})

        # lookback timestamps
        ts_5m = t_now - LOOKBACK_5M
        ts_15m = t_now - LOOKBACK_15M
        ts_30m = t_now - LOOKBACK_30M
        ts_0916 = a.get("0916")
        ts_prior = a.get("prior_eod")

        lb_rows = {
            "5m": lookup_row(keys, ts_5m),
            "15m": lookup_row(keys, ts_15m),
            "30m": lookup_row(keys, ts_30m),
            "0916": lookup_row(keys, ts_0916) if ts_0916 is not None else None,
            "prior_eod": lookup_row(keys, ts_prior) if ts_prior is not None else None,
        }

        for src, short, is_pct in DELTA_METRICS:
            now = cur.get(src, np.nan)
            now = float(now) if pd.notna(now) else np.nan
            for tag, _ in HORIZONS:
                name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
                lb = lb_rows[tag]
                if lb is None:
                    records[name].append(np.nan)
                    continue
                base = lb[src] if src in lb.index else np.nan
                base = float(base) if pd.notna(base) else np.nan
                if not (np.isfinite(now) and np.isfinite(base)):
                    records[name].append(np.nan)
                elif is_pct:
                    records[name].append((now / base - 1.0) * 100.0 if base != 0 else np.nan)
                else:
                    records[name].append(now - base)

    for name, vals in records.items():
        df[name] = vals
    return df


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    spot_vix: pd.DataFrame,
    winrate: pd.DataFrame,
    spot_trend: pd.DataFrame | None = None,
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
    pair = pair.loc[pair["wing_k"].isin(list(wings))]
    pair = filter_output_window(pair)
    if pair.empty:
        print("  empty after window/wing filter")
        return None

    pair = keep_nearest_two_expiries(pair)

    if "pe_IV" in pair.columns and "ce_IV" in pair.columns:
        pair = pair.loc[(pair["pe_IV"] > 0.01) & (pair["ce_IV"] > 0.01)]

    out = pair.merge(spot_vix[["Datetime", "vix_close"]], on="Datetime", how="left")
    out["abs_delta_sum"] = out["pe_Delta"].abs() + out["ce_Delta"].abs()
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)

    if spot_trend is not None and len(spot_trend):
        out = out.merge(spot_trend[["Datetime"] + list(MODEL_TREND)], on="Datetime", how="left")
    else:
        for c in MODEL_TREND:
            out[c] = np.nan

    # option tape for 09:16 / 5m / 15m / 30m / prior EOD lookbacks
    days = sorted(out["TradeDate"].unique())
    contracts = out[CONTRACT_KEYS].drop_duplicates()
    print(f"  loading option tape for lookbacks ({len(contracts)} contracts)...")
    opt = load_option_tape_for_contracts(repo, days, contracts)
    tape = build_contract_level_tape(out, opt, spot_vix)
    out = add_multi_horizon_deltas(out, tape)

    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    out = out.merge(
        wr[["TradeDate", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]],
        on=["TradeDate", "wing_k"],
        how="left",
    )

    # Join buy horizon labels when target parquet exists
    tfp = target_buy_dir(repo) / f"{TARGET_STEM}_{year}_Q{quarter}_1m.parquet"
    if tfp.exists():
        tgt = pd.read_parquet(tfp)
        tgt["Datetime"] = pd.to_datetime(tgt["Datetime"])
        tgt["ExpiryDate"] = pd.to_datetime(tgt["ExpiryDate"]).dt.normalize()
        use = [c for c in JOIN_KEYS + LABEL_COLS if c in tgt.columns]
        out = out.merge(tgt[use].drop_duplicates(JOIN_KEYS), on=JOIN_KEYS, how="left")
        print(f"  joined labels from {tfp.name} | labelled={(out[LABEL_COLS[0]].notna().mean()*100):.1f}%")
    else:
        print(f"  WARN missing labels {tfp.name} — features only")

    keep: list[str] = []
    for c in JOIN_KEYS + ["TradeDate", "pe_offset", "ce_offset"] + list(MODEL_FEATURE_COLS) + list(LABEL_COLS):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: rows={len(out):,} | "
        f"{out['Datetime'].min()} -> {out['Datetime'].max()} | "
        f"X={sum(c in out.columns for c in MODEL_FEATURE_COLS)} | "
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
    print("Wings:", list(wings))
    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Horizons: 5m | 15m | 30m | since 09:16 | prior EOD -> t")
    print("Trend: path_eff | move_vs_r5")
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading spot+VIX...")
    spot_vix = load_spot_vix(repo)
    print("spot_vix", spot_vix.shape)

    print("Loading spot trend (path_eff / move_vs_r5)...")
    spot_trend = build_spot_trend_context(repo)
    print("spot_trend", spot_trend.shape)

    wr_years = sorted(set(years) | {min(years) - 1, 2023, 2024, 2025, 2026})
    print("Loading wing daily buy-1h for winrate...")
    daily = load_wing_daily_eod(repo, wr_years)
    winrate = build_winrate_table(daily, windows=(3, 7))
    print("winrate", winrate.shape)

    written = []
    for y in years:
        for q in (1, 2, 3, 4):
            print(f"Building {y} Q{q}...")
            df = build_quarter(
                repo, y, q, spot_vix=spot_vix, winrate=winrate, spot_trend=spot_trend, wings=wings
            )
            if df is None or df.empty:
                continue
            fp = odir / f"{COMBINE_STEM}_{y}_Q{q}_1m.parquet"
            df.to_parquet(fp, index=False)
            written.append(fp)
            print("  wrote", fp.name, "rows", len(df))

    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "focus_wings": list(wings),
        "expiries": "nearest + next-nearest only",
        "horizons": {
            "5m": "t vs t-5m (e.g. 09:55 vs 10:00)",
            "15m": "t vs t-15m (e.g. 09:45 vs 10:00)",
            "30m": "t vs t-30m",
            "0916": "t vs 09:16",
            "prior_eod": "t vs prior day 15:15",
        },
        "trend": {"path_eff": "signed 09:15→t", "move_vs_r5": "signed overnight / R5"},
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "side": "buy",
        "label_cols": list(LABEL_COLS),
        "winrate_label": WINRATE_LABEL,
        "notes": [
            "Buy (long) strangle two-sided PE+CE features, window 09:45-12:00",
            "Horizons include 30m; trend features path_eff + move_vs_r5",
            "Labels: return_30m_pct / return_1h_pct / return_2h_pct",
            "Winrate uses prior return_1h_pct > 0 at 09:45",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print("Wrote", len(written), "quarter files + catalog")
    return odir
