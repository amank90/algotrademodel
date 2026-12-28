"""
Lean combine for strangle forward-horizon entries (09:45–13:15 @ 5m).

Universe + labels come from
`target_variable_strangle_pnl_90_120_hourly_1515_0930_1430`
(from target_variable_nifty_strangle_pnl_60_90_120m_0930_1430_5m).

Predict whether a short strangle is worth entering for **90m** / **120m** exits.

Features are evaluated at each signal bar t (not a fixed morning snapshot):
  - structure / IV / greeks / credit / OI at t
  - rolling deltas: t vs t-5m, t-15m, t-30m (+ optional 09:16 / prior EOD)
  - path_eff (session), path_eff_30m, path_eff_1h; move_vs_r5
  - S/R breaks on 15m / 30m / 1h windows (1h falls back to session-open if short)
  - OI change over 15m / 30m / 1h (1h falls back to day-open OI if short)
  - wing winrate at the same HH:MM from prior sessions
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOCUS_WINGS = tuple(range(0, 11))
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(13, 15)
SIGNAL_INTERVAL_MIN = 5
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0915 = 9 * 60 + 15
ANCHOR_0916 = dt_time(9, 16)
EOD_MIN = 15 * 60 + 15
TAPE_START_MIN = 9 * 60 + 15
TAPE_END_MIN = 13 * 60 + 15
N_ENTRY_EXPIRIES = 2

POS_THRESHOLD = 0.0  # y_pos_* = 1 if return_*_pct > this

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
CONTRACT_KEYS = ["TradeDate", "wing_k", "ExpiryDate", "pe_strike", "ce_strike"]
LABEL_COLS = [
    "return_90m_pct",
    "return_120m_pct",
    "return_180m_pct",
    "max_adverse_return_pct_90m",
    "max_adverse_return_pct_120m",
    "max_adverse_return_pct_180m",
    "hold_minutes_90m",
    "hold_minutes_120m",
    "hold_minutes_180m",
    "direct_eod",
    "remaining_to_session_end_min",
    "y_pos_90m",
    "y_pos_120m",
    "y_pos_180m",
]

LEVEL_METRICS = [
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
HORIZONS = ["5m", "15m", "30m", "0916", "prior_eod"]
HORIZON_OFFSET = {"5m": 5, "15m": 15, "30m": 30}
OI_LOOKBACKS = {"15m": 15, "30m": 30, "1h": 60}
SR_WINDOWS = {"15m": 15, "30m": 30, "1h": 60}

MODEL_STRUCTURE = [
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "is_next_nearest_expiry",
    "day_of_week",
    "is_expiry_day",
    "minutes_left_session",
    "minutes_to_eod",  # alias of minutes_left_session (15:15)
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
    "ce_Vega_Chg_15m",
    "pe_Gamma_Chg_15m",
    "ce_Gamma_Chg_15m",
    "pair_credit_pct_spot",
    "path_eff",
    "path_eff_30m",
    "path_eff_1h",
    "move_vs_r5",
    "pe_OI",
    "ce_OI",
    "pair_oi_sum",
]
MODEL_SR_BREAK = [
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "broke_roll30_high",
    "broke_roll30_low",
    "broke_roll1h_high",
    "broke_roll1h_low",
    "range_loc",
    "range_loc_15m",
    "range_loc_30m",
    "range_loc_1h",
    "break_up_thrust",
    "break_dn_thrust",
    "break_up_age_min",
    "break_dn_age_min",
    "false_break_up_15m",
    "false_break_dn_15m",
    "broke_vwap",
    "dist_vwap_pct",
    "mins_above_resist_15",
    "mins_below_support_15",
    "mins_above_resist_30",
    "mins_below_support_30",
    "extension_from_break_pct",
]
MODEL_OI = [
    "d_pe_oi_15m",
    "d_ce_oi_15m",
    "d_pair_oi_15m",
    "d_pe_oi_30m",
    "d_ce_oi_30m",
    "d_pair_oi_30m",
    "d_pe_oi_1h",
    "d_ce_oi_1h",
    "d_pair_oi_1h",
    "oi_1h_used_day_open",
]
MODEL_DELTAS: list[str] = []
for _src, short, is_pct in LEVEL_METRICS:
    for tag in HORIZONS:
        MODEL_DELTAS.append(f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}")
MODEL_WINRATE = [
    "wing_winrate_3d_90m",
    "wing_winrate_7d_90m",
    "wing_winrate_3d_120m",
    "wing_winrate_7d_120m",
    "wing_winrate_3d_180m",
    "wing_winrate_7d_180m",
]
MODEL_FEATURE_COLS = (
    MODEL_STRUCTURE + MODEL_LEVELS + MODEL_SR_BREAK + MODEL_OI + MODEL_DELTAS + MODEL_WINRATE
)

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "sr_break": MODEL_SR_BREAK,
    "oi_change": MODEL_OI,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m")],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m")],
    "delta_30m": [c for c in MODEL_DELTAS if c.endswith("_30m")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "ATM steps 0..10 (PE -k / CE +k)"},
    "tte_days": {"group": "structure", "why": "Calendar days TradeDate→ExpiryDate"},
    "is_nearest_expiry": {"group": "structure", "why": "1 if nearest listed expiry that day"},
    "is_next_nearest_expiry": {"group": "structure", "why": "1 if next-nearest expiry"},
    "day_of_week": {"group": "structure", "why": "Mon=0 … Fri=4"},
    "is_expiry_day": {"group": "structure", "why": "1 if TradeDate == ExpiryDate"},
    "minutes_left_session": {"group": "structure", "why": "Minutes from bar clock to 15:15"},
    "minutes_to_eod": {"group": "structure", "why": "Same as minutes_left_session (minutes until 15:15)"},
    "vix_close": {"group": "levels", "why": "India VIX at entry bar t"},
    "pair_iv_mean": {"group": "levels", "why": "Mean PE/CE IV at t"},
    "pe_IV": {"group": "levels", "why": "PE IV at t"},
    "ce_IV": {"group": "levels", "why": "CE IV at t"},
    "abs_delta_sum": {"group": "levels", "why": "|PE delta| + |CE delta| at t"},
    "pe_Vega": {"group": "levels", "why": "PE vega at t"},
    "ce_Vega": {"group": "levels", "why": "CE vega at t"},
    "pe_Gamma": {"group": "levels", "why": "PE gamma at t"},
    "ce_Gamma": {"group": "levels", "why": "CE gamma at t"},
    "pe_Vega_Chg_15m": {"group": "levels", "why": "PE vega(t) - vega(t-15m)"},
    "ce_Vega_Chg_15m": {"group": "levels", "why": "CE vega(t) - vega(t-15m)"},
    "pe_Gamma_Chg_15m": {"group": "levels", "why": "PE gamma(t) - gamma(t-15m)"},
    "ce_Gamma_Chg_15m": {"group": "levels", "why": "CE gamma(t) - gamma(t-15m)"},
    "pair_credit_pct_spot": {"group": "levels", "why": "(PE+CE price) / spot at t"},
    "path_eff": {"group": "levels", "why": "Path efficiency from 09:15 close to t"},
    "path_eff_30m": {"group": "levels", "why": "Path efficiency over last 30m; if shorter history, from 09:15"},
    "path_eff_1h": {"group": "levels", "why": "Path efficiency over last 60m; if shorter history, from 09:15"},
    "move_vs_r5": {"group": "levels", "why": "|spot_t - yday 15:15| / (yday×normal day range); updates each bar"},
    "pe_OI": {"group": "levels", "why": "PE open interest at t"},
    "ce_OI": {"group": "levels", "why": "CE open interest at t"},
    "pair_oi_sum": {"group": "levels", "why": "PE OI + CE OI at t"},
    "broke_sess_high": {"group": "sr_break", "why": "1 if close > max high from 09:15 to prior minute"},
    "broke_sess_low": {"group": "sr_break", "why": "1 if close < min low from 09:15 to prior minute"},
    "broke_roll15_high": {"group": "sr_break", "why": "1 if close > prior 15m high (from open if <15m history)"},
    "broke_roll15_low": {"group": "sr_break", "why": "1 if close < prior 15m low (from open if <15m history)"},
    "broke_roll30_high": {"group": "sr_break", "why": "1 if close > prior 30m high (from open if <30m history)"},
    "broke_roll30_low": {"group": "sr_break", "why": "1 if close < prior 30m low (from open if <30m history)"},
    "broke_roll1h_high": {"group": "sr_break", "why": "1 if close > prior 60m high (from open if <60m history)"},
    "broke_roll1h_low": {"group": "sr_break", "why": "1 if close < prior 60m low (from open if <60m history)"},
    "range_loc": {"group": "sr_break", "why": "(close - sess_low) / (sess_high - sess_low) at t"},
    "range_loc_15m": {"group": "sr_break", "why": "Position in last-15m range (open fallback)"},
    "range_loc_30m": {"group": "sr_break", "why": "Position in last-30m range (open fallback)"},
    "range_loc_1h": {"group": "sr_break", "why": "Position in last-60m range (open fallback)"},
    "break_up_thrust": {"group": "sr_break", "why": "Upside break size / prior day range"},
    "break_dn_thrust": {"group": "sr_break", "why": "Downside break size / prior day range"},
    "break_up_age_min": {"group": "sr_break", "why": "Minutes since current upside break episode"},
    "break_dn_age_min": {"group": "sr_break", "why": "Minutes since current downside break episode"},
    "false_break_up_15m": {"group": "sr_break", "why": "Broke high then reclaimed below within 15m"},
    "false_break_dn_15m": {"group": "sr_break", "why": "Broke low then reclaimed above within 15m"},
    "broke_vwap": {"group": "sr_break", "why": "1 if close > session typical-price mean as of t"},
    "dist_vwap_pct": {"group": "sr_break", "why": "(close - vwap_t) / close * 100"},
    "mins_above_resist_15": {"group": "sr_break", "why": "Bars in last 15m above then-prev session high"},
    "mins_below_support_15": {"group": "sr_break", "why": "Bars in last 15m below then-prev session low"},
    "mins_above_resist_30": {
        "group": "sr_break",
        "why": "Bars in last 30m above then-prev session high; at 09:45 uses 09:16..09:45",
    },
    "mins_below_support_30": {
        "group": "sr_break",
        "why": "Bars in last 30m below then-prev session low; at 09:45 uses 09:16..09:45",
    },
    "extension_from_break_pct": {"group": "sr_break", "why": "% extension from active break level"},
    "d_pe_oi_15m": {"group": "oi_change", "why": "PE OI(t) - PE OI(t-15m)"},
    "d_ce_oi_15m": {"group": "oi_change", "why": "CE OI(t) - CE OI(t-15m)"},
    "d_pair_oi_15m": {"group": "oi_change", "why": "(PE+CE OI)(t) - (PE+CE OI)(t-15m)"},
    "d_pe_oi_30m": {"group": "oi_change", "why": "PE OI(t) - PE OI(t-30m)"},
    "d_ce_oi_30m": {"group": "oi_change", "why": "CE OI(t) - CE OI(t-30m)"},
    "d_pair_oi_30m": {"group": "oi_change", "why": "(PE+CE OI)(t) - (PE+CE OI)(t-30m)"},
    "d_pe_oi_1h": {"group": "oi_change", "why": "PE OI(t) - PE OI(t-60m); if unavailable, vs day-open OI"},
    "d_ce_oi_1h": {"group": "oi_change", "why": "CE OI(t) - CE OI(t-60m); if unavailable, vs day-open OI"},
    "d_pair_oi_1h": {"group": "oi_change", "why": "Pair OI change over 1h with day-open fallback"},
    "oi_1h_used_day_open": {"group": "oi_change", "why": "1 if 1h OI lookback used day-open instead of t-60m"},
    "wing_winrate_3d_90m": {"group": "winrate", "why": "Prior 3d hit rate of return_90m_pct > thr at same HH:MM + wing"},
    "wing_winrate_7d_90m": {"group": "winrate", "why": "Prior 7d hit rate of return_90m_pct > thr at same HH:MM + wing"},
    "wing_winrate_3d_120m": {"group": "winrate", "why": "Prior 3d hit rate of return_120m_pct > thr at same HH:MM + wing"},
    "wing_winrate_7d_120m": {"group": "winrate", "why": "Prior 7d hit rate of return_120m_pct > thr at same HH:MM + wing"},
    "wing_winrate_3d_180m": {"group": "winrate", "why": "Prior 3d hit rate of return_180m_pct > thr at same HH:MM + wing"},
    "wing_winrate_7d_180m": {"group": "winrate", "why": "Prior 7d hit rate of return_180m_pct > thr at same HH:MM + wing"},
}
for _col in MODEL_DELTAS:
    if _col.endswith("_30m"):
        FEATURE_EXPLAINABILITY[_col] = {
            "group": "delta_30m",
            "why": "Value at t minus same contract 30m earlier (rolling)",
        }
    elif _col.endswith("_15m"):
        FEATURE_EXPLAINABILITY[_col] = {
            "group": "delta_15m",
            "why": "Value at t minus same contract 15m earlier (rolling)",
        }
    elif _col.endswith("_5m"):
        FEATURE_EXPLAINABILITY[_col] = {
            "group": "delta_5m",
            "why": "Value at t minus same contract 5m earlier (rolling)",
        }
    elif _col.endswith("_0916"):
        FEATURE_EXPLAINABILITY[_col] = {
            "group": "delta_0916",
            "why": "Value at t minus same contract at 09:16",
        }
    else:
        FEATURE_EXPLAINABILITY[_col] = {
            "group": "delta_prior_eod",
            "why": "Value at t minus same contract at prior session 15:15",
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
        / "combine_data_strangle_fwd_0945_1315_lean_5m"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "target_variable_strangle_pnl_90_120_hourly_1515_0930_1430"
    )


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return (
        target_dir(repo)
        / f"NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_{year}_Q{quarter}_5m.parquet"
    )


def option_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def spot_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "NIFTY_SPOT_FEATURES.parquet"


def _quarter_bounds(year: int, quarter: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    m0 = (quarter - 1) * 3 + 1
    start = pd.Timestamp(year=year, month=m0, day=1)
    end = (
        pd.Timestamp(year=year + 1, month=1, day=1)
        if quarter == 4
        else pd.Timestamp(year=year, month=m0 + 3, day=1)
    )
    return start, end


def _in_emit_window(ts: pd.Timestamp) -> bool:
    t = pd.Timestamp(ts).time()
    if not (ENTRY_START <= t <= ENTRY_END):
        return False
    mins = int(ts.hour) * 60 + int(ts.minute)
    start = ENTRY_START.hour * 60 + ENTRY_START.minute
    return ((mins - start) % SIGNAL_INTERVAL_MIN) == 0


def list_years(repo: Path) -> list[int]:
    import re

    years: set[int] = set()
    pat = re.compile(r"_(\d{4})_Q([1-4])_5m$")
    for fp in target_dir(repo).glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_Q*_5m.parquet"):
        m = pat.search(fp.stem)
        if m:
            years.add(int(m.group(1)))
    return sorted(years)


def resolve_start_year_quarter(
    start_year_quarter: tuple[int, int] | None,
) -> tuple[int, int]:
    if start_year_quarter is None:
        return (2022, 1)
    y, q = int(start_year_quarter[0]), int(start_year_quarter[1])
    if q not in (1, 2, 3, 4):
        raise ValueError(f"quarter must be 1..4, got {q}")
    return (y, q)


def iter_year_quarters(
    years: list[int],
    start_year_quarter: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    sy, sq = resolve_start_year_quarter(start_year_quarter)
    out: list[tuple[int, int]] = []
    for y in years:
        for q in (1, 2, 3, 4):
            if (y, q) >= (sy, sq):
                out.append((y, q))
    return out


def load_target_quarter(repo: Path, year: int, quarter: int) -> pd.DataFrame | None:
    fp = target_path(repo, year, quarter)
    if not fp.exists():
        print(f"  SKIP missing target {fp.name}")
        return None
    want = JOIN_KEYS + [
        "TradeDate",
        "pe_offset",
        "ce_offset",
        "wing_k",
        "Spot_Close",
        "return_90m_pct",
        "return_120m_pct",
        "return_180m_pct",
        "max_adverse_return_pct_90m",
        "max_adverse_return_pct_120m",
        "max_adverse_return_pct_180m",
        "hold_minutes_90m",
        "hold_minutes_120m",
        "hold_minutes_180m",
        "direct_eod",
        "remaining_to_session_end_min",
    ]
    schema = set(pq.read_schema(fp).names)
    cols = [c for c in want if c in schema]
    df = pd.read_parquet(fp, columns=cols)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["TradeDate"] = pd.to_datetime(df.get("TradeDate", df["Datetime"].dt.normalize())).dt.normalize()
    df["wing_k"] = df["wing_k"].astype(int)
    df = df.loc[df["Datetime"].map(_in_emit_window)].copy()
    if df.empty:
        print(f"  empty after 09:45–13:15 / 5m filter {year} Q{quarter}")
        return None
    if "return_180m_pct" not in df.columns:
        raise KeyError(
            f"Missing return_180m_pct in {fp.name}. Rebuild "
            "target_variable_nifty_strangle_pnl_60_90_120m_0930_1430_5m "
            "(hourly 1515 targets) before FWD combine."
        )
    r90 = pd.to_numeric(df["return_90m_pct"], errors="coerce")
    r120 = pd.to_numeric(df["return_120m_pct"], errors="coerce")
    r180 = pd.to_numeric(df["return_180m_pct"], errors="coerce")
    df["y_pos_90m"] = (r90 > POS_THRESHOLD).astype(float)
    df["y_pos_120m"] = (r120 > POS_THRESHOLD).astype(float)
    df["y_pos_180m"] = (r180 > POS_THRESHOLD).astype(float)
    df.loc[r90.isna(), "y_pos_90m"] = np.nan
    df.loc[r120.isna(), "y_pos_120m"] = np.nan
    df.loc[r180.isna(), "y_pos_180m"] = np.nan
    print(
        f"  target {year} Q{quarter}: {len(df):,} rows | "
        f"{df['Datetime'].dt.time.min()} -> {df['Datetime'].dt.time.max()} | "
        f"pos90={df['y_pos_90m'].mean():.3f} pos120={df['y_pos_120m'].mean():.3f} "
        f"pos180={df['y_pos_180m'].mean():.3f}"
    )
    return df


def load_vix(repo: Path) -> pd.DataFrame:
    vix_dir = repo / "data" / "raw_data" / "india_vix"
    candidates: list[Path] = []
    if vix_dir.is_dir():
        candidates.extend(sorted(vix_dir.glob("INDIA_VIX*.parquet"), key=lambda p: p.stat().st_mtime))
    for stem in ("INDIA_VIX_1m_2021_2022", "INDIA_VIX_1m_2023_present", "INDIA_VIX_1m_2026_present"):
        pq_fp = vix_dir / f"{stem}.parquet"
        csv_fp = vix_dir / f"{stem}.csv"
        if pq_fp.exists() and pq_fp not in candidates:
            candidates.append(pq_fp)
        if (not pq_fp.exists()) and csv_fp.exists() and csv_fp not in candidates:
            candidates.append(csv_fp)
    frames: list[pd.DataFrame] = []
    for fp in candidates:
        if not fp.exists():
            continue
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        frames.append(tmp)
    if not frames:
        raise FileNotFoundError("India VIX not found")
    vix = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["Datetime", "vix_close"])
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    print(f"VIX rows={len(vix):,} {vix['Datetime'].min()} -> {vix['Datetime'].max()}")
    return vix


def _path_eff_window(
    mins: np.ndarray,
    closes: np.ndarray,
    i0: int,
    i: int,
    minute: int,
    window_min: int,
) -> float:
    """Path efficiency over last `window_min` minutes; if shorter, from day open (i0)."""
    target = minute - int(window_min)
    j_anchor = i0
    for j in range(i, i0 - 1, -1):
        if int(mins[j]) <= target:
            j_anchor = j
            break
    # If lookback is before open / missing, j_anchor stays i0 (beginning of day).
    if i <= j_anchor:
        return np.nan
    p_a = float(closes[j_anchor])
    p_t = float(closes[i])
    path = 0.0
    prev = p_a
    for j in range(j_anchor + 1, i + 1):
        cur = float(closes[j])
        path += abs(cur - prev)
        prev = cur
    if path <= 0:
        return np.nan
    return abs(p_t - p_a) / path


def _roll_hl_before(
    mins: np.ndarray,
    highs: np.ndarray,
    lows: np.ndarray,
    i0: int,
    i: int,
    minute: int,
    window_min: int,
) -> tuple[float, float]:
    """High/low of bars in (t-window, t) excluding current; if short, from open."""
    target = minute - int(window_min)
    j0 = i0
    for j in range(i - 1, i0 - 1, -1):
        if int(mins[j]) <= target:
            break
        j0 = j
    if i <= j0:
        return np.nan, np.nan
    return float(np.nanmax(highs[j0:i])), float(np.nanmin(lows[j0:i]))


def build_trend_sr(
    repo: Path,
    spot: pd.DataFrame | None = None,
    only_days: Iterable[pd.Timestamp] | None = None,
) -> pd.DataFrame:
    """Path efficiency (session/30m/1h), move_vs_r5, and multi-window S/R breaks.

    All signals are evaluated at minute t using only bars up to t (or t-1 for
    break thresholds). Windows shorter than requested fall back to day open (09:15).

    ``spot`` (Date, High, Low, Close) replaces NIFTY_SPOT.csv; ``only_days`` limits
    which days are emitted (earlier days in ``spot`` still feed the priors).
    """
    if spot is None:
        spot = pd.read_csv(repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv", parse_dates=["Date"])
    spot = spot.loc[spot["Date"] >= "2020-11-01"].copy()
    keep_days = None if only_days is None else {pd.Timestamp(d).normalize() for d in only_days}
    spot["day"] = spot["Date"].dt.normalize()
    spot["minute"] = spot["Date"].dt.hour * 60 + spot["Date"].dt.minute
    paths: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for day, g in spot.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        paths[pd.Timestamp(day)] = (
            g["minute"].to_numpy(dtype=np.int32),
            g["High"].to_numpy(dtype=np.float64),
            g["Low"].to_numpy(dtype=np.float64),
            g["Close"].to_numpy(dtype=np.float64),
        )
    day_high = spot.groupby("day")["High"].max()
    day_low = spot.groupby("day")["Low"].min()
    close = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in day_high.index.sort_values()]
    c_map = {pd.Timestamp(d): float(close.loc[d]) for d in close.index}
    r_map: dict[pd.Timestamp, float] = {}
    prior_range: dict[pd.Timestamp, float] = {}
    for i, day in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(day_high.loc[days[k]]) - float(day_low.loc[days[k]])) / prev_c)
        r_map[day] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan
        prior_range[day] = (
            float(day_high.loc[days[i - 1]]) - float(day_low.loc[days[i - 1]]) if i else np.nan
        )
    yday = {day: (c_map.get(days[i - 1]) if i else None) for i, day in enumerate(days)}

    entry0 = ENTRY_START.hour * 60 + ENTRY_START.minute
    entry1 = ENTRY_END.hour * 60 + ENTRY_END.minute
    rows: list[dict] = []
    for day, (mins, highs, lows, closes) in paths.items():
        if keep_days is not None and day not in keep_days:
            continue
        if not np.any(mins == ANCHOR_0915):
            continue
        i0 = int(np.flatnonzero(mins == ANCHOR_0915)[0])
        p0 = float(closes[i0])
        acc = 0.0
        prev_px = p0
        c_y = yday.get(day)
        r5 = r_map.get(day, np.nan)
        scale = prior_range.get(day, np.nan)
        if not (np.isfinite(scale) and scale > 0):
            scale = np.nan

        sess_hi = -np.inf
        sess_lo = np.inf
        tp_sum = 0.0
        tp_n = 0
        up_break_min: int | None = None
        dn_break_min: int | None = None
        up_break_px = np.nan
        dn_break_px = np.nan
        false_up_until = -1
        false_dn_until = -1
        false_up_level = np.nan
        false_dn_level = np.nan
        hist: list[tuple[int, float, float, float, int, int]] = []

        for i in range(i0, len(mins)):
            minute = int(mins[i])
            hi = float(highs[i])
            lo = float(lows[i])
            px = float(closes[i])
            if i > i0:
                acc += abs(px - prev_px)
            prev_px = px

            resist = sess_hi if np.isfinite(sess_hi) and sess_hi > -np.inf else np.nan
            support = sess_lo if np.isfinite(sess_lo) and sess_lo < np.inf else np.nan

            roll15_hi, roll15_lo = _roll_hl_before(mins, highs, lows, i0, i, minute, 15)
            roll30_hi, roll30_lo = _roll_hl_before(mins, highs, lows, i0, i, minute, 30)
            roll1h_hi, roll1h_lo = _roll_hl_before(mins, highs, lows, i0, i, minute, 60)

            broke_hi = float(px > resist) if np.isfinite(resist) else 0.0
            broke_lo = float(px < support) if np.isfinite(support) else 0.0
            broke_r15_hi = float(px > roll15_hi) if np.isfinite(roll15_hi) else 0.0
            broke_r15_lo = float(px < roll15_lo) if np.isfinite(roll15_lo) else 0.0
            broke_r30_hi = float(px > roll30_hi) if np.isfinite(roll30_hi) else 0.0
            broke_r30_lo = float(px < roll30_lo) if np.isfinite(roll30_lo) else 0.0
            broke_r1h_hi = float(px > roll1h_hi) if np.isfinite(roll1h_hi) else 0.0
            broke_r1h_lo = float(px < roll1h_lo) if np.isfinite(roll1h_lo) else 0.0

            if np.isfinite(hi):
                sess_hi = hi if sess_hi == -np.inf else max(sess_hi, hi)
            if np.isfinite(lo):
                sess_lo = lo if sess_lo == np.inf else min(sess_lo, lo)
            rng = sess_hi - sess_lo if np.isfinite(sess_hi) and np.isfinite(sess_lo) else np.nan
            range_loc = (px - sess_lo) / rng if np.isfinite(rng) and rng > 0 else np.nan

            def _range_loc(hi_v: float, lo_v: float) -> float:
                if not (np.isfinite(hi_v) and np.isfinite(lo_v)):
                    return np.nan
                w = hi_v - lo_v
                return (px - lo_v) / w if w > 0 else np.nan

            range_loc_15 = _range_loc(roll15_hi, roll15_lo)
            range_loc_30 = _range_loc(roll30_hi, roll30_lo)
            range_loc_1h = _range_loc(roll1h_hi, roll1h_lo)

            if np.isfinite(scale) and scale > 0 and np.isfinite(resist) and px > resist:
                break_up_thrust = (px - resist) / scale
            else:
                break_up_thrust = 0.0
            if np.isfinite(scale) and scale > 0 and np.isfinite(support) and px < support:
                break_dn_thrust = (support - px) / scale
            else:
                break_dn_thrust = 0.0

            if broke_hi > 0 and up_break_min is None and np.isfinite(resist):
                up_break_min = minute
                up_break_px = float(resist)
                false_up_until = minute + 15
                false_up_level = float(resist)
            if up_break_min is not None and np.isfinite(up_break_px) and px >= up_break_px:
                break_up_age = float(minute - up_break_min)
            else:
                up_break_min = None
                up_break_px = np.nan
                break_up_age = 0.0

            if broke_lo > 0 and dn_break_min is None and np.isfinite(support):
                dn_break_min = minute
                dn_break_px = float(support)
                false_dn_until = minute + 15
                false_dn_level = float(support)
            if dn_break_min is not None and np.isfinite(dn_break_px) and px <= dn_break_px:
                break_dn_age = float(minute - dn_break_min)
            else:
                dn_break_min = None
                dn_break_px = np.nan
                break_dn_age = 0.0

            false_up = float(
                np.isfinite(false_up_level)
                and minute <= false_up_until
                and px < false_up_level
                and any(h[4] == 1 for h in hist if minute - 15 <= h[0] < minute)
            )
            false_dn = float(
                np.isfinite(false_dn_level)
                and minute <= false_dn_until
                and px > false_dn_level
                and any(h[5] == 1 for h in hist if minute - 15 <= h[0] < minute)
            )

            tp = (hi + lo + px) / 3.0 if np.isfinite(hi) and np.isfinite(lo) and np.isfinite(px) else np.nan
            if np.isfinite(tp):
                tp_sum += tp
                tp_n += 1
            vwap = tp_sum / tp_n if tp_n > 0 else np.nan
            broke_vwap = float(px > vwap) if np.isfinite(vwap) else 0.0
            dist_vwap = (px - vwap) / px * 100.0 if np.isfinite(vwap) and px > 0 else np.nan

            hist.append(
                (
                    minute,
                    px,
                    float(resist) if np.isfinite(resist) else np.nan,
                    float(support) if np.isfinite(support) else np.nan,
                    int(broke_hi),
                    int(broke_lo),
                )
            )
            recent = [h for h in hist if minute - 15 < h[0] <= minute]
            mins_above = float(sum(h[4] for h in recent))
            mins_below = float(sum(h[5] for h in recent))
            # Same window rule as 15m: (t-W, t]. At 09:45 → 09:16..09:45 (09:15 anchor
            # is available in spot but contributes 0 breaks — resist undefined on first bar).
            recent30 = [h for h in hist if minute - 30 < h[0] <= minute]
            mins_above_30 = float(sum(h[4] for h in recent30))
            mins_below_30 = float(sum(h[5] for h in recent30))

            if broke_hi > 0 and np.isfinite(up_break_px) and up_break_px > 0:
                extension = (px - up_break_px) / up_break_px * 100.0
            elif broke_lo > 0 and np.isfinite(dn_break_px) and dn_break_px > 0:
                extension = (px - dn_break_px) / dn_break_px * 100.0
            else:
                extension = 0.0

            if minute < TAPE_START_MIN or minute > TAPE_END_MIN:
                continue
            if minute < entry0 or minute > entry1:
                continue

            er = abs(px - p0) / acc if i > i0 and acc > 0 else np.nan
            er_30 = _path_eff_window(mins, closes, i0, i, minute, 30)
            er_1h = _path_eff_window(mins, closes, i0, i, minute, 60)
            mval = np.nan
            if np.isfinite(px) and c_y is not None and np.isfinite(r5) and c_y > 0 and r5 > 0:
                mval = abs(px - float(c_y)) / (float(c_y) * float(r5))

            rows.append(
                {
                    "Datetime": pd.Timestamp(day) + pd.Timedelta(minutes=minute),
                    "path_eff": er,
                    "path_eff_30m": er_30,
                    "path_eff_1h": er_1h,
                    "move_vs_r5": mval,
                    "broke_sess_high": broke_hi,
                    "broke_sess_low": broke_lo,
                    "broke_roll15_high": broke_r15_hi,
                    "broke_roll15_low": broke_r15_lo,
                    "broke_roll30_high": broke_r30_hi,
                    "broke_roll30_low": broke_r30_lo,
                    "broke_roll1h_high": broke_r1h_hi,
                    "broke_roll1h_low": broke_r1h_lo,
                    "range_loc": range_loc,
                    "range_loc_15m": range_loc_15,
                    "range_loc_30m": range_loc_30,
                    "range_loc_1h": range_loc_1h,
                    "break_up_thrust": float(break_up_thrust),
                    "break_dn_thrust": float(break_dn_thrust),
                    "break_up_age_min": break_up_age,
                    "break_dn_age_min": break_dn_age,
                    "false_break_up_15m": false_up,
                    "false_break_dn_15m": false_dn,
                    "broke_vwap": broke_vwap,
                    "dist_vwap_pct": dist_vwap,
                    "mins_above_resist_15": mins_above,
                    "mins_below_support_15": mins_below,
                    "mins_above_resist_30": mins_above_30,
                    "mins_below_support_30": mins_below_30,
                    "extension_from_break_pct": float(extension),
                }
            )

    out = pd.DataFrame(rows)
    if keep_days is not None and out.empty:
        return pd.DataFrame({"Datetime": pd.Series(dtype="datetime64[ns]")})
    out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    if keep_days is None:
        print(f"Trend+SR minutes={len(out):,}")
    return out


def _option_type_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Option_Type" not in out.columns and "CE_PE" in out.columns:
        out = out.rename(columns={"CE_PE": "Option_Type"})
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    return out


def load_option_tape_for_contracts(
    repo: Path,
    days: list[pd.Timestamp],
    contracts: pd.DataFrame,
) -> pd.DataFrame:
    if not days:
        return pd.DataFrame()
    need_days = sorted({pd.Timestamp(d).normalize() for d in days})
    # Include several prior calendar days so prior_eod can resolve across
    # weekends/holidays (not only d-1, which is often a non-session day).
    prior_pad = {
        d - pd.Timedelta(days=k) for d in need_days for k in (1, 2, 3, 4)
    }
    need_days = sorted(set(need_days) | prior_pad)
    years = sorted({d.year for d in need_days})
    pe_keys = contracts[["ExpiryDate", "pe_strike"]].drop_duplicates().rename(
        columns={"pe_strike": "StrikePrice"}
    )
    pe_keys["Option_Type"] = "PE"
    ce_keys = contracts[["ExpiryDate", "ce_strike"]].drop_duplicates().rename(
        columns={"ce_strike": "StrikePrice"}
    )
    ce_keys["Option_Type"] = "CE"
    key_set = pd.concat([pe_keys, ce_keys], ignore_index=True)
    key_set["ExpiryDate"] = pd.to_datetime(key_set["ExpiryDate"]).dt.normalize()
    key_set["StrikePrice"] = key_set["StrikePrice"].astype(float)

    frames: list[pd.DataFrame] = []
    for y in years:
        fp = option_path(repo, y)
        if not fp.exists():
            continue
        y0 = pd.Timestamp(year=y, month=1, day=1)
        y1 = pd.Timestamp(year=y + 1, month=1, day=1)
        day_lo = max(min(need_days), y0)
        day_hi = min(max(need_days) + pd.Timedelta(days=1), y1)
        schema = set(pq.read_schema(fp).names)
        cols = [
            c
            for c in (
                "Datetime",
                "ExpiryDate",
                "StrikePrice",
                "CE_PE",
                "Option_Type",
                "Option_Close",
                "Spot_Close",
                "IV",
                "Delta",
                "Gamma",
                "Vega",
                "OpenInterest",
                "TimeToExpiry",
            )
            if c in schema
        ]
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", day_lo), ("Datetime", "<", day_hi)],
            engine="pyarrow",
        )
        if raw.empty:
            continue
        raw = _option_type_col(raw)
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
        raw["StrikePrice"] = raw["StrikePrice"].astype(float)
        raw = raw.merge(key_set, on=["ExpiryDate", "StrikePrice", "Option_Type"], how="inner")
        if raw.empty:
            continue
        minute = raw["Datetime"].dt.hour * 60 + raw["Datetime"].dt.minute
        keep = ((minute >= TAPE_START_MIN) & (minute <= TAPE_END_MIN)) | (minute == EOD_MIN)
        raw = raw.loc[keep].copy()
        frames.append(raw)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["Datetime", "ExpiryDate", "StrikePrice", "Option_Type"]).drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "Option_Type"], keep="last"
    )
    print(f"  option tape rows={len(out):,}")
    return out


def _leg_lookup(tape: pd.DataFrame) -> pd.DataFrame:
    if tape.empty:
        return tape
    keep = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "Option_Type",
        "Option_Close",
        "Spot_Close",
        "IV",
        "Delta",
        "Gamma",
        "Vega",
        "OpenInterest",
        "TimeToExpiry",
    ]
    keep = [c for c in keep if c in tape.columns]
    out = tape[keep].copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["StrikePrice"] = out["StrikePrice"].astype(float)
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    return out


def _attach_leg_at(
    base: pd.DataFrame,
    lookup: pd.DataFrame,
    *,
    side: str,
    strike_col: str,
    ts: pd.Series | np.ndarray,
    tag: str,
) -> pd.DataFrame:
    key = f"_ts_{tag}_{side}"
    # Position-align timestamps: never assign a Series `ts` by index — after PE
    # merge the index can drift and CE/lookbacks become NaT → mass nulls.
    left = base.copy().reset_index(drop=True)
    ts_arr = pd.to_datetime(np.asarray(ts), errors="coerce")
    if len(ts_arr) != len(left):
        raise ValueError(f"ts length {len(ts_arr)} != base rows {len(left)} for tag={tag} side={side}")
    left[key] = pd.Series(ts_arr, index=left.index).astype("datetime64[ns]")
    left["ExpiryDate"] = pd.to_datetime(left["ExpiryDate"]).dt.normalize()
    left[strike_col] = left[strike_col].astype(float)
    right = lookup.loc[lookup["Option_Type"] == side].copy()
    pref = side.lower()
    empty_cols = ("Option_Close", "IV", "Delta", "Gamma", "Vega", "OpenInterest", "Spot_Close", "TimeToExpiry")
    if right.empty:
        for c in empty_cols:
            if c == "Option_Close":
                left[f"{pref}_px__{tag}"] = np.nan
            elif c == "OpenInterest":
                left[f"{pref}_OI__{tag}"] = np.nan
            elif c == "Spot_Close":
                left[f"Spot_Close__{side}_{tag}"] = np.nan
            elif c == "TimeToExpiry":
                left[f"{pref}_TTE__{tag}"] = np.nan
            else:
                left[f"{pref}_{c}__{tag}"] = np.nan
        return left.drop(columns=[key])
    rename = {
        "Datetime": key,
        "StrikePrice": strike_col,
        "Option_Close": f"{pref}_px__{tag}",
        "IV": f"{pref}_IV__{tag}",
        "Delta": f"{pref}_Delta__{tag}",
        "Gamma": f"{pref}_Gamma__{tag}",
        "Vega": f"{pref}_Vega__{tag}",
        "OpenInterest": f"{pref}_OI__{tag}",
        "Spot_Close": f"Spot_Close__{side}_{tag}",
        "TimeToExpiry": f"{pref}_TTE__{tag}",
    }
    right = right.rename(columns={k: v for k, v in rename.items() if k in right.columns})
    use = [c for c in rename.values() if c in right.columns]
    use = [key, "ExpiryDate", strike_col] + [c for c in use if c not in (key, "ExpiryDate", strike_col)]
    right = right[use].drop_duplicates([key, "ExpiryDate", strike_col], keep="last")
    right[key] = pd.to_datetime(right[key]).astype("datetime64[ns]")
    right["ExpiryDate"] = pd.to_datetime(right["ExpiryDate"]).dt.normalize()
    right[strike_col] = right[strike_col].astype(float)
    return left.merge(right, on=[key, "ExpiryDate", strike_col], how="left", sort=False).drop(columns=[key])


def _delta(now: pd.Series, base: pd.Series, is_pct: bool) -> pd.Series:
    now_v = pd.to_numeric(now, errors="coerce")
    base_v = pd.to_numeric(base, errors="coerce")
    if is_pct:
        return (now_v / base_v - 1.0) * 100.0
    return now_v - base_v


def enrich_levels_and_deltas(
    target: pd.DataFrame,
    tape: pd.DataFrame,
    vix: pd.DataFrame,
) -> pd.DataFrame:
    out = target.copy().reset_index(drop=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["pe_strike"] = out["pe_strike"].astype(float)
    out["ce_strike"] = out["ce_strike"].astype(float)
    out["wing_k"] = out["wing_k"].astype(int)

    lookup = _leg_lookup(tape)

    def _attach_both(tag: str, ts: pd.Series | np.ndarray) -> None:
        """Attach PE then CE using timestamps aligned to the *current* row order."""
        nonlocal out
        ts_arr = pd.to_datetime(np.asarray(ts), errors="coerce")
        # Always re-base to positional array so PE/CE cannot desync after merges.
        out = _attach_leg_at(
            out, lookup, side="PE", strike_col="pe_strike", ts=ts_arr, tag=tag
        )
        out = _attach_leg_at(
            out, lookup, side="CE", strike_col="ce_strike", ts=ts_arr, tag=tag
        )

    # Recompute lookback clocks from the live Datetime column each time (never
    # reuse a Series captured before earlier attaches — that caused CE/prior
    # nulls when row identity drifted).
    _attach_both("now", out["Datetime"].to_numpy())
    for tag, minutes in HORIZON_OFFSET.items():
        _attach_both(tag, out["Datetime"].to_numpy() - np.timedelta64(minutes, "m"))
    _attach_both("1h", out["Datetime"].to_numpy() - np.timedelta64(60, "m"))
    _attach_both(
        "0916",
        (
            out["TradeDate"]
            + pd.to_timedelta(ANCHOR_0916.hour * 60 + ANCHOR_0916.minute, unit="m")
        ).to_numpy(),
    )
    _attach_both(
        "day_open",
        (out["TradeDate"] + pd.to_timedelta(ANCHOR_0915, unit="m")).to_numpy(),
    )

    # prior EOD: previous session day that has an EOD print in the tape
    # (not just shift of this quarter's TradeDates — first day of a quarter
    # would otherwise get NaT even when prior calendar session exists).
    tape_eod_days = (
        lookup.loc[
            (lookup["Datetime"].dt.hour * 60 + lookup["Datetime"].dt.minute) == EOD_MIN,
            "Datetime",
        ]
        .dt.normalize()
        .drop_duplicates()
        .sort_values()
    )
    trade_days = pd.Series(sorted(pd.to_datetime(out["TradeDate"].unique())))
    day_pool = pd.Series(sorted(set(trade_days.tolist()) | set(tape_eod_days.tolist())))
    prior_map = dict(zip(day_pool, day_pool.shift(1)))
    prior_date = out["TradeDate"].map(prior_map)
    # If shift lands on a non-session day, walk back to the latest tape EOD day < TradeDate.
    eod_day_arr = tape_eod_days.to_numpy(dtype="datetime64[ns]")
    if len(eod_day_arr):
        need = prior_date.isna() | ~prior_date.isin(set(tape_eod_days))
        if need.any():
            td = out.loc[need, "TradeDate"].to_numpy(dtype="datetime64[ns]")
            idx = np.searchsorted(eod_day_arr, td, side="left") - 1
            filled = pd.Series(pd.NaT, index=out.index)
            ok = idx >= 0
            # map back onto need rows
            need_idx = out.index[need]
            vals = np.full(len(need_idx), np.datetime64("NaT"), dtype="datetime64[ns]")
            vals[ok] = eod_day_arr[idx[ok]]
            filled.loc[need_idx] = vals
            prior_date = prior_date.where(~need, filled)
    prior_ts = pd.to_datetime(prior_date) + pd.to_timedelta(EOD_MIN, unit="m")
    _attach_both("prior_eod", prior_ts.to_numpy())

    # levels at now
    out["pe_IV"] = pd.to_numeric(out.get("pe_IV__now"), errors="coerce")
    out["ce_IV"] = pd.to_numeric(out.get("ce_IV__now"), errors="coerce")
    out["pe_Delta"] = pd.to_numeric(out.get("pe_Delta__now"), errors="coerce")
    out["ce_Delta"] = pd.to_numeric(out.get("ce_Delta__now"), errors="coerce")
    out["pe_Gamma"] = pd.to_numeric(out.get("pe_Gamma__now"), errors="coerce")
    out["ce_Gamma"] = pd.to_numeric(out.get("ce_Gamma__now"), errors="coerce")
    out["pe_Vega"] = pd.to_numeric(out.get("pe_Vega__now"), errors="coerce")
    out["ce_Vega"] = pd.to_numeric(out.get("ce_Vega__now"), errors="coerce")
    out["pe_OI"] = pd.to_numeric(out.get("pe_OI__now"), errors="coerce")
    out["ce_OI"] = pd.to_numeric(out.get("ce_OI__now"), errors="coerce")
    out["pair_oi_sum"] = out["pe_OI"] + out["ce_OI"]
    pe_px = pd.to_numeric(out.get("pe_px__now"), errors="coerce")
    ce_px = pd.to_numeric(out.get("ce_px__now"), errors="coerce")
    spot_now = pd.to_numeric(out.get("Spot_Close__PE_now"), errors="coerce")
    spot_now = spot_now.fillna(pd.to_numeric(out.get("Spot_Close__CE_now"), errors="coerce"))
    spot_now = spot_now.fillna(pd.to_numeric(out.get("Spot_Close"), errors="coerce"))
    out["Spot_Close"] = spot_now
    credit = pe_px + ce_px
    out["pair_credit"] = credit
    out["pair_credit_pct_spot"] = credit / spot_now
    out["pair_iv_mean"] = (out["pe_IV"] + out["ce_IV"]) / 2.0
    out["abs_delta_sum"] = out["pe_Delta"].abs() + out["ce_Delta"].abs()
    out["pe_Vega_Chg_15m"] = out["pe_Vega"] - pd.to_numeric(out.get("pe_Vega__15m"), errors="coerce")
    out["ce_Vega_Chg_15m"] = out["ce_Vega"] - pd.to_numeric(out.get("ce_Vega__15m"), errors="coerce")
    out["pe_Gamma_Chg_15m"] = out["pe_Gamma"] - pd.to_numeric(out.get("pe_Gamma__15m"), errors="coerce")
    out["ce_Gamma_Chg_15m"] = out["ce_Gamma"] - pd.to_numeric(out.get("ce_Gamma__15m"), errors="coerce")

    # OI changes: 15m / 30m fixed; 1h with day-open fallback when t-60m missing or before open
    pe_oi_15 = pd.to_numeric(out.get("pe_OI__15m"), errors="coerce")
    ce_oi_15 = pd.to_numeric(out.get("ce_OI__15m"), errors="coerce")
    pe_oi_30 = pd.to_numeric(out.get("pe_OI__30m"), errors="coerce")
    ce_oi_30 = pd.to_numeric(out.get("ce_OI__30m"), errors="coerce")
    pe_oi_1h = pd.to_numeric(out.get("pe_OI__1h"), errors="coerce")
    ce_oi_1h = pd.to_numeric(out.get("ce_OI__1h"), errors="coerce")
    pe_oi_open = pd.to_numeric(out.get("pe_OI__day_open"), errors="coerce")
    ce_oi_open = pd.to_numeric(out.get("ce_OI__day_open"), errors="coerce")
    # If lookback clock is before session open, treat 1h base as missing → day open
    mins_since_open = (
        out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute - ANCHOR_0915
    ).astype(float)
    need_open = (mins_since_open < 60) | pe_oi_1h.isna() | ce_oi_1h.isna()
    pe_oi_1h_base = pe_oi_1h.where(~need_open, pe_oi_open)
    ce_oi_1h_base = ce_oi_1h.where(~need_open, ce_oi_open)
    out["oi_1h_used_day_open"] = need_open.astype(float)
    out["d_pe_oi_15m"] = out["pe_OI"] - pe_oi_15
    out["d_ce_oi_15m"] = out["ce_OI"] - ce_oi_15
    out["d_pair_oi_15m"] = out["pair_oi_sum"] - (pe_oi_15 + ce_oi_15)
    out["d_pe_oi_30m"] = out["pe_OI"] - pe_oi_30
    out["d_ce_oi_30m"] = out["ce_OI"] - ce_oi_30
    out["d_pair_oi_30m"] = out["pair_oi_sum"] - (pe_oi_30 + ce_oi_30)
    out["d_pe_oi_1h"] = out["pe_OI"] - pe_oi_1h_base
    out["d_ce_oi_1h"] = out["ce_OI"] - ce_oi_1h_base
    out["d_pair_oi_1h"] = out["pair_oi_sum"] - (pe_oi_1h_base + ce_oi_1h_base)

    tte = pd.to_numeric(out.get("pe_TTE__now"), errors="coerce")
    # TimeToExpiry in processed tape is in years when present
    out["tte_days"] = tte * 365.25
    out["tte_days"] = out["tte_days"].fillna(
        (out["ExpiryDate"] - out["TradeDate"]).dt.days.astype(float)
    )

    out = out.merge(vix, on="Datetime", how="left")

    # build level series per horizon for deltas
    level_now = {
        "vix_close": out["vix_close"],
        "Spot_Close": out["Spot_Close"],
        "pair_iv_mean": out["pair_iv_mean"],
        "pe_IV": out["pe_IV"],
        "ce_IV": out["ce_IV"],
        "abs_delta_sum": out["abs_delta_sum"],
        "pe_Vega": out["pe_Vega"],
        "ce_Vega": out["ce_Vega"],
        "pe_Gamma": out["pe_Gamma"],
        "pair_credit_pct_spot": out["pair_credit_pct_spot"],
    }
    for tag in HORIZONS:
        pe_iv = pd.to_numeric(out.get(f"pe_IV__{tag}"), errors="coerce")
        ce_iv = pd.to_numeric(out.get(f"ce_IV__{tag}"), errors="coerce")
        pe_d = pd.to_numeric(out.get(f"pe_Delta__{tag}"), errors="coerce")
        ce_d = pd.to_numeric(out.get(f"ce_Delta__{tag}"), errors="coerce")
        pe_v = pd.to_numeric(out.get(f"pe_Vega__{tag}"), errors="coerce")
        ce_v = pd.to_numeric(out.get(f"ce_Vega__{tag}"), errors="coerce")
        pe_g = pd.to_numeric(out.get(f"pe_Gamma__{tag}"), errors="coerce")
        pe_px_t = pd.to_numeric(out.get(f"pe_px__{tag}"), errors="coerce")
        ce_px_t = pd.to_numeric(out.get(f"ce_px__{tag}"), errors="coerce")
        spot_t = pd.to_numeric(out.get(f"Spot_Close__PE_{tag}"), errors="coerce")
        spot_t = spot_t.fillna(pd.to_numeric(out.get(f"Spot_Close__CE_{tag}"), errors="coerce"))
        credit_t = pe_px_t + ce_px_t
        # VIX at lookback timestamp: merge later via separate series if needed — use now-vs-lag on spot/iv primarily
        level_then = {
            "vix_close": np.nan,  # filled below
            "Spot_Close": spot_t,
            "pair_iv_mean": (pe_iv + ce_iv) / 2.0,
            "pe_IV": pe_iv,
            "ce_IV": ce_iv,
            "abs_delta_sum": pe_d.abs() + ce_d.abs(),
            "pe_Vega": pe_v,
            "ce_Vega": ce_v,
            "pe_Gamma": pe_g,
            "pair_credit_pct_spot": credit_t / spot_t,
        }
        # VIX lookback
        if tag in HORIZON_OFFSET:
            vix_ts = out["Datetime"] - pd.Timedelta(minutes=HORIZON_OFFSET[tag])
        elif tag == "0916":
            vix_ts = out["TradeDate"] + pd.to_timedelta(
                ANCHOR_0916.hour * 60 + ANCHOR_0916.minute, unit="m"
            )
        else:
            vix_ts = prior_ts
        vtmp = pd.DataFrame({"Datetime": vix_ts.astype("datetime64[ns]"), "_i": np.arange(len(out))})
        vtmp = vtmp.merge(vix, on="Datetime", how="left").sort_values("_i")
        level_then["vix_close"] = vtmp["vix_close"].to_numpy()

        for src, short, is_pct in LEVEL_METRICS:
            name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
            out[name] = _delta(level_now[src], pd.Series(level_then[src]), is_pct)

    return out


def keep_nearest_two_expiries(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["_exp_rank"] = (
        out.groupby(["TradeDate", "Datetime"])["ExpiryDate"]
        .rank(method="dense", ascending=True)
        .astype(int)
    )
    out = out.loc[out["_exp_rank"] <= N_ENTRY_EXPIRIES].copy()
    out["is_nearest_expiry"] = (out["_exp_rank"] == 1).astype(float)
    out["is_next_nearest_expiry"] = (out["_exp_rank"] == 2).astype(float)
    return out.drop(columns=["_exp_rank"])


def build_winrate_table(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    frames = []
    for year in years:
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if not fp.exists():
                continue
            want = ["Datetime", "TradeDate", "wing_k", "return_90m_pct", "return_120m_pct", "return_180m_pct"]
            schema = set(pq.read_schema(fp).names)
            df = pd.read_parquet(fp, columns=[c for c in want if c in schema])
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].map(_in_emit_window)].copy()
            frames.append(df)
    if not frames:
        raise FileNotFoundError("no target files for winrate")
    daily = pd.concat(frames, ignore_index=True)
    daily["TradeDate"] = pd.to_datetime(daily.get("TradeDate", daily["Datetime"].dt.normalize())).dt.normalize()
    daily["wing_k"] = daily["wing_k"].astype(int)
    daily["clock"] = daily["Datetime"].dt.strftime("%H:%M")
    daily = daily.drop_duplicates(["TradeDate", "wing_k", "clock"], keep="last")
    parts = []
    for _, g in daily.groupby(["wing_k", "clock"], sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win90"] = (pd.to_numeric(g["return_90m_pct"], errors="coerce") > POS_THRESHOLD).astype(float)
        g["win120"] = (pd.to_numeric(g["return_120m_pct"], errors="coerce") > POS_THRESHOLD).astype(float)
        if "return_180m_pct" in g.columns:
            g["win180"] = (pd.to_numeric(g["return_180m_pct"], errors="coerce") > POS_THRESHOLD).astype(float)
        else:
            g["win180"] = np.nan
        for window in (3, 7):
            g[f"wing_winrate_{window}d_90m"] = (
                g["win90"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
            g[f"wing_winrate_{window}d_120m"] = (
                g["win120"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
            g[f"wing_winrate_{window}d_180m"] = (
                g["win180"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    print(f"Winrate rows={len(out):,} clocks={out['clock'].nunique()}")
    return out[
        [
            "TradeDate",
            "wing_k",
            "clock",
            "wing_winrate_3d_90m",
            "wing_winrate_7d_90m",
            "wing_winrate_3d_120m",
            "wing_winrate_7d_120m",
            "wing_winrate_3d_180m",
            "wing_winrate_7d_180m",
        ]
    ]


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = FOCUS_WINGS,
    only_days: Iterable[pd.Timestamp] | None = None,
) -> pd.DataFrame | None:
    tgt = load_target_quarter(repo, year, quarter)
    if tgt is None or tgt.empty:
        return None
    if only_days is not None:
        keep_days = {pd.Timestamp(d).normalize() for d in only_days}
        tgt = tgt.loc[tgt["TradeDate"].isin(keep_days)].copy()
        if tgt.empty:
            return None
    tgt = tgt.loc[tgt["wing_k"].isin(list(wings))].copy()
    tgt = keep_nearest_two_expiries(tgt)

    days = sorted(tgt["TradeDate"].unique())
    contracts = tgt[CONTRACT_KEYS].drop_duplicates()
    print(f"  loading option tape ({len(contracts):,} contracts)...")
    tape = load_option_tape_for_contracts(repo, days, contracts)
    out = enrich_levels_and_deltas(tgt, tape, vix)

    out = out.merge(trend, on="Datetime", how="left")
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    eod_min = SESSION_EOD.hour * 60 + SESSION_EOD.minute
    out["minutes_left_session"] = (
        eod_min - (out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute)
    ).astype(float)
    out["minutes_to_eod"] = out["minutes_left_session"]

    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    wr["clock"] = wr["clock"].astype(str)
    out["clock"] = out["Datetime"].dt.strftime("%H:%M")
    out = out.merge(wr, on=["TradeDate", "wing_k", "clock"], how="left")
    out = out.drop(columns=["clock"])

    keep: list[str] = []
    for c in JOIN_KEYS + ["TradeDate", "pe_offset", "ce_offset", "Spot_Close"] + LABEL_COLS + list(
        MODEL_FEATURE_COLS
    ):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: rows={len(out):,} | "
        f"clocks {out['Datetime'].dt.time.min()} -> {out['Datetime'].dt.time.max()} | "
        f"X={sum(c in out.columns for c in MODEL_FEATURE_COLS)}"
    )
    return out


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = FOCUS_WINGS,
    start_year_quarter: tuple[int, int] | None = None,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    start_yq = resolve_start_year_quarter(start_year_quarter)
    quarters = iter_year_quarters(years, start_yq)
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Start quarter:", f"{start_yq[0]} Q{start_yq[1]}", "(inclusive; None -> 2022 Q1)")
    print("Quarters:", len(quarters), "|", quarters[0] if quarters else None, "->", quarters[-1] if quarters else None)
    print("Window:", ENTRY_START, "->", ENTRY_END, f"every {SIGNAL_INTERVAL_MIN}m")
    print("Labels: y_pos_90m / y_pos_120m / y_pos_180m | thr=", POS_THRESHOLD)
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading VIX...")
    vix = load_vix(repo)
    print("Building trend + S/R (rolling at each minute)...")
    trend = build_trend_sr(repo)
    wr_years = sorted(set(years) | {start_yq[0] - 1})
    print("Loading wing winrate from forward-horizon target...")
    winrate = build_winrate_table(repo, wr_years)

    written = []
    for y, q in quarters:
        print(f"Building {y} Q{q}...")
        df = build_quarter(repo, y, q, vix=vix, trend=trend, winrate=winrate, wings=wings)
        if df is None or df.empty:
            continue
        fp = odir / f"NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet"
        df.to_parquet(fp, index=False)
        written.append(fp)
        print("  wrote", fp.name, "rows", len(df))

    write_catalog(repo, start_yq)
    print("Wrote", len(written), "quarter files + catalog")
    return odir


def write_catalog(repo: Path, start_yq: tuple[int, int] | None = None) -> Path:
    odir = out_dir(repo)
    start_yq = start_yq or resolve_start_year_quarter(None)
    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END), "interval_min": SIGNAL_INTERVAL_MIN},
        "start_year_quarter": {"year": start_yq[0], "quarter": start_yq[1]},
        "labels": {
            "y_pos_90m": f"return_90m_pct > {POS_THRESHOLD}",
            "y_pos_120m": f"return_120m_pct > {POS_THRESHOLD}",
            "y_pos_180m": f"return_180m_pct > {POS_THRESHOLD}",
            "target_dir": str(target_dir(repo)),
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Universe from target_variable_strangle_pnl_90_120_hourly_1515_0930_1430 filtered to 09:45–13:15",
            "path_eff (session) + path_eff_30m + path_eff_1h; 1h/30m fall back to day open if short history",
            "S/R breaks on 15m / 30m / 1h windows (open fallback) plus session high/low",
            "OI change 15m / 30m / 1h; 1h uses day-open OI when t-60m unavailable",
            "Predict entry quality for 90m / 120m / 180m forward exits",
            "minutes_to_eod aliases minutes_left_session (minutes until 15:15)",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    return odir / "SIGNAL_GROUPS.json"
