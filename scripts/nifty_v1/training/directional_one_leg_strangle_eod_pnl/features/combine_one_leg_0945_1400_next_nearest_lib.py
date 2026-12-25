"""
One-leg features for the 09:45–14:00 **next-to-nearest expiry** book.

Each output row is one side (CE or PE) at one wing, and it joins to
`target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400`
on Datetime, side, wing_k, strike, and ExpiryDate.

Same feature family as `combine_one_leg_0945_1200_lib`, but:
- entry / tape window through **14:00**
- universe is **next-nearest** expiry only (via that target)
"""
from __future__ import annotations

import json
import re
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(14, 0)
ANCHOR_0915 = 9 * 60 + 15
ANCHOR_0916 = dt_time(9, 16)
SESSION_EOD = dt_time(15, 15)
TAPE_START_MIN = 9 * 60 + 15
TAPE_END_MIN = 14 * 60
EOD_MIN = 15 * 60 + 15

JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]
LABEL_COLS = [
    "return_10m_pct",
    "return_15m_pct",
    "return_20m_pct",
    "return_30m_pct",
    "premium_pnl_10m_pct",
    "premium_pnl_15m_pct",
    "premium_pnl_20m_pct",
    "premium_pnl_30m_pct",
    "eod_return_pct",
    "max_loss_return_pct",
]

LEVEL_METRICS = [
    ("vix_close", "vix", False),
    ("Spot_Close", "spot", True),
    ("iv", "iv", False),
    ("abs_delta", "abs_delta", False),
    ("vega", "vega", False),
    ("gamma", "gamma", False),
    ("credit_pct_spot", "credit_pct", False),
]
HORIZONS = ["5m", "15m", "30m", "0916", "prior_eod"]
HORIZON_OFFSET = {"5m": 5, "15m": 15, "30m": 30}

MODEL_STRUCTURE = [
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "is_next_nearest_expiry",
    "day_of_week",
    "is_expiry_day",
    "is_call",
]
MODEL_LEVELS = [
    "vix_close",
    "iv",
    "abs_delta",
    "vega",
    "gamma",
    "vega_chg_15m",
    "gamma_chg_15m",
    "credit_pct_spot",
    "path_eff",
    "move_vs_r5",
]
MODEL_SR_BREAK = [
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll30_high",
    "broke_roll30_low",
    "range_loc",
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
    "extension_from_break_pct",
    "break_aligned_with_side",
]
MODEL_DELTAS: list[str] = []
for _src, short, is_pct in LEVEL_METRICS:
    for tag in HORIZONS:
        MODEL_DELTAS.append(f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}")
MODEL_WINRATE = ["wing_winrate_3d", "wing_winrate_7d"]
MODEL_FEATURE_COLS = MODEL_STRUCTURE + MODEL_LEVELS + MODEL_SR_BREAK + MODEL_DELTAS + MODEL_WINRATE

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "sr_break": MODEL_SR_BREAK,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m")],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m") and not c.endswith("_015m")],
    "delta_30m": [c for c in MODEL_DELTAS if c.endswith("_30m")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "Steps from the at-the-money strike, 0 to 10"},
    "tte_days": {"group": "structure", "why": "Calendar days from the session date to expiry"},
    "is_nearest_expiry": {"group": "structure", "why": "Always 0. This book keeps only the next-nearest expiry"},
    "is_next_nearest_expiry": {"group": "structure", "why": "Always 1. Next-to-nearest expiry only"},
    "day_of_week": {"group": "structure", "why": "Monday = 0 through Friday = 4"},
    "is_expiry_day": {"group": "structure", "why": "1 when the session date is the expiry date"},
    "is_call": {"group": "structure", "why": "1 for the call, 0 for the put"},
    "vix_close": {"group": "levels", "why": "India VIX at the entry minute"},
    "iv": {"group": "levels", "why": "Implied volatility of this leg at the entry minute"},
    "abs_delta": {"group": "levels", "why": "Absolute delta of this leg"},
    "vega": {"group": "levels", "why": "Vega of this leg"},
    "gamma": {"group": "levels", "why": "Gamma of this leg"},
    "vega_chg_15m": {"group": "levels", "why": "Vega now minus vega 15 minutes earlier"},
    "gamma_chg_15m": {"group": "levels", "why": "Gamma now minus gamma 15 minutes earlier"},
    "credit_pct_spot": {"group": "levels", "why": "This leg's option price divided by the spot"},
    "path_eff": {"group": "levels", "why": "Path efficiency from the 09:15 close to this minute"},
    "move_vs_r5": {"group": "levels", "why": "Move from yesterday's 15:15 close, in units of a normal day"},
    "wing_winrate_3d": {"group": "winrate", "why": "Prior 3-session hit rate of this side and wing at 09:45"},
    "wing_winrate_7d": {"group": "winrate", "why": "Prior 7-session hit rate of this side and wing at 09:45"},
    "broke_sess_high": {"group": "sr_break", "why": "1 if close > max high from 09:15 to prior minute (rolling session resistance)"},
    "broke_sess_low": {"group": "sr_break", "why": "1 if close < min low from 09:15 to prior minute (rolling session support)"},
    "broke_roll30_high": {"group": "sr_break", "why": "1 if close > max high of prior 30 minutes"},
    "broke_roll30_low": {"group": "sr_break", "why": "1 if close < min low of prior 30 minutes"},
    "range_loc": {"group": "sr_break", "why": "(close - sess_low_so_far) / (sess_high_so_far - sess_low_so_far) at t"},
    "break_up_thrust": {"group": "sr_break", "why": "max(0, close - sess_resist) / prior_day_range"},
    "break_dn_thrust": {"group": "sr_break", "why": "max(0, sess_support - close) / prior_day_range"},
    "break_up_age_min": {"group": "sr_break", "why": "Minutes since current upside break episode started (0 if not above)"},
    "break_dn_age_min": {"group": "sr_break", "why": "Minutes since current downside break episode started (0 if not below)"},
    "false_break_up_15m": {"group": "sr_break", "why": "1 if broke above session resist then closed back below within 15m"},
    "false_break_dn_15m": {"group": "sr_break", "why": "1 if broke below session support then closed back above within 15m"},
    "broke_vwap": {"group": "sr_break", "why": "1 if close > session typical-price mean (VWAP proxy) as of t"},
    "dist_vwap_pct": {"group": "sr_break", "why": "(close - vwap_t) / close * 100; updates every minute"},
    "mins_above_resist_15": {"group": "sr_break", "why": "Count of last 15 minutes with close > then-prev session high"},
    "mins_below_support_15": {"group": "sr_break", "why": "Count of last 15 minutes with close < then-prev session low"},
    "extension_from_break_pct": {"group": "sr_break", "why": "Signed % move from break reference price to now (0 if flat/inside)"},
    "break_aligned_with_side": {"group": "sr_break", "why": "CE: broke_sess_high; PE: broke_sess_low"},
}
for _col in MODEL_DELTAS:
    if _col.endswith("_30m"):
        _why = "Value at t minus the same leg 30 minutes earlier"
        _group = "delta_30m"
    elif _col.endswith("_15m"):
        _why = "Value at t minus the same leg 15 minutes earlier"
        _group = "delta_15m"
    elif _col.endswith("_5m"):
        _why = "Value at t minus the same leg 5 minutes earlier"
        _group = "delta_5m"
    elif _col.endswith("_0916"):
        _why = "Value at t minus the same leg at 09:16"
        _group = "delta_0916"
    else:
        _why = "Value at t minus the same leg at the previous session 15:15"
        _group = "delta_prior_eod"
    FEATURE_EXPLAINABILITY[_col] = {"group": _group, "why": _why}


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


def out_dir(repo: Path) -> Path:
    d = repo / "data" / "features" / "v1" / "nifty" / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
    )


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return (
        target_dir(repo)
        / f"NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_{year}_Q{quarter}_1m.parquet"
    )


def option_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def list_years(repo: Path) -> list[int]:
    """Parse year from `..._0945_1400_{YYYY}_Q{q}_1m` (ignore 0945/1400 in the stem)."""
    years: set[int] = set()
    pat = re.compile(
        r"NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_(\d{4})_Q[1-4]_1m$"
    )
    for fp in target_dir(repo).glob(
        "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_*_Q*_1m.parquet"
    ):
        m = pat.match(fp.stem)
        if m:
            years.add(int(m.group(1)))
    return sorted(years)


def _india_vix_dirs(repo: Path) -> list[Path]:
    """Canonical + fetch-notebook locations (unique run files may land in either)."""
    return [
        repo / "data" / "raw_data" / "india_vix",
        repo / "algotrademodel" / "data" / "raw_data" / "india_vix",
    ]


def _discover_india_vix_files(repo: Path) -> list[Path]:
    """All INDIA_VIX_1m_* snapshots: prefer parquet over csv per stem; newer mtime last."""
    best: dict[str, Path] = {}
    for d in _india_vix_dirs(repo):
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("INDIA_VIX_1m_*.parquet")) + sorted(d.glob("INDIA_VIX_1m_*.csv")):
            stem = fp.stem
            prev = best.get(stem)
            if prev is None:
                best[stem] = fp
                continue
            prev_pq = prev.suffix.lower() == ".parquet"
            cur_pq = fp.suffix.lower() == ".parquet"
            if cur_pq and not prev_pq:
                best[stem] = fp
            elif cur_pq == prev_pq and fp.stat().st_mtime >= prev.stat().st_mtime:
                best[stem] = fp
    return sorted(best.values(), key=lambda p: p.stat().st_mtime)


def load_vix(repo: Path) -> pd.DataFrame:
    """Load India VIX 1m closes from canonical stems + any fetch run files.

    Includes e.g. ``INDIA_VIX_1m_20260905_to_20261110_run…`` so recent months are
    not left null when ``INDIA_VIX_1m_2026_present`` stops earlier.
    """
    candidates = _discover_india_vix_files(repo)
    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for fp in candidates:
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        tmp["vix_close"] = pd.to_numeric(tmp["vix_close"], errors="coerce")
        frames.append(tmp)
        used.append(fp.name)
    if not frames:
        raise FileNotFoundError(
            "India VIX not found under data/raw_data/india_vix "
            "(expected INDIA_VIX_1m_*.parquet/csv, including fetch run files)"
        )
    vix = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["Datetime", "vix_close"])
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    print(f"VIX files ({len(used)}): {', '.join(used)}")
    print(f"VIX rows={len(vix):,} {vix['Datetime'].min()} -> {vix['Datetime'].max()}")
    return vix


def build_trend(repo: Path) -> pd.DataFrame:
    """Path efficiency, move_vs_r5, and minute-rolling S/R break features from spot OHLC.

    All S/R signals are evaluated at minute t using only bars up to t (or t-1 for
    break thresholds). No feature is a frozen 09:45 snapshot.
    VWAP uses equal-weight typical price (H+L+C)/3 because NIFTY_SPOT has no volume.
    """
    spot = pd.read_csv(repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv", parse_dates=["Date"])
    spot = spot.loc[spot["Date"] >= "2020-11-01"].copy()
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
        if i:
            prev = days[i - 1]
            prior_range[day] = float(day_high.loc[prev]) - float(day_low.loc[prev])
        else:
            prior_range[day] = np.nan
    yday = {day: (c_map.get(days[i - 1]) if i else None) for i, day in enumerate(days)}

    entry0 = ENTRY_START.hour * 60 + ENTRY_START.minute
    rows: list[dict] = []
    for day, (mins, highs, lows, closes) in paths.items():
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

        # Running state from 09:15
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
        # history for roll30 / mins_above counts: list of (minute, close, resist_before, support_before, above, below)
        hist: list[tuple[int, float, float, float, int, int]] = []

        for i in range(i0, len(mins)):
            minute = int(mins[i])
            hi = float(highs[i])
            lo = float(lows[i])
            px = float(closes[i])
            if i > i0:
                acc += abs(px - prev_px)
            prev_px = px

            # Levels from bars strictly before t (causal break threshold)
            resist = sess_hi if np.isfinite(sess_hi) and sess_hi > -np.inf else np.nan
            support = sess_lo if np.isfinite(sess_lo) and sess_lo < np.inf else np.nan

            # Rolling 30m high/low of completed prior bars in (t-30, t)
            roll_hi = np.nan
            roll_lo = np.nan
            j1 = i
            j0 = i0
            for j in range(i - 1, i0 - 1, -1):
                if int(mins[j]) <= minute - 30:
                    break
                j0 = j
            if j1 > j0:
                roll_hi = float(np.nanmax(highs[j0:j1]))
                roll_lo = float(np.nanmin(lows[j0:j1]))

            broke_hi = float(px > resist) if np.isfinite(resist) else 0.0
            broke_lo = float(px < support) if np.isfinite(support) else 0.0
            broke_r30_hi = float(px > roll_hi) if np.isfinite(roll_hi) else 0.0
            broke_r30_lo = float(px < roll_lo) if np.isfinite(roll_lo) else 0.0

            # Update session extremes with current bar after break check
            if np.isfinite(hi):
                sess_hi = hi if sess_hi == -np.inf else max(sess_hi, hi)
            if np.isfinite(lo):
                sess_lo = lo if sess_lo == np.inf else min(sess_lo, lo)
            rng = sess_hi - sess_lo if np.isfinite(sess_hi) and np.isfinite(sess_lo) else np.nan
            range_loc = (px - sess_lo) / rng if np.isfinite(rng) and rng > 0 else np.nan

            # Thrust vs pre-bar resist/support
            if np.isfinite(scale) and scale > 0 and np.isfinite(resist) and px > resist:
                break_up_thrust = (px - resist) / scale
            else:
                break_up_thrust = 0.0
            if np.isfinite(scale) and scale > 0 and np.isfinite(support) and px < support:
                break_dn_thrust = (support - px) / scale
            else:
                break_dn_thrust = 0.0

            # Break episode: start on fresh break; hold while close stays beyond break level
            if broke_hi > 0 and up_break_min is None and np.isfinite(resist):
                up_break_min = minute
                up_break_px = float(resist)
                false_up_until = minute + 15
                false_up_level = float(resist)
            if up_break_min is not None and np.isfinite(up_break_px) and px >= up_break_px:
                break_up_age = float(minute - up_break_min)
            else:
                if (
                    up_break_min is not None
                    and np.isfinite(false_up_level)
                    and minute <= false_up_until
                    and px < false_up_level
                ):
                    # reclaim below break level within 15m → false break (flagged below)
                    pass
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

            # Typical-price VWAP proxy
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

            if broke_hi > 0 and np.isfinite(up_break_px) and up_break_px > 0:
                extension = (px - up_break_px) / up_break_px * 100.0
            elif broke_lo > 0 and np.isfinite(dn_break_px) and dn_break_px > 0:
                extension = (px - dn_break_px) / dn_break_px * 100.0
            else:
                extension = 0.0

            if minute < TAPE_START_MIN or minute > TAPE_END_MIN:
                continue
            if minute < entry0:
                continue

            er = abs(px - p0) / acc if i > i0 and acc > 0 else np.nan
            mval = np.nan
            if np.isfinite(px) and c_y is not None and np.isfinite(r5) and c_y > 0 and r5 > 0:
                mval = abs(px - float(c_y)) / (float(c_y) * float(r5))

            rows.append(
                {
                    "Datetime": pd.Timestamp(day) + pd.Timedelta(minutes=minute),
                    "path_eff": er,
                    "move_vs_r5": mval,
                    "broke_sess_high": broke_hi,
                    "broke_sess_low": broke_lo,
                    "broke_roll30_high": broke_r30_hi,
                    "broke_roll30_low": broke_r30_lo,
                    "range_loc": range_loc,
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
                    "extension_from_break_pct": float(extension),
                }
            )

    out = pd.DataFrame(rows)
    out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    print(f"Trend+SR minutes={len(out):,}")
    return out


def load_option_window(
    repo: Path,
    year: int,
    *,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    fp = option_path(repo, year)
    filters = []
    if start is not None:
        filters.append(("Datetime", ">=", pd.Timestamp(start)))
    if end is not None:
        filters.append(("Datetime", "<", pd.Timestamp(end)))
    df = pd.read_parquet(
        fp,
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Vega"],
        filters=filters or None,
    )
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    minute = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df = df.loc[((minute >= TAPE_START_MIN) & (minute <= TAPE_END_MIN)) | (minute == EOD_MIN)].copy()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["strike"] = df["StrikePrice"].astype(float)
    df["side"] = df["CE_PE"].astype(str).str.upper()
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    for col in ("IV", "Delta", "Gamma", "Vega"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.loc[df["Option_Close"] > 0]
    df["iv"] = df["IV"]
    df["abs_delta"] = df["Delta"].abs()
    df["vega"] = df["Vega"]
    df["gamma"] = df["Gamma"]
    df["credit_pct_spot"] = df["Option_Close"] / df["Spot_Close"]
    keep = ["Datetime", "ExpiryDate", "strike", "side", "Spot_Close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    out = df[keep].drop_duplicates(["Datetime", "ExpiryDate", "strike", "side"], keep="last")
    print(f"  option window {year}: {len(out):,} rows")
    return out


def build_winrate(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    """Prior hit-rate from 09:45 rows; prefer return_30m_pct (buy next-nearest), else eod_return_pct."""
    frames = []
    for year in years:
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if not fp.exists():
                continue
            cols_base = ["Datetime", "TradeDate", "side", "wing_k"]
            ret_col = None
            for cand in ("return_30m_pct", "eod_return_pct"):
                try:
                    df = pd.read_parquet(fp, columns=cols_base + [cand])
                    ret_col = cand
                    break
                except Exception:
                    continue
            if ret_col is None:
                continue
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].dt.time == ENTRY_START]
            df = df.rename(columns={ret_col: "_ret"})
            frames.append(df[["Datetime", "TradeDate", "side", "wing_k", "_ret"]])
    if not frames:
        raise FileNotFoundError("no next-nearest one-leg target files for winrate")
    daily = pd.concat(frames, ignore_index=True)
    daily["TradeDate"] = pd.to_datetime(daily["TradeDate"]).dt.normalize()
    daily["wing_k"] = daily["wing_k"].astype(int)
    daily["side"] = daily["side"].astype(str).str.upper()
    daily = daily.drop_duplicates(["TradeDate", "side", "wing_k"], keep="last")
    parts = []
    for _, g in daily.groupby(["side", "wing_k"], sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (pd.to_numeric(g["_ret"], errors="coerce") > 0).astype(float)
        for window in (3, 7):
            g[f"wing_winrate_{window}d"] = g["win"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    print(f"Winrate rows={len(out):,}")
    return out[["TradeDate", "side", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]]


def _as_lookup(tape: pd.DataFrame) -> pd.DataFrame:
    cols = ["Datetime", "ExpiryDate", "strike", "side", "Spot_Close", "vix_close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    return tape[cols].drop_duplicates(["Datetime", "ExpiryDate", "strike", "side"], keep="last")


def _attach_horizon(base: pd.DataFrame, lookup: pd.DataFrame, ts: pd.Series, tag: str) -> pd.DataFrame:
    key = f"_ts_{tag}"
    left = base.copy()
    left[key] = ts.astype("datetime64[ns]")
    right = lookup.rename(columns={"Datetime": key})
    value_cols = ["Spot_Close", "vix_close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    right = right[[key, "ExpiryDate", "strike", "side"] + value_cols]
    right = right.rename(columns={c: f"{c}__{tag}" for c in value_cols})
    return left.merge(right, on=[key, "ExpiryDate", "strike", "side"], how="left").drop(columns=[key])


def _delta(now: pd.Series, base: pd.Series, is_pct: bool) -> pd.Series:
    now_v = pd.to_numeric(now, errors="coerce")
    base_v = pd.to_numeric(base, errors="coerce")
    if is_pct:
        return (now_v / base_v - 1.0) * 100.0
    return now_v - base_v


def attach_features(
    target: pd.DataFrame,
    lookup: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    prior_day: dict[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    out = target.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["side"] = out["side"].astype(str).str.upper()
    out["wing_k"] = out["wing_k"].astype(int)
    out["strike"] = out["strike"].astype(float)
    out = _attach_horizon(out, lookup, out["Datetime"], "now")
    for tag, minutes in HORIZON_OFFSET.items():
        out = _attach_horizon(out, lookup, out["Datetime"] - pd.Timedelta(minutes=minutes), tag)
    anchor_0916 = out["TradeDate"] + pd.to_timedelta(ANCHOR_0916.hour * 60 + ANCHOR_0916.minute, unit="m")
    out = _attach_horizon(out, lookup, anchor_0916, "0916")
    prior_date = out["TradeDate"].map(lambda d: prior_day.get(pd.Timestamp(d), pd.NaT))
    prior_ts = pd.to_datetime(prior_date) + pd.to_timedelta(EOD_MIN, unit="m")
    out = _attach_horizon(out, lookup, prior_ts, "prior_eod")

    rename_now = {
        "Spot_Close__now": "Spot_Close",
        "vix_close__now": "vix_close",
        "iv__now": "iv",
        "abs_delta__now": "abs_delta",
        "vega__now": "vega",
        "gamma__now": "gamma",
        "credit_pct_spot__now": "credit_pct_spot",
    }
    overlap = [name for name in rename_now.values() if name in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    out = out.rename(columns=rename_now)
    for src, short, is_pct in LEVEL_METRICS:
        now_col = "Spot_Close" if src == "Spot_Close" else src
        for tag in HORIZONS:
            name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
            out[name] = _delta(out[now_col], out[f"{src}__{tag}"], is_pct)
    out["vega_chg_15m"] = out["d_vega_15m"]
    out["gamma_chg_15m"] = out["d_gamma_15m"]
    out["tte_days"] = (out["ExpiryDate"] - out["TradeDate"]).dt.days.astype(float)
    out["is_nearest_expiry"] = 0.0
    out["is_next_nearest_expiry"] = 1.0
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    out["is_call"] = out["side"].eq("CE").astype(float)
    out = out.merge(trend, on="Datetime", how="left")
    if "broke_sess_high" in out.columns and "broke_sess_low" in out.columns:
        out["break_aligned_with_side"] = np.where(
            out["side"].eq("CE"),
            out["broke_sess_high"],
            out["broke_sess_low"],
        ).astype(float)
    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["side"] = wr["side"].astype(str).str.upper()
    wr["wing_k"] = wr["wing_k"].astype(int)
    out = out.merge(wr, on=["TradeDate", "side", "wing_k"], how="left")

    keep = ["Datetime", "TradeDate", "side", "wing_k", "strike", "ExpiryDate", "atm_strike", "Spot_Close"]
    keep += [c for c in LABEL_COLS if c in out.columns]
    keep += [
        c
        for c in out.columns
        if c.startswith(("return_", "premium_pnl_", "premium_points_", "pnl_rupees_", "exit_"))
        and c not in keep
    ]
    keep += [c for c in MODEL_FEATURE_COLS if c not in keep]
    keep = [c for c in keep if c in out.columns]
    return out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)


def run_all(repo: Path | None = None, *, years: list[int] | None = None, skip_existing: bool = False) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    # Keep only calendar years that have an options tape (guards stale parsers / bad stems).
    years = [y for y in years if option_path(repo, int(y)).exists() and 2000 <= int(y) <= 2100]
    if not years:
        raise FileNotFoundError(
            f"No usable years under {target_dir(repo)} with matching NIFTY_OPTION_PROCESSED_*.parquet"
        )
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Model features:", len(MODEL_FEATURE_COLS))

    vix = load_vix(repo)
    trend = build_trend(repo)
    winrate = build_winrate(repo, years)
    session_days = pd.DatetimeIndex(
        pd.to_datetime(trend["Datetime"]).dt.normalize().unique()
    ).sort_values()
    prior_day = {
        pd.Timestamp(session_days[i]): (pd.Timestamp(session_days[i - 1]) if i else pd.NaT)
        for i in range(len(session_days))
    }
    prior_eod = pd.DataFrame()
    written: list[Path] = []
    for year in years:
        print(f"\n=== {year} ===", flush=True)
        tape = load_option_window(repo, year)
        wanted = []
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if fp.exists():
                wanted.append(pd.read_parquet(fp, columns=["ExpiryDate", "strike", "side"]))
        if wanted:
            keys = pd.concat(wanted, ignore_index=True)
            keys["ExpiryDate"] = pd.to_datetime(keys["ExpiryDate"]).dt.normalize()
            keys["strike"] = keys["strike"].astype(float)
            keys["side"] = keys["side"].astype(str).str.upper()
            keys = keys.drop_duplicates(["ExpiryDate", "strike", "side"])
            tape = tape.merge(keys, on=["ExpiryDate", "strike", "side"], how="inner")
            print(f"  contracts in target: {len(keys):,} | tape after filter: {len(tape):,}")
        tape = tape.merge(vix, on="Datetime", how="left")
        eod = tape.loc[tape["Datetime"].dt.hour * 60 + tape["Datetime"].dt.minute == EOD_MIN]
        morning = tape.loc[tape["Datetime"].dt.hour * 60 + tape["Datetime"].dt.minute <= TAPE_END_MIN]
        lookup = _as_lookup(pd.concat([morning, prior_eod, eod], ignore_index=True))
        del tape, morning
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            dest = odir / f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{year}_Q{quarter}_1m.parquet"
            if not fp.exists():
                print(f"  Q{quarter}: no target")
                continue
            if skip_existing and dest.exists():
                print("  reuse", dest.name)
                written.append(dest)
                continue
            target = pd.read_parquet(fp)
            featured = attach_features(target, lookup, trend, winrate, prior_day)
            featured.to_parquet(dest, index=False)
            written.append(dest)
            print(
                f"  saved {dest.name} rows={len(featured):,} "
                f"target={len(target):,} iv={featured['iv'].notna().mean():.1%} "
                f"path_eff={featured['path_eff'].notna().mean():.1%} "
                f"broke_hi={featured['broke_sess_high'].mean():.1%}",
                flush=True,
            )
            del target, featured
        prior_eod = eod
        del lookup, eod
    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "join_keys": JOIN_KEYS,
        "horizons": {
            "5m": "t versus t-5m",
            "15m": "t versus t-15m",
            "30m": "t versus t-30m",
            "0916": "t versus 09:16",
            "prior_eod": "t versus prior session 15:15",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "explainability": FEATURE_EXPLAINABILITY,
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": name, **FEATURE_EXPLAINABILITY.get(name, {})} for name in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print(f"Done. Files: {len(written)}")
    return odir


def combine_path(repo: Path, year: int, quarter: int) -> Path:
    return out_dir(repo) / (
        f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{year}_Q{quarter}_1m.parquet"
    )


def _norm_join_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    if "TradeDate" in out.columns:
        out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["side"] = out["side"].astype(str).str.upper()
    out["wing_k"] = out["wing_k"].astype(int)
    out["strike"] = out["strike"].astype(float)
    return out


def latest_combine_datetime(repo: Path) -> pd.Timestamp | None:
    mx: pd.Timestamp | None = None
    folder = out_dir(repo)
    for fp in sorted(folder.glob("NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_*_1m.parquet")):
        try:
            s = pd.read_parquet(fp, columns=["Datetime"])["Datetime"]
        except Exception:
            continue
        if s.empty:
            continue
        cand = pd.Timestamp(pd.to_datetime(s).max())
        if mx is None or cand > mx:
            mx = cand
    return mx


def missing_combine_target_rows(repo: Path, through: str | pd.Timestamp) -> pd.DataFrame:
    """Target rows through `through` whose join keys are not already in combine."""
    through_ts = pd.Timestamp(through).normalize()
    latest = latest_combine_datetime(repo)
    if latest is not None and latest.normalize() > through_ts:
        return pd.DataFrame()
    start_day = (
        latest.normalize()
        if latest is not None
        else through_ts - pd.Timedelta(days=60)
    )
    missing_parts: list[pd.DataFrame] = []
    for year in range(int(start_day.year), int(through_ts.year) + 1):
        for quarter in (1, 2, 3, 4):
            tgt_fp = target_path(repo, year, quarter)
            if not tgt_fp.exists():
                continue
            target = _norm_join_frame(pd.read_parquet(tgt_fp))
            target = target.loc[
                (target["TradeDate"] >= start_day) & (target["TradeDate"] <= through_ts)
            ]
            if target.empty:
                continue
            dest = combine_path(repo, year, quarter)
            if dest.exists():
                have = _norm_join_frame(pd.read_parquet(dest, columns=JOIN_KEYS))
                keyed = target.merge(have.assign(_have=1), on=JOIN_KEYS, how="left")
                target = keyed.loc[keyed["_have"].isna()].drop(columns=["_have"])
            if not target.empty:
                missing_parts.append(target)
    if not missing_parts:
        return pd.DataFrame()
    return pd.concat(missing_parts, ignore_index=True)


def catch_up_combine_through(
    through: str | pd.Timestamp,
    *,
    repo: Path | None = None,
) -> dict:
    """
    Append combine features only for target minutes missing through `through`.

    Existing combine rows are left unchanged. Does not rebuild a full year.
    """
    repo = repo or find_repo_dir()
    through_ts = pd.Timestamp(through).normalize()
    latest = latest_combine_datetime(repo)
    out: dict = {
        "ok": True,
        "through": str(through_ts.date()),
        "latest_combine_before": None if latest is None else str(latest),
        "n_missing_rows": 0,
        "wrote_files": [],
        "up_to_date": False,
    }
    missing = missing_combine_target_rows(repo, through_ts)
    out["n_missing_rows"] = int(len(missing))
    if missing.empty:
        out["up_to_date"] = True
        out["note"] = (
            f"combine already has every target minute through {through_ts.date()}"
        )
        return out

    vix = load_vix(repo)
    trend = build_trend(repo)
    years = list(range(int(missing["TradeDate"].min().year), int(through_ts.year) + 1))
    # Winrate is a prior-day rolling rate, so include earlier target years already on disk.
    winrate_years = sorted(set(list_years(repo) + years))
    winrate = build_winrate(repo, winrate_years)
    session_days = pd.DatetimeIndex(
        pd.to_datetime(trend["Datetime"]).dt.normalize().unique()
    ).sort_values()
    prior_day = {
        pd.Timestamp(session_days[i]): (pd.Timestamp(session_days[i - 1]) if i else pd.NaT)
        for i in range(len(session_days))
    }

    missing = _norm_join_frame(missing)
    for year, year_rows in missing.groupby(missing["TradeDate"].dt.year, sort=True):
        year = int(year)
        first_day = pd.Timestamp(year_rows["TradeDate"].min()).normalize()
        prior = prior_day.get(first_day, pd.NaT)
        load_start = pd.Timestamp(prior).normalize() if pd.notna(prior) else first_day
        load_end = through_ts + pd.Timedelta(days=1)
        tapes = []
        for tape_year in range(int(load_start.year), year + 1):
            if not option_path(repo, tape_year).exists():
                continue
            tapes.append(
                load_option_window(
                    repo,
                    tape_year,
                    start=load_start,
                    end=load_end,
                )
            )
        if not tapes:
            out["ok"] = False
            out["note"] = f"no PROCESSED option tape for missing combine year {year}"
            return out
        tape = pd.concat(tapes, ignore_index=True)
        keys = year_rows[["ExpiryDate", "strike", "side"]].drop_duplicates()
        tape = tape.merge(keys, on=["ExpiryDate", "strike", "side"], how="inner")
        tape = tape.merge(vix, on="Datetime", how="left")
        lookup = _as_lookup(tape)
        featured = attach_features(year_rows, lookup, trend, winrate, prior_day)
        for quarter, q_rows in featured.groupby(
            ((featured["TradeDate"].dt.month - 1) // 3 + 1), sort=True
        ):
            dest = combine_path(repo, year, int(quarter))
            if dest.exists():
                old = pd.read_parquet(dest)
                merged = pd.concat([old, q_rows], ignore_index=True)
            else:
                merged = q_rows
            merged = _norm_join_frame(merged)
            merged = merged.drop_duplicates(JOIN_KEYS, keep="first")
            merged = merged.sort_values(JOIN_KEYS).reset_index(drop=True)
            merged.to_parquet(dest, index=False)
            out["wrote_files"].append(
                {
                    "path": str(dest),
                    "appended_rows": int(len(q_rows)),
                    "rows_after": int(len(merged)),
                }
            )
            print(
                f"  appended {dest.name} +{len(q_rows):,} rows -> {len(merged):,}",
                flush=True,
            )
        del tape, lookup, featured

    latest_after = latest_combine_datetime(repo)
    out["latest_combine_after"] = None if latest_after is None else str(latest_after)
    out["up_to_date"] = latest_after is not None and latest_after.normalize() >= through_ts
    out["note"] = (
        f"appended {out['n_missing_rows']} missing combine row(s) through {through_ts.date()}"
    )
    return out
