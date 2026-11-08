"""RV Q90 strangle simulation — realistic sizing + near-expiry roll + ratio routing."""
from __future__ import annotations

from collections import Counter
from datetime import time as dt_time
from pathlib import Path
import random

import numpy as np
import pandas as pd

import baseline_940_w7_sim as core

# Re-export shared execution / sizing from baseline
TRADE_ALLOCATION = core.TRADE_ALLOCATION
INITIAL_CAPITAL = core.INITIAL_CAPITAL
TAKE_PROFIT_PCT = core.TAKE_PROFIT_PCT
STOP_LOSS_PCT = core.STOP_LOSS_PCT
MAX_TRADE_HOLD_MINUTES = core.MAX_TRADE_HOLD_MINUTES
MIN_HOLD_MINUTES = core.MIN_HOLD_MINUTES
MIN_HOLD_BLOCKS_STOP_LOSS = getattr(core, "MIN_HOLD_BLOCKS_STOP_LOSS", False)
MAX_WING_IV_EXPANSION_RATIO = core.MAX_WING_IV_EXPANSION_RATIO
IV_EXPANSION_EXIT_CONFIRM_MINUTES = core.IV_EXPANSION_EXIT_CONFIRM_MINUTES
IV_EXPANSION_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD = (
    core.IV_EXPANSION_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD
)
IV_EXPANSION_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD = (
    core.IV_EXPANSION_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD
)
STOP_LOSS_EXIT_CONFIRM_MINUTES = core.STOP_LOSS_EXIT_CONFIRM_MINUTES
STOP_LOSS_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD = (
    core.STOP_LOSS_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD
)
STOP_LOSS_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD = (
    core.STOP_LOSS_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD
)
HARD_STOP_LOSS_PCT = core.HARD_STOP_LOSS_PCT
HARD_STOP_LOSS_EXIT_CONFIRM_MINUTES = core.HARD_STOP_LOSS_EXIT_CONFIRM_MINUTES
SLIPPAGE_ENTRY_PCT = core.SLIPPAGE_ENTRY_PCT
SLIPPAGE_EXIT_PCT = core.SLIPPAGE_EXIT_PCT
BROKERAGE_PCT_OF_TURNOVER = core.BROKERAGE_PCT_OF_TURNOVER
FIXED_CHARGE_PER_ORDER = core.FIXED_CHARGE_PER_ORDER
ORDERS_PER_ROUND_TRIP = core.ORDERS_PER_ROUND_TRIP
MIN_ENTRY_CREDIT_RUPEES = core.MIN_ENTRY_CREDIT_RUPEES
MIN_LEG_PREMIUM = core.MIN_LEG_PREMIUM
MIN_PE_PREMIUM = core.MIN_PE_PREMIUM
MIN_CE_PREMIUM = core.MIN_CE_PREMIUM
MIN_LEG_OPEN_INTEREST = core.MIN_LEG_OPEN_INTEREST
MAX_ACTIVE_EXPIRY_DTE_DAYS = core.MAX_ACTIVE_EXPIRY_DTE_DAYS
NIFTY_LOT_SIZE = core.NIFTY_LOT_SIZE
MIN_LOTS = core.MIN_LOTS
MAX_LOTS = core.MAX_LOTS

ENTRY_TIME = core.ENTRY_TIME
ENTRY_LAST_CHANCE = core.ENTRY_LAST_CHANCE
SESSION_END = core.SESSION_END
# Optional per-weekday entry start (Mon=0 … Fri=4); unset days use ENTRY_TIME
ENTRY_TIME_BY_WEEKDAY: dict[int, dt_time] | None = None
# When True, ignore weekday map / fixed ENTRY_TIME and draw a per-day start
# uniformly from RANDOM_ENTRY_START_FROM..TO (inclusive, 1-minute steps).
# Seeded by (RANDOM_ENTRY_START_SEED, trade_date) so backtests are reproducible.
USE_RANDOM_ENTRY_START = False
RANDOM_ENTRY_START_FROM = dt_time(9, 40)
RANDOM_ENTRY_START_TO = dt_time(12, 30)
RANDOM_ENTRY_START_SEED = 42
# After a first fill, optionally scan again for a second strangle starting
# FIRST_ENTRY + SECOND_STRANGLE_DELAY_MINUTES, still before ENTRY_LAST_CHANCE.
ALLOW_SECOND_STRANGLE = False
SECOND_STRANGLE_DELAY_MINUTES = 60


def _fnum(x) -> float:
    """Coerce to float; missing/invalid -> NaN (safe for np.isfinite)."""
    if x is None:
        return float("nan")
    try:
        if pd.isna(x):
            return float("nan")
    except (TypeError, ValueError):
        pass
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")

STRANGLE_WING_MIN = 4
STRANGLE_WING_MAX = 6
# tightest | range_tightest | range_farthest | median | widest
STRANGLE_WING_PICK = "tightest"
RV_IV_RATIO_MAX = 0.55
RV_ANN_FACTOR = 94500
NIFTY_STRIKE_STEP = 50
RANGE_BUFFER = 1
# Max predicted MaxExcursionPct (decimal) to enter; None = no filter. 0.0035 ≈ intraday
# median pred q90 — below typical 9:40 open (~0.0045), defers entry to calmer minutes.
MAX_PRED_EXCURSION_PCT: float | None = None
# Min predicted MaxExcursionPct (decimal) to enter; None = no lower bound.
MIN_PRED_EXCURSION_PCT: float | None = None
# Require N consecutive 1m bars where model IV-expansion preds stay "green"
# (both legs <= max_pred_iv_expansion_ratio) before entering. 1 = current behavior.
ENTRY_MODEL_CONFIRM_MINUTES = 1
MIN_WING_IV = 0.10  # ann decimal IV floor when RV/IV ratio gate is off (e.g. 0.10 = 10%)
MAX_WING_IV: float | None = None  # ann decimal IV ceiling; enter only when wing IV < max
COMBINE_IV_WING_MAX = 5
# nearest = active near-expiry roll; next = second listed expiry only
EXPIRY_MODE = "nearest"
TARGET_COL = "RealisedVolatility"

OPTION_READ_COLS = core.OPTION_READ_COLS


def _time_ge(ts: pd.Timestamp, t: dt_time) -> bool:
    return core._time_ge(ts, t)


def _time_le(ts: pd.Timestamp, t: dt_time) -> bool:
    return core._time_le(ts, t)


def _norm_expiry(exp) -> pd.Timestamp:
    return core._norm_expiry(exp)


def processed_option_path(features_dir: Path, year: int) -> Path:
    return core.processed_option_path(features_dir, year)


def load_option_day(features_dir: Path, trade_date: pd.Timestamp) -> pd.DataFrame:
    return core.load_option_day(features_dir, trade_date)


def build_day_context(day_df: pd.DataFrame, entry_start: dt_time | None = None):
    """Build minute context; re-filter entry window here (works with stale baseline imports)."""
    minutes_sorted, minute_groups, price_lookups, _ = core.build_day_context(day_df)
    start = ENTRY_TIME if entry_start is None else entry_start
    entry_indices = [
        i for i, minute in enumerate(minutes_sorted)
        if _time_ge(pd.Timestamp(minute), start)
        and not _time_ge(pd.Timestamp(minute), ENTRY_LAST_CHANCE)
    ]
    return minutes_sorted, minute_groups, price_lookups, entry_indices


def _time_to_minutes(t: dt_time) -> int:
    return int(t.hour) * 60 + int(t.minute)


def _minutes_to_time(total_mins: int) -> dt_time:
    total_mins = int(total_mins)
    return dt_time(total_mins // 60, total_mins % 60)


def random_entry_start_for_date(
    trade_date: pd.Timestamp,
    *,
    start_from: dt_time | None = None,
    start_to: dt_time | None = None,
    seed: int | None = None,
) -> dt_time:
    """Draw one scan-start minute in [start_from, start_to], stable per trade_date."""
    lo = _time_to_minutes(RANDOM_ENTRY_START_FROM if start_from is None else start_from)
    hi = _time_to_minutes(RANDOM_ENTRY_START_TO if start_to is None else start_to)
    if hi < lo:
        lo, hi = hi, lo
    base = int(RANDOM_ENTRY_START_SEED if seed is None else seed)
    day_key = pd.Timestamp(trade_date).strftime("%Y%m%d")
    rng = random.Random(f"{base}:{day_key}")
    return _minutes_to_time(rng.randint(lo, hi))


def entry_start_for_date(
    trade_date: pd.Timestamp,
    entry_time_by_weekday: dict[int, dt_time] | None = None,
    *,
    use_random_entry_start: bool | None = None,
    random_entry_start_from: dt_time | None = None,
    random_entry_start_to: dt_time | None = None,
    random_entry_start_seed: int | None = None,
) -> dt_time:
    """Resolve day's entry scan start.

    Random mode (USE_RANDOM_ENTRY_START / flag) takes precedence over weekday map.
    Otherwise: Mon=0 … Fri=4 from map; days not in map use default ENTRY_TIME.
    """
    use_rand = (
        USE_RANDOM_ENTRY_START
        if use_random_entry_start is None
        else bool(use_random_entry_start)
    )
    if use_rand:
        return random_entry_start_for_date(
            trade_date,
            start_from=random_entry_start_from,
            start_to=random_entry_start_to,
            seed=random_entry_start_seed,
        )
    mapping = ENTRY_TIME_BY_WEEKDAY if entry_time_by_weekday is None else entry_time_by_weekday
    if mapping:
        wd = int(pd.Timestamp(trade_date).weekday())
        if wd in mapping:
            return mapping[wd]
    return ENTRY_TIME


def _minutes_are_consecutive(
    minutes_sorted: list[pd.Timestamp], start_idx: int, n: int
) -> bool:
    """True if bars [start_idx, start_idx+n) are adjacent 1-minute timestamps."""
    if start_idx < 0 or n <= 0 or start_idx + n > len(minutes_sorted):
        return False
    for j in range(1, n):
        prev_ts = pd.Timestamp(minutes_sorted[start_idx + j - 1])
        cur_ts = pd.Timestamp(minutes_sorted[start_idx + j])
        if (cur_ts - prev_ts).total_seconds() != 60.0:
            return False
    return True


def consecutive_model_iv_green_ok(
    entry_idx: int,
    k_pe: int,
    k_ce: int,
    minutes_sorted: list[pd.Timestamp],
    *,
    pred_iv_expansion_by_minute_leg: dict[tuple[pd.Timestamp, int, str], float] | None,
    pred_iv_expansion_by_minute_wing: dict[tuple[pd.Timestamp, int], float] | None,
    max_pred_iv_expansion_ratio: float,
    streak_len: int = ENTRY_MODEL_CONFIRM_MINUTES,
) -> tuple[bool, list[float]]:
    """True if last streak_len consecutive bars are model-green for the chosen wings.

    Green = predicted IV-expansion ratio <= max_pred_iv_expansion_ratio.
    With leg map: both PE and CE at (k_pe, k_ce) must be green each minute.
    With wing map only: wing pred at max(k_pe, k_ce) must be green each minute.
    """
    streak_len = max(1, int(streak_len))
    thr = float(max_pred_iv_expansion_ratio)
    start_idx = entry_idx - streak_len + 1
    if start_idx < 0:
        return False, []
    if not _minutes_are_consecutive(minutes_sorted, start_idx, streak_len):
        return False, []

    wing_vals: list[float] = []
    for j in range(streak_len):
        ts = pd.Timestamp(minutes_sorted[start_idx + j])
        if pred_iv_expansion_by_minute_leg is not None:
            pe = pred_iv_expansion_by_minute_leg.get((ts, int(k_pe), "PE"))
            ce = pred_iv_expansion_by_minute_leg.get((ts, int(k_ce), "CE"))
            pe_f = _fnum(pe) if pe is not None else float("nan")
            ce_f = _fnum(ce) if ce is not None else float("nan")
            if not np.isfinite(pe_f) or not np.isfinite(ce_f):
                return False, wing_vals
            if pe_f > thr or ce_f > thr:
                return False, wing_vals
            wing_vals.append(float(max(pe_f, ce_f)))
        elif pred_iv_expansion_by_minute_wing is not None:
            k = max(int(k_pe), int(k_ce))
            w = pred_iv_expansion_by_minute_wing.get((ts, k))
            w_f = _fnum(w) if w is not None else float("nan")
            if not np.isfinite(w_f) or w_f > thr:
                return False, wing_vals
            wing_vals.append(float(w_f))
        else:
            return False, wing_vals
    return True, wing_vals


def wing_iv_at_row(row: pd.Series, k: int) -> float:
    pe = row.get(f"near_pe_iv_w{k}")
    ce = row.get(f"near_ce_iv_w{k}")
    if pd.isna(pe) or pd.isna(ce):
        return np.nan
    return float(max(pe, ce))


def wing_iv_from_tape(minute_df: pd.DataFrame, k: int, expiry: pd.Timestamp) -> float:
    if "IV" not in minute_df.columns:
        return np.nan
    exp = _norm_expiry(expiry)
    pe = minute_df.loc[
        (minute_df["Option_Type"] == "PE")
        & (minute_df["ATM_Offset"] == -k)
        & (minute_df["_exp_norm"] == exp),
        "IV",
    ]
    ce = minute_df.loc[
        (minute_df["Option_Type"] == "CE")
        & (minute_df["ATM_Offset"] == k)
        & (minute_df["_exp_norm"] == exp),
        "IV",
    ]
    if pe.empty or ce.empty:
        return np.nan
    return float(max(pe.max(), ce.max()))


def wing_iv_at_wing(
    row: pd.Series,
    k: int,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    force_tape_iv: bool = False,
) -> float:
    if not force_tape_iv and k <= COMBINE_IV_WING_MAX:
        wiv = wing_iv_at_row(row, k)
        if np.isfinite(wiv):
            return wiv
    if minute_df is not None and near_expiry is not None:
        return wing_iv_from_tape(minute_df, k, near_expiry)
    return np.nan


def pred_rv_ann(row: pd.Series, pred_q90: float) -> float:
    mins = _fnum(row.get("minutes_left_till_horizon"))
    pred_v = _fnum(pred_q90)
    if not np.isfinite(mins) or mins <= 0 or not np.isfinite(pred_v):
        return np.nan
    return float(pred_v * np.sqrt(RV_ANN_FACTOR / mins))


def rv_iv_ratio_ann(
    row: pd.Series,
    pred_q90: float,
    k: int,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    force_tape_iv: bool = False,
) -> float:
    wiv = wing_iv_at_wing(
        row, k, minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
    )
    pred_ann = pred_rv_ann(row, pred_q90)
    if not np.isfinite(wiv) or wiv <= 0 or not np.isfinite(pred_ann):
        return np.nan
    return float(pred_ann / wiv)


def rv_passes_at_wing(
    row: pd.Series,
    pred_q90: float,
    k: int,
    ratio_max: float,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    force_tape_iv: bool = False,
) -> bool:
    ratio = rv_iv_ratio_ann(
        row, pred_q90, k, minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
    )
    return np.isfinite(ratio) and ratio <= ratio_max


def wing_iv_passes_at_wing(
    row: pd.Series,
    k: int,
    min_wing_iv: float,
    max_wing_iv: float | None = None,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    force_tape_iv: bool = False,
) -> bool:
    wiv = wing_iv_at_wing(
        row, k, minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
    )
    if not np.isfinite(wiv) or wiv < float(min_wing_iv):
        return False
    if max_wing_iv is not None and wiv >= float(max_wing_iv):
        return False
    return True


def wing_passes_at_wing(
    row: pd.Series,
    k: int,
    *,
    use_rv_iv_ratio: bool = True,
    pred_q90: float = float("nan"),
    ratio_max: float = RV_IV_RATIO_MAX,
    min_wing_iv: float = MIN_WING_IV,
    max_wing_iv: float | None = MAX_WING_IV,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    force_tape_iv: bool = False,
) -> bool:
    if use_rv_iv_ratio:
        return rv_passes_at_wing(
            row, pred_q90, k, ratio_max,
            minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
        )
    return wing_iv_passes_at_wing(
        row, k, min_wing_iv, max_wing_iv=max_wing_iv,
        minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
    )


def spot_from_minute_df(minute_df: pd.DataFrame) -> float:
    for col in ("Spot_Close", "Spot_Close_Rounded"):
        if col in minute_df.columns:
            s = minute_df[col].dropna()
            if not s.empty:
                return float(s.iloc[0])
    return float("nan")


def expected_move_pts(spot: float, pred_q90: float) -> float:
    s = _fnum(spot)
    p = _fnum(pred_q90)
    if not np.isfinite(s) or s <= 0 or not np.isfinite(p) or p <= 0:
        return float("nan")
    return float(s * p)


def range_floor_wing(
    spot: float,
    pred_q90: float,
    wing_min: int = STRANGLE_WING_MIN,
    buffer: int = RANGE_BUFFER,
    strike_step: int = NIFTY_STRIKE_STEP,
) -> int:
    """Minimum wing from pred_q90 spot range: ceil(move/strike_step) + buffer."""
    move = expected_move_pts(spot, pred_q90)
    if not np.isfinite(move):
        return max(0, int(wing_min))
    k_raw = int(np.ceil(move / float(strike_step)))
    return max(int(wing_min), k_raw + int(buffer))


def predicted_range_bounds(spot: float, move_pts: float) -> tuple[float, float]:
    if not np.isfinite(spot) or not np.isfinite(move_pts):
        return float("nan"), float("nan")
    return float(spot - move_pts), float(spot + move_pts)


def spot_stats_during_trade(
    minutes_sorted: list[pd.Timestamp],
    minute_groups: dict[pd.Timestamp, pd.DataFrame],
    entry_idx: int,
    exit_ts: pd.Timestamp,
) -> dict[str, float]:
    """Spot at exit, min/max during trade, and max |spot - entry| through exit minute."""
    exit_ts = pd.Timestamp(exit_ts)
    spots: list[float] = []
    for i in range(entry_idx, len(minutes_sorted)):
        minute = minutes_sorted[i]
        ts = pd.Timestamp(minute)
        if ts > exit_ts:
            break
        mdf = minute_groups.get(minute)
        if mdf is None:
            continue
        s = spot_from_minute_df(mdf)
        if np.isfinite(s):
            spots.append(float(s))
    if not spots:
        nan = float("nan")
        return {
            "spot_at_exit": nan,
            "spot_min_during_trade": nan,
            "spot_max_during_trade": nan,
            "actual_spot_excursion_pts": nan,
            "actual_spot_range_pts": nan,
        }
    s0 = spots[0]
    spot_lo = min(spots)
    spot_hi = max(spots)
    return {
        "spot_at_exit": spots[-1],
        "spot_min_during_trade": spot_lo,
        "spot_max_during_trade": spot_hi,
        "actual_spot_excursion_pts": max(spot_hi - s0, s0 - spot_lo),
        "actual_spot_range_pts": spot_hi - spot_lo,
    }


def leg_pred_iv_expansion_passes(
    leg_map: dict[tuple[pd.Timestamp, int, str], float],
    entry_ts: pd.Timestamp,
    k: int,
    threshold: float,
) -> bool:
    """Both PE and CE prev-minute preds must be finite and strictly below threshold."""
    pred_pe = leg_map.get((pd.Timestamp(entry_ts), int(k), "PE"))
    pred_ce = leg_map.get((pd.Timestamp(entry_ts), int(k), "CE"))
    if pred_pe is None or pred_ce is None:
        return False
    pe_v = _fnum(pred_pe)
    ce_v = _fnum(pred_ce)
    if not np.isfinite(pe_v) or not np.isfinite(ce_v):
        return False
    thr = float(threshold)
    return pe_v < thr and ce_v < thr


def wing_pred_iv_expansion_passes(
    wing_map: dict[tuple[pd.Timestamp, int], float],
    entry_ts: pd.Timestamp,
    k: int,
    threshold: float,
) -> bool:
    pred = wing_map.get((pd.Timestamp(entry_ts), int(k)))
    if pred is None:
        return False
    v = _fnum(pred)
    return np.isfinite(v) and v < float(threshold)


ASYMMETRIC_MIN_PRED_IV_PICKS = frozenset({
    "min_pred_iv_expansion",
    "min_pred_iv",
    "asymmetric_min_pred_iv",
})


def is_asymmetric_min_pred_iv_pick(wing_pick: str) -> bool:
    return str(wing_pick).lower() in ASYMMETRIC_MIN_PRED_IV_PICKS


def leg_iv_from_tape(
    minute_df: pd.DataFrame,
    leg: str,
    k: int,
    expiry: pd.Timestamp,
) -> float:
    offset = -int(k) if str(leg).upper() == "PE" else int(k)
    row = core._pick_leg_for_expiry(minute_df, str(leg).upper(), offset, expiry)
    if row is None:
        return float("nan")
    return _fnum(row.get("IV", np.nan))


def leg_tape_iv_passes(
    minute_df: pd.DataFrame,
    leg: str,
    k: int,
    expiry: pd.Timestamp,
    min_wing_iv: float,
    max_wing_iv: float | None = None,
) -> bool:
    iv = leg_iv_from_tape(minute_df, leg, k, expiry)
    if not np.isfinite(iv) or iv < float(min_wing_iv):
        return False
    if max_wing_iv is not None and iv >= float(max_wing_iv):
        return False
    return True


def _resolve_min_leg_premiums(
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
) -> tuple[float, float]:
    pe = MIN_PE_PREMIUM if min_pe_premium is None else min_pe_premium
    ce = MIN_CE_PREMIUM if min_ce_premium is None else min_ce_premium
    if pe is None:
        pe = MIN_LEG_PREMIUM
    if ce is None:
        ce = MIN_LEG_PREMIUM
    return float(pe), float(ce)


def _count_liquid_skip(skip_counts: Counter[str], reason: str) -> None:
    key = reason if reason in SKIP_REASON_LABELS else "legs_illiquid"
    skip_counts[key] += 1


def strangle_offsets_on_tape(
    minute_df: pd.DataFrame,
    k_pe: int,
    k_ce: int,
    trade_expiry: pd.Timestamp,
) -> bool:
    """PE @ -k_pe and CE @ +k_ce exist on tape with min OI (no premium gate)."""
    picked = core._pick_strangle_legs(minute_df, -int(k_pe), int(k_ce), trade_expiry)
    if picked is None:
        return False
    pe_row, ce_row, _ = picked
    ok, _ = core._legs_pass_oi(pe_row, ce_row)
    return ok


def strangle_offsets_pass_entry_filters(
    minute_df: pd.DataFrame,
    k_pe: int,
    k_ce: int,
    trade_expiry: pd.Timestamp,
    *,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
) -> bool:
    """Final gate after wing pick: legs on tape, per-leg min premium, min credit."""
    picked = core._pick_strangle_legs(minute_df, -int(k_pe), int(k_ce), trade_expiry)
    if picked is None:
        return False
    pe_row, ce_row, _ = picked
    ok, _ = core._legs_liquid(
        pe_row,
        ce_row,
        min_pe_premium=min_pe_premium,
        min_ce_premium=min_ce_premium,
    )
    if not ok:
        return False
    legs = core._legs_from_rows(pe_row, ce_row)
    _, credit_per_lot = core._sim_pack(legs, num_lots=1)
    if credit_per_lot < MIN_ENTRY_CREDIT_RUPEES:
        return False
    return core.num_lots_for_trade(credit_per_lot) > 0


def _leg_pred_iv_expansion_value(
    leg_map: dict[tuple[pd.Timestamp, int, str], float],
    entry_ts: pd.Timestamp,
    k: int,
    leg: str,
) -> float:
    v = leg_map.get((pd.Timestamp(entry_ts), int(k), str(leg).upper()))
    if v is None:
        return float("nan")
    return _fnum(v)


def select_asymmetric_min_pred_iv_wings(
    minute_df: pd.DataFrame,
    near_expiry: pd.Timestamp,
    entry_ts: pd.Timestamp,
    *,
    pred_iv_expansion_by_minute_leg: dict[tuple[pd.Timestamp, int, str], float],
    max_pred_iv_expansion_ratio: float,
    min_wing_k: int,
    wing_max: int,
    min_wing_iv: float,
    max_wing_iv: float | None,
    pred_q90: float,
    spot: float,
    range_buffer: int,
) -> tuple[int | None, int | None, dict]:
    """Pick PE wing k_pe and CE wing k_ce independently (may differ).

    Each leg: k in [wing_min, wing_max] (and >= range floor), tape IV passes,
    pred IV expansion < threshold; choose k with **minimum** pred per leg.
    Per-leg min premium is applied later (after wing pick) in simulate_rv_strangle_day.
    """
    lo = max(0, int(min_wing_k))
    hi = int(wing_max)
    k_range_min = range_floor_wing(spot, pred_q90, wing_min=lo, buffer=range_buffer)
    lo = max(lo, k_range_min)
    range_meta = build_range_meta(spot, pred_q90, k_range_min, range_buffer)
    thr = float(max_pred_iv_expansion_ratio)
    ts = pd.Timestamp(entry_ts)

    had_pe_tape = had_ce_tape = False
    pe_opts: list[tuple[int, float]] = []
    ce_opts: list[tuple[int, float]] = []
    for k in range(lo, hi + 1):
        if leg_tape_iv_passes(minute_df, "PE", k, near_expiry, min_wing_iv, max_wing_iv):
            had_pe_tape = True
            pv = _leg_pred_iv_expansion_value(pred_iv_expansion_by_minute_leg, ts, k, "PE")
            if np.isfinite(pv) and pv < thr:
                pe_opts.append((k, pv))
        if leg_tape_iv_passes(minute_df, "CE", k, near_expiry, min_wing_iv, max_wing_iv):
            had_ce_tape = True
            cv = _leg_pred_iv_expansion_value(pred_iv_expansion_by_minute_leg, ts, k, "CE")
            if np.isfinite(cv) and cv < thr:
                ce_opts.append((k, cv))

    if not pe_opts or not ce_opts:
        if had_pe_tape or had_ce_tape:
            range_meta["blocked_by_pred_iv"] = True
        return None, None, range_meta

    k_pe, pe_pred = min(pe_opts, key=lambda x: x[1])
    k_ce, ce_pred = min(ce_opts, key=lambda x: x[1])
    if not strangle_offsets_on_tape(minute_df, k_pe, k_ce, near_expiry):
        return None, None, range_meta

    range_meta["wing_k_pe"] = int(k_pe)
    range_meta["wing_k_ce"] = int(k_ce)
    range_meta["pred_pe_iv_expansion_at_pick"] = float(pe_pred)
    range_meta["pred_ce_iv_expansion_at_pick"] = float(ce_pred)
    return int(k_pe), int(k_ce), range_meta


def wing_passes_entry_filters(
    minute_df: pd.DataFrame,
    k: int,
    trade_expiry: pd.Timestamp,
) -> bool:
    """Symmetric wing on tape with min OI (premium applied after wing pick)."""
    picked = core._pick_strangle_legs(minute_df, -k, k, trade_expiry)
    if picked is None:
        return False
    pe_row, ce_row, _ = picked
    ok, _ = core._legs_pass_oi(pe_row, ce_row)
    return ok


def build_range_meta(
    spot: float,
    pred_q90: float,
    k_range_min: int,
    buffer: int,
) -> dict[str, float | int]:
    move_pts = expected_move_pts(spot, pred_q90)
    lo, hi = predicted_range_bounds(spot, move_pts)
    return {
        "spot_at_entry": float(spot) if np.isfinite(spot) else float("nan"),
        "expected_move_pts": move_pts,
        "pred_range_low": lo,
        "pred_range_high": hi,
        "k_range_min": int(k_range_min),
        "range_buffer": int(buffer),
    }


def select_wing_offset(
    row: pd.Series,
    pred_q90: float,
    ratio_max: float | None = None,
    min_wing_k: int = STRANGLE_WING_MIN,
    wing_pick: str = STRANGLE_WING_PICK,
    wing_max: int | None = None,
    minute_df: pd.DataFrame | None = None,
    near_expiry: pd.Timestamp | None = None,
    spot: float | None = None,
    range_buffer: int | None = None,
    pred_ratio: float | None = None,
    use_rv_iv_ratio: bool = True,
    min_wing_iv: float | None = None,
    max_wing_iv: float | None = None,
    force_tape_iv: bool = False,
    entry_ts: pd.Timestamp | None = None,
    pred_iv_expansion_by_minute_leg: dict[tuple[pd.Timestamp, int, str], float] | None = None,
    pred_iv_expansion_by_minute_wing: dict[tuple[pd.Timestamp, int], float] | None = None,
    max_pred_iv_expansion_ratio: float | None = None,
) -> tuple[int | None, float, dict]:
    """Return (wing_k, ratio_at_wing, range_meta).

    wing_pick: widest | tightest | range_tightest | range_farthest | lowest_ratio | median.
    Scan k in range; keep wings passing IV (or RV/IV ratio). When minute_df and near_expiry
    are set, also require liquidity + min credit per lot.
    When pred IV maps + entry_ts are set, keep only wings passing the entry pred IV gate
    **before** wing_pick (median / etc.) is applied.
    range_tightest / range_farthest: min/max of tradeable passers >= range floor.
    median: median of tradeable passers from k_range_min through wing_max
    (even wing count: upper of the two central wings).
    range_meta may include blocked_by_pred_iv=True when tradeable wings existed but
    none passed the pred IV expansion gate.
    """
    _ratio_max = RV_IV_RATIO_MAX if ratio_max is None else float(ratio_max)
    _min_iv = MIN_WING_IV if min_wing_iv is None else float(min_wing_iv)
    _max_iv = MAX_WING_IV if max_wing_iv is None else max_wing_iv
    _buffer = RANGE_BUFFER if range_buffer is None else int(range_buffer)
    lo = max(0, int(min_wing_k))
    hi = int(STRANGLE_WING_MAX if wing_max is None else wing_max)
    pick = str(wing_pick).lower()

    _spot = float("nan") if spot is None else float(spot)
    if not np.isfinite(_spot) and minute_df is not None:
        _spot = spot_from_minute_df(minute_df)
    _pred_ratio = float(pred_q90) if pred_ratio is None else float(pred_ratio)
    k_range_min = range_floor_wing(_spot, pred_q90, wing_min=lo, buffer=_buffer)
    if pick in ("range_tightest", "range_farthest", "median"):
        lo = max(lo, k_range_min)

    range_meta = build_range_meta(_spot, pred_q90, k_range_min, _buffer)

    passing: list[tuple[int, float]] = []
    for k in range(lo, hi + 1):
        if use_rv_iv_ratio:
            ratio = rv_iv_ratio_ann(
                row, _pred_ratio, k,
                minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
            )
            if np.isfinite(ratio) and ratio <= _ratio_max:
                passing.append((k, float(ratio)))
        elif wing_iv_passes_at_wing(
            row, k, _min_iv, max_wing_iv=_max_iv,
            minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
        ):
            wiv = wing_iv_at_wing(
                row, k, minute_df=minute_df, near_expiry=near_expiry, force_tape_iv=force_tape_iv,
            )
            passing.append((k, float(wiv)))
    if minute_df is not None and near_expiry is not None:
        passing = [
            (k, ratio)
            for k, ratio in passing
            if wing_passes_entry_filters(minute_df, k, near_expiry)
        ]
    had_tradeable_passers = bool(passing)
    if (
        max_pred_iv_expansion_ratio is not None
        and entry_ts is not None
        and pred_iv_expansion_by_minute_leg is not None
    ):
        thr = float(max_pred_iv_expansion_ratio)
        passing = [
            (k, ratio)
            for k, ratio in passing
            if leg_pred_iv_expansion_passes(
                pred_iv_expansion_by_minute_leg, entry_ts, k, thr
            )
        ]
    elif (
        max_pred_iv_expansion_ratio is not None
        and entry_ts is not None
        and pred_iv_expansion_by_minute_wing is not None
    ):
        thr = float(max_pred_iv_expansion_ratio)
        passing = [
            (k, ratio)
            for k, ratio in passing
            if wing_pred_iv_expansion_passes(
                pred_iv_expansion_by_minute_wing, entry_ts, k, thr
            )
        ]
    if had_tradeable_passers and not passing and (
        pred_iv_expansion_by_minute_leg is not None
        or pred_iv_expansion_by_minute_wing is not None
    ):
        range_meta["blocked_by_pred_iv"] = True
    if not passing:
        return None, float("nan"), range_meta

    if pick in ("widest", "range_farthest"):
        k = max(p[0] for p in passing)
    elif pick in ("tightest", "range_tightest"):
        k = min(p[0] for p in passing)
    elif pick in ("lowest_ratio", "best", "best_ratio"):
        k = min(passing, key=lambda p: p[1])[0]
    elif pick == "median":
        ks = sorted(p[0] for p in passing)
        n = len(ks)
        if n % 2 == 0:
            k = max(ks[n // 2 - 1], ks[n // 2])
        else:
            k = ks[n // 2]
    else:
        k = max(p[0] for p in passing)
    ratio_k = next(r for kk, r in passing if kk == k)
    return k, ratio_k, range_meta


def _skip_summary(counts: Counter[str]) -> tuple[str, str]:
    if not counts:
        return "no_entry_window", ""
    top = counts.most_common(1)[0][0]
    detail = ", ".join(f"{k}={v}" for k, v in counts.most_common(5))
    total = sum(counts.values())
    return top, f"{detail} ({total} entry mins scanned)"


# Short codes returned in trade rows; see config_summary / notebook for labels.
SKIP_REASON_LABELS: dict[str, str] = {
    "no_pred": "no scored pred/vol row at entry minute",
    "pred_below_min": "pred_q90 below MIN_PRED_EXCURSION_PCT",
    "pred_above_max": "pred_q90 at or above MAX_PRED_EXCURSION_PCT",
    "no_expiry": "no trade expiry on chain",
    "dte_cap": "expiry beyond MAX_ACTIVE_EXPIRY_DTE_DAYS",
    "no_wing": "no wing passed IV + liquidity scan",
    "wing_iv_gate": "selected wing failed min IV (or RV/IV) gate",
    "wing_iv_above_max": "wing IV at or above MAX_WING_IV",
    "legs_missing": "PE/CE legs missing on tape",
    "legs_illiquid": "legs below min OI or other liquidity",
    "pe_premium_below_min": "PE premium below MIN_PE_PREMIUM (after wing pick)",
    "ce_premium_below_min": "CE premium below MIN_CE_PREMIUM (after wing pick)",
    "pe_oi_below_min": "PE open interest below minimum",
    "ce_oi_below_min": "CE open interest below minimum",
    "credit_too_low": "strangle credit below min / zero lots",
    "sim_price_gap": "incomplete option prices during hold (not entry filter)",
    "no_entry_window": "no minutes in entry scan window",
    "no_option_rows": "empty option tape for session",
    "missing_option_file": "option parquet file missing",
    "no_pred_iv_expansion": "missing PE or CE IV expansion pred at entry minute for selected wing",
    "pred_iv_expansion_above_max": "PE or CE predicted IV expansion ratio at or above entry gate",
    "pred_iv_expansion_pe_above_max": "PE predicted IV expansion ratio at or above entry gate",
    "pred_iv_expansion_ce_above_max": "CE predicted IV expansion ratio at or above entry gate",
    "model_green_streak_not_met": "model entry gate was not green for required consecutive minutes",
    "unknown": "unspecified",
}


def _no_trade_day(
    trade_date: pd.Timestamp,
    skip_reason: str,
    skip_detail: str = "",
) -> dict:
    return {
        "trade_date": trade_date.date(),
        "traded": False,
        "skip_reason": skip_reason,
        "skip_detail": skip_detail,
    }


def simulate_rv_strangle_day(
    day_df: pd.DataFrame,
    pred_rv_by_minute: dict[pd.Timestamp, float],
    vol_row_by_minute: dict[pd.Timestamp, pd.Series],
    wing_k: int | None,
    dynamic_wing: bool,
    min_wing_k: int = STRANGLE_WING_MIN,
    wing_pick: str = STRANGLE_WING_PICK,
    ratio_max: float | None = None,
    wing_max: int | None = None,
    range_buffer: int | None = None,
    pred_range_by_minute: dict[pd.Timestamp, float] | None = None,
    pred_ratio_by_minute: dict[pd.Timestamp, float] | None = None,
    use_rv_iv_ratio: bool = True,
    min_wing_iv: float | None = None,
    max_wing_iv: float | None = None,
    entry_time_by_weekday: dict[int, dt_time] | None = None,
    use_random_entry_start: bool | None = None,
    random_entry_start_from: dt_time | None = None,
    random_entry_start_to: dt_time | None = None,
    random_entry_start_seed: int | None = None,
    max_pred_excursion_pct: float | None = None,
    min_pred_excursion_pct: float | None = None,
    expiry_mode: str | None = None,
    pred_iv_expansion_by_minute_wing: dict[tuple[pd.Timestamp, int], float] | None = None,
    pred_iv_expansion_by_minute_leg: dict[tuple[pd.Timestamp, int, str], float] | None = None,
    max_pred_iv_expansion_ratio: float | None = None,
    max_wing_iv_expansion_ratio: float | None = None,
    max_option_iv_expansion_ratio: float | None = None,
    use_option_level_iv_gates: bool = False,
    iv_expansion_exit_confirm_minutes: int | None = None,
    stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_minutes: float | None = None,
    iv_expansion_exit_confirm_minutes_before_min_hold: int | None = None,
    iv_expansion_exit_confirm_minutes_after_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_before_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_after_min_hold: int | None = None,
    hard_stop_loss_pct: float | None = None,
    hard_stop_loss_pct_before_min_hold: float | None = None,
    hard_stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_blocks_stop_loss: bool | None = None,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
    entry_model_confirm_minutes: int | None = None,
    min_credit_per_lot_rupees: float | None = None,
    allow_second_strangle: bool | None = None,
    second_strangle_delay_minutes: float | None = None,
) -> list[dict]:
    _ratio_max = RV_IV_RATIO_MAX if ratio_max is None else float(ratio_max)
    _min_iv = MIN_WING_IV if min_wing_iv is None else float(min_wing_iv)
    _max_iv = MAX_WING_IV if max_wing_iv is None else max_wing_iv
    _min_pe_prem, _min_ce_prem = _resolve_min_leg_premiums(min_pe_premium, min_ce_premium)
    _entry_model_confirm = max(
        1,
        int(
            ENTRY_MODEL_CONFIRM_MINUTES
            if entry_model_confirm_minutes is None
            else entry_model_confirm_minutes
        ),
    )
    _min_credit_per_lot = float(
        MIN_ENTRY_CREDIT_RUPEES
        if min_credit_per_lot_rupees is None
        else min_credit_per_lot_rupees
    )
    _allow_second = (
        ALLOW_SECOND_STRANGLE
        if allow_second_strangle is None
        else bool(allow_second_strangle)
    )
    _second_delay_mins = float(
        SECOND_STRANGLE_DELAY_MINUTES
        if second_strangle_delay_minutes is None
        else second_strangle_delay_minutes
    )
    _max_strangles = 2 if _allow_second else 1
    _max_exc = (
        MAX_PRED_EXCURSION_PCT if max_pred_excursion_pct is None else max_pred_excursion_pct
    )
    _min_exc = (
        MIN_PRED_EXCURSION_PCT if min_pred_excursion_pct is None else min_pred_excursion_pct
    )
    _exp_mode = EXPIRY_MODE if expiry_mode is None else str(expiry_mode)
    _force_tape_iv = _exp_mode.lower() == "next"
    if day_df.empty:
        return [_no_trade_day(pd.Timestamp("NaT"), "no_option_rows")]
    trade_date = pd.Timestamp(day_df["Datetime"].iloc[0]).normalize()
    entry_start = entry_start_for_date(
        trade_date,
        entry_time_by_weekday,
        use_random_entry_start=use_random_entry_start,
        random_entry_start_from=random_entry_start_from,
        random_entry_start_to=random_entry_start_to,
        random_entry_start_seed=random_entry_start_seed,
    )
    minutes_sorted, minute_groups, price_lookups, entry_indices = build_day_context(
        day_df, entry_start=entry_start
    )
    if not entry_indices:
        return [
            _no_trade_day(
                trade_date,
                "no_entry_window",
                f"no minutes {entry_start.strftime('%H:%M')}–{ENTRY_LAST_CHANCE.strftime('%H:%M')}",
            )
        ]
    min_k = max(0, int(min_wing_k))

    trades: list[dict] = []
    pending_indices = list(entry_indices)
    pending_start = entry_start
    strangle_seq = 1
    last_skip_counts: Counter[str] = Counter()

    while strangle_seq <= _max_strangles and pending_indices:
        skip_counts: Counter[str] = Counter()
        found: dict | None = None
        for entry_idx in pending_indices:
            minute = minutes_sorted[entry_idx]
            ts = pd.Timestamp(minute)
            pred_rv = pred_rv_by_minute.get(ts)
            vol_row = vol_row_by_minute.get(ts)
            if vol_row is None or pred_rv is None or not np.isfinite(_fnum(pred_rv)):
                skip_counts["no_pred"] += 1
                continue
            pred_range = _fnum(pred_rv)
            if pred_range_by_minute is not None:
                pr = pred_range_by_minute.get(ts)
                if pr is not None:
                    pr_f = _fnum(pr)
                    if np.isfinite(pr_f):
                        pred_range = pr_f
            pred_ratio = _fnum(pred_rv)
            if pred_ratio_by_minute is not None:
                pr = pred_ratio_by_minute.get(ts)
                if pr is not None:
                    pr_f = _fnum(pr)
                    if np.isfinite(pr_f):
                        pred_ratio = pr_f
            if _min_exc is not None:
                _min_exc_f = _fnum(_min_exc)
                if not np.isfinite(pred_range) or pred_range < _min_exc_f:
                    skip_counts["pred_below_min"] += 1
                    continue
            if _max_exc is not None:
                _max_exc_f = _fnum(_max_exc)
                if not np.isfinite(pred_range) or pred_range >= _max_exc_f:
                    skip_counts["pred_above_max"] += 1
                    continue
            mdf = minute_groups[minute]
            trade_exp = core.select_trade_expiry(mdf, trade_date, _exp_mode)
            if trade_exp is None:
                skip_counts["no_expiry"] += 1
                continue
            tte_days = float(
                mdf.loc[mdf["_exp_norm"] == trade_exp, "TTE_Minutes"].min() / (24.0 * 60.0)
            )
            if not np.isfinite(tte_days) or tte_days > MAX_ACTIVE_EXPIRY_DTE_DAYS:
                skip_counts["dte_cap"] += 1
                continue

            range_meta: dict = {}
            spot = spot_from_minute_df(mdf)
            k_pe: int | None = None
            k_ce: int | None = None
            k: int | None = None
            ratio_at_k = float("nan")
            asymmetric_pick = dynamic_wing and is_asymmetric_min_pred_iv_pick(wing_pick)
            _wing_hi = int(STRANGLE_WING_MAX if wing_max is None else wing_max)
            _buf = RANGE_BUFFER if range_buffer is None else int(range_buffer)

            if asymmetric_pick:
                if pred_iv_expansion_by_minute_leg is None or max_pred_iv_expansion_ratio is None:
                    skip_counts["no_pred_iv_expansion"] += 1
                    continue
                k_pe, k_ce, range_meta = select_asymmetric_min_pred_iv_wings(
                    mdf,
                    trade_exp,
                    ts,
                    pred_iv_expansion_by_minute_leg=pred_iv_expansion_by_minute_leg,
                    max_pred_iv_expansion_ratio=max_pred_iv_expansion_ratio,
                    min_wing_k=min_k,
                    wing_max=_wing_hi,
                    min_wing_iv=_min_iv,
                    max_wing_iv=_max_iv,
                    pred_q90=pred_range,
                    spot=spot,
                    range_buffer=_buf,
                )
                if k_pe is None or k_ce is None:
                    if range_meta.get("blocked_by_pred_iv"):
                        skip_counts["pred_iv_expansion_above_max"] += 1
                    else:
                        skip_counts["no_wing"] += 1
                    continue
                k = max(int(k_pe), int(k_ce))
            elif dynamic_wing:
                k, ratio_at_k, range_meta = select_wing_offset(
                    vol_row, pred_range, ratio_max=_ratio_max, min_wing_k=min_k,
                    wing_pick=wing_pick, wing_max=wing_max,
                    minute_df=mdf, near_expiry=trade_exp, spot=spot,
                    range_buffer=range_buffer, pred_ratio=pred_ratio,
                    use_rv_iv_ratio=use_rv_iv_ratio, min_wing_iv=_min_iv,
                    max_wing_iv=_max_iv,
                    force_tape_iv=_force_tape_iv,
                    entry_ts=ts,
                    pred_iv_expansion_by_minute_leg=(
                        pred_iv_expansion_by_minute_leg if use_option_level_iv_gates else None
                    ),
                    pred_iv_expansion_by_minute_wing=(
                        pred_iv_expansion_by_minute_wing
                        if not use_option_level_iv_gates
                        and pred_iv_expansion_by_minute_wing is not None
                        else None
                    ),
                    max_pred_iv_expansion_ratio=max_pred_iv_expansion_ratio,
                )
                if k is None or k < min_k:
                    if range_meta.get("blocked_by_pred_iv"):
                        skip_counts["pred_iv_expansion_above_max"] += 1
                    else:
                        skip_counts["no_wing"] += 1
                    continue
                k_pe = k_ce = int(k)
            else:
                k = wing_k
                if k is not None and use_rv_iv_ratio:
                    ratio_at_k = rv_iv_ratio_ann(
                        vol_row, pred_ratio, int(k),
                        minute_df=mdf, near_expiry=trade_exp, force_tape_iv=_force_tape_iv,
                    )
                elif k is not None:
                    ratio_at_k = wing_iv_at_wing(
                        vol_row, int(k),
                        minute_df=mdf, near_expiry=trade_exp, force_tape_iv=_force_tape_iv,
                    )
                else:
                    ratio_at_k = float("nan")
                k_rng = range_floor_wing(spot, pred_range, wing_min=min_k, buffer=_buf) if k is not None else min_k
                range_meta = build_range_meta(spot, pred_range, k_rng, _buf)
                if k is None or k < min_k:
                    skip_counts["no_wing"] += 1
                    continue
                k_pe = k_ce = int(k)

            if _entry_model_confirm > 1:
                if max_pred_iv_expansion_ratio is None:
                    raise ValueError(
                        "entry_model_confirm_minutes > 1 requires "
                        "max_pred_iv_expansion_ratio"
                    )
                model_green, _ = consecutive_model_iv_green_ok(
                    entry_idx,
                    int(k_pe),
                    int(k_ce),
                    minutes_sorted,
                    pred_iv_expansion_by_minute_leg=pred_iv_expansion_by_minute_leg,
                    pred_iv_expansion_by_minute_wing=pred_iv_expansion_by_minute_wing,
                    max_pred_iv_expansion_ratio=float(max_pred_iv_expansion_ratio),
                    streak_len=_entry_model_confirm,
                )
                if not model_green:
                    skip_counts["model_green_streak_not_met"] += 1
                    continue

            pred_wing_iv_expansion_ratio = float("nan")
            pred_pe_iv_expansion_ratio = float("nan")
            pred_ce_iv_expansion_ratio = float("nan")
            if pred_iv_expansion_by_minute_leg is not None or use_option_level_iv_gates:
                pred_pe = (
                    pred_iv_expansion_by_minute_leg.get((ts, int(k_pe), "PE"))
                    if pred_iv_expansion_by_minute_leg is not None
                    else None
                )
                pred_ce = (
                    pred_iv_expansion_by_minute_leg.get((ts, int(k_ce), "CE"))
                    if pred_iv_expansion_by_minute_leg is not None
                    else None
                )
                if pred_pe is not None and np.isfinite(_fnum(pred_pe)):
                    pred_pe_iv_expansion_ratio = _fnum(pred_pe)
                if pred_ce is not None and np.isfinite(_fnum(pred_ce)):
                    pred_ce_iv_expansion_ratio = _fnum(pred_ce)
                if np.isfinite(pred_pe_iv_expansion_ratio) or np.isfinite(pred_ce_iv_expansion_ratio):
                    vals = [v for v in (pred_pe_iv_expansion_ratio, pred_ce_iv_expansion_ratio) if np.isfinite(v)]
                    pred_wing_iv_expansion_ratio = max(vals) if vals else float("nan")
            elif pred_iv_expansion_by_minute_wing is not None:
                pred_ivx = pred_iv_expansion_by_minute_wing.get((ts, int(k)))
                if pred_ivx is not None and np.isfinite(_fnum(pred_ivx)):
                    pred_wing_iv_expansion_ratio = _fnum(pred_ivx)
            if not asymmetric_pick:
                if not use_rv_iv_ratio:
                    _chk_iv = wing_iv_at_wing(
                        vol_row, k,
                        minute_df=mdf, near_expiry=trade_exp, force_tape_iv=_force_tape_iv,
                    )
                    if _max_iv is not None and np.isfinite(_chk_iv) and _chk_iv >= float(_max_iv):
                        skip_counts["wing_iv_above_max"] += 1
                        continue
                if not wing_passes_at_wing(
                    vol_row, k,
                    use_rv_iv_ratio=use_rv_iv_ratio,
                    pred_q90=pred_ratio,
                    ratio_max=_ratio_max,
                    min_wing_iv=_min_iv,
                    max_wing_iv=_max_iv,
                    minute_df=mdf, near_expiry=trade_exp,
                    force_tape_iv=_force_tape_iv,
                ):
                    skip_counts["wing_iv_gate"] += 1
                    continue

            picked = core._pick_strangle_legs(mdf, -int(k_pe), int(k_ce), trade_exp)
            if picked is None:
                skip_counts["legs_missing"] += 1
                continue
            pe_row, ce_row, expiry = picked
            ok, liq_reason = core._legs_liquid(
                pe_row,
                ce_row,
                min_pe_premium=_min_pe_prem,
                min_ce_premium=_min_ce_prem,
            )
            if not ok:
                _count_liquid_skip(skip_counts, liq_reason)
                continue

            legs = core._legs_from_rows(pe_row, ce_row)
            _, credit_per_lot = core._sim_pack(legs, num_lots=1)
            if credit_per_lot < _min_credit_per_lot:
                skip_counts["credit_too_low"] += 1
                continue
            num_lots = core.num_lots_for_trade(credit_per_lot)
            if num_lots <= 0:
                skip_counts["credit_too_low"] += 1
                continue
            sim_items, credit = core._sim_pack(legs, num_lots=num_lots)
            entry_pe_iv = _fnum(pe_row.get("IV", np.nan))
            entry_ce_iv = _fnum(ce_row.get("IV", np.nan))
            entry_wing_iv = (
                float(max(entry_pe_iv, entry_ce_iv))
                if np.isfinite(entry_pe_iv) and np.isfinite(entry_ce_iv)
                else wing_iv_from_tape(mdf, int(k), trade_exp)
            )
            if not np.isfinite(entry_wing_iv):
                entry_wing_iv = wing_iv_at_wing(
                    vol_row, int(k), minute_df=mdf, near_expiry=trade_exp, force_tape_iv=_force_tape_iv,
                )

            _hold_k_pe = int(k_pe)
            _hold_k_ce = int(k_ce)

            def _wing_iv_at_idx(bar_idx: int) -> float:
                bar_minute = minutes_sorted[bar_idx]
                bar_mdf = minute_groups.get(bar_minute)
                if bar_mdf is None:
                    return float("nan")
                pe_iv = leg_iv_from_tape(bar_mdf, "PE", _hold_k_pe, trade_exp)
                ce_iv = leg_iv_from_tape(bar_mdf, "CE", _hold_k_ce, trade_exp)
                if np.isfinite(pe_iv) and np.isfinite(ce_iv):
                    return float(max(pe_iv, ce_iv))
                return wing_iv_from_tape(bar_mdf, int(k), trade_exp)

            def _leg_iv_at_idx(bar_idx: int, leg: str) -> float:
                bar_minute = minutes_sorted[bar_idx]
                bar_mdf = minute_groups.get(bar_minute)
                if bar_mdf is None:
                    return float("nan")
                picked_leg = core._pick_strangle_legs(bar_mdf, -_hold_k_pe, _hold_k_ce, trade_exp)
                if picked_leg is None:
                    return float("nan")
                pe_row_i, ce_row_i, _ = picked_leg
                row = pe_row_i if leg == "PE" else ce_row_i
                return _fnum(row.get("IV", np.nan))

            # Option-leg IV exit only when an explicit ratio is provided.
            # use_option_level_iv_gates alone must NOT fall back to wing-IV exit
            # (allows per-expiry toggles to turn exit off via ratio=None).
            if max_option_iv_expansion_ratio is not None:
                _opt_exit_ratio = float(max_option_iv_expansion_ratio)
                _use_option_exit = (
                    np.isfinite(entry_pe_iv)
                    and np.isfinite(entry_ce_iv)
                    and entry_pe_iv > 0
                    and entry_ce_iv > 0
                )
                _wing_exit_ratio = None
            elif use_option_level_iv_gates:
                _opt_exit_ratio = None
                _use_option_exit = False
                _wing_exit_ratio = None
            else:
                _opt_exit_ratio = None
                _use_option_exit = False
                _wing_exit_ratio = max_wing_iv_expansion_ratio

            sim = core.simulate_strangle_from_entry(
                entry_idx, sim_items, credit, num_lots, minutes_sorted, price_lookups,
                entry_wing_iv=entry_wing_iv,
                wing_iv_at_idx=_wing_iv_at_idx,
                max_wing_iv_expansion_ratio=_wing_exit_ratio,
                entry_leg_iv={"PE": entry_pe_iv, "CE": entry_ce_iv} if _use_option_exit else None,
                leg_iv_at_idx=_leg_iv_at_idx if _use_option_exit else None,
                max_option_iv_expansion_ratio=_opt_exit_ratio if _use_option_exit else None,
                iv_expansion_exit_confirm_minutes=iv_expansion_exit_confirm_minutes,
                stop_loss_exit_confirm_minutes=stop_loss_exit_confirm_minutes,
                min_hold_minutes=min_hold_minutes,
                iv_expansion_exit_confirm_minutes_before_min_hold=(
                    iv_expansion_exit_confirm_minutes_before_min_hold
                ),
                iv_expansion_exit_confirm_minutes_after_min_hold=(
                    iv_expansion_exit_confirm_minutes_after_min_hold
                ),
                stop_loss_exit_confirm_minutes_before_min_hold=(
                    stop_loss_exit_confirm_minutes_before_min_hold
                ),
                stop_loss_exit_confirm_minutes_after_min_hold=(
                    stop_loss_exit_confirm_minutes_after_min_hold
                ),
                hard_stop_loss_pct=hard_stop_loss_pct,
                hard_stop_loss_pct_before_min_hold=hard_stop_loss_pct_before_min_hold,
                hard_stop_loss_exit_confirm_minutes=hard_stop_loss_exit_confirm_minutes,
                min_hold_blocks_stop_loss=min_hold_blocks_stop_loss,
            )
            if sim is None:
                skip_counts["sim_price_gap"] += 1
                continue
            wiv = float(entry_wing_iv) if np.isfinite(entry_wing_iv) else wing_iv_at_wing(
                vol_row, k, minute_df=mdf, near_expiry=trade_exp, force_tape_iv=_force_tape_iv,
            )
            spot_path = spot_stats_during_trade(
                minutes_sorted, minute_groups, entry_idx, sim["exit_datetime"]
            )
            found = {
                "traded": True,
                "trade_date": trade_date.date(),
                "entry_datetime": ts,
                "entry_start_time": pending_start.strftime("%H:%M"),
                "strangle_seq": int(strangle_seq),
                "min_pred_excursion_pct": (
                    float(_min_exc) if _min_exc is not None else np.nan
                ),
                "max_pred_excursion_pct": (
                    float(_max_exc) if _max_exc is not None else np.nan
                ),
                "min_wing_iv": float(_min_iv),
                "max_wing_iv": float(_max_iv) if _max_iv is not None else np.nan,
                "wing_k": int(k),
                "wing_k_pe": int(k_pe),
                "wing_k_ce": int(k_ce),
                "asymmetric_wings": bool(int(k_pe) != int(k_ce)),
                "wing_pick": wing_pick if dynamic_wing else "fixed",
                "min_wing_k": min_k,
                "pe_offset": -int(k_pe),
                "ce_offset": int(k_ce),
                "pe_strike": float(pe_row["StrikePrice"]),
                "ce_strike": float(ce_row["StrikePrice"]),
                "num_lots": int(num_lots),
                "credit_per_lot_rupees": float(credit_per_lot),
                "min_credit_per_lot_gate": float(_min_credit_per_lot),
                "entry_model_confirm_minutes": int(_entry_model_confirm),
                "pred_q90_rv": _fnum(pred_rv),
                "pred_range_pct": _fnum(pred_range),
                "pred_ratio_rv": _fnum(pred_ratio),
                "pred_wing_iv_expansion_ratio": pred_wing_iv_expansion_ratio,
                "pred_pe_iv_expansion_ratio": pred_pe_iv_expansion_ratio,
                "pred_ce_iv_expansion_ratio": pred_ce_iv_expansion_ratio,
                "pred_q90_ann": pred_rv_ann(vol_row, pred_ratio) if use_rv_iv_ratio else float("nan"),
                "wing_iv": wiv,
                "rv_iv_ratio_ann": float(ratio_at_k) if use_rv_iv_ratio else float("nan"),
                "actual_rv": _fnum(vol_row.get(TARGET_COL, np.nan)),
                "actual_excursion_pct": _fnum(
                    vol_row.get("MaxExcursionPct", vol_row.get("actual_excursion_pct", np.nan))
                ),
                "near_expiry_dte_days": tte_days,
                "selected_expiry": trade_exp.date(),
                "expiry_mode": _exp_mode,
                "entry_credit_rupees": float(credit),
                "trade_allocation": float(TRADE_ALLOCATION),
                "min_pe_premium_gate": float(_min_pe_prem),
                "min_ce_premium_gate": float(_min_ce_prem),
                "ExpiryDate": expiry,
                **range_meta,
                **spot_path,
                **sim,
            }
            break  # filled this strangle_seq

        last_skip_counts = skip_counts
        if found is None:
            break
        trades.append(found)
        if strangle_seq >= _max_strangles or not _allow_second:
            break

        first_entry_ts = pd.Timestamp(found["entry_datetime"])
        second_start_ts = first_entry_ts + pd.Timedelta(minutes=_second_delay_mins)
        if _time_ge(second_start_ts, ENTRY_LAST_CHANCE):
            break
        pending_start = second_start_ts.time().replace(second=0, microsecond=0)
        pending_indices = [
            i
            for i, minute in enumerate(minutes_sorted)
            if pd.Timestamp(minute) >= second_start_ts
            and not _time_ge(pd.Timestamp(minute), ENTRY_LAST_CHANCE)
        ]
        strangle_seq += 1

    if not trades:
        reason, detail = _skip_summary(last_skip_counts)
        return [_no_trade_day(trade_date, reason, detail)]
    return trades



def run_rv_strangle_backtest(
    features_dir: Path,
    scored_vol: pd.DataFrame,
    wing_k: int | None,
    dynamic_wing: bool,
    label: str,
    min_wing_k: int = STRANGLE_WING_MIN,
    wing_pick: str = STRANGLE_WING_PICK,
    ratio_max: float | None = None,
    wing_max: int | None = None,
    range_buffer: int | None = None,
    initial_capital: float = INITIAL_CAPITAL,
    range_pred_col: str = "pred_q90",
    ratio_pred_col: str | None = None,
    use_rv_iv_ratio: bool = True,
    min_wing_iv: float | None = None,
    max_wing_iv: float | None = None,
    entry_time_by_weekday: dict[int, dt_time] | None = None,
    use_random_entry_start: bool | None = None,
    random_entry_start_from: dt_time | None = None,
    random_entry_start_to: dt_time | None = None,
    random_entry_start_seed: int | None = None,
    max_pred_excursion_pct: float | None = None,
    min_pred_excursion_pct: float | None = None,
    expiry_mode: str | None = None,
    pred_iv_expansion_by_minute_wing: dict[tuple[pd.Timestamp, int], float] | None = None,
    pred_iv_expansion_by_minute_leg: dict[tuple[pd.Timestamp, int, str], float] | None = None,
    max_pred_iv_expansion_ratio: float | None = None,
    max_wing_iv_expansion_ratio: float | None = None,
    max_option_iv_expansion_ratio: float | None = None,
    use_option_level_iv_gates: bool = False,
    iv_expansion_exit_confirm_minutes: int | None = None,
    stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_minutes: float | None = None,
    iv_expansion_exit_confirm_minutes_before_min_hold: int | None = None,
    iv_expansion_exit_confirm_minutes_after_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_before_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_after_min_hold: int | None = None,
    hard_stop_loss_pct: float | None = None,
    hard_stop_loss_pct_before_min_hold: float | None = None,
    hard_stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_blocks_stop_loss: bool | None = None,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
    entry_model_confirm_minutes: int | None = None,
    min_credit_per_lot_rupees: float | None = None,
    allow_second_strangle: bool | None = None,
    second_strangle_delay_minutes: float | None = None,
) -> pd.DataFrame:
    min_k = max(0, int(min_wing_k))
    _exp_mode = EXPIRY_MODE if expiry_mode is None else str(expiry_mode)
    _exc_gate_max = (
        float(max_pred_excursion_pct)
        if max_pred_excursion_pct is not None
        else (
            float(MAX_PRED_EXCURSION_PCT)
            if MAX_PRED_EXCURSION_PCT is not None
            else np.nan
        )
    )
    _exc_gate_min = (
        float(min_pred_excursion_pct)
        if min_pred_excursion_pct is not None
        else (
            float(MIN_PRED_EXCURSION_PCT)
            if MIN_PRED_EXCURSION_PCT is not None
            else np.nan
        )
    )
    _ratio_col = range_pred_col if ratio_pred_col is None else ratio_pred_col
    pred_rv_by_minute: dict[pd.Timestamp, float] = {}
    pred_range_by_minute: dict[pd.Timestamp, float] = {}
    pred_ratio_by_minute: dict[pd.Timestamp, float] = {}
    vol_row_by_minute: dict[pd.Timestamp, pd.Series] = {}
    for _, row in scored_vol.iterrows():
        ts = pd.Timestamp(row["Datetime"])
        _pv = row.get(range_pred_col, row.get("pred_q95", row.get("pred_q90")))
        pred_rv_by_minute[ts] = _fnum(_pv)
        if range_pred_col in row.index and pd.notna(row.get(range_pred_col)):
            pred_range_by_minute[ts] = _fnum(row[range_pred_col])
        if _ratio_col in row.index and pd.notna(row.get(_ratio_col)):
            pred_ratio_by_minute[ts] = _fnum(row[_ratio_col])
        vol_row_by_minute[ts] = row

    capital = float(initial_capital)
    rows: list[dict] = []
    for trade_date in sorted(scored_vol["Datetime"].dt.normalize().unique()):
        td = pd.Timestamp(trade_date)
        try:
            day_opts = load_option_day(features_dir, td)
        except FileNotFoundError:
            rows.append({
                "trade_date": td.date(),
                "strategy": label,
                "min_wing_k": min_k,
                "min_pred_excursion_pct": _exc_gate_min,
                "max_pred_excursion_pct": _exc_gate_max,
                "expiry_mode": _exp_mode,
                "traded": False,
                "skip_reason": "missing_option_file",
                "skip_detail": "",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        if day_opts.empty:
            rows.append({
                "trade_date": td.date(),
                "strategy": label,
                "min_wing_k": min_k,
                "min_pred_excursion_pct": _exc_gate_min,
                "max_pred_excursion_pct": _exc_gate_max,
                "expiry_mode": _exp_mode,
                "traded": False,
                "skip_reason": "no_option_rows",
                "skip_detail": "",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        res = simulate_rv_strangle_day(
            day_opts, pred_rv_by_minute, vol_row_by_minute, wing_k, dynamic_wing,
            min_wing_k=min_k, wing_pick=wing_pick, ratio_max=ratio_max, wing_max=wing_max,
            range_buffer=range_buffer,
            pred_range_by_minute=pred_range_by_minute or None,
            pred_ratio_by_minute=pred_ratio_by_minute or None,
            use_rv_iv_ratio=use_rv_iv_ratio, min_wing_iv=min_wing_iv,
            max_wing_iv=max_wing_iv,
            entry_time_by_weekday=entry_time_by_weekday,
            use_random_entry_start=use_random_entry_start,
            random_entry_start_from=random_entry_start_from,
            random_entry_start_to=random_entry_start_to,
            random_entry_start_seed=random_entry_start_seed,
            max_pred_excursion_pct=max_pred_excursion_pct,
            min_pred_excursion_pct=min_pred_excursion_pct,
            expiry_mode=_exp_mode,
            pred_iv_expansion_by_minute_wing=pred_iv_expansion_by_minute_wing,
            pred_iv_expansion_by_minute_leg=pred_iv_expansion_by_minute_leg,
            max_pred_iv_expansion_ratio=max_pred_iv_expansion_ratio,
            max_wing_iv_expansion_ratio=max_wing_iv_expansion_ratio,
            max_option_iv_expansion_ratio=max_option_iv_expansion_ratio,
            use_option_level_iv_gates=use_option_level_iv_gates,
            iv_expansion_exit_confirm_minutes=iv_expansion_exit_confirm_minutes,
            stop_loss_exit_confirm_minutes=stop_loss_exit_confirm_minutes,
            min_hold_minutes=min_hold_minutes,
            iv_expansion_exit_confirm_minutes_before_min_hold=(
                iv_expansion_exit_confirm_minutes_before_min_hold
            ),
            iv_expansion_exit_confirm_minutes_after_min_hold=(
                iv_expansion_exit_confirm_minutes_after_min_hold
            ),
            stop_loss_exit_confirm_minutes_before_min_hold=(
                stop_loss_exit_confirm_minutes_before_min_hold
            ),
            stop_loss_exit_confirm_minutes_after_min_hold=(
                stop_loss_exit_confirm_minutes_after_min_hold
            ),
            hard_stop_loss_pct=hard_stop_loss_pct,
            hard_stop_loss_pct_before_min_hold=hard_stop_loss_pct_before_min_hold,
            hard_stop_loss_exit_confirm_minutes=hard_stop_loss_exit_confirm_minutes,
            min_hold_blocks_stop_loss=min_hold_blocks_stop_loss,
            min_pe_premium=min_pe_premium,
            min_ce_premium=min_ce_premium,
            entry_model_confirm_minutes=entry_model_confirm_minutes,
            min_credit_per_lot_rupees=min_credit_per_lot_rupees,
            allow_second_strangle=allow_second_strangle,
            second_strangle_delay_minutes=second_strangle_delay_minutes,
        )
        day_results = res if isinstance(res, list) else ([res] if res is not None else [])
        traded_results = [r for r in day_results if r and r.get("traded") is True]
        if not traded_results:
            skip_res = day_results[0] if day_results else None
            rows.append({
                "trade_date": td.date(),
                "strategy": label,
                "min_wing_k": min_k,
                "min_pred_excursion_pct": _exc_gate_min,
                "max_pred_excursion_pct": _exc_gate_max,
                "expiry_mode": _exp_mode,
                "traded": False,
                "skip_reason": skip_res.get("skip_reason", "unknown") if skip_res else "unknown",
                "skip_detail": skip_res.get("skip_detail", "") if skip_res else "",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        for trade_res in traded_results:
            net = float(trade_res["net_pnl_rupees"])
            rows.append({
                "strategy": label,
                "min_wing_k": min_k,
                "min_pred_excursion_pct": _exc_gate_min,
                "max_pred_excursion_pct": _exc_gate_max,
                "expiry_mode": _exp_mode,
                "traded": True,
                "capital_before": capital,
                "capital_after": capital + net,
                "net_pnl_rupees": net,
                **trade_res,
            })
            capital += net
    return pd.DataFrame(rows)


def config_summary(
    *,
    wing_pick: str | None = None,
    ratio_max: float | None = None,
    wing_min: int | None = None,
    wing_max: int | None = None,
    range_buffer: int | None = None,
    tp_pct: float | None = None,
    sl_pct: float | None = None,
    use_rv_iv_ratio: bool = True,
    min_wing_iv: float | None = None,
    max_wing_iv: float | None = None,
    entry_time_by_weekday: dict[int, dt_time] | None = None,
    use_random_entry_start: bool | None = None,
    random_entry_start_from: dt_time | None = None,
    random_entry_start_to: dt_time | None = None,
    random_entry_start_seed: int | None = None,
    max_pred_excursion_pct: float | None = None,
    min_pred_excursion_pct: float | None = None,
    expiry_mode: str | None = None,
    max_trade_hold_minutes: float | None = None,
    max_wing_iv_expansion_ratio: float | None = None,
    max_option_iv_expansion_ratio: float | None = None,
    max_pred_iv_expansion_ratio: float | None = None,
    use_option_level_iv_gates: bool = False,
    iv_expansion_exit_confirm_minutes: int | None = None,
    stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_minutes: float | None = None,
    iv_expansion_exit_confirm_minutes_before_min_hold: int | None = None,
    iv_expansion_exit_confirm_minutes_after_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_before_min_hold: int | None = None,
    stop_loss_exit_confirm_minutes_after_min_hold: int | None = None,
    hard_stop_loss_pct: float | None = None,
    hard_stop_loss_exit_confirm_minutes: int | None = None,
    min_hold_blocks_stop_loss: bool | None = None,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
) -> str:
    _pick = STRANGLE_WING_PICK if wing_pick is None else wing_pick
    _exp_mode = EXPIRY_MODE if expiry_mode is None else str(expiry_mode)
    _ratio = RV_IV_RATIO_MAX if ratio_max is None else ratio_max
    _min_iv = MIN_WING_IV if min_wing_iv is None else min_wing_iv
    _max_iv = MAX_WING_IV if max_wing_iv is None else max_wing_iv
    _wmin = STRANGLE_WING_MIN if wing_min is None else wing_min
    _wmax = STRANGLE_WING_MAX if wing_max is None else wing_max
    _buf = RANGE_BUFFER if range_buffer is None else range_buffer
    _tp = TAKE_PROFIT_PCT if tp_pct is None else tp_pct
    _sl = STOP_LOSS_PCT if sl_pct is None else sl_pct
    _min_hold = float(MIN_HOLD_MINUTES if min_hold_minutes is None else min_hold_minutes)

    def _confirm_pair(
        before: int | None,
        after: int | None,
        legacy: int | None,
        module_before: int | None,
        module_after: int | None,
        module_legacy: int,
    ) -> tuple[int, int]:
        legacy_val = module_legacy if legacy is None else int(legacy)
        b = before if before is not None else module_before
        a = after if after is not None else module_after
        if b is None and a is None:
            val = max(1, int(legacy_val))
            return val, val
        return (
            max(1, int(legacy_val if b is None else b)),
            max(1, int(legacy_val if a is None else a)),
        )

    _sl_before, _sl_after = _confirm_pair(
        stop_loss_exit_confirm_minutes_before_min_hold,
        stop_loss_exit_confirm_minutes_after_min_hold,
        stop_loss_exit_confirm_minutes,
        STOP_LOSS_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD,
        STOP_LOSS_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD,
        STOP_LOSS_EXIT_CONFIRM_MINUTES,
    )
    _iv_before, _iv_after = _confirm_pair(
        iv_expansion_exit_confirm_minutes_before_min_hold,
        iv_expansion_exit_confirm_minutes_after_min_hold,
        iv_expansion_exit_confirm_minutes,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES,
    )
    if _sl_before == _sl_after:
        sl_confirm_s = f", SL {_sl_before}×1m confirm" if _sl_before > 1 else ""
    else:
        sl_confirm_s = (
            f", SL confirm {_sl_before}×1m before / {_sl_after}×1m after "
            f"{_min_hold:.0f}m min-hold"
        )
    range_s = f" | range buffer +{_buf}" if str(_pick).lower() in ("range_tightest", "range_farthest") else ""
    _entry_map = ENTRY_TIME_BY_WEEKDAY if entry_time_by_weekday is None else entry_time_by_weekday
    _use_rand = (
        USE_RANDOM_ENTRY_START
        if use_random_entry_start is None
        else bool(use_random_entry_start)
    )
    if _use_rand:
        _from = RANDOM_ENTRY_START_FROM if random_entry_start_from is None else random_entry_start_from
        _to = RANDOM_ENTRY_START_TO if random_entry_start_to is None else random_entry_start_to
        entry_s = (
            f" | entry RANDOM {_from.strftime('%H:%M')}–{_to.strftime('%H:%M')} "
            f"(seed={RANDOM_ENTRY_START_SEED if random_entry_start_seed is None else random_entry_start_seed})"
            f" then scan to {ENTRY_LAST_CHANCE.strftime('%H:%M')}"
        )
    elif _entry_map:
        parts = []
        for wd, label in enumerate(("Mon", "Tue", "Wed", "Thu", "Fri")):
            if wd in _entry_map:
                parts.append(f"{label} {_entry_map[wd].strftime('%H:%M')}")
        entry_s = f" | entry {', '.join(parts)}; other days {ENTRY_TIME.strftime('%H:%M')}"
    else:
        entry_s = f" | entry {ENTRY_TIME.strftime('%H:%M')}–{ENTRY_LAST_CHANCE.strftime('%H:%M')}"
    _max_exc = (
        MAX_PRED_EXCURSION_PCT if max_pred_excursion_pct is None else max_pred_excursion_pct
    )
    _min_exc = (
        MIN_PRED_EXCURSION_PCT if min_pred_excursion_pct is None else min_pred_excursion_pct
    )
    if _min_exc is not None and _max_exc is not None:
        exc_s = (
            f" | pred excursion [{_min_exc:.4f}, {_max_exc:.4f}) "
            f"({_min_exc * 100:.2f}%–{_max_exc * 100:.2f}%)"
        )
    elif _max_exc is not None:
        exc_s = f" | pred excursion < {_max_exc:.4f} ({_max_exc * 100:.2f}%)"
    elif _min_exc is not None:
        exc_s = f" | pred excursion >= {_min_exc:.4f} ({_min_exc * 100:.2f}%)"
    else:
        exc_s = ""
    if use_rv_iv_ratio:
        gate_s = f"RV/IV ratio max (ann): {_ratio}"
    elif _min_iv > 0 or _max_iv is not None:
        if _max_iv is not None:
            gate_s = f"wing IV [{_min_iv:.2f}, {_max_iv:.2f})"
        else:
            gate_s = f"min wing IV: {_min_iv:.2f}"
    else:
        gate_s = "entry gate: range floor only"
    expiry_s = "next-expiry only" if _exp_mode.lower() == "next" else "near-expiry roll"
    _hold = (
        MAX_TRADE_HOLD_MINUTES if max_trade_hold_minutes is None else max_trade_hold_minutes
    )
    hold_s = f" | hard stop {_hold:.0f}m from entry" if _hold is not None else ""
    _blocks_sl = (
        MIN_HOLD_BLOCKS_STOP_LOSS
        if min_hold_blocks_stop_loss is None
        else bool(min_hold_blocks_stop_loss)
    )
    if _min_hold > 0:
        if _blocks_sl:
            min_hold_s = (
                f" | min hold {_min_hold:.0f}m (TP/IV/soft SL/hard SL blocked; "
                f"session/time-stop still active)"
            )
        else:
            min_hold_s = (
                f" | min hold {_min_hold:.0f}m (TP/IV blocked; soft+hard SL active)"
            )
    else:
        min_hold_s = ""
    _hard_sl = HARD_STOP_LOSS_PCT if hard_stop_loss_pct is None else hard_stop_loss_pct
    _hard_sl_confirm = max(
        1,
        int(
            HARD_STOP_LOSS_EXIT_CONFIRM_MINUTES
            if hard_stop_loss_exit_confirm_minutes is None
            else hard_stop_loss_exit_confirm_minutes
        ),
    )
    if _hard_sl is not None:
        if _blocks_sl and _min_hold > 0:
            hard_sl_s = (
                f" | hard SL {_hard_sl:.0f}% ×{_hard_sl_confirm}1m confirm "
                f"(after {_min_hold:.0f}m min-hold)"
            )
        else:
            hard_sl_s = (
                f" | hard SL {_hard_sl:.0f}% ×{_hard_sl_confirm}1m confirm "
                f"(bypasses min-hold)"
            )
    else:
        hard_sl_s = ""
    _opt_ivx = max_option_iv_expansion_ratio
    _ivx = (
        MAX_WING_IV_EXPANSION_RATIO
        if max_wing_iv_expansion_ratio is None
        else max_wing_iv_expansion_ratio
    )
    if _opt_ivx is not None:
        thr = float(_opt_ivx)
        if _iv_before == _iv_after:
            confirm_s = f", {_iv_before}×1m confirm" if _iv_before > 1 else ""
        else:
            confirm_s = (
                f", confirm {_iv_before}×1m before / {_iv_after}×1m after "
                f"{_min_hold:.0f}m min-hold"
            )
        ivx_s = (
            f" | option IV exit >= {thr:.2f}× entry (PE or CE leg @ wing k){confirm_s}"
        )
    elif use_option_level_iv_gates:
        ivx_s = " | option IV exit OFF"
    else:
        if _iv_before == _iv_after:
            confirm_s = f", {_iv_before}×1m confirm" if _iv_before > 1 else ""
        else:
            confirm_s = (
                f", confirm {_iv_before}×1m before / {_iv_after}×1m after "
                f"{_min_hold:.0f}m min-hold"
            )
        ivx_s = (
            f" | wing IV exit >= {_ivx:.2f}× entry (tape PE/CE @ wing k){confirm_s}"
            if _ivx is not None
            else ""
        )
    _pred_ivx = max_pred_iv_expansion_ratio
    if is_asymmetric_min_pred_iv_pick(_pick) and _pred_ivx is not None:
        pred_ivx_s = (
            f" | asymmetric min pred IV expansion per leg < {_pred_ivx:.3f} "
            f"(PE/CE wings in [{_wmin},{_wmax}] may differ)"
        )
    elif use_option_level_iv_gates and _pred_ivx is not None:
        pred_ivx_s = f" | pred option IV expansion (PE & CE) < {_pred_ivx:.3f} (entry gate)"
    else:
        pred_ivx_s = (
            f" | pred wing IV expansion < {_pred_ivx:.3f} (entry gate)"
            if _pred_ivx is not None
            else ""
        )
    _min_pe_prem, _min_ce_prem = _resolve_min_leg_premiums(min_pe_premium, min_ce_premium)
    prem_s = f" | min premium PE≥₹{_min_pe_prem:.2f} CE≥₹{_min_ce_prem:.2f} (post wing-pick)"
    return (
        f"{gate_s} | wings {_wmin}-{_wmax} ({_pick} pick){range_s}{exc_s}{pred_ivx_s}{entry_s}{prem_s} "
        f"| {expiry_s} | alloc ₹{TRADE_ALLOCATION:,.0f} → lots\n"
        f"TP {_tp}% SL {_sl}%{sl_confirm_s} on total credit{hold_s}{min_hold_s}{hard_sl_s}{ivx_s} | "
        f"slip {SLIPPAGE_ENTRY_PCT}/{SLIPPAGE_EXIT_PCT}% | "
        f"brokerage {BROKERAGE_PCT_OF_TURNOVER}% + ₹{FIXED_CHARGE_PER_ORDER:.0f}×{ORDERS_PER_ROUND_TRIP}"
    )
