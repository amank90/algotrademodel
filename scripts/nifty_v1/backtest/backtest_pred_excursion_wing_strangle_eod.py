"""
Pred-excursion wing short strangle EOD backtest.

Wing sizing:
  move_pts = max(spot * pred_q90, spot * iv_k * ATM_IV * sqrt(TTE_days/365))  [optional IV floor]
  wing_k from move_pts / strike_step via wing_offset_mode + buffer

Entry:
  Scan minutes from ENTRY_TIME through entry_last_chance (default 11:30);
  enter on the first minute with valid prev-min pred + wing legs AND
  wing_k_desired in [wing_min, wing_max] (no clamping — skip if prediction
  needs a wider/tighter wing than allowed, try later minutes).

Exits (first hit):
  - Pred-wing-threat vs original strikes +/- buffer (optional; dual-model monitor)
  - Return PnL <= -return_stop_pct of capital (optional; alternative to premium stop)
  - Premium PnL <= -premium_stop_pct of entry credit (optional)
  - Leg SL: dual_leg (both legs) or single_leg (either leg) vs entry mids
  - Horizon EOD: same-day 15:15, or next-session 15:15 capped at near expiry

Open window:
  - No exits between 09:15 and 09:45 (mark-to-market only); exits allowed from 09:45.
"""
from __future__ import annotations

import argparse
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

from backtest_delta02_strangle_eod import (
    CAPITAL_BASE,
    ENTRY_TIME,
    LOT_SIZE,
    SESSION_END,
    SLIPPAGE_ENTRY_PCT,
    SLIPPAGE_EXIT_PCT,
    STOP_LOSS_PCT,
    _entry_px_live,
    _exit_px_live,
    _time_ge,
    _time_le,
    enrich_trades_atm_offsets,
    filter_nearest_expiry,
    load_option_day,
    price_at,
    return_pct_from_points,
    select_near_expiry,
    summarize_atm_offset_distributions,
    summarize_entry_time_distribution,
)

HOLD_HORIZON_SAME_DAY = "same_day_eod"
HOLD_HORIZON_NEXT_SESSION_CAP_NEAR = "next_session_eod_cap_near"
HOLD_HORIZONS = {HOLD_HORIZON_SAME_DAY, HOLD_HORIZON_NEXT_SESSION_CAP_NEAR}

# No stop / threat / forced exits in the open auction window (inclusive start, exclusive end).
OPEN_NO_EXIT_START = dt_time(9, 15)
OPEN_NO_EXIT_END = dt_time(9, 45)


def in_open_no_exit_window(ts: pd.Timestamp) -> bool:
    """True for clock times in [09:15, 09:45) — mark-to-market only, no exits."""
    t = pd.Timestamp(ts).time()
    return OPEN_NO_EXIT_START <= t < OPEN_NO_EXIT_END


def session_eod_ts(day: pd.Timestamp, session_end: dt_time = SESSION_END) -> pd.Timestamp:
    d = pd.Timestamp(day).normalize()
    return d + pd.Timedelta(hours=int(session_end.hour), minutes=int(session_end.minute))


def next_option_trading_day(
    features_dir: Path,
    after_date: pd.Timestamp,
    *,
    max_ahead: int = 10,
) -> pd.Timestamp | None:
    """Next calendar day with option tape rows (skips weekends/holidays)."""
    d = pd.Timestamp(after_date).normalize() + pd.Timedelta(days=1)
    for _ in range(int(max_ahead)):
        if d.weekday() < 5:
            df = load_option_day(features_dir, d)
            if not df.empty:
                return d
        d = d + pd.Timedelta(days=1)
    return None


def resolve_hold_horizon_end(
    trade_date: pd.Timestamp,
    near_expiry: pd.Timestamp,
    *,
    hold_horizon: str = HOLD_HORIZON_SAME_DAY,
    next_session: pd.Timestamp | None = None,
    session_end: dt_time = SESSION_END,
) -> tuple[pd.Timestamp, str, str]:
    """
    Returns (horizon_end_ts, horizon_kind, eod_exit_reason).

    next_session_eod_cap_near:
      - expiry day -> same-day EOD
      - else -> min(next_session, near_expiry) @ EOD
    """
    td = pd.Timestamp(trade_date).normalize()
    exp = pd.Timestamp(near_expiry).normalize()
    hz = str(hold_horizon).lower()
    if hz not in HOLD_HORIZONS:
        raise ValueError(f"hold_horizon must be one of {sorted(HOLD_HORIZONS)}")

    if hz == HOLD_HORIZON_SAME_DAY:
        return session_eod_ts(td, session_end), "same_day_eod", "eod"

    if td == exp:
        return session_eod_ts(td, session_end), "expiry_same_day", "eod"

    if next_session is None:
        # Caller should pass next_session when possible; fall back to +1 calendar weekday
        nxt = td + pd.Timedelta(days=1)
        while nxt.weekday() >= 5:
            nxt = nxt + pd.Timedelta(days=1)
    else:
        nxt = pd.Timestamp(next_session).normalize()

    if nxt <= exp:
        kind = "next_session"
        reason = "next_session_eod"
        h_day = nxt
    else:
        kind = "capped_at_expiry"
        reason = "eod"
        h_day = exp
    return session_eod_ts(h_day, session_end), kind, reason


def load_option_days(
    features_dir: Path,
    start_date: pd.Timestamp,
    end_date: pd.Timestamp,
) -> pd.DataFrame:
    parts: list[pd.DataFrame] = []
    d = pd.Timestamp(start_date).normalize()
    end = pd.Timestamp(end_date).normalize()
    while d <= end:
        part = load_option_day(features_dir, d)
        if not part.empty:
            parts.append(part)
        d = d + pd.Timedelta(days=1)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True).sort_values(
        ["Datetime", "CE_PE", "ExpiryDate", "StrikePrice"]
    )


__all__ = [
    "build_lagged_pred_map",
    "build_lagged_column_map",
    "wing_from_pred_excursion",
    "wing_k_from_move_pts",
    "blend_move_pts",
    "wing_k_in_bounds",
    "WING_OFFSET_MODES",
    "LEG_SL_MODES",
    "STRANGLE_LEVEL_STOP_MODES",
    "ENTRY_LAST_CHANCE",
    "HOLD_HORIZON_SAME_DAY",
    "HOLD_HORIZON_NEXT_SESSION_CAP_NEAR",
    "HOLD_HORIZONS",
    "OPEN_NO_EXIT_START",
    "OPEN_NO_EXIT_END",
    "in_open_no_exit_window",
    "pred_wing_threat_hit",
    "session_eod_ts",
    "next_option_trading_day",
    "resolve_hold_horizon_end",
    "load_option_days",
    "run_pred_wing_strangle_backtest",
    "simulate_day_pred_wing",
    "summarize_delta_at_entry",
    "summarize_wing_distribution",
    "print_backtest_summary",
    "enrich_trades_atm_offsets",
    "summarize_atm_offset_distributions",
    "summarize_entry_time_distribution",
    "enrich_trades_actual_excursion",
    "summarize_move_pts_comparison",
]

NIFTY_STRIKE_STEP = 50
WING_MIN = 0
WING_MAX = 10
WING_OFFSET_MODE = "nearest"
WING_OFFSET_BUFFER = 0
IV_MOVE_K = 1.28
USE_IV_MOVE_FLOOR = True
ATM_IV_COL = "near_atm_iv_mean"
LEG_SL_MODE = "dual_leg"  # dual_leg | single_leg
PREMIUM_STOP_PCT: float | None = None  # e.g. 15 = exit at -15% of credit
RETURN_STOP_PCT: float | None = None  # e.g. 1.5 = exit when return_pct <= -1.5% of capital
STRANGLE_LEVEL_STOP_MODES = frozenset({"return_pct", "premium_pct", "off"})
ENTRY_LAST_CHANCE = dt_time(11, 30)  # last minute allowed to enter (scan until first fill)

WING_OFFSET_MODES = frozenset({"nearest", "round", "floor", "ceil"})
LEG_SL_MODES = frozenset({"dual_leg", "single_leg"})
WING_BOUNDS_SOURCES = frozenset({"expected", "pred_only"})
WING_BOUNDS_SOURCE = "expected"  # expected | pred_only


def _entry_scan_minutes(
    minutes,
    *,
    entry_time: dt_time = ENTRY_TIME,
    entry_last_chance: dt_time = ENTRY_LAST_CHANCE,
) -> list:
    """Minutes eligible for entry: scan forward until first valid fill or last chance."""
    return [
        m
        for m in minutes
        if _time_ge(pd.Timestamp(m), entry_time) and _time_le(pd.Timestamp(m), entry_last_chance)
    ]


def iv_implied_move_pts(
    spot: float,
    atm_iv: float,
    tte_days: float,
    *,
    iv_move_k: float = IV_MOVE_K,
) -> float:
    """spot * k * IV * sqrt(TTE_days/365)."""
    s = float(spot)
    iv = float(atm_iv)
    tte = float(tte_days)
    if not np.isfinite(s) or s <= 0 or not np.isfinite(iv) or iv <= 0:
        return float("nan")
    if not np.isfinite(tte) or tte <= 0:
        tte = 1.0 / 365.0
    return float(s * float(iv_move_k) * iv * np.sqrt(tte / 365.0))


def blend_move_pts(
    spot: float,
    pred_q90: float,
    atm_iv: float,
    tte_days: float,
    *,
    use_iv_move_floor: bool = USE_IV_MOVE_FLOOR,
    iv_move_k: float = IV_MOVE_K,
) -> tuple[float, float, float]:
    """Return (blended_move_pts, pred_move_pts, iv_move_pts)."""
    s = float(spot)
    p = float(pred_q90)
    pred_pts = s * p if np.isfinite(s) and s > 0 and np.isfinite(p) and p > 0 else float("nan")
    iv_pts = (
        iv_implied_move_pts(s, atm_iv, tte_days, iv_move_k=iv_move_k)
        if use_iv_move_floor
        else float("nan")
    )
    candidates = [x for x in (pred_pts, iv_pts) if np.isfinite(x) and x > 0]
    blended = float(max(candidates)) if candidates else float("nan")
    return blended, pred_pts, iv_pts


def wing_k_from_move_pts(
    move_pts: float,
    *,
    strike_step: int = NIFTY_STRIKE_STEP,
    wing_offset_mode: str = WING_OFFSET_MODE,
    wing_offset_buffer: int = WING_OFFSET_BUFFER,
) -> tuple[int, int, float]:
    """Return (wing_k_desired, wing_k_base, move_ratio). desired = base + buffer (not clipped)."""
    if not np.isfinite(move_pts) or move_pts <= 0:
        return 0, 0, float("nan")
    ratio = float(move_pts) / float(strike_step)
    mode = str(wing_offset_mode).lower()
    if mode in ("nearest", "round"):
        k_base = int(round(ratio))
    elif mode == "floor":
        k_base = int(np.floor(ratio))
    elif mode == "ceil":
        k_base = int(np.ceil(ratio))
    else:
        raise ValueError(
            f"wing_offset_mode must be one of {sorted(WING_OFFSET_MODES)}, got {wing_offset_mode!r}"
        )
    k_desired = k_base + int(wing_offset_buffer)
    return k_desired, k_base, ratio


def wing_k_in_bounds(k_desired: int, *, wing_min: int, wing_max: int) -> bool:
    return int(wing_min) <= int(k_desired) <= int(wing_max)


def wing_from_pred_excursion(
    spot: float,
    pred_q90: float,
    *,
    atm_iv: float | None = None,
    tte_days: float | None = None,
    use_iv_move_floor: bool = USE_IV_MOVE_FLOOR,
    iv_move_k: float = IV_MOVE_K,
    strike_step: int = NIFTY_STRIKE_STEP,
    wing_min: int = WING_MIN,
    wing_max: int = WING_MAX,
    wing_offset_mode: str = WING_OFFSET_MODE,
    wing_offset_buffer: int = WING_OFFSET_BUFFER,
) -> dict:
    """Wing index + move breakdown from pred and optional IV floor."""
    s = float(spot)
    p = float(pred_q90)
    iv = float("nan") if atm_iv is None else float(atm_iv)
    tte = float("nan") if tte_days is None else float(tte_days)
    if not np.isfinite(s) or s <= 0 or not np.isfinite(p) or p <= 0:
        return {
            "wing_k": 0,
            "move_pts": float("nan"),
            "pred_move_pts": float("nan"),
            "iv_move_pts": float("nan"),
            "wing_k_ratio": float("nan"),
            "atm_iv": iv,
        }
    move_pts, pred_pts, iv_pts = blend_move_pts(
        s, p, iv, tte, use_iv_move_floor=use_iv_move_floor, iv_move_k=iv_move_k
    )
    k_desired, k_base, k_ratio = wing_k_from_move_pts(
        move_pts,
        strike_step=strike_step,
        wing_offset_mode=wing_offset_mode,
        wing_offset_buffer=wing_offset_buffer,
    )
    k_clamped = int(np.clip(k_desired, wing_min, wing_max))
    return {
        "wing_k": k_clamped,
        "wing_k_desired": int(k_desired),
        "wing_k_base": int(k_base),
        "wing_in_bounds": wing_k_in_bounds(k_desired, wing_min=wing_min, wing_max=wing_max),
        "move_pts": move_pts,
        "pred_move_pts": pred_pts,
        "iv_move_pts": iv_pts,
        "wing_k_ratio": k_ratio,
        "atm_iv": iv,
    }


def pick_wing_leg(
    minute_df: pd.DataFrame,
    leg: str,
    expiry: pd.Timestamp,
    wing_k: int,
) -> pd.Series | None:
    offset = -int(wing_k) if leg == "PE" else int(wing_k)
    exp = pd.Timestamp(expiry).normalize()
    sub = minute_df.loc[
        (minute_df["CE_PE"] == leg)
        & (minute_df["_exp_norm"] == exp)
        & (minute_df["ATM_Offset"] == offset)
        & minute_df["Option_Close"].notna()
        & (minute_df["Option_Close"] > 0)
    ]
    if sub.empty:
        return None
    return sub.iloc[0]


def _atm_iv_from_minute_df(mdf: pd.DataFrame, expiry: pd.Timestamp) -> float:
    """Fallback ATM IV from option tape when scored IV missing."""
    exp = pd.Timestamp(expiry).normalize()
    sub = mdf.loc[(mdf["_exp_norm"] == exp) & (mdf["ATM_Offset"] == 0)]
    if sub.empty or "IV" not in sub.columns:
        return float("nan")
    vals = pd.to_numeric(sub["IV"], errors="coerce").dropna()
    return float(vals.mean()) if not vals.empty else float("nan")


def build_lagged_column_map(
    scored: pd.DataFrame,
    col: str,
    time_col: str = "Datetime",
) -> dict[pd.Timestamp, float]:
    """Map entry minute T -> value from minute T-1."""
    if col not in scored.columns:
        return {}
    out: dict[pd.Timestamp, float] = {}
    df = scored.sort_values(time_col)
    for _, day_df in df.groupby(pd.to_datetime(df[time_col]).dt.normalize()):
        val_map = dict(
            zip(
                pd.to_datetime(day_df[time_col]),
                pd.to_numeric(day_df[col], errors="coerce"),
            )
        )
        for ts in val_map:
            prev = pd.Timestamp(ts) - pd.Timedelta(minutes=1)
            out[pd.Timestamp(ts)] = float(val_map.get(prev, np.nan))
    return out


def build_lagged_pred_map(
    scored: pd.DataFrame,
    pred_col: str = "pred_q90",
    time_col: str = "Datetime",
) -> dict[pd.Timestamp, float]:
    return build_lagged_column_map(scored, pred_col, time_col=time_col)


def _leg_sl_hit(
    pe_px: float,
    ce_px: float,
    pe_sl: float,
    ce_sl: float,
    leg_sl_mode: str,
) -> bool:
    pe_hit = np.isfinite(pe_px) and pe_px >= pe_sl
    ce_hit = np.isfinite(ce_px) and ce_px >= ce_sl
    mode = str(leg_sl_mode).lower()
    if mode == "single_leg":
        return pe_hit or ce_hit
    return pe_hit and ce_hit


def _return_stop_hit(
    pe_px: float,
    ce_px: float,
    pe_entry: float,
    ce_entry: float,
    return_stop_pct: float,
) -> bool:
    """Exit when capital return_pct (after slippage) <= -return_stop_pct."""
    if not np.isfinite(return_stop_pct) or return_stop_pct <= 0:
        return False
    if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
        return False
    pe_exit = _exit_px_live(pe_px)
    ce_exit = _exit_px_live(ce_px)
    points = (pe_entry - pe_exit) + (ce_entry - ce_exit)
    ret_pct = return_pct_from_points(points)
    return ret_pct <= -float(return_stop_pct)


def _premium_stop_hit(
    pe_px: float,
    ce_px: float,
    pe_entry: float,
    ce_entry: float,
    entry_credit: float,
    premium_stop_pct: float,
) -> bool:
    if not np.isfinite(premium_stop_pct) or premium_stop_pct <= 0:
        return False
    if not np.isfinite(entry_credit) or entry_credit <= 0:
        return False
    if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
        return False
    pe_exit = _exit_px_live(pe_px)
    ce_exit = _exit_px_live(ce_px)
    points = (pe_entry - pe_exit) + (ce_entry - ce_exit)
    pnl_pct = 100.0 * points / entry_credit
    return pnl_pct <= -float(premium_stop_pct)


def pred_wing_threat_hit(
    spot: float,
    pred_q90: float,
    pe_strike: float,
    ce_strike: float,
    buffer_pts: float = 0.0,
) -> tuple[bool, dict]:
    """
    True when predicted path from *current* spot (spot ± spot*pred_q90) reaches
    beyond the short wings by ``buffer_pts`` points.

    Example: PE=23800, CE=24200, buffer=100 → threat at 23700 / 24300.
    """
    info = {
        "monitor_pred_q90": float("nan"),
        "monitor_pred_move_pts": float("nan"),
        "monitor_pred_lo": float("nan"),
        "monitor_pred_hi": float("nan"),
        "threat_pe_level": float("nan"),
        "threat_ce_level": float("nan"),
        "wing_threat_buffer_pts": float(buffer_pts),
    }
    if not (
        np.isfinite(spot)
        and spot > 0
        and np.isfinite(pred_q90)
        and pred_q90 > 0
        and np.isfinite(pe_strike)
        and np.isfinite(ce_strike)
    ):
        return False, info
    move = float(spot) * float(pred_q90)
    pred_lo = float(spot) - move
    pred_hi = float(spot) + move
    threat_pe = float(pe_strike) - float(buffer_pts)
    threat_ce = float(ce_strike) + float(buffer_pts)
    info.update(
        {
            "monitor_pred_q90": float(pred_q90),
            "monitor_pred_move_pts": move,
            "monitor_pred_lo": pred_lo,
            "monitor_pred_hi": pred_hi,
            "threat_pe_level": threat_pe,
            "threat_ce_level": threat_ce,
        }
    )
    return bool(pred_lo <= threat_pe or pred_hi >= threat_ce), info


def simulate_day_pred_wing(
    day_df: pd.DataFrame,
    trade_date: pd.Timestamp,
    pred_by_minute: dict[pd.Timestamp, float],
    *,
    iv_by_minute: dict[pd.Timestamp, float] | None = None,
    exit_pred_by_minute: dict[pd.Timestamp, float] | None = None,
    use_pred_wing_threat_exit: bool = False,
    wing_threat_buffer_pts: float = 0.0,
    hold_horizon: str = HOLD_HORIZON_SAME_DAY,
    horizon_end_ts: pd.Timestamp | None = None,
    horizon_kind: str | None = None,
    eod_exit_reason: str = "eod",
    stop_loss_pct: float = STOP_LOSS_PCT,
    leg_sl_mode: str = LEG_SL_MODE,
    premium_stop_pct: float | None = PREMIUM_STOP_PCT,
    return_stop_pct: float | None = RETURN_STOP_PCT,
    use_iv_move_floor: bool = USE_IV_MOVE_FLOOR,
    iv_move_k: float = IV_MOVE_K,
    strike_step: int = NIFTY_STRIKE_STEP,
    wing_min: int = WING_MIN,
    wing_max: int = WING_MAX,
    wing_offset_mode: str = WING_OFFSET_MODE,
    wing_offset_buffer: int = WING_OFFSET_BUFFER,
    entry_time: dt_time = ENTRY_TIME,
    entry_last_chance: dt_time = ENTRY_LAST_CHANCE,
    wing_bounds_source: str = WING_BOUNDS_SOURCE,
) -> dict:
    empty = {
        "trade_date": trade_date.date(),
        "traded": False,
        "skip_reason": "no_option_rows",
        "expiry_mode": "nearest",
    }
    if day_df.empty:
        return empty

    trade_day = pd.Timestamp(trade_date).normalize()
    # Entry only on the trade date (day_df may span overnight horizon days).
    entry_day_minutes = sorted(
        m for m in day_df["Datetime"].unique() if pd.Timestamp(m).normalize() == trade_day
    )
    entry_minutes = _entry_scan_minutes(
        entry_day_minutes, entry_time=entry_time, entry_last_chance=entry_last_chance
    )
    if not entry_minutes:
        return {**empty, "skip_reason": "no_entry_window"}

    expiry = None
    for m in entry_minutes:
        mdf0 = day_df.loc[day_df["Datetime"] == m]
        expiry = select_near_expiry(mdf0, trade_date)
        if expiry is not None:
            break
    if expiry is None:
        return {**empty, "skip_reason": "no_nearest_expiry"}

    day_near = filter_nearest_expiry(day_df, expiry)
    if day_near.empty:
        return {**empty, "skip_reason": "no_nearest_expiry_rows"}
    dte_days = float((pd.Timestamp(expiry).normalize() - trade_day).days)

    entry_day_near_minutes = sorted(
        m for m in day_near["Datetime"].unique() if pd.Timestamp(m).normalize() == trade_day
    )
    entry_minutes = _entry_scan_minutes(
        entry_day_near_minutes, entry_time=entry_time, entry_last_chance=entry_last_chance
    )

    pe_row = ce_row = None
    entry_ts = None
    wing_k = 0
    wing_k_desired = wing_k_base = 0
    pred_prev = move_pts = pred_move_pts = iv_move_pts = wing_k_ratio = atm_iv_entry = float("nan")

    iv_map = iv_by_minute or {}
    last_skip = "no_valid_entry_minute"
    bounds_src = str(wing_bounds_source).lower()
    if bounds_src not in WING_BOUNDS_SOURCES:
        raise ValueError(f"wing_bounds_source must be one of {sorted(WING_BOUNDS_SOURCES)}")
    scan_k_expected: list[int] = []
    scan_k_pred: list[int] = []
    scan_n_with_pred = 0

    for m in entry_minutes:
        ts = pd.Timestamp(m)
        pred_prev = float(pred_by_minute.get(ts, np.nan))
        if not np.isfinite(pred_prev) or pred_prev <= 0:
            continue
        mdf = day_near.loc[day_near["Datetime"] == m]
        spot = float(mdf["Spot_Close"].dropna().iloc[0]) if mdf["Spot_Close"].notna().any() else np.nan
        if not np.isfinite(spot) or spot <= 0:
            continue
        atm_iv = float(iv_map.get(ts, np.nan))
        if not np.isfinite(atm_iv):
            atm_iv = _atm_iv_from_minute_df(mdf, expiry)
        wing_info = wing_from_pred_excursion(
            spot,
            pred_prev,
            atm_iv=atm_iv,
            tte_days=dte_days,
            use_iv_move_floor=use_iv_move_floor,
            iv_move_k=iv_move_k,
            strike_step=strike_step,
            wing_min=wing_min,
            wing_max=wing_max,
            wing_offset_mode=wing_offset_mode,
            wing_offset_buffer=wing_offset_buffer,
        )
        k_expected = int(wing_info["wing_k_desired"])
        move_pts = float(wing_info["move_pts"])
        pred_move_pts = float(wing_info["pred_move_pts"])
        iv_move_pts = float(wing_info["iv_move_pts"])
        wing_k_ratio = float(wing_info["wing_k_ratio"])
        atm_iv_entry = float(wing_info["atm_iv"])
        k_pred, _, _ = wing_k_from_move_pts(
            pred_move_pts,
            strike_step=strike_step,
            wing_offset_mode=wing_offset_mode,
            wing_offset_buffer=wing_offset_buffer,
        )
        if not np.isfinite(move_pts) or move_pts <= 0:
            continue
        scan_n_with_pred += 1
        if np.isfinite(pred_move_pts) and pred_move_pts > 0:
            scan_k_pred.append(int(k_pred))
        scan_k_expected.append(k_expected)
        k_desired = k_pred if bounds_src == "pred_only" else k_expected
        if not wing_k_in_bounds(k_desired, wing_min=wing_min, wing_max=wing_max):
            if k_desired > wing_max:
                last_skip = "wing_above_max"
            elif k_desired < wing_min:
                last_skip = "wing_below_min"
            else:
                last_skip = "wing_out_of_bounds"
            continue
        wing_k = k_desired
        wing_k_desired = k_desired
        wing_k_base = int(wing_info["wing_k_base"])
        pe = pick_wing_leg(mdf, "PE", expiry, wing_k)
        ce = pick_wing_leg(mdf, "CE", expiry, wing_k)
        if pe is None or ce is None:
            last_skip = "no_wing_legs"
            continue
        pe_row, ce_row, entry_ts = pe, ce, ts
        break

    scan_summary = {
        "entry_scan_n_minutes": len(entry_minutes),
        "entry_scan_n_with_pred": scan_n_with_pred,
        "entry_scan_first_minute": pd.Timestamp(entry_minutes[0]).strftime("%H:%M") if entry_minutes else "",
        "entry_scan_last_minute": pd.Timestamp(entry_minutes[-1]).strftime("%H:%M") if entry_minutes else "",
        "wing_k_expected_min": int(min(scan_k_expected)) if scan_k_expected else np.nan,
        "wing_k_expected_max": int(max(scan_k_expected)) if scan_k_expected else np.nan,
        "wing_k_pred_min": int(min(scan_k_pred)) if scan_k_pred else np.nan,
        "wing_k_pred_max": int(max(scan_k_pred)) if scan_k_pred else np.nan,
        "wing_bounds_source": bounds_src,
    }

    if pe_row is None or ce_row is None or entry_ts is None:
        return {
            **empty,
            "skip_reason": last_skip if last_skip.startswith("wing_") else "no_entry_by_last_chance",
            "expiry": pd.Timestamp(expiry).date(),
            "dte_days": dte_days,
            "entry_last_chance": entry_last_chance.strftime("%H:%M"),
            "wing_min": wing_min,
            "wing_max": wing_max,
            **scan_summary,
        }

    if horizon_end_ts is None:
        horizon_end_ts, horizon_kind, eod_exit_reason = resolve_hold_horizon_end(
            trade_day,
            expiry,
            hold_horizon=hold_horizon,
        )
    else:
        horizon_end_ts = pd.Timestamp(horizon_end_ts)
        horizon_kind = horizon_kind or str(hold_horizon)
        eod_exit_reason = str(eod_exit_reason or "eod")

    pe_strike = float(pe_row["StrikePrice"])
    ce_strike = float(ce_row["StrikePrice"])
    pe_entry_mid = float(pe_row["Option_Close"])
    ce_entry_mid = float(ce_row["Option_Close"])
    pe_entry = _entry_px_live(pe_entry_mid)
    ce_entry = _entry_px_live(ce_entry_mid)
    entry_credit = pe_entry + ce_entry
    pe_delta = float(pe_row["Delta"]) if pd.notna(pe_row.get("Delta")) else float("nan")
    ce_delta = float(ce_row["Delta"]) if pd.notna(ce_row.get("Delta")) else float("nan")
    spot_entry = float(pe_row.get("Spot_Close", ce_row.get("Spot_Close", np.nan)))
    pe_atm_offset = int(pe_row["ATM_Offset"])
    ce_atm_offset = int(ce_row["ATM_Offset"])
    pe_wing = abs(pe_atm_offset)
    ce_wing = abs(ce_atm_offset)
    wing_offset = int(round(float(np.median([pe_wing, ce_wing]))))

    pe_sl = pe_entry_mid * (1.0 + stop_loss_pct / 100.0)
    ce_sl = ce_entry_mid * (1.0 + stop_loss_pct / 100.0)

    hold_minutes = [
        m
        for m in sorted(day_near["Datetime"].unique())
        if pd.Timestamp(m) > entry_ts and pd.Timestamp(m) <= horizon_end_ts
    ]
    exit_ts = None
    exit_reason = eod_exit_reason
    pe_exit_mid = ce_exit_mid = float("nan")
    spot_exit = float("nan")
    threat_info = {
        "monitor_pred_q90": float("nan"),
        "monitor_pred_move_pts": float("nan"),
        "monitor_pred_lo": float("nan"),
        "monitor_pred_hi": float("nan"),
        "threat_pe_level": float(pe_strike) - float(wing_threat_buffer_pts),
        "threat_ce_level": float(ce_strike) + float(wing_threat_buffer_pts),
        "wing_threat_buffer_pts": float(wing_threat_buffer_pts),
    }
    exit_pred_map = exit_pred_by_minute or {}

    for m in hold_minutes:
        mdf = day_near.loc[day_near["Datetime"] == m]
        pe_px = price_at(mdf, "PE", expiry, pe_strike)
        ce_px = price_at(mdf, "CE", expiry, ce_strike)
        if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
            continue
        pe_exit_mid, ce_exit_mid = pe_px, ce_px
        spot_exit = float(mdf["Spot_Close"].iloc[0]) if "Spot_Close" in mdf.columns else np.nan
        exit_ts = pd.Timestamp(m)

        # Overnight / next-session open: do not exit in [09:15, 09:45).
        if in_open_no_exit_window(exit_ts):
            continue

        if use_pred_wing_threat_exit and exit_pred_map:
            mon_pred = float(exit_pred_map.get(pd.Timestamp(m), np.nan))
            hit, threat_info = pred_wing_threat_hit(
                spot_exit,
                mon_pred,
                pe_strike,
                ce_strike,
                buffer_pts=float(wing_threat_buffer_pts),
            )
            if hit:
                exit_reason = "pred_wing_threat"
                break

        if return_stop_pct is not None and _return_stop_hit(
            pe_px, ce_px, pe_entry, ce_entry, float(return_stop_pct)
        ):
            exit_reason = "return_stop"
            break
        if premium_stop_pct is not None and _premium_stop_hit(
            pe_px, ce_px, pe_entry, ce_entry, entry_credit, float(premium_stop_pct)
        ):
            exit_reason = "premium_stop"
            break
        if _leg_sl_hit(pe_px, ce_px, pe_sl, ce_sl, leg_sl_mode):
            exit_reason = "stop_loss"
            break
        if pd.Timestamp(m) >= horizon_end_ts:
            exit_reason = eod_exit_reason
            break

    if exit_ts is None or not (np.isfinite(pe_exit_mid) and np.isfinite(ce_exit_mid)):
        return {
            "trade_date": trade_date.date(),
            "traded": False,
            "skip_reason": "no_exit_prices",
            "expiry_mode": "nearest",
            "entry_datetime": entry_ts,
            "expiry": pd.Timestamp(expiry).date(),
            "dte_days": dte_days,
            "pred_q90_prevmin": pred_prev,
            "expected_move_pts": move_pts,
            "pred_move_pts": pred_move_pts,
            "iv_move_pts": iv_move_pts,
            "atm_iv_entry": atm_iv_entry,
            "wing_k": wing_k,
        }

    pe_exit = _exit_px_live(pe_exit_mid)
    ce_exit = _exit_px_live(ce_exit_mid)
    points_delta = (pe_entry - pe_exit) + (ce_entry - ce_exit)
    ret_pct = return_pct_from_points(points_delta)
    hold_mins = (exit_ts - entry_ts).total_seconds() / 60.0
    prem_pnl_pct = 100.0 * points_delta / entry_credit if entry_credit > 0 else float("nan")

    return {
        "trade_date": trade_date.date(),
        "traded": True,
        "skip_reason": "",
        "expiry_mode": "nearest",
        "entry_datetime": entry_ts,
        "exit_datetime": exit_ts,
        "exit_reason": exit_reason,
        "hold_mins": hold_mins,
        "expiry": pd.Timestamp(expiry).date(),
        "dte_days": dte_days,
        "spot_entry": spot_entry,
        "spot_exit": spot_exit,
        "pred_q90_prevmin": pred_prev,
        "expected_move_pts": move_pts,
        "pred_move_pts": pred_move_pts,
        "iv_move_pts": iv_move_pts,
        "atm_iv_entry": atm_iv_entry,
        "expected_move_pct": pred_prev,
        "use_iv_move_floor": bool(use_iv_move_floor),
        "iv_move_k": float(iv_move_k),
        "wing_k": wing_k,
        "wing_k_desired": wing_k_desired,
        "wing_k_base": wing_k_base,
        "wing_min": wing_min,
        "wing_max": wing_max,
        "wing_k_ratio": wing_k_ratio,
        "wing_offset_mode": wing_offset_mode,
        "wing_offset_buffer": int(wing_offset_buffer),
        "leg_sl_mode": leg_sl_mode,
        "premium_stop_pct": np.nan if premium_stop_pct is None else float(premium_stop_pct),
        "return_stop_pct": np.nan if return_stop_pct is None else float(return_stop_pct),
        "use_pred_wing_threat_exit": bool(use_pred_wing_threat_exit),
        "hold_horizon": str(hold_horizon),
        "horizon_kind": str(horizon_kind),
        "horizon_end": horizon_end_ts,
        **threat_info,
        "pe_strike": pe_strike,
        "ce_strike": ce_strike,
        "pe_atm_offset": pe_atm_offset,
        "ce_atm_offset": ce_atm_offset,
        "pe_wing": pe_wing,
        "ce_wing": ce_wing,
        "wing_offset": wing_offset,
        "pe_delta_entry": pe_delta,
        "ce_delta_entry": ce_delta,
        "pe_abs_delta_entry": abs(pe_delta) if np.isfinite(pe_delta) else np.nan,
        "ce_abs_delta_entry": abs(ce_delta) if np.isfinite(ce_delta) else np.nan,
        "pe_entry_mid": pe_entry_mid,
        "ce_entry_mid": ce_entry_mid,
        "pe_entry": pe_entry,
        "ce_entry": ce_entry,
        "pe_exit_mid": pe_exit_mid,
        "ce_exit_mid": ce_exit_mid,
        "pe_exit": pe_exit,
        "ce_exit": ce_exit,
        "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
        "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
        "pe_sl_level": pe_sl,
        "ce_sl_level": ce_sl,
        "entry_credit_pts": entry_credit,
        "exit_debit_pts": pe_exit + ce_exit,
        "premium_pnl_pct": prem_pnl_pct,
        "premium_points_delta": points_delta,
        "pnl_rupees": points_delta * LOT_SIZE,
        "return_pct": ret_pct,
        "lot_size": LOT_SIZE,
        "capital_base": CAPITAL_BASE,
        "stop_loss_pct": stop_loss_pct,
        "strike_step": strike_step,
        "entry_last_chance": entry_last_chance.strftime("%H:%M"),
        **scan_summary,
    }


def run_pred_wing_strangle_backtest(
    features_dir: Path,
    scored: pd.DataFrame,
    *,
    pred_col: str = "pred_q90",
    atm_iv_col: str = ATM_IV_COL,
    scored_exit: pd.DataFrame | None = None,
    exit_pred_col: str = "pred_q90",
    use_pred_wing_threat_exit: bool = False,
    wing_threat_buffer_pts: float = 0.0,
    hold_horizon: str = HOLD_HORIZON_SAME_DAY,
    start_date: pd.Timestamp | None = None,
    end_date: pd.Timestamp | None = None,
    stop_loss_pct: float = STOP_LOSS_PCT,
    leg_sl_mode: str = LEG_SL_MODE,
    premium_stop_pct: float | None = PREMIUM_STOP_PCT,
    return_stop_pct: float | None = RETURN_STOP_PCT,
    use_iv_move_floor: bool = USE_IV_MOVE_FLOOR,
    iv_move_k: float = IV_MOVE_K,
    strike_step: int = NIFTY_STRIKE_STEP,
    wing_min: int = WING_MIN,
    wing_max: int = WING_MAX,
    wing_offset_mode: str = WING_OFFSET_MODE,
    wing_offset_buffer: int = WING_OFFSET_BUFFER,
    entry_time: dt_time = ENTRY_TIME,
    entry_last_chance: dt_time = ENTRY_LAST_CHANCE,
    wing_bounds_source: str = WING_BOUNDS_SOURCE,
) -> pd.DataFrame:
    pred_map = build_lagged_pred_map(scored, pred_col=pred_col)
    iv_map = build_lagged_column_map(scored, atm_iv_col) if use_iv_move_floor else {}
    exit_map: dict[pd.Timestamp, float] = {}
    if use_pred_wing_threat_exit:
        exit_src = scored_exit if scored_exit is not None else scored
        exit_map = build_lagged_pred_map(exit_src, pred_col=exit_pred_col)
    if not pred_map:
        return pd.DataFrame()

    dates = sorted({pd.Timestamp(k).normalize() for k in pred_map})
    if start_date is not None:
        dates = [d for d in dates if d >= pd.Timestamp(start_date).normalize()]
    if end_date is not None:
        dates = [d for d in dates if d <= pd.Timestamp(end_date).normalize()]

    hz = str(hold_horizon).lower()
    if hz not in HOLD_HORIZONS:
        raise ValueError(f"hold_horizon must be one of {sorted(HOLD_HORIZONS)}")

    sim_kw = dict(
        stop_loss_pct=stop_loss_pct,
        leg_sl_mode=leg_sl_mode,
        premium_stop_pct=premium_stop_pct,
        return_stop_pct=return_stop_pct,
        use_iv_move_floor=use_iv_move_floor,
        iv_move_k=iv_move_k,
        strike_step=strike_step,
        wing_min=wing_min,
        wing_max=wing_max,
        wing_offset_mode=wing_offset_mode,
        wing_offset_buffer=wing_offset_buffer,
        iv_by_minute=iv_map,
        exit_pred_by_minute=exit_map if use_pred_wing_threat_exit else None,
        use_pred_wing_threat_exit=use_pred_wing_threat_exit,
        wing_threat_buffer_pts=float(wing_threat_buffer_pts),
        hold_horizon=hz,
        entry_time=entry_time,
        entry_last_chance=entry_last_chance,
        wing_bounds_source=wing_bounds_source,
    )

    rows: list[dict] = []
    for td in dates:
        day_opts = load_option_day(features_dir, td)
        if day_opts.empty:
            rows.append(simulate_day_pred_wing(day_opts, td, {}, **sim_kw))
            continue

        # Resolve horizon using entry-day near expiry (probe first entry-window minute).
        expiry = None
        entry_minutes = _entry_scan_minutes(
            sorted(day_opts["Datetime"].unique()),
            entry_time=entry_time,
            entry_last_chance=entry_last_chance,
        )
        for m in entry_minutes:
            expiry = select_near_expiry(day_opts.loc[day_opts["Datetime"] == m], td)
            if expiry is not None:
                break
        next_sess = None
        if hz == HOLD_HORIZON_NEXT_SESSION_CAP_NEAR and expiry is not None:
            exp_n = pd.Timestamp(expiry).normalize()
            if pd.Timestamp(td).normalize() != exp_n:
                next_sess = next_option_trading_day(features_dir, td)
        horizon_end_ts, horizon_kind, eod_exit_reason = resolve_hold_horizon_end(
            td,
            expiry if expiry is not None else td,
            hold_horizon=hz,
            next_session=next_sess,
        )
        # Load option tape through horizon date (same expiry contracts overnight).
        opts = load_option_days(features_dir, td, horizon_end_ts.normalize())
        day_pred = {k: v for k, v in pred_map.items() if pd.Timestamp(k).normalize() == td}
        rows.append(
            simulate_day_pred_wing(
                opts if not opts.empty else day_opts,
                td,
                day_pred,
                horizon_end_ts=horizon_end_ts,
                horizon_kind=horizon_kind,
                eod_exit_reason=eod_exit_reason,
                **sim_kw,
            )
        )
    return pd.DataFrame(rows)


def summarize_delta_at_entry(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame()
    t = trades.loc[trades.get("traded", False)].copy()
    if t.empty:
        return pd.DataFrame()
    t["win"] = t["return_pct"] > 0
    rows: list[dict] = []
    for leg, col in (("PE", "pe_abs_delta_entry"), ("CE", "ce_abs_delta_entry")):
        if col not in t.columns:
            continue
        for delta_val, grp in t.groupby(col, dropna=False):
            rows.append({
                "leg": leg,
                "abs_delta_entry": delta_val,
                "trades": len(grp),
                "wins": int(grp["win"].sum()),
                "losses": int((~grp["win"]).sum()),
                "win_rate": float(grp["win"].mean()) if len(grp) else np.nan,
                "avg_return_pct": float(grp["return_pct"].mean()),
            })
    return pd.DataFrame(rows).sort_values(["leg", "abs_delta_entry"])


def summarize_wing_distribution(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty or "wing_k" not in trades.columns:
        return pd.DataFrame()
    t = trades.loc[trades.get("traded", False)].copy()
    if t.empty:
        return pd.DataFrame()
    t["win"] = t["return_pct"] > 0
    rows = []
    for k, grp in t.groupby("wing_k"):
        rows.append({
            "wing_k": int(k),
            "trades": len(grp),
            "wins": int(grp["win"].sum()),
            "win_rate": float(grp["win"].mean()),
            "avg_return_pct": float(grp["return_pct"].mean()),
            "avg_pe_abs_delta": float(grp["pe_abs_delta_entry"].mean()),
            "avg_ce_abs_delta": float(grp["ce_abs_delta_entry"].mean()),
            "avg_pred_q90_prevmin": float(grp["pred_q90_prevmin"].mean()),
        })
    return pd.DataFrame(rows).sort_values("wing_k")


def enrich_trades_actual_excursion(
    trades: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    time_col: str = "Datetime",
    actual_col: str = "actual_excursion_pct",
) -> pd.DataFrame:
    """Join realized EOD excursion at entry minute; add actual_move_pts vs expected_move_pts."""
    if trades.empty:
        return trades
    out = trades.copy()
    # Skip-only weeks have no entry_datetime — leave enrichment no-op.
    if "entry_datetime" not in out.columns:
        return out
    col = actual_col if actual_col in scored.columns else "MaxExcursionPct"
    if col not in scored.columns:
        return out

    exc = scored[[time_col, col]].copy()
    exc[time_col] = pd.to_datetime(exc[time_col])
    exc = exc.rename(columns={time_col: "entry_datetime", col: "actual_excursion_pct"})
    exc["actual_excursion_pct"] = pd.to_numeric(exc["actual_excursion_pct"], errors="coerce")

    out["entry_datetime"] = pd.to_datetime(out["entry_datetime"], errors="coerce")
    out = out.merge(exc, on="entry_datetime", how="left", suffixes=("", "_dup"))
    if "actual_excursion_pct_dup" in out.columns:
        out = out.drop(columns=["actual_excursion_pct_dup"])

    spot = pd.to_numeric(out.get("spot_entry"), errors="coerce")
    spot_exit = pd.to_numeric(out.get("spot_exit"), errors="coerce")
    out["spot_move_pts"] = spot_exit - spot
    out["spot_move_abs_pts"] = (spot_exit - spot).abs()

    act_pct = pd.to_numeric(out.get("actual_excursion_pct"), errors="coerce")
    out["actual_move_pts"] = spot * act_pct

    exp_pts = pd.to_numeric(out.get("expected_move_pts"), errors="coerce")
    out["expected_over_actual_move"] = np.where(
        act_pct > 0, exp_pts / out["actual_move_pts"], np.nan
    )
    pred_pts = pd.to_numeric(out.get("pred_move_pts"), errors="coerce")
    out["pred_over_actual_move"] = np.where(
        act_pct > 0, pred_pts / out["actual_move_pts"], np.nan
    )
    return out


def summarize_move_pts_comparison(trades: pd.DataFrame) -> pd.DataFrame:
    """Per-trade move sizing vs realized EOD excursion."""
    if trades.empty:
        return pd.DataFrame()
    t = trades.loc[trades.get("traded", False)].copy()
    if t.empty:
        return pd.DataFrame()
    cols = [
        "trade_date",
        "entry_datetime",
        "pred_move_pts",
        "iv_move_pts",
        "expected_move_pts",
        "actual_move_pts",
        "spot_move_pts",
        "spot_move_abs_pts",
        "expected_over_actual_move",
        "wing_k",
        "return_pct",
    ]
    present = [c for c in cols if c in t.columns]
    return t[present].copy()


def print_backtest_summary(trades: pd.DataFrame) -> None:
    if trades.empty:
        print("No trades")
        return
    done = trades.loc[trades.get("traded", False)]
    skipped = trades.loc[~trades.get("traded", False)]
    print(f"Days: {len(trades)}  traded: {len(done)}  skipped: {len(skipped)}")
    if not skipped.empty and "skip_reason" in skipped.columns:
        print("Skip reasons:")
        print(skipped["skip_reason"].value_counts().to_string())
    if done.empty:
        return
    print(
        f"Return % — mean={done['return_pct'].mean():+.3f}  "
        f"sum={done['return_pct'].sum():+.3f}  "
        f"win_rate={(done['return_pct'] > 0).mean():.1%}"
    )
    if "exit_reason" in done.columns:
        print("Exit reasons:")
        print(done["exit_reason"].value_counts().to_string())
    if "wing_k" in done.columns:
        print(
            f"Avg wing_k={done['wing_k'].mean():.2f}  "
            f"PE |delta|={done['pe_abs_delta_entry'].mean():.3f}  "
            f"CE |delta|={done['ce_abs_delta_entry'].mean():.3f}"
        )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Pred-excursion wing EOD strangle backtest")
    p.add_argument("--features-dir", type=Path, default=None)
    p.add_argument("--scored-csv", type=Path, required=True)
    p.add_argument("--start-date", type=str, default=None)
    p.add_argument("--end-date", type=str, default=None)
    p.add_argument("--sl-pct", type=float, default=STOP_LOSS_PCT)
    p.add_argument("--leg-sl-mode", choices=sorted(LEG_SL_MODES), default=LEG_SL_MODE)
    p.add_argument("--premium-stop-pct", type=float, default=None)
    p.add_argument("--no-iv-floor", action="store_true")
    p.add_argument("--iv-move-k", type=float, default=IV_MOVE_K)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    repo = Path(__file__).resolve().parents[4]
    features_dir = args.features_dir or (repo / "data" / "features" / "v1" / "nifty")
    scored = pd.read_csv(args.scored_csv, parse_dates=["Datetime"])
    trades = run_pred_wing_strangle_backtest(
        features_dir,
        scored,
        start_date=pd.Timestamp(args.start_date) if args.start_date else None,
        end_date=pd.Timestamp(args.end_date) if args.end_date else None,
        stop_loss_pct=args.sl_pct,
        leg_sl_mode=args.leg_sl_mode,
        premium_stop_pct=args.premium_stop_pct,
        use_iv_move_floor=not args.no_iv_floor,
        iv_move_k=args.iv_move_k,
    )
    print_backtest_summary(trades)
    if args.out is not None:
        trades.to_csv(args.out, index=False)


if __name__ == "__main__":
    main()
