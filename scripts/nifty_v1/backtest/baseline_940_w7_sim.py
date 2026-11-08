"""Baseline 09:40 w7 strangle simulation — no ML, allocation-based lot sizing.

Size each trade from TRADE_ALLOCATION: sell whole NIFTY lots until ~₹25k of
premium is deployed (num_lots = floor(allocation / credit_per_lot)), then PnL
and TP/SL apply to that full position — not a hidden leverage multiplier.
"""
from __future__ import annotations

from collections.abc import Callable
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

BASELINE_WING_K = 7
N_ENTRY_EXPIRIES = 1

ENTRY_TIME = dt_time(9, 40)
ENTRY_LAST_CHANCE = dt_time(13, 0)
SESSION_END = dt_time(15, 20)
REQUIRE_EXACT_940 = True

# Realistic entry filters (weekly near-expiry roll, liquid wings only)
MAX_ACTIVE_EXPIRY_DTE_DAYS = 14.0  # cap: skip if selected chain is too far out
MIN_LEG_PREMIUM = 2.0            # ₹ per option before slippage (fallback when leg-specific min unset)
MIN_PE_PREMIUM: float | None = None  # None → MIN_LEG_PREMIUM; checked on final picked PE leg
MIN_CE_PREMIUM: float | None = None  # None → MIN_LEG_PREMIUM; checked on final picked CE leg
MIN_ENTRY_CREDIT_RUPEES = 500.0  # skip penny strangles (unrealistic fills)
MIN_LEG_OPEN_INTEREST = 5_000

TAKE_PROFIT_PCT = 12.0
STOP_LOSS_PCT = 10.0
# Hard exit when hold time from entry >= this many minutes; None = session end only
MAX_TRADE_HOLD_MINUTES: float | None = None
# Soft SL / hard SL may exit during min-hold by default; TP and IV-expansion exits wait.
# Set MIN_HOLD_BLOCKS_STOP_LOSS=True for a true minimum hold (soft+hard SL also wait).
MIN_HOLD_MINUTES: float = 30.0
MIN_HOLD_BLOCKS_STOP_LOSS: bool = False
# Exit when wing IV (max of PE/CE at entered wing k) >= entry_wing_iv * this ratio; None = off
MAX_WING_IV_EXPANSION_RATIO: float | None = None
# IV expansion exit: consecutive 1m bars above threshold (filters single-minute spikes)
# Split by min-hold window; legacy IV_EXPANSION_EXIT_CONFIRM_MINUTES applies to both when split unset
IV_EXPANSION_EXIT_CONFIRM_MINUTES = 1
IV_EXPANSION_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD: int | None = None
IV_EXPANSION_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD: int | None = None
# Stop-loss exit: consecutive 1m bars at/below -STOP_LOSS_PCT
STOP_LOSS_EXIT_CONFIRM_MINUTES = 1
STOP_LOSS_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD: int | None = None
STOP_LOSS_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD: int | None = None
# Hard SL (bypasses min-hold): exit when prem_pct <= -HARD_STOP_LOSS_PCT for N consecutive 1m bars; None = off
HARD_STOP_LOSS_PCT: float | None = None
HARD_STOP_LOSS_EXIT_CONFIRM_MINUTES = 2
INITIAL_CAPITAL = 100_000.0
TRADE_ALLOCATION = 25_000.0   # target premium budget per trade → lot count
NIFTY_LOT_SIZE = 25
MIN_LOTS = 1
MAX_LOTS = 50                 # safety cap (with min credit ₹500 → max 50 lots)

# PnL / TP-SL framing:
#   "credit_pct"  — TP/SL and profit_pct vs entry credit (legacy)
#   "capital_pct" — TP/SL and profit_pct vs CAPITAL_BASE (PnL denominator only;
#                 not the book starting capital / INITIAL_CAPITAL)
#                 profit% = lot_size * Δpremium_points * 100 / CAPITAL_BASE
#                 (e.g. 65 * 10 * 100 / 220000 when premium decays 10 pts)
PNL_MODE = "credit_pct"  # "credit_pct" | "capital_pct"
CAPITAL_BASE = 220_000.0  # PnL% denominator only
FIXED_NUM_LOTS = 1  # used when PNL_MODE == "capital_pct"

# Conservative live-style costs (close bar is mid — not bid/ask)
SLIPPAGE_ENTRY_PCT = 0.5  # per leg; ~1% combined on PE+CE strangle entry
SLIPPAGE_EXIT_PCT = 0.5   # per leg; ~1% combined on PE+CE strangle exit
BROKERAGE_PCT_OF_TURNOVER = 0.35
FIXED_CHARGE_PER_ORDER = 20.0
ORDERS_PER_ROUND_TRIP = 4

OPTION_READ_COLS = [
    "Datetime", "CE_PE", "ExpiryDate", "StrikePrice", "Option_Close",
    "Spot_Close", "Spot_Close_Rounded", "TimeToExpiry", "IV",
    "Volume", "OpenInterest",
]


def _position_scale(num_lots: int) -> float:
    return float(NIFTY_LOT_SIZE * max(1, int(num_lots)))


def num_lots_from_allocation(credit_per_lot: float) -> int:
    """Whole lots sized from TRADE_ALLOCATION / per-lot credit (premium received)."""
    if not np.isfinite(credit_per_lot) or credit_per_lot <= 0:
        return 0
    n = int(TRADE_ALLOCATION // credit_per_lot)
    return max(MIN_LOTS, min(MAX_LOTS, n))


def num_lots_for_trade(credit_per_lot: float) -> int:
    """Lot count for the active PnL mode."""
    if str(PNL_MODE).lower() == "capital_pct":
        return max(MIN_LOTS, int(FIXED_NUM_LOTS))
    return num_lots_from_allocation(credit_per_lot)


def capital_pnl_pct_from_rupees(pnl_rupees: float) -> float:
    base = float(CAPITAL_BASE)
    if base <= 0:
        return 0.0
    return float(100.0 * pnl_rupees / base)


def _entry_px_live(raw_px: float) -> float:
    return float(raw_px) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)


def _exit_px_live(raw_px: float) -> float:
    return float(raw_px) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)


def _live_charges_rupees(entry_turnover: float, exit_turnover: float) -> tuple[float, float]:
    var = (entry_turnover + exit_turnover) * BROKERAGE_PCT_OF_TURNOVER / 100.0
    fixed = FIXED_CHARGE_PER_ORDER * ORDERS_PER_ROUND_TRIP
    return float(var), float(fixed)


def processed_option_path(features_dir: Path, year: int) -> Path:
    return features_dir / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def _time_ge(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() >= t


def _time_le(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() <= t


def _normalize_option_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).astype("datetime64[ns]")
    if "Option_Type" not in out.columns and "CE_PE" in out.columns:
        out = out.rename(columns={"CE_PE": "Option_Type"})
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    if "TimeToExpiry" in out.columns:
        out["TTE_Minutes"] = out["TimeToExpiry"].astype(float) * 365.25 * 24.0 * 60.0
    return out


def add_atm_offset(df: pd.DataFrame) -> pd.DataFrame:
    if "ATM_Offset" in df.columns:
        out = df.copy()
        out["ATM_Offset"] = out["ATM_Offset"].astype(int)
        return out
    keys = ["Datetime", "ExpiryDate"]
    strikes_df = (
        df.groupby(keys, sort=False)["StrikePrice"]
        .apply(lambda s: np.sort(s.unique()))
        .reset_index(name="strikes")
    )
    spot_df = (
        df.groupby(keys, as_index=False)["Spot_Close_Rounded"]
        .first()
        .rename(columns={"Spot_Close_Rounded": "Spot_R"})
    )
    meta = spot_df.merge(strikes_df, on=keys)
    meta["step"] = meta["strikes"].apply(
        lambda arr: float(np.median(np.diff(arr))) if len(arr) > 1 else 50.0
    )
    meta["atm_strike"] = [
        float(arr[np.argmin(np.abs(arr - spot))]) if len(arr) else spot
        for arr, spot in zip(meta["strikes"], meta["Spot_R"], strict=True)
    ]
    out = df.merge(meta[keys + ["atm_strike", "step"]], on=keys, how="left")
    out["ATM_Offset"] = np.round(
        (out["StrikePrice"] - out["atm_strike"]) / out["step"]
    ).astype(int)
    return out.drop(columns=["atm_strike", "step"])


def _contract_key(option_type: str, expiry, strike: float) -> tuple:
    return (str(option_type).upper(), pd.Timestamp(expiry).normalize().value, float(strike))


def _build_price_lookup(grp: pd.DataFrame) -> dict:
    ot = grp["Option_Type"].to_numpy(dtype=object)
    ed = grp["ExpiryDate"].to_numpy(dtype="datetime64[ns]")
    sp = grp["StrikePrice"].to_numpy(dtype=np.float64, copy=False)
    oc = grp["Option_Close"].to_numpy(dtype=np.float64, copy=False)
    return {
        (str(ot[i]).upper(), pd.Timestamp(ed[i]).normalize().value, float(sp[i])): float(oc[i])
        for i in range(len(grp))
    }


def _norm_expiry(exp) -> pd.Timestamp:
    return pd.Timestamp(exp).normalize()


def select_active_near_expiry(
    minute_df: pd.DataFrame, trade_date: pd.Timestamp
) -> pd.Timestamp | None:
    """Weekly near-expiry roll: Mon..expiry-day use that expiry; next session onward roll.

    Example — expiry on Tuesday: Monday and Tuesday trade the Tuesday series; from
    Wednesday the Tuesday series is dropped (ExpiryDate < trade_date) and the next
    listed expiry (typically next Tuesday) is selected.
    """
    if minute_df.empty or minute_df["TTE_Minutes"].isna().all():
        return None
    trade_day = pd.Timestamp(trade_date).normalize()
    sub = minute_df.dropna(subset=["TTE_Minutes", "_exp_norm"])
    if sub.empty:
        return None
    by_exp = sub.groupby("_exp_norm", as_index=False)["TTE_Minutes"].min()
    by_exp["_exp_norm"] = by_exp["_exp_norm"].map(_norm_expiry)
    by_exp = by_exp.loc[by_exp["_exp_norm"] >= trade_day]
    by_exp = by_exp.loc[by_exp["TTE_Minutes"] > 0]
    if by_exp.empty:
        return None
    by_exp = by_exp.sort_values(["TTE_Minutes", "_exp_norm"])
    return _norm_expiry(by_exp.iloc[0]["_exp_norm"])


def select_active_next_expiry(
    minute_df: pd.DataFrame, trade_date: pd.Timestamp
) -> pd.Timestamp | None:
    """Second listed expiry after :func:`select_active_near_expiry` roll logic."""
    if minute_df.empty or minute_df["TTE_Minutes"].isna().all():
        return None
    trade_day = pd.Timestamp(trade_date).normalize()
    sub = minute_df.dropna(subset=["TTE_Minutes", "_exp_norm"])
    if sub.empty:
        return None
    by_exp = sub.groupby("_exp_norm", as_index=False)["TTE_Minutes"].min()
    by_exp["_exp_norm"] = by_exp["_exp_norm"].map(_norm_expiry)
    by_exp = by_exp.loc[by_exp["_exp_norm"] >= trade_day]
    by_exp = by_exp.loc[by_exp["TTE_Minutes"] > 0]
    if len(by_exp) < 2:
        return None
    by_exp = by_exp.sort_values(["TTE_Minutes", "_exp_norm"])
    return _norm_expiry(by_exp.iloc[1]["_exp_norm"])


def select_trade_expiry(
    minute_df: pd.DataFrame,
    trade_date: pd.Timestamp,
    mode: str = "nearest",
) -> pd.Timestamp | None:
    """``nearest`` = active near series; ``next`` = following listed expiry only."""
    if str(mode).lower() == "next":
        return select_active_next_expiry(minute_df, trade_date)
    return select_active_near_expiry(minute_df, trade_date)


def _pick_leg_for_expiry(
    minute_df: pd.DataFrame, option_type: str, offset: int, expiry: pd.Timestamp
) -> pd.Series | None:
    exp = _norm_expiry(expiry)
    sub = minute_df.loc[
        (minute_df["Option_Type"] == option_type)
        & (minute_df["ATM_Offset"] == offset)
        & (minute_df["_exp_norm"] == exp)
    ]
    return None if sub.empty else sub.iloc[0]


def _pick_strangle_legs(
    minute_df: pd.DataFrame, pe_offset: int, ce_offset: int, expiry: pd.Timestamp
) -> tuple[pd.Series, pd.Series, pd.Timestamp] | None:
    pe_row = _pick_leg_for_expiry(minute_df, "PE", pe_offset, expiry)
    ce_row = _pick_leg_for_expiry(minute_df, "CE", ce_offset, expiry)
    if pe_row is None or ce_row is None:
        return None
    return pe_row, ce_row, _norm_expiry(expiry)


def _resolve_leg_min_premium(
    leg: str,
    *,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
) -> float:
    leg_u = str(leg).upper()
    if leg_u == "PE":
        thr = MIN_PE_PREMIUM if min_pe_premium is None else min_pe_premium
    else:
        thr = MIN_CE_PREMIUM if min_ce_premium is None else min_ce_premium
    return float(MIN_LEG_PREMIUM if thr is None else thr)


def _legs_pass_oi(pe_row: pd.Series, ce_row: pd.Series) -> tuple[bool, str]:
    for label, row in ("PE", pe_row), ("CE", ce_row):
        oi = row.get("OpenInterest", np.nan)
        if pd.notna(oi) and float(oi) < MIN_LEG_OPEN_INTEREST:
            return False, f"{label}_oi_below_min"
    return True, ""


def _legs_liquid(
    pe_row: pd.Series,
    ce_row: pd.Series,
    *,
    min_pe_premium: float | None = None,
    min_ce_premium: float | None = None,
) -> tuple[bool, str]:
    """Final entry gate: per-leg min premium (after wing pick) + min OI."""
    for label, row in ("PE", pe_row), ("CE", ce_row):
        px = float(row["Option_Close"])
        thr = _resolve_leg_min_premium(
            label, min_pe_premium=min_pe_premium, min_ce_premium=min_ce_premium
        )
        if not np.isfinite(px) or px < thr:
            return False, f"{label}_premium_below_min"
    return _legs_pass_oi(pe_row, ce_row)


def _legs_from_rows(pe_row: pd.Series, ce_row: pd.Series) -> list[dict]:
    legs = [
        {
            "Option_Type": "PE",
            "ExpiryDate": pe_row["ExpiryDate"],
            "ATM_Offset": int(pe_row["ATM_Offset"]),
            "StrikePrice": float(pe_row["StrikePrice"]),
            "entry_price": float(pe_row["Option_Close"]),
        },
        {
            "Option_Type": "CE",
            "ExpiryDate": ce_row["ExpiryDate"],
            "ATM_Offset": int(ce_row["ATM_Offset"]),
            "StrikePrice": float(ce_row["StrikePrice"]),
            "entry_price": float(ce_row["Option_Close"]),
        },
    ]
    for leg in legs:
        leg["contract_key"] = _contract_key(
            leg["Option_Type"], leg["ExpiryDate"], leg["StrikePrice"]
        )
    return legs


def _sim_pack(legs: list[dict], num_lots: int) -> tuple[list[tuple], float]:
    items = [(leg["contract_key"], _entry_px_live(leg["entry_price"])) for leg in legs]
    credit = sum(ep for _, ep in items) * _position_scale(num_lots)
    return items, credit


def simulate_strangle_from_entry(
    entry_idx: int,
    sim_items: list[tuple],
    credit: float,
    num_lots: int,
    minutes_sorted: list[pd.Timestamp],
    price_lookups: dict[pd.Timestamp, dict],
    *,
    entry_wing_iv: float | None = None,
    wing_iv_at_idx: Callable[[int], float] | None = None,
    max_wing_iv_expansion_ratio: float | None = None,
    entry_leg_iv: dict[str, float] | None = None,
    leg_iv_at_idx: Callable[[int, str], float] | None = None,
    max_option_iv_expansion_ratio: float | None = None,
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
) -> dict | None:
    """Position PnL for num_lots.

    PNL_MODE == "credit_pct" (legacy): TP/SL and profit_pct vs entry credit.
    PNL_MODE == "capital_pct": TP/SL and profit_pct vs CAPITAL_BASE
      (lot_size * Δpremium_points * 100 / CAPITAL_BASE).

    Gross / premium metrics always use mark-to-market at the exit bar (no TP/SL fill clip).
    """
    if credit <= 0 or num_lots <= 0:
        return None
    pos_scale = _position_scale(num_lots)
    _pnl_mode = str(PNL_MODE).lower()
    _capital_base = float(CAPITAL_BASE)
    entry_ts = pd.Timestamp(minutes_sorted[entry_idx])
    _min_hold = float(MIN_HOLD_MINUTES if min_hold_minutes is None else min_hold_minutes)
    _min_hold_blocks_sl = (
        MIN_HOLD_BLOCKS_STOP_LOSS
        if min_hold_blocks_stop_loss is None
        else bool(min_hold_blocks_stop_loss)
    )
    _hard_sl_pct = (
        HARD_STOP_LOSS_PCT if hard_stop_loss_pct is None else hard_stop_loss_pct
    )
    _hard_sl_before_pct = (
        None
        if hard_stop_loss_pct_before_min_hold is None
        else float(hard_stop_loss_pct_before_min_hold)
    )
    _hard_sl_confirm = max(
        1,
        int(
            HARD_STOP_LOSS_EXIT_CONFIRM_MINUTES
            if hard_stop_loss_exit_confirm_minutes is None
            else hard_stop_loss_exit_confirm_minutes
        ),
    )

    def _resolve_confirm_pair(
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
        b_val = max(1, int(legacy_val if b is None else b))
        a_val = max(1, int(legacy_val if a is None else a))
        return b_val, a_val

    _iv_confirm_before, _iv_confirm_after = _resolve_confirm_pair(
        iv_expansion_exit_confirm_minutes_before_min_hold,
        iv_expansion_exit_confirm_minutes_after_min_hold,
        iv_expansion_exit_confirm_minutes,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD,
        IV_EXPANSION_EXIT_CONFIRM_MINUTES,
    )
    _sl_confirm_before, _sl_confirm_after = _resolve_confirm_pair(
        stop_loss_exit_confirm_minutes_before_min_hold,
        stop_loss_exit_confirm_minutes_after_min_hold,
        stop_loss_exit_confirm_minutes,
        STOP_LOSS_EXIT_CONFIRM_MINUTES_BEFORE_MIN_HOLD,
        STOP_LOSS_EXIT_CONFIRM_MINUTES_AFTER_MIN_HOLD,
        STOP_LOSS_EXIT_CONFIRM_MINUTES,
    )
    opt_ratio_thr = max_option_iv_expansion_ratio
    iv_ratio_thr = (
        MAX_WING_IV_EXPANSION_RATIO
        if max_wing_iv_expansion_ratio is None
        else max_wing_iv_expansion_ratio
    )
    option_iv_monitor = (
        opt_ratio_thr is not None
        and leg_iv_at_idx is not None
        and entry_leg_iv is not None
        and all(
            np.isfinite(v) and v > 0
            for v in (entry_leg_iv.get("PE"), entry_leg_iv.get("CE"))
        )
    )
    iv_monitor = (
        not option_iv_monitor
        and iv_ratio_thr is not None
        and wing_iv_at_idx is not None
        and entry_wing_iv is not None
        and np.isfinite(entry_wing_iv)
        and entry_wing_iv > 0
    )
    iv_expansion_streak = 0
    stop_loss_streak = 0
    hard_stop_loss_streak = 0

    for idx in range(entry_idx + 1, len(minutes_sorted)):
        minute = minutes_sorted[idx]
        ts = pd.Timestamp(minute)
        if not _time_le(ts, SESSION_END):
            break
        lookup = price_lookups.get(minute)
        if not lookup:
            return None
        gross_pos = 0.0
        exit_turnover = 0.0
        premium_points = 0.0
        for key, entry_px in sim_items:
            exit_px = lookup.get(key)
            if exit_px is None or exit_px <= 0:
                return None
            exit_px_eff = _exit_px_live(exit_px)
            delta_pts = float(entry_px - exit_px_eff)
            premium_points += delta_pts
            gross_pos += delta_pts * pos_scale
            exit_turnover += exit_px_eff * pos_scale
        prem_pct_credit = 100.0 * gross_pos / credit if credit > 0 else 0.0
        prem_pct_capital = (
            capital_pnl_pct_from_rupees(gross_pos) if _capital_base > 0 else 0.0
        )
        prem_pct = prem_pct_capital if _pnl_mode == "capital_pct" else prem_pct_credit
        hold_mins = (ts - entry_ts).total_seconds() / 60.0
        past_min_hold = hold_mins >= _min_hold
        _sl_confirm = _sl_confirm_after if past_min_hold else _sl_confirm_before
        _iv_confirm = _iv_confirm_after if past_min_hold else _iv_confirm_before
        hit_tp = prem_pct >= TAKE_PROFIT_PCT
        sl_breach = prem_pct <= -STOP_LOSS_PCT
        stop_loss_streak = stop_loss_streak + 1 if sl_breach else 0
        hit_sl = stop_loss_streak >= _sl_confirm
        active_hard_sl_pct = (
            _hard_sl_pct
            if past_min_hold
            else (
                _hard_sl_before_pct
                if _hard_sl_before_pct is not None
                else (_hard_sl_pct if not _min_hold_blocks_sl else None)
            )
        )
        hard_sl_breach = (
            active_hard_sl_pct is not None
            and prem_pct <= -float(active_hard_sl_pct)
        )
        hard_stop_loss_streak = hard_stop_loss_streak + 1 if hard_sl_breach else 0
        hit_hard_sl = (
            active_hard_sl_pct is not None
            and hard_stop_loss_streak >= _hard_sl_confirm
        )
        is_last = idx == len(minutes_sorted) - 1
        hit_time_stop = (
            MAX_TRADE_HOLD_MINUTES is not None
            and hold_mins >= float(MAX_TRADE_HOLD_MINUTES)
        )
        hit_iv_expansion = False
        iv_breach = False
        exit_wing_iv = float("nan")
        exit_pe_iv = float("nan")
        exit_ce_iv = float("nan")
        if option_iv_monitor:
            thr = float(opt_ratio_thr)
            pe_iv = leg_iv_at_idx(idx, "PE")
            ce_iv = leg_iv_at_idx(idx, "CE")
            if np.isfinite(pe_iv):
                exit_pe_iv = float(pe_iv)
                if pe_iv >= entry_leg_iv["PE"] * thr:
                    iv_breach = True
            if np.isfinite(ce_iv):
                exit_ce_iv = float(ce_iv)
                if ce_iv >= entry_leg_iv["CE"] * thr:
                    iv_breach = True
            if np.isfinite(exit_pe_iv) and np.isfinite(exit_ce_iv):
                exit_wing_iv = max(exit_pe_iv, exit_ce_iv)
        elif iv_monitor:
            cur_iv = wing_iv_at_idx(idx)
            if np.isfinite(cur_iv):
                exit_wing_iv = float(cur_iv)
                iv_breach = cur_iv >= entry_wing_iv * float(iv_ratio_thr)
        if option_iv_monitor or iv_monitor:
            iv_expansion_streak = iv_expansion_streak + 1 if iv_breach else 0
            hit_iv_expansion = iv_expansion_streak >= _iv_confirm
        # Min-hold: always block TP / IV. Soft + hard SL stay active unless
        # min_hold_blocks_stop_loss (true minimum hold) is enabled.
        if not past_min_hold:
            hit_tp = False
            hit_iv_expansion = False
            if _min_hold_blocks_sl:
                hit_sl = False
        force_exit = (
            _time_ge(ts, SESSION_END)
            or (is_last and ts.time() >= dt_time(15, 15))
            or hit_time_stop
        )
        if not (hit_tp or hit_sl or hit_hard_sl or hit_iv_expansion or force_exit):
            continue

        # Record actual mark-to-market at the exit bar (no TP/SL fill clipping)
        gross_rupees = gross_pos

        var_charges, fixed_charges = _live_charges_rupees(credit, exit_turnover)
        total_charges = var_charges + fixed_charges
        net_rupees = gross_rupees - total_charges
        if not np.isfinite(net_rupees):
            return None
        reason = (
            "take_profit"
            if hit_tp
            else "hard_stop_loss"
            if hit_hard_sl
            else "stop_loss"
            if hit_sl
            else "iv_expansion"
            if hit_iv_expansion
            else "time_stop"
            if hit_time_stop
            else "session_end"
        )
        if _pnl_mode == "capital_pct":
            profit_pct = capital_pnl_pct_from_rupees(net_rupees)
            gross_premium_pct = float(prem_pct_capital)
        else:
            profit_pct = float(100.0 * net_rupees / credit) if credit > 0 else 0.0
            gross_premium_pct = float(prem_pct_credit)
        out = {
            "exit_datetime": ts,
            "exit_reason": reason,
            "gross_premium_pct": gross_premium_pct,
            "gross_pnl_rupees": float(gross_rupees),
            "turnover_charges_rupees": float(var_charges),
            "order_charges_rupees": float(fixed_charges),
            "total_charges_rupees": float(total_charges),
            "net_pnl_rupees": float(net_rupees),
            "profit_pct": float(profit_pct),
            "premium_points_delta": float(premium_points),
            "pnl_mode": _pnl_mode,
            "capital_base": float(_capital_base),
            "TargetClass": 1.0 if net_rupees > 0 else 0.0,
        }
        if option_iv_monitor or iv_monitor:
            out["exit_wing_iv"] = exit_wing_iv
        if iv_monitor and np.isfinite(exit_wing_iv) and entry_wing_iv > 0:
            out["wing_iv_expansion_ratio"] = float(exit_wing_iv / entry_wing_iv)
        if option_iv_monitor:
            if np.isfinite(exit_pe_iv) and entry_leg_iv["PE"] > 0:
                out["pe_iv_expansion_ratio"] = float(exit_pe_iv / entry_leg_iv["PE"])
            if np.isfinite(exit_ce_iv) and entry_leg_iv["CE"] > 0:
                out["ce_iv_expansion_ratio"] = float(exit_ce_iv / entry_leg_iv["CE"])
            if np.isfinite(exit_pe_iv) and np.isfinite(exit_ce_iv):
                wing_entry = max(entry_leg_iv["PE"], entry_leg_iv["CE"])
                if wing_entry > 0:
                    out["wing_iv_expansion_ratio"] = float(max(exit_pe_iv, exit_ce_iv) / wing_entry)
        return out
    return None


def load_option_day(features_dir: Path, trade_date: pd.Timestamp) -> pd.DataFrame:
    path = processed_option_path(features_dir, trade_date.year)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing processed options: {path}\n"
            "Run process_nifty_option_data.ipynb for this year first."
        )
    start = trade_date.normalize()
    end = start + pd.Timedelta(days=1)
    df = pd.read_parquet(
        path, engine="pyarrow", filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=OPTION_READ_COLS,
    )
    if df.empty:
        return df
    df = _normalize_option_df(df)
    df = add_atm_offset(df)
    df = df.loc[df["Option_Close"] > 0].copy()
    df["_exp_norm"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    return df.sort_values(["Datetime", "Option_Type", "ExpiryDate", "StrikePrice"])


def build_day_context(day_df: pd.DataFrame, entry_start: dt_time | None = None):
    minute_groups: dict[pd.Timestamp, pd.DataFrame] = {}
    price_lookups: dict[pd.Timestamp, dict] = {}
    minutes_sorted: list[pd.Timestamp] = []
    for minute, grp in day_df.groupby("Datetime", sort=True):
        minutes_sorted.append(minute)
        minute_groups[minute] = grp
        price_lookups[minute] = _build_price_lookup(grp)
    start = ENTRY_TIME if entry_start is None else entry_start
    entry_indices = [
        i for i, minute in enumerate(minutes_sorted)
        if _time_ge(pd.Timestamp(minute), start)
        and not _time_ge(pd.Timestamp(minute), ENTRY_LAST_CHANCE)
    ]
    return minutes_sorted, minute_groups, price_lookups, entry_indices


def _pick_entry_index(minutes_sorted: list[pd.Timestamp], entry_indices: list[int]) -> int | None:
    if not entry_indices:
        return None
    for i in entry_indices:
        if pd.Timestamp(minutes_sorted[i]).time() == ENTRY_TIME:
            return i
    if REQUIRE_EXACT_940:
        return None
    return entry_indices[0]


def simulate_baseline_strangle_day(
    day_df: pd.DataFrame, wing_k: int = BASELINE_WING_K
) -> dict | None:
    if day_df.empty:
        return None
    minutes_sorted, minute_groups, price_lookups, entry_indices = build_day_context(day_df)
    entry_idx = _pick_entry_index(minutes_sorted, entry_indices)
    if entry_idx is None:
        return None
    minute = minutes_sorted[entry_idx]
    ts = pd.Timestamp(minute)
    trade_date = ts.normalize()
    k = int(wing_k)
    mdf = minute_groups[minute]
    near_exp = select_active_near_expiry(mdf, trade_date)
    if near_exp is None:
        return None
    tte_days = float(
        mdf.loc[mdf["_exp_norm"] == near_exp, "TTE_Minutes"].min() / (24.0 * 60.0)
    )
    if not np.isfinite(tte_days) or tte_days > MAX_ACTIVE_EXPIRY_DTE_DAYS:
        return None

    picked = _pick_strangle_legs(mdf, -k, k, near_exp)
    if picked is None:
        return None
    pe_row, ce_row, expiry = picked
    ok, _ = _legs_liquid(pe_row, ce_row)
    if not ok:
        return None
    legs = _legs_from_rows(pe_row, ce_row)
    _, credit_per_lot = _sim_pack(legs, num_lots=1)
    if credit_per_lot < MIN_ENTRY_CREDIT_RUPEES:
        return None
    num_lots = num_lots_for_trade(credit_per_lot)
    if num_lots <= 0:
        return None
    sim_items, credit = _sim_pack(legs, num_lots=num_lots)
    sim = simulate_strangle_from_entry(
        entry_idx, sim_items, credit, num_lots, minutes_sorted, price_lookups
    )
    if sim is None:
        return None
    return {
        "trade_date": trade_date.date(),
        "entry_datetime": ts,
        "wing_k": k,
        "wing_pick": "fixed_baseline",
        "pe_offset": -k,
        "ce_offset": k,
        "entry_at_exact_940": ts.time() == ENTRY_TIME,
        "near_expiry_dte_days": tte_days,
        "selected_expiry": near_exp.date(),
        "num_lots": int(num_lots),
        "credit_per_lot_rupees": float(credit_per_lot),
        "entry_credit_rupees": float(credit),
        "trade_allocation": float(TRADE_ALLOCATION),
        "ExpiryDate": expiry,
        **sim,
    }


def oot_session_dates(oot_mon: pd.Timestamp, oot_fri: pd.Timestamp) -> list[pd.Timestamp]:
    days = pd.date_range(oot_mon.normalize(), oot_fri.normalize(), freq="D")
    return [pd.Timestamp(d) for d in days if d.weekday() < 5]


def run_baseline_week(
    features_dir: Path,
    oot_mon: pd.Timestamp,
    oot_fri: pd.Timestamp,
    initial_capital: float,
    label: str,
) -> pd.DataFrame:
    capital = float(initial_capital)
    rows: list[dict] = []
    for trade_date in oot_session_dates(oot_mon, oot_fri):
        try:
            day_opts = load_option_day(features_dir, trade_date)
        except FileNotFoundError:
            rows.append({
                "trade_date": trade_date.date(),
                "strategy": label,
                "traded": False,
                "skip_reason": "missing_option_file",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        if day_opts.empty:
            rows.append({
                "trade_date": trade_date.date(),
                "strategy": label,
                "traded": False,
                "skip_reason": "no_option_rows",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        res = simulate_baseline_strangle_day(day_opts, wing_k=BASELINE_WING_K)
        if res is None:
            rows.append({
                "trade_date": trade_date.date(),
                "strategy": label,
                "traded": False,
                "skip_reason": "filters_failed",
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        net = float(res["net_pnl_rupees"])
        rows.append({
            "strategy": label,
            "traded": True,
            "capital_before": capital,
            "capital_after": capital + net,
            "net_pnl_rupees": net,
            **res,
        })
        capital += net
    return pd.DataFrame(rows)
