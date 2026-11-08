"""RV Q90 strangle — enter after N consecutive minutes with ratio below threshold."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

import baseline_940_w7_sim as core
import rv_strangle_sim as rv

# Re-export shared config / helpers
TRADE_ALLOCATION = rv.TRADE_ALLOCATION
INITIAL_CAPITAL = rv.INITIAL_CAPITAL
TAKE_PROFIT_PCT = rv.TAKE_PROFIT_PCT
STOP_LOSS_PCT = rv.STOP_LOSS_PCT
ENTRY_TIME = rv.ENTRY_TIME
ENTRY_LAST_CHANCE = rv.ENTRY_LAST_CHANCE
STRANGLE_WING_MIN = rv.STRANGLE_WING_MIN
STRANGLE_WING_MAX = rv.STRANGLE_WING_MAX
STRANGLE_WING_PICK = rv.STRANGLE_WING_PICK
RV_IV_RATIO_MAX = rv.RV_IV_RATIO_MAX
MAX_ACTIVE_EXPIRY_DTE_DAYS = rv.MAX_ACTIVE_EXPIRY_DTE_DAYS

# Streak entry rule
CONSECUTIVE_RATIO_MINS = 3  # sell after this many consecutive 1m bars below threshold

build_day_context = rv.build_day_context
load_option_day = rv.load_option_day
select_wing_offset = rv.select_wing_offset
rv_iv_ratio_ann = rv.rv_iv_ratio_ann
pred_rv_ann = rv.pred_rv_ann
wing_iv_at_wing = rv.wing_iv_at_wing


def _minutes_are_consecutive(minutes_sorted: list[pd.Timestamp], start_idx: int, n: int) -> bool:
    if start_idx < 0 or start_idx + n > len(minutes_sorted):
        return False
    for j in range(1, n):
        prev_ts = pd.Timestamp(minutes_sorted[start_idx + j - 1])
        cur_ts = pd.Timestamp(minutes_sorted[start_idx + j])
        if (cur_ts - prev_ts).total_seconds() != 60.0:
            return False
    return True


def _ratio_at_minute_for_wing(
    minute: pd.Timestamp,
    wing_k: int,
    trade_date: pd.Timestamp,
    minute_groups: dict,
    pred_rv_by_minute: dict,
    vol_row_by_minute: dict,
) -> float:
    ts = pd.Timestamp(minute)
    pred_rv = pred_rv_by_minute.get(ts)
    vol_row = vol_row_by_minute.get(ts)
    if vol_row is None or pred_rv is None or not np.isfinite(pred_rv):
        return float("nan")
    mdf = minute_groups.get(minute)
    if mdf is None or mdf.empty:
        return float("nan")
    near_exp = core.select_active_near_expiry(mdf, trade_date)
    if near_exp is None:
        return float("nan")
    return rv_iv_ratio_ann(vol_row, pred_rv, wing_k, minute_df=mdf, near_expiry=near_exp)


def consecutive_ratio_streak_ok(
    entry_idx: int,
    wing_k: int,
    trade_date: pd.Timestamp,
    minutes_sorted: list[pd.Timestamp],
    minute_groups: dict,
    pred_rv_by_minute: dict,
    vol_row_by_minute: dict,
    ratio_max: float,
    streak_len: int = CONSECUTIVE_RATIO_MINS,
) -> tuple[bool, list[float], pd.Timestamp | None]:
    """True if the streak_len bars ending at entry_idx are consecutive and ratio <= max."""
    streak_len = max(1, int(streak_len))
    start_idx = entry_idx - streak_len + 1
    if start_idx < 0:
        return False, [], None
    if not _minutes_are_consecutive(minutes_sorted, start_idx, streak_len):
        return False, [], None

    ratios: list[float] = []
    for j in range(streak_len):
        idx = start_idx + j
        minute = minutes_sorted[idx]
        ratio = _ratio_at_minute_for_wing(
            minute, wing_k, trade_date, minute_groups,
            pred_rv_by_minute, vol_row_by_minute,
        )
        if not np.isfinite(ratio) or ratio > ratio_max:
            return False, ratios, None
        ratios.append(float(ratio))

    streak_start = pd.Timestamp(minutes_sorted[start_idx])
    return True, ratios, streak_start


def simulate_rv_strangle_streak_day(
    day_df: pd.DataFrame,
    pred_rv_by_minute: dict[pd.Timestamp, float],
    vol_row_by_minute: dict[pd.Timestamp, pd.Series],
    wing_k: int | None,
    dynamic_wing: bool,
    min_wing_k: int = STRANGLE_WING_MIN,
    wing_pick: str = STRANGLE_WING_PICK,
    ratio_max: float | None = None,
    wing_max: int | None = None,
    streak_len: int = CONSECUTIVE_RATIO_MINS,
) -> dict | None:
    """Same as rv_strangle_sim day sim, but entry requires N consecutive minutes below ratio_max."""
    _ratio_max = RV_IV_RATIO_MAX if ratio_max is None else float(ratio_max)
    _streak = max(1, int(streak_len))
    if day_df.empty:
        return None
    minutes_sorted, minute_groups, price_lookups, entry_indices = build_day_context(day_df)
    if not entry_indices:
        return None
    trade_date = pd.Timestamp(minutes_sorted[0]).normalize()
    min_k = max(0, int(min_wing_k))

    for entry_idx in entry_indices:
        if entry_idx < _streak - 1:
            continue

        minute = minutes_sorted[entry_idx]
        ts = pd.Timestamp(minute)
        pred_rv = pred_rv_by_minute.get(ts)
        vol_row = vol_row_by_minute.get(ts)
        if vol_row is None or pred_rv is None or not np.isfinite(pred_rv):
            continue
        mdf = minute_groups[minute]
        near_exp = core.select_active_near_expiry(mdf, trade_date)
        if near_exp is None:
            continue
        tte_days = float(
            mdf.loc[mdf["_exp_norm"] == near_exp, "TTE_Minutes"].min() / (24.0 * 60.0)
        )
        if not np.isfinite(tte_days) or tte_days > MAX_ACTIVE_EXPIRY_DTE_DAYS:
            continue

        if dynamic_wing:
            k, ratio_at_k, _ = select_wing_offset(
                vol_row, pred_rv, ratio_max=_ratio_max, min_wing_k=min_k,
                wing_pick=wing_pick, wing_max=wing_max,
                minute_df=mdf, near_expiry=near_exp,
            )
        else:
            k = wing_k
            ratio_at_k = rv_iv_ratio_ann(
                vol_row, pred_rv, int(k), minute_df=mdf, near_expiry=near_exp
            ) if k is not None else float("nan")

        if k is None or k < min_k:
            continue

        ok, streak_ratios, streak_start = consecutive_ratio_streak_ok(
            entry_idx, k, trade_date, minutes_sorted, minute_groups,
            pred_rv_by_minute, vol_row_by_minute, _ratio_max, streak_len=_streak,
        )
        if not ok:
            continue

        picked = core._pick_strangle_legs(mdf, -k, k, near_exp)
        if picked is None:
            continue
        pe_row, ce_row, expiry = picked
        ok_liq, _ = core._legs_liquid(pe_row, ce_row)
        if not ok_liq:
            continue

        legs = core._legs_from_rows(pe_row, ce_row)
        _, credit_per_lot = core._sim_pack(legs, num_lots=1)
        if credit_per_lot < rv.MIN_ENTRY_CREDIT_RUPEES:
            continue
        num_lots = core.num_lots_from_allocation(credit_per_lot)
        if num_lots <= 0:
            continue
        sim_items, credit = core._sim_pack(legs, num_lots=num_lots)
        sim = core.simulate_strangle_from_entry(
            entry_idx, sim_items, credit, num_lots, minutes_sorted, price_lookups
        )
        if sim is None:
            continue
        wiv = wing_iv_at_wing(vol_row, k, minute_df=mdf, near_expiry=near_exp)
        return {
            "trade_date": trade_date.date(),
            "entry_datetime": ts,
            "streak_start_datetime": streak_start,
            "consecutive_ratio_mins": _streak,
            "streak_ratios": streak_ratios,
            "streak_ratio_max": float(max(streak_ratios)) if streak_ratios else float("nan"),
            "streak_ratio_min": float(min(streak_ratios)) if streak_ratios else float("nan"),
            "wing_k": k,
            "wing_pick": wing_pick if dynamic_wing else "fixed",
            "min_wing_k": min_k,
            "pe_offset": -k,
            "ce_offset": k,
            "num_lots": int(num_lots),
            "credit_per_lot_rupees": float(credit_per_lot),
            "pred_q90_rv": float(pred_rv),
            "pred_q90_ann": pred_rv_ann(vol_row, pred_rv),
            "wing_iv": wiv,
            "rv_iv_ratio_ann": float(ratio_at_k),
            "actual_rv": float(vol_row.get(rv.TARGET_COL, np.nan)),
            "near_expiry_dte_days": tte_days,
            "selected_expiry": near_exp.date(),
            "entry_credit_rupees": float(credit),
            "trade_allocation": float(TRADE_ALLOCATION),
            "ExpiryDate": expiry,
            **sim,
        }
    return None


def run_rv_strangle_streak_backtest(
    features_dir: Path,
    scored_vol: pd.DataFrame,
    wing_k: int | None,
    dynamic_wing: bool,
    label: str,
    min_wing_k: int = STRANGLE_WING_MIN,
    wing_pick: str = STRANGLE_WING_PICK,
    ratio_max: float | None = None,
    wing_max: int | None = None,
    streak_len: int = CONSECUTIVE_RATIO_MINS,
    initial_capital: float = INITIAL_CAPITAL,
) -> pd.DataFrame:
    min_k = max(0, int(min_wing_k))
    pred_rv_by_minute: dict[pd.Timestamp, float] = {}
    vol_row_by_minute: dict[pd.Timestamp, pd.Series] = {}
    for _, row in scored_vol.iterrows():
        ts = pd.Timestamp(row["Datetime"])
        pred_rv_by_minute[ts] = float(row["pred_q90"])
        vol_row_by_minute[ts] = row

    capital = float(initial_capital)
    rows: list[dict] = []
    for trade_date in sorted(scored_vol["Datetime"].dt.normalize().unique()):
        day_opts = load_option_day(features_dir, pd.Timestamp(trade_date))
        if day_opts.empty:
            continue
        res = simulate_rv_strangle_streak_day(
            day_opts, pred_rv_by_minute, vol_row_by_minute, wing_k, dynamic_wing,
            min_wing_k=min_k, wing_pick=wing_pick, ratio_max=ratio_max, wing_max=wing_max,
            streak_len=streak_len,
        )
        if res is None:
            rows.append({
                "trade_date": pd.Timestamp(trade_date).date(),
                "strategy": label,
                "min_wing_k": min_k,
                "traded": False,
                "capital_before": capital,
                "capital_after": capital,
            })
            continue
        net = float(res["net_pnl_rupees"])
        row_out = {
            "strategy": label,
            "min_wing_k": min_k,
            "traded": True,
            "capital_before": capital,
            "capital_after": capital + net,
            "net_pnl_rupees": net,
            **res,
        }
        rows.append(row_out)
        capital += net
    return pd.DataFrame(rows)


def config_summary(
    streak_len: int = CONSECUTIVE_RATIO_MINS,
    ratio_max: float | None = None,
) -> str:
    _ratio = RV_IV_RATIO_MAX if ratio_max is None else float(ratio_max)
    return (
        f"Streak entry: {streak_len} consecutive 1m bars, ann RV/IV <= {_ratio:.2f} "
        f"(wing k fixed at entry minute for streak check)\n"
        + rv.config_summary()
    )
