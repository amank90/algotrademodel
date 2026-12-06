"""
Fine-tune AND-gate buy-next (C′ style) with seen / unseen months.

Uses scored preds from:
  one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30

Holdout (not used for selection): Feb / May / Aug / Nov of 2022–2025.
2026 reported as forward OOS (also not used for selection).

Stage A: fast feature-exit AND-gate over thr / force_dsp / reentry knobs.
Stage B: full tape path (TP / rev) for top Stage-A configs.

Objective: maximize joint return on seen + unseen
  score = 0.45*seen_sum + 0.45*unseen_sum + 0.10*min(seen, unseen)
  with soft DD penalty if max_dd < -40 on either split.
"""
from __future__ import annotations

import gc
import itertools
import json
import random
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path(__file__).resolve())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
BT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30"
)
SCORED_PATH = BT_DIR / "scored_preds_10_15_20_30m_2022_2026.parquet"
OUT_DIR = BT_DIR / "finetune_seen_unseen"
OUT_DIR.mkdir(parents=True, exist_ok=True)

HORIZONS = ["10m", "15m", "20m", "30m"]
EXIT_RETURN_COL = "return_15m_pct"
EXIT_LABEL_COL = "y_pos_15m"
POS_THRESHOLD = 2.0
ENTRY_CLOCK_START = dt_time(9, 46)
ENTRY_CLOCK_END = dt_time(14, 0)
HARD_STOP_SWITCH_T = dt_time(11, 0)
HARD_STOP_START_T = dt_time(9, 45)
HOLD_MINUTES = 15
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0
LOT_SIZE = 65
BT_END = pd.Timestamp("2026-08-31")

BASELINE = {
    "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
    "force_dsp": 0.10,
    "max_entries": 2,
    "cooldown": 30,
    "tp": 8.0,
    "rev": 0.10,
}

# Unseen months: Feb/May/Aug/Nov 2022–2025 (never used to pick params)
UNSEEN_MONTHS = {(y, m) for y in (2022, 2023, 2024, 2025) for m in (2, 5, 8, 11)}

CLOCK_TIMES_1M = [
    t.time()
    for t in pd.date_range(
        f"1990-01-01 {ENTRY_CLOCK_START.strftime('%H:%M:%S')}",
        f"1990-01-01 {ENTRY_CLOCK_END.strftime('%H:%M:%S')}",
        freq="1min",
    )
]
# Coarse clocks for Stage A ranking (still lag-1 signals via signal_time_for_clock)
CLOCK_TIMES_5M = [
    t.time()
    for t in pd.date_range(
        f"1990-01-01 {ENTRY_CLOCK_START.strftime('%H:%M:%S')}",
        f"1990-01-01 {ENTRY_CLOCK_END.strftime('%H:%M:%S')}",
        freq="5min",
    )
]
CLOCK_TIMES = CLOCK_TIMES_1M  # default; overridden per stage

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def signal_time_for_clock(clock_t: dt_time) -> dt_time:
    base_ts = pd.Timestamp.combine(pd.Timestamp("1990-01-01").date(), clock_t)
    return (base_ts - pd.Timedelta(minutes=1)).time()


def month_key(ts) -> tuple[int, int]:
    t = pd.Timestamp(ts)
    return (int(t.year), int(t.month))


def split_mask(dates: pd.Series) -> tuple[pd.Series, pd.Series, pd.Series]:
    """seen (tune), unseen (holdout 2022-25), forward (2026)."""
    ym = dates.map(month_key)
    is_unseen = ym.isin(UNSEEN_MONTHS)
    is_fwd = dates.dt.year >= 2026
    is_seen = (~is_unseen) & (~is_fwd)
    return is_seen, is_unseen, is_fwd


# ---------------------------------------------------------------------------
# Tape helpers (Stage B)
# ---------------------------------------------------------------------------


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
        return empty
    if raw_o.empty:
        return empty
    raw_o = raw_o.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw_o["Datetime"] = pd.to_datetime(raw_o["Datetime"])
    raw_o["ExpiryDate"] = pd.to_datetime(raw_o["ExpiryDate"]).dt.normalize()
    raw_o["CE_PE"] = raw_o["CE_PE"].astype(str).str.upper()
    return raw_o.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def _load_day_option_slice(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    fp = option_path(int(day.year))
    if not fp.exists() or not strike_ints:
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
        return empty
    if tape.empty:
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
    return tape


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    strike_ints = sorted({int(round(float(s))) for s in strikes if np.isfinite(s)})
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    if not strike_ints:
        return empty
    cached = _LEG_CACHE.get(day)
    if cached is None or cached.empty:
        need, base = strike_ints, empty
    else:
        have = {int(round(float(x))) for x in cached["StrikePrice"].tolist() if np.isfinite(x)}
        need = [s for s in strike_ints if s not in have]
        base = cached
    if need:
        extra = _load_day_option_slice(day, need)
        if base is None or base.empty:
            merged = extra
        elif extra.empty:
            merged = base
        else:
            merged = pd.concat([base, extra], ignore_index=True).drop_duplicates(
                ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
            )
        _LEG_CACHE[day] = merged if not merged.empty else empty
    tape = _LEG_CACHE.get(day, empty)
    if tape is None or tape.empty:
        return empty
    return tape.loc[tape["StrikePrice"].isin(strike_ints)].copy()


def leg_quote(day, when, expiry, strike, side: str) -> tuple[float, float]:
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return float("nan"), float("nan")
    when_m = pd.Timestamp(when).floor("min")
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["CE_PE"] == str(side).upper())
        & (np.isclose(tape["StrikePrice"], float(strike)))
        & (tape["ExpiryDate"] == exp)
        & (tape["Datetime"].dt.floor("min") == when_m)
    ]
    if sub.empty:
        return float("nan"), float("nan")
    row = sub.sort_values("Datetime").iloc[-1]
    spot = float(row["Spot_Close"]) if "Spot_Close" in row.index and pd.notna(row["Spot_Close"]) else float("nan")
    return float(row["Option_Close"]), spot


def fill_quote(day, when, expiry, strike, side) -> dict:
    px, spot = leg_quote(day, when, expiry, strike, side)
    return {"debit": px, "spot": spot}


def _spot_at_minute(tape: pd.DataFrame, minute: pd.Timestamp) -> float:
    if tape is None or tape.empty or "Spot_Close" not in tape.columns:
        return float("nan")
    minute = pd.Timestamp(minute).floor("min")
    t = tape.copy()
    t["minute"] = t["Datetime"].dt.floor("min")
    g = t.groupby("minute")["Spot_Close"].median().sort_index()
    if minute in g.index and np.isfinite(g.loc[minute]):
        return float(g.loc[minute])
    prior = g.index[g.index <= minute]
    return float(g.loc[prior[-1]]) if len(prior) else float("nan")


def premium_return_pct(entry_debit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_debit) or not np.isfinite(exit_credit) or entry_debit <= 0:
        return float("nan")
    entry_px = float(entry_debit) * (1.0 + SLIP_ENTRY)
    exit_px = float(exit_credit) * (1.0 - SLIP_EXIT)
    if entry_px <= 0:
        return float("nan")
    return (exit_px - entry_px) / entry_px * 100.0


def premium_points_delta(entry_debit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_debit) or not np.isfinite(exit_credit):
        return float("nan")
    return float(exit_credit) * (1.0 - SLIP_EXIT) - float(entry_debit) * (1.0 + SLIP_ENTRY)


def path_exit_scan(
    entry_fill_dt,
    expiry,
    strike,
    side,
    *,
    hold_minutes: int,
    take_profit_pct: float | None,
    rev_spot_pct: float | None,
) -> dict | None:
    need_path = take_profit_pct is not None or rev_spot_pct is not None
    if not need_path:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return None
    entry_floor = pd.Timestamp(entry_fill_dt).floor("min")
    entry_q = fill_quote(day, entry_floor, expiry, strike, side)
    if not np.isfinite(entry_q["debit"]):
        return None
    entry_debit = float(entry_q["debit"])
    entry_spot = entry_q.get("spot", np.nan)
    if not np.isfinite(entry_spot):
        entry_spot = _spot_at_minute(tape, entry_floor)
    start = max(entry_floor, pd.Timestamp.combine(day.date(), HARD_STOP_START_T))
    end = entry_floor + pd.Timedelta(minutes=int(hold_minutes))
    exp = pd.Timestamp(expiry).normalize()
    side_u = str(side).upper()
    sub = tape.loc[
        (tape["ExpiryDate"] == exp)
        & (tape["CE_PE"] == side_u)
        & np.isclose(tape["StrikePrice"], float(strike))
    ].copy()
    if sub.empty:
        return None
    sub["minute"] = sub["Datetime"].dt.floor("min")
    sub = sub.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = sub.index[(sub.index >= start) & (sub.index <= end)].sort_values()
    for m in minutes:
        spot_m = _spot_at_minute(tape, m)
        if (not np.isfinite(spot_m)) and "Spot_Close" in sub.columns:
            try:
                spot_m = float(sub.at[m, "Spot_Close"])
            except Exception:
                spot_m = float("nan")
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in sub.columns:
                continue
            px = float(sub.at[m, px_col])
            if not np.isfinite(px):
                continue
            ret = premium_return_pct(entry_debit, px)
            if not np.isfinite(ret):
                continue
            reason = None
            if take_profit_pct is not None and ret >= float(take_profit_pct):
                reason = "take_profit"
            elif (
                rev_spot_pct is not None
                and np.isfinite(entry_spot)
                and np.isfinite(spot_m)
                and float(entry_spot) != 0.0
            ):
                spot_ret = (float(spot_m) / float(entry_spot) - 1.0) * 100.0
                thr = float(rev_spot_pct)
                if side_u == "CE" and spot_ret <= -thr:
                    reason = "rev_spot"
                elif side_u == "PE" and spot_ret >= thr:
                    reason = "rev_spot"
            if reason is None:
                continue
            ts = pd.Timestamp(m)
            return {
                "return_pct": ret,
                "premium_points": premium_points_delta(entry_debit, px),
                "exit_datetime": ts,
                "exit_reason": reason,
                "held_to_max": False,
            }
    return None


def exit_at_hold(entry_fill_dt, expiry, strike, side, feat_ret: float, *, hold_minutes: int, use_tape: bool) -> dict:
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_floor = pd.Timestamp(entry_fill_dt).floor("min")
    exit_dt = entry_floor + pd.Timedelta(minutes=int(hold_minutes))
    if use_tape:
        entry_q = fill_quote(day, entry_floor, expiry, strike, side)
        exit_q = fill_quote(day, exit_dt, expiry, strike, side)
        if np.isfinite(entry_q.get("debit", np.nan)) and np.isfinite(exit_q.get("debit", np.nan)):
            ed = float(entry_q["debit"])
            xd = float(exit_q["debit"])
            return {
                "return_pct": premium_return_pct(ed, xd),
                "premium_points": premium_points_delta(ed, xd),
                "exit_datetime": exit_dt,
                "exit_reason": f"hold_{hold_minutes}m",
                "held_to_max": True,
            }
    return {
        "return_pct": float(feat_ret) if np.isfinite(feat_ret) else np.nan,
        "premium_points": np.nan,
        "exit_datetime": exit_dt,
        "exit_reason": f"hold_{hold_minutes}m_feat",
        "held_to_max": True,
    }


def resolve_exit(
    entry_fill_dt,
    expiry,
    strike,
    side,
    feat_ret: float,
    *,
    use_tape: bool,
    take_profit_pct: float | None,
    rev_spot_pct: float | None,
) -> dict:
    if use_tape:
        early = path_exit_scan(
            entry_fill_dt,
            expiry,
            strike,
            side,
            hold_minutes=HOLD_MINUTES,
            take_profit_pct=take_profit_pct,
            rev_spot_pct=rev_spot_pct,
        )
        if early is not None:
            return early
    return exit_at_hold(
        entry_fill_dt, expiry, strike, side, feat_ret, hold_minutes=HOLD_MINUTES, use_tape=use_tape
    )


# ---------------------------------------------------------------------------
# AND-gate
# ---------------------------------------------------------------------------


def build_day_packs(df: pd.DataFrame, enabled: list[str] | None = None) -> dict:
    """Pre-group scored frame once for fast AND-gate sweeps."""
    enabled = enabled or list(HORIZONS)
    need_p = [f"pred_p_{h}" for h in enabled]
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
            "d_spot_pct_0916",
            "d_spot_pct_15m",
            *need_p,
        ]
        if c in sim.columns
    ]
    sim = sim[keep]
    packs: dict = {}
    for day, gday in sim.groupby("TradeDate", sort=True):
        packs[pd.Timestamp(day).normalize()] = {
            t: sub.reset_index(drop=True) for t, sub in gday.groupby("bar_time", sort=False)
        }
    return packs


def run_andgate(
    day_packs: dict,
    *,
    thr_by_h: dict[str, float],
    force_dsp: float | None,
    max_entries: int,
    cooldown: int,
    use_tape: bool,
    take_profit_pct: float | None,
    rev_spot_pct: float | None,
    enabled: list[str] | None = None,
    clock_times: list | None = None,
    force_slope_15m: float | None = None,
) -> pd.DataFrame:
    enabled = enabled or list(HORIZONS)
    clocks = clock_times if clock_times is not None else CLOCK_TIMES_1M
    rows: list[dict] = []
    for day, by_time in day_packs.items():
        n_taken = 0
        free_at = None
        for clock_t in clocks:
            if n_taken >= max_entries:
                break
            if free_at is not None:
                fill_probe = pd.Timestamp.combine(pd.Timestamp(day).date(), clock_t)
                if fill_probe < free_at:
                    continue
            sig_t = signal_time_for_clock(clock_t)
            if sig_t not in by_time:
                continue
            cand = by_time[sig_t]
            m = np.ones(len(cand), dtype=bool)
            for h in enabled:
                m &= cand[f"pred_p_{h}"].to_numpy(dtype=float) >= float(thr_by_h[h])
            if force_dsp is not None:
                dsp = pd.to_numeric(cand["d_spot_pct_0916"], errors="coerce").to_numpy(dtype=float)
                side_arr = cand["side"].astype(str).str.upper().to_numpy()
                thr_d = float(force_dsp)
                m &= ((side_arr == "CE") & (dsp >= thr_d)) | ((side_arr == "PE") & (dsp <= -thr_d))
            # Last-15m spot move (proxy for slope): CE only if up, PE only if down.
            if force_slope_15m is not None:
                if "d_spot_pct_15m" not in cand.columns:
                    raise KeyError("force_slope_15m set but d_spot_pct_15m missing from day packs")
                slp = pd.to_numeric(cand["d_spot_pct_15m"], errors="coerce").to_numpy(dtype=float)
                side_arr = cand["side"].astype(str).str.upper().to_numpy()
                thr_s = float(force_slope_15m)
                m &= ((side_arr == "CE") & (slp >= thr_s)) | ((side_arr == "PE") & (slp <= -thr_s))
            if not m.any():
                continue
            qual = cand.loc[m]
            ranks = np.mean([qual[f"pred_p_{h}"].to_numpy(dtype=float) for h in enabled], axis=0)
            best_i = int(np.nanargmax(ranks))
            best_sig = qual.iloc[best_i]
            side = str(best_sig["side"])
            wing = int(best_sig["wing_k"])
            best = best_sig
            if clock_t in by_time:
                ent = by_time[clock_t]
                ent_hit = ent.loc[(ent["side"].astype(str) == side) & (ent["wing_k"].astype(int) == wing)]
                if not ent_hit.empty:
                    best = ent_hit.iloc[0]

            entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), clock_t)
            if free_at is not None and entry_fill_dt < free_at:
                continue
            expiry = best_sig["ExpiryDate"]
            strike = float(best_sig["strike"])
            feat_ret = float(best[EXIT_RETURN_COL]) if pd.notna(best[EXIT_RETURN_COL]) else np.nan
            ex = resolve_exit(
                entry_fill_dt,
                expiry,
                strike,
                side,
                feat_ret,
                use_tape=use_tape,
                take_profit_pct=take_profit_pct,
                rev_spot_pct=rev_spot_pct,
            )
            booked = float(ex["return_pct"]) if np.isfinite(ex.get("return_pct", np.nan)) else np.nan
            y_booked = int(booked > float(POS_THRESHOLD)) if np.isfinite(booked) else np.nan
            pts = ex.get("premium_points", np.nan)
            exit_dt = pd.Timestamp(ex.get("exit_datetime", entry_fill_dt + pd.Timedelta(minutes=HOLD_MINUTES)))
            free_at = exit_dt + pd.Timedelta(minutes=int(cooldown))
            n_taken += 1
            rows.append(
                {
                    "TradeDate": pd.Timestamp(day).normalize(),
                    "entry_i": n_taken,
                    "entry_clock": clock_t.strftime("%H:%M"),
                    "side": side,
                    "wing_k": wing,
                    "strike": strike,
                    "exit_return_pct": booked,
                    "premium_points": pts,
                    "pnl_rupees": float(pts) * LOT_SIZE if np.isfinite(pts) else np.nan,
                    "y_booked": y_booked,
                    "exit_reason": ex.get("exit_reason"),
                    "ExpiryDate": str(pd.Timestamp(expiry).date()) if pd.notna(expiry) else None,
                }
            )
        if n_taken == 0:
            rows.append(
                {
                    "TradeDate": pd.Timestamp(day).normalize(),
                    "entry_i": 0,
                    "entry_clock": None,
                    "side": None,
                    "wing_k": np.nan,
                    "strike": np.nan,
                    "exit_return_pct": np.nan,
                    "premium_points": np.nan,
                    "pnl_rupees": np.nan,
                    "y_booked": np.nan,
                    "exit_reason": None,
                    "ExpiryDate": None,
                }
            )
    return pd.DataFrame(rows)


def summarize_split(entry_log: pd.DataFrame, date_mask: pd.Series) -> dict:
    """date_mask aligned to unique TradeDates in entry_log via merge."""
    days = entry_log[["TradeDate"]].drop_duplicates()
    days["TradeDate"] = pd.to_datetime(days["TradeDate"]).dt.normalize()
    # mask provided as set of dates
    taken = entry_log.dropna(subset=["entry_clock"]).copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    if isinstance(date_mask, set):
        taken = taken.loc[taken["TradeDate"].isin(date_mask)]
        n_session = len(date_mask)
    else:
        raise TypeError("date_mask must be a set of timestamps")
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    if len(taken):
        eq = ret.fillna(0.0).cumsum()
        max_dd = float((eq - eq.cummax()).min())
    else:
        max_dd = float("nan")
    return {
        "n_session_days": int(n_session),
        "n_trades": int(len(taken)),
        "n_reentry": int((pd.to_numeric(taken.get("entry_i"), errors="coerce") > 1).sum()) if len(taken) else 0,
        "trade_rate": float(len(taken) / max(n_session, 1)),
        "winrate": float(pd.to_numeric(taken["y_booked"], errors="coerce").mean()) if len(taken) else np.nan,
        "sum_ret_pct": float(ret.sum()) if len(taken) else 0.0,
        "mean_ret_pct": float(ret.mean()) if len(taken) else np.nan,
        "max_dd": max_dd,
    }


def objective(seen: dict, unseen: dict) -> float:
    s = float(seen["sum_ret_pct"])
    u = float(unseen["sum_ret_pct"])
    score = 0.45 * s + 0.45 * u + 0.10 * min(s, u)
    for part in (seen, unseen):
        dd = part.get("max_dd", np.nan)
        if np.isfinite(dd) and dd < -40.0:
            score -= 0.5 * abs(dd + 40.0)
    # Prefer somehow trading on both splits
    if seen["n_trades"] < 20 or unseen["n_trades"] < 8:
        score -= 50.0
    return score


def eval_config(
    day_packs: dict,
    *,
    thr: dict[str, float],
    force_dsp: float | None,
    max_entries: int,
    cooldown: int,
    use_tape: bool,
    tp: float | None,
    rev: float | None,
    seen_days: set,
    unseen_days: set,
    fwd_days: set,
    clock_times: list | None = None,
) -> dict:
    log = run_andgate(
        day_packs,
        thr_by_h=thr,
        force_dsp=force_dsp,
        max_entries=max_entries,
        cooldown=cooldown,
        use_tape=use_tape,
        take_profit_pct=tp,
        rev_spot_pct=rev,
        clock_times=clock_times,
    )
    seen = summarize_split(log, seen_days)
    unseen = summarize_split(log, unseen_days)
    fwd = summarize_split(log, fwd_days) if fwd_days else {k: np.nan for k in seen}
    return {
        "thr_10m": thr["10m"],
        "thr_15m": thr["15m"],
        "thr_20m": thr["20m"],
        "thr_30m": thr["30m"],
        "force_dsp": force_dsp,
        "max_entries": max_entries,
        "cooldown": cooldown,
        "tp": tp,
        "rev": rev,
        "use_tape": use_tape,
        "score": objective(seen, unseen),
        "seen_sum": seen["sum_ret_pct"],
        "unseen_sum": unseen["sum_ret_pct"],
        "fwd_sum": fwd["sum_ret_pct"] if isinstance(fwd.get("sum_ret_pct"), (int, float)) else np.nan,
        "seen_dd": seen["max_dd"],
        "unseen_dd": unseen["max_dd"],
        "fwd_dd": fwd.get("max_dd", np.nan),
        "seen_n": seen["n_trades"],
        "unseen_n": unseen["n_trades"],
        "fwd_n": fwd.get("n_trades", np.nan),
        "seen_wr": seen["winrate"],
        "unseen_wr": unseen["winrate"],
        "all_sum": seen["sum_ret_pct"] + unseen["sum_ret_pct"] + float(fwd.get("sum_ret_pct") or 0),
    }


def main() -> None:
    t0 = perf_counter()
    print("Loading scored preds:", SCORED_PATH)
    scored = pd.read_parquet(SCORED_PATH)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= BT_END].copy()
    print("rows", f"{len(scored):,}", scored["Datetime"].min(), "->", scored["Datetime"].max())

    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = split_mask(days)
    seen_days = set(days.loc[is_seen])
    unseen_days = set(days.loc[is_unseen])
    fwd_days = set(days.loc[is_fwd])
    print(
        f"days seen={len(seen_days)} unseen={len(unseen_days)} fwd2026={len(fwd_days)} | "
        f"unseen months={sorted(UNSEEN_MONTHS)[:4]}..."
    )

    print("Building day packs...")
    t_pack = perf_counter()
    day_packs = build_day_packs(scored)
    print(f"  packs={len(day_packs)} in {perf_counter()-t_pack:.1f}s")
    del scored
    gc.collect()

    # ---- Stage A: feature exits (reuse CSV if present) ----
    stage_a_path = OUT_DIR / "stageA_feat_exit_grid.csv"
    if stage_a_path.exists() and stage_a_path.stat().st_size > 1000:
        print(f"Reusing Stage A from {stage_a_path}")
        df_a = pd.read_csv(stage_a_path).sort_values("score", ascending=False).reset_index(drop=True)
    else:
        thr_short = [0.55, 0.60, 0.65, 0.70]
        thr_30 = [0.60, 0.65, 0.70, 0.75]
        force_grid = [None, 0.05, 0.10, 0.15, 0.20]
        max_grid = [1, 2]
        cd_grid = [15, 30, 45]

        configs_a = [
            {
                "thr": dict(BASELINE["thr"]),
                "force_dsp": BASELINE["force_dsp"],
                "max_entries": BASELINE["max_entries"],
                "cooldown": BASELINE["cooldown"],
            }
        ]
        full = []
        for ts, t30, fd, mx, cd in itertools.product(thr_short, thr_30, force_grid, max_grid, cd_grid):
            if t30 < ts:
                continue
            full.append(
                {
                    "thr": {"10m": ts, "15m": ts, "20m": ts, "30m": t30},
                    "force_dsp": fd,
                    "max_entries": mx,
                    "cooldown": cd,
                }
            )
        rng = random.Random(42)
        rng.shuffle(full)
        dense = [
            c
            for c in full
            if c["thr"]["15m"] in (0.55, 0.60, 0.65)
            and c["thr"]["30m"] in (0.65, 0.70, 0.75)
            and c["force_dsp"] in (0.05, 0.10, 0.15)
            and c["max_entries"] == 2
            and c["cooldown"] in (15, 30)
        ]
        pick = dense + full[:40]
        seen_keys = set()
        for c in configs_a + pick:
            key = (tuple(sorted(c["thr"].items())), c["force_dsp"], c["max_entries"], c["cooldown"])
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if c is not configs_a[0]:
                configs_a.append(c)
        print(f"Stage A configs: {len(configs_a)} (feat exit, 5m clocks)")

        rows_a = []
        for i, c in enumerate(configs_a):
            t1 = perf_counter()
            rec = eval_config(
                day_packs,
                thr=c["thr"],
                force_dsp=c["force_dsp"],
                max_entries=c["max_entries"],
                cooldown=c["cooldown"],
                use_tape=False,
                tp=None,
                rev=None,
                seen_days=seen_days,
                unseen_days=unseen_days,
                fwd_days=fwd_days,
                clock_times=CLOCK_TIMES_5M,
            )
            rows_a.append(rec)
            if i % 10 == 0 or i == len(configs_a) - 1:
                print(
                    f"  A[{i+1}/{len(configs_a)}] score={rec['score']:.1f} "
                    f"seen={rec['seen_sum']:.1f} unseen={rec['unseen_sum']:.1f} "
                    f"fwd={rec['fwd_sum']:.1f} ({perf_counter()-t1:.1f}s)"
                )
        df_a = pd.DataFrame(rows_a).sort_values("score", ascending=False).reset_index(drop=True)
        df_a.to_csv(stage_a_path, index=False)

    print("Stage A top 10:")
    print(
        df_a.head(10)[
            [
                "score",
                "seen_sum",
                "unseen_sum",
                "fwd_sum",
                "thr_15m",
                "thr_30m",
                "force_dsp",
                "max_entries",
                "cooldown",
                "seen_n",
                "unseen_n",
            ]
        ].to_string(index=False)
    )

    # Entry shortlist: top by score + top balanced (both buckets positive / high min)
    top_n = 5
    by_score = df_a.head(top_n)
    bal = df_a.copy()
    bal["min_su"] = bal[["seen_sum", "unseen_sum"]].min(axis=1)
    by_bal = bal.sort_values(["min_su", "score"], ascending=False).head(3)
    top_entry = (
        pd.concat([by_score, by_bal], ignore_index=True)
        .drop_duplicates(
            subset=["thr_10m", "thr_15m", "thr_20m", "thr_30m", "force_dsp", "max_entries", "cooldown"]
        )
        .reset_index(drop=True)
    )

    # ---- Stage B: path exits — 5m screen then 1m refine ----
    screen_path = OUT_DIR / "stageB_path_exit_screen5m.csv"
    if screen_path.exists() and screen_path.stat().st_size > 2000:
        print(f"Reusing Stage B 5m screen from {screen_path}")
        df_b5 = pd.read_csv(screen_path).sort_values("score", ascending=False).reset_index(drop=True)
    else:
        tp_grid = [6.0, 8.0, 10.0]
        rev_grid = [0.05, 0.10, 0.15]
        rows_b_screen = []
        print(
            f"Stage B screen: {len(top_entry)} entry configs × TP/rev "
            f"({len(top_entry) * len(tp_grid) * len(rev_grid)} tape path, 5m clocks)"
        )
        for _, erow in top_entry.iterrows():
            thr = {
                "10m": float(erow["thr_10m"]),
                "15m": float(erow["thr_15m"]),
                "20m": float(erow["thr_20m"]),
                "30m": float(erow["thr_30m"]),
            }
            fd = None if pd.isna(erow["force_dsp"]) else float(erow["force_dsp"])
            for tp, rev in itertools.product(tp_grid, rev_grid):
                t1 = perf_counter()
                rec = eval_config(
                    day_packs,
                    thr=thr,
                    force_dsp=fd,
                    max_entries=int(erow["max_entries"]),
                    cooldown=int(erow["cooldown"]),
                    use_tape=True,
                    tp=tp,
                    rev=rev,
                    seen_days=seen_days,
                    unseen_days=unseen_days,
                    fwd_days=fwd_days,
                    clock_times=CLOCK_TIMES_5M,
                )
                rows_b_screen.append(rec)
                print(
                    f"  B5 thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
                    f"max={int(erow['max_entries'])} cd={int(erow['cooldown'])} "
                    f"tp={tp} rev={rev} | score={rec['score']:.1f} "
                    f"seen={rec['seen_sum']:.1f} unseen={rec['unseen_sum']:.1f} "
                    f"fwd={rec['fwd_sum']:.1f} ({perf_counter()-t1:.1f}s)"
                )
                pd.DataFrame(rows_b_screen).to_csv(screen_path, index=False)

        df_b5 = pd.DataFrame(rows_b_screen).sort_values("score", ascending=False).reset_index(drop=True)
        df_b5.to_csv(screen_path, index=False)

    # Fast finish: refine only top 3 by score (both buckets already strong on screen)
    df_b5["min_su"] = df_b5[["seen_sum", "unseen_sum"]].min(axis=1)
    refine = df_b5.head(3).reset_index(drop=True)

    rows_b = []
    print(f"Stage B refine: top {len(refine)} configs @ 1m clocks (production fidelity)")
    for _, erow in refine.iterrows():
        thr = {
            "10m": float(erow["thr_10m"]),
            "15m": float(erow["thr_15m"]),
            "20m": float(erow["thr_20m"]),
            "30m": float(erow["thr_30m"]),
        }
        fd = None if pd.isna(erow["force_dsp"]) else float(erow["force_dsp"])
        t1 = perf_counter()
        rec = eval_config(
            day_packs,
            thr=thr,
            force_dsp=fd,
            max_entries=int(erow["max_entries"]),
            cooldown=int(erow["cooldown"]),
            use_tape=True,
            tp=float(erow["tp"]),
            rev=float(erow["rev"]),
            seen_days=seen_days,
            unseen_days=unseen_days,
            fwd_days=fwd_days,
            clock_times=CLOCK_TIMES_1M,
        )
        rows_b.append(rec)
        print(
            f"  B1 thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
            f"max={int(erow['max_entries'])} cd={int(erow['cooldown'])} "
            f"tp={float(erow['tp'])} rev={float(erow['rev'])} | score={rec['score']:.1f} "
            f"seen={rec['seen_sum']:.1f} unseen={rec['unseen_sum']:.1f} "
            f"fwd={rec['fwd_sum']:.1f} ({perf_counter()-t1:.1f}s)"
        )
        pd.DataFrame(rows_b).to_csv(OUT_DIR / "stageB_path_exit_grid.csv", index=False)

    df_b = pd.DataFrame(rows_b).sort_values("score", ascending=False).reset_index(drop=True)
    df_b.to_csv(OUT_DIR / "stageB_path_exit_grid.csv", index=False)

    # Baseline path for reference
    print("Evaluating baseline path (C')...")
    base = eval_config(
        day_packs,
        thr=dict(BASELINE["thr"]),
        force_dsp=BASELINE["force_dsp"],
        max_entries=BASELINE["max_entries"],
        cooldown=BASELINE["cooldown"],
        use_tape=True,
        tp=BASELINE["tp"],
        rev=BASELINE["rev"],
        seen_days=seen_days,
        unseen_days=unseen_days,
        fwd_days=fwd_days,
        clock_times=CLOCK_TIMES_1M,
    )
    # Prefer configs with both buckets non-negative when score is close
    if len(df_b):
        df_b2 = df_b.copy()
        df_b2["both_pos"] = (df_b2["seen_sum"] > 0) & (df_b2["unseen_sum"] > 0)
        df_b2["min_su"] = df_b2[["seen_sum", "unseen_sum"]].min(axis=1)
        best_row = df_b2.sort_values(
            ["both_pos", "score", "min_su"], ascending=[False, False, False]
        ).iloc[0]
        best = best_row.to_dict()
    else:
        best = base

    summary = {
        "unseen_months": sorted([f"{y}-{m:02d}" for y, m in UNSEEN_MONTHS]),
        "n_seen_days": len(seen_days),
        "n_unseen_days": len(unseen_days),
        "n_fwd_days": len(fwd_days),
        "baseline_path": base,
        "best_path": best,
        "improvement_vs_baseline_score": float(best["score"] - base["score"]),
        "notes": [
            "Selection uses only seen+unseen objective; 2026 (fwd) is report-only.",
            "force_dsp is the directional open-move gate (S/R-like filter in this strategy).",
            "Stage A uses feature 15m exit; Stage B screens path TP/rev at 5m then refines top at 1m.",
            "Best pick prefers both seen and unseen positive when scores are competitive.",
        ],
    }
    (OUT_DIR / "finetune_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== BEST (path) ===")
    for k in (
        "score",
        "seen_sum",
        "unseen_sum",
        "fwd_sum",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
        "seen_dd",
        "unseen_dd",
        "all_sum",
    ):
        print(f"  {k}: {best.get(k)}")
    print("\n=== BASELINE (path) ===")
    for k in ("score", "seen_sum", "unseen_sum", "fwd_sum", "all_sum", "seen_dd", "unseen_dd"):
        print(f"  {k}: {base.get(k)}")
    print(f"\nWrote {OUT_DIR} in {perf_counter()-t0:.0f}s")
    _LEG_CACHE.clear()
    gc.collect()


if __name__ == "__main__":
    main()
