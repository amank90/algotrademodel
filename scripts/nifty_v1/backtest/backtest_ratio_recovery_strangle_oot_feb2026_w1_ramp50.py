"""
OOT Week-1 short-strangle backtest: ratio entry + recovery exit.

Strategy
--------
1. Entry window fills **09:46 → 10:30** (inclusive).
   Strict **1-minute lag**: a fill at time T uses only features dated **T-1**
   (and earlier). Example: 09:46 fill → decide on 09:45 features.
2. At feature minute T-1, score nearest-expiry wings with dual-head models
   - pred_pnl = LightGBM return Q50 (median EOD return %)
   - pred_maxloss = LightGBM max-loss Q90
   - score = pred_pnl / pred_maxloss
   - pick wing with **max score** among candidates with **pred_pnl > 0**
     and wing_k in [wing_k_min, wing_k_max]
3. Chronological first opportunity in the fill window where that wing has
   live mids at T (same slippage as delta02).
4. While holding, each minute t (priority):
   - premium both-leg stop / return stop (if enabled)
   - if recovery_proba_cutoff is set: recovery score as of t-1;
     exit when pred_recovery_proba < cutoff
   - else EOD 15:15

``recovery_proba_cutoff=None`` disables the recovery model entirely (no load,
no scoring, no recovery exits).

Usage
-----
    python backtest_ratio_recovery_strangle_oot_feb2026_w1_ramp50.py --cutoff 0.30
    python backtest_ratio_recovery_strangle_oot_feb2026_w1_ramp50.py  # recovery off if default None
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

# Allow importing sibling backtest helpers when run as a script
_BACKTEST_DIR = Path(__file__).resolve().parent
if str(_BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKTEST_DIR))

from backtest_delta02_strangle_eod import (  # noqa: E402
    CAPITAL_BASE,
    LOT_SIZE,
    SESSION_END,
    SLIPPAGE_ENTRY_PCT,
    SLIPPAGE_EXIT_PCT,
    _entry_px_live,
    _exit_px_live,
    filter_nearest_expiry,
    load_option_day,
    price_at,
    return_pct_from_points,
    select_near_expiry,
    trading_dates_for_years,
)

REPO_DIR = Path(__file__).resolve().parents[4]
FEATURES_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
ENTRY_MODEL_GROUP = "strangle_eod_pnl_median_maxloss_q90_feb2026_w1_ramp50_oot"
RECOVERY_MODEL_GROUP = "strangle_recovery_underwater_binary_feb2026_w1_ramp50_oot"
ENTRY_MODEL_ROOT = REPO_DIR / "data" / "models" / "v1" / "nifty" / ENTRY_MODEL_GROUP
RECOVERY_MODEL_ROOT = REPO_DIR / "data" / "models" / "v1" / "nifty" / RECOVERY_MODEL_GROUP
COMBINE_DIR = FEATURES_DIR / "combine_data_strangle_eod_explainable_0930_1030"
RECOVERY_DIR = FEATURES_DIR / "combine_data_strangle_recovery_underwater_eod"
OUT_DIR = REPO_DIR / "data" / "backtest" / "v1" / "nifty" / "ratio_recovery_strangle_oot_feb2026_w1_ramp50"

# Calendar (matches training notebook)
# OOT W1 = Feb W1; train ends the Friday before
OOT_W1_MON = pd.Timestamp("2026-02-02")
OOT_W1_FRI = pd.Timestamp("2026-02-06")
OOT_W2_MON = pd.Timestamp("2026-02-09")
OOT_W2_FRI = pd.Timestamp("2026-02-13")
TRAIN_END = OOT_W1_MON - pd.Timedelta(days=3)  # 2026-01-30
TRAIN_START = TRAIN_END - pd.DateOffset(months=3)
FIT_FRAC = 0.70

DECISION_LAG_MIN = 1
FILL_ENTRY_START = dt_time(9, 46)   # earliest fill
FILL_ENTRY_END = dt_time(10, 30)    # latest fill
# Feature minutes used for entry decisions = fill − lag → 09:45 .. 10:29
FEATURE_ENTRY_START = (
    pd.Timestamp("2000-01-01 09:46:00") - pd.Timedelta(minutes=DECISION_LAG_MIN)
).time()
FEATURE_ENTRY_END = (
    pd.Timestamp("2000-01-01 10:30:00") - pd.Timedelta(minutes=DECISION_LAG_MIN)
).time()
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]

# ── Tunable exit knobs (override via run() / CLI / notebook) ──
DEFAULT_STOP_LOSS_PCT = 30.0       # both-leg mid rise vs entry mid (%); 0/None disables
DEFAULT_RETURN_STOP_PCT = 0.5      # exit if MTM return_pct <= -this; 0/None disables
DEFAULT_RECOVERY_PROBA_CUTOFF = None  # None → recovery exits OFF; else exit if proba < cutoff
DEFAULT_WING_K_MIN = 0               # inclusive; allow ATM-ish through wide
DEFAULT_WING_K_MAX = 10              # inclusive; typical combine grid is 0..10
DEFAULT_MIN_PRED_PNL = 0.0           # require pred_eod_return_q50 >= this (%); None → any pred>0

# Cutoff grid tuned on val (exit when proba < tau)
CUTOFF_GRID = np.round(np.arange(0.20, 0.71, 0.05), 2)


def latest_run_dir(root: Path) -> Path:
    runs = [p for p in root.iterdir() if p.is_dir() and p.name[:8].isdigit()]
    if not runs:
        raise FileNotFoundError(f"No model runs under {root}")
    return sorted(runs, key=lambda p: p.name)[-1]


def load_pickle(path: Path) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def cast_cats(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def predict_booster(art: dict, df: pd.DataFrame) -> np.ndarray:
    cols = list(art["features"])
    X = cast_cats(df.reindex(columns=cols).apply(pd.to_numeric, errors="coerce"))
    booster = art["model"]
    n_iter = getattr(booster, "best_iteration", None) or booster.num_trees()
    return booster.predict(X.to_numpy(dtype=float), num_iteration=int(n_iter))


def combine_path(year: int, quarter: int) -> Path:
    return COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_1m.parquet"


def recovery_path(year: int, quarter: int) -> Path:
    return RECOVERY_DIR / f"NIFTY_RECOVERY_UNDERWATER_{year}_Q{quarter}_5m.parquet"


def _quarters_covering(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[int, int]]:
    cur = pd.Timestamp(start).to_period("Q")
    last = pd.Timestamp(end).to_period("Q")
    out = []
    while cur <= last:
        out.append((int(cur.year), int(cur.quarter)))
        cur += 1
    return out


def load_combine_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for y, q in _quarters_covering(start, end):
        p = combine_path(y, q)
        if not p.is_file():
            print(f"  warn: missing combine {p.name}")
            continue
        df = pd.read_parquet(p)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
        day = df["Datetime"].dt.normalize()
        m = (day >= pd.Timestamp(start).normalize()) & (day <= pd.Timestamp(end).normalize())
        df = df.loc[m].copy()
        if "is_nearest_expiry" in df.columns:
            df = df.loc[pd.to_numeric(df["is_nearest_expiry"], errors="coerce").fillna(0) == 1]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_recovery_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    frames = []
    for y, q in _quarters_covering(start, end):
        p = recovery_path(y, q)
        if not p.is_file():
            print(f"  warn: missing recovery {p.name}")
            continue
        df = pd.read_parquet(p)
        # Feature builder uses entry_datetime; training/models join on Datetime
        if "Datetime" not in df.columns and "entry_datetime" in df.columns:
            df = df.rename(columns={"entry_datetime": "Datetime"})
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["monitor_datetime"] = pd.to_datetime(df["monitor_datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
        day = df["monitor_datetime"].dt.normalize()
        m = (day >= pd.Timestamp(start).normalize()) & (day <= pd.Timestamp(end).normalize())
        df = df.loc[m].copy()
        if "is_nearest_expiry" in df.columns:
            df = df.loc[pd.to_numeric(df["is_nearest_expiry"], errors="coerce").fillna(0) == 1]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def load_target_eod_range(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    """Official EOD return targets keyed by entry Datetime + strikes + expiry."""
    tgt_dir = FEATURES_DIR / "target_variable_strangle_pnl_eod_maxloss"
    frames = []
    for y, q in _quarters_covering(start, end):
        p = tgt_dir / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{y}_Q{q}_1m.parquet"
        if not p.is_file():
            continue
        df = pd.read_parquet(p)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"])
        day = df["Datetime"].dt.normalize()
        m = (day >= pd.Timestamp(start).normalize()) & (day <= pd.Timestamp(end).normalize())
        cols = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate", "eod_return_pct"]
        cols = [c for c in cols if c in df.columns]
        frames.append(df.loc[m, cols].copy())
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True).drop_duplicates(
        ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
    )


def score_entry_frame(df: pd.DataFrame, ret_art: dict, ml_art: dict) -> pd.DataFrame:
    out = df.copy()
    out["pred_eod_return_q50"] = predict_booster(ret_art, out)
    out["pred_max_loss_q90"] = predict_booster(ml_art, out)
    ml = out["pred_max_loss_q90"].astype(float)
    pnl = out["pred_eod_return_q50"].astype(float)
    out["pred_pnl_over_maxloss"] = np.where(np.abs(ml) > 1e-12, pnl / ml, np.nan)
    return out


def score_recovery_frame(df: pd.DataFrame, rec_art: dict) -> pd.DataFrame:
    out = df.copy()
    out["pred_recovery_proba"] = predict_booster(rec_art, out)
    return out


def filter_feature_entry_window(
    df: pd.DataFrame,
    *,
    start: dt_time = FEATURE_ENTRY_START,
    end: dt_time = FEATURE_ENTRY_END,
) -> pd.DataFrame:
    """Keep combine rows whose clock time is in the lagged feature window."""
    hhmm = df["Datetime"].dt.time
    return df.loc[(hhmm >= start) & (hhmm <= end)].copy()


def pick_max_ratio_wing(
    day_cands: pd.DataFrame,
    *,
    wing_k_min: float | None = DEFAULT_WING_K_MIN,
    wing_k_max: float | None = DEFAULT_WING_K_MAX,
    min_pred_pnl: float | None = DEFAULT_MIN_PRED_PNL,
) -> pd.Series | None:
    """Among eligible wings, pick max pred_pnl / pred_maxloss.

    Eligibility:
    - pred_eod_return_q50 finite
    - if min_pred_pnl is None: require pred > 0
      else: require pred >= min_pred_pnl
    - optional wing_k band
    """
    if day_cands.empty:
        return None
    pred = pd.to_numeric(day_cands["pred_eod_return_q50"], errors="coerce")
    ratio = pd.to_numeric(day_cands["pred_pnl_over_maxloss"], errors="coerce")
    if min_pred_pnl is None:
        ok_mask = (pred > 0) & np.isfinite(ratio)
    else:
        ok_mask = (pred >= float(min_pred_pnl)) & np.isfinite(ratio)
    ok = day_cands.loc[ok_mask].copy()
    if ok.empty:
        return None
    if "wing_k" in ok.columns and (wing_k_min is not None or wing_k_max is not None):
        wk = pd.to_numeric(ok["wing_k"], errors="coerce")
        if wing_k_min is not None:
            ok = ok.loc[wk >= float(wing_k_min)]
            wk = pd.to_numeric(ok["wing_k"], errors="coerce")
        if wing_k_max is not None and not ok.empty:
            ok = ok.loc[wk <= float(wing_k_max)]
    if ok.empty:
        return None
    return ok.loc[ok["pred_pnl_over_maxloss"].idxmax()]


def _time_in_fill_window(tm: pd.Timestamp) -> bool:
    t = tm.time()
    return t >= FILL_ENTRY_START and t <= FILL_ENTRY_END


def choose_lagged_entry_for_day(
    day_entry_scored: pd.DataFrame,
    day_opt: pd.DataFrame,
    trade_date: pd.Timestamp,
    *,
    wing_k_min: float | None = DEFAULT_WING_K_MIN,
    wing_k_max: float | None = DEFAULT_WING_K_MAX,
    min_pred_pnl: float | None = DEFAULT_MIN_PRED_PNL,
) -> tuple[pd.Series | None, pd.Timestamp | None, dict]:
    """
    Scan fill minutes 09:46→10:30. At fill T use only feature minute T-lag.
    Return (pick, fill_ts, fill_info) for the first minute with a valid wing+prices.
    """
    info = {"skip_reason": "no_entry_opportunity"}
    if day_entry_scored.empty or day_opt.empty:
        return None, None, info

    day_opt = day_opt.copy()
    if "_exp_norm" not in day_opt.columns:
        day_opt["_exp_norm"] = pd.to_datetime(day_opt["ExpiryDate"]).dt.normalize()

    trade_day = pd.Timestamp(trade_date).normalize()
    minutes = sorted(
        pd.Timestamp(m)
        for m in day_opt["Datetime"].unique()
        if pd.Timestamp(m).normalize() == trade_day and _time_in_fill_window(pd.Timestamp(m))
    )
    if not minutes:
        return None, None, {"skip_reason": "no_fill_window_minutes"}

    scored = day_entry_scored.copy()
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])

    for fill_ts in minutes:
        feat_ts = fill_ts - pd.Timedelta(minutes=DECISION_LAG_MIN)
        cands = scored.loc[scored["Datetime"] == feat_ts]
        pick = pick_max_ratio_wing(
            cands,
            wing_k_min=wing_k_min,
            wing_k_max=wing_k_max,
            min_pred_pnl=min_pred_pnl,
        )
        if pick is None:
            continue
        expiry = pd.Timestamp(pick["ExpiryDate"]).normalize()
        mdf = day_opt.loc[day_opt["Datetime"] == fill_ts]
        pe_mid = price_at(mdf, "PE", expiry, float(pick["pe_strike"]))
        ce_mid = price_at(mdf, "CE", expiry, float(pick["ce_strike"]))
        if not (np.isfinite(pe_mid) and np.isfinite(ce_mid)):
            continue
        spot = float(mdf["Spot_Close"].iloc[0]) if "Spot_Close" in mdf.columns else np.nan
        return pick, fill_ts, {
            "skip_reason": "",
            "feature_datetime": feat_ts,
            "fill_datetime": fill_ts,
            "pe_entry_mid": pe_mid,
            "ce_entry_mid": ce_mid,
            "spot_entry": spot,
            "decision_lag_min": DECISION_LAG_MIN,
            "wing_k_min": wing_k_min,
            "wing_k_max": wing_k_max,
            "min_pred_pnl": min_pred_pnl,
        }
    return None, None, info


def _entry_keys(row: pd.Series) -> tuple:
    return (
        pd.Timestamp(row["Datetime"]),
        float(row["pe_strike"]),
        float(row["ce_strike"]),
        pd.Timestamp(row["ExpiryDate"]).normalize(),
    )


def recovery_rows_for_entry(rec_scored: pd.DataFrame, pick: pd.Series) -> pd.DataFrame:
    if rec_scored is None or rec_scored.empty or "Datetime" not in rec_scored.columns:
        return pd.DataFrame()
    dt, pe, ce, exp = _entry_keys(pick)
    m = (
        (rec_scored["Datetime"] == dt)
        & (rec_scored["pe_strike"].astype(float) == pe)
        & (rec_scored["ce_strike"].astype(float) == ce)
        & (rec_scored["ExpiryDate"].dt.normalize() == exp)
    )
    return rec_scored.loc[m].sort_values("monitor_datetime").copy()


def latest_recovery_signal(
    rec_wing: pd.DataFrame,
    asof: pd.Timestamp,
) -> tuple[float, pd.Timestamp | None, float]:
    """Latest monitor with monitor_datetime <= asof → (proba, monitor_ts, return_pct_now)."""
    if rec_wing.empty:
        return float("nan"), None, float("nan")
    sub = rec_wing.loc[rec_wing["monitor_datetime"] <= asof]
    if sub.empty:
        return float("nan"), None, float("nan")
    r = sub.iloc[-1]
    return (
        float(r["pred_recovery_proba"]),
        pd.Timestamp(r["monitor_datetime"]),
        float(r.get("return_pct_now", np.nan)),
    )


def chronological_fit_val_days(days: np.ndarray) -> tuple[set, set]:
    days = np.array(sorted(pd.to_datetime(days).normalize().unique()))
    n_fit = max(1, int(np.floor(len(days) * FIT_FRAC)))
    return set(days[:n_fit]), set(days[n_fit:])


def tune_cutoff_on_val(
    entry_scored: pd.DataFrame,
    rec_scored: pd.DataFrame,
    val_days: set,
    grid: np.ndarray = CUTOFF_GRID,
    *,
    wing_k_min: float | None = DEFAULT_WING_K_MIN,
    wing_k_max: float | None = DEFAULT_WING_K_MAX,
    min_pred_pnl: float | None = DEFAULT_MIN_PRED_PNL,
) -> tuple[float, pd.DataFrame]:
    """
    Val picks = first lagged opportunity each val day (feature minute in window,
    same rules as live: max ratio with pred_pnl>0 at earliest feature minute that
    has a candidate — without requiring option fills for cutoff proxy).
    Then walk recovery monitors: exit at first proba < tau else eod_return_pct.
    """
    picks = []
    for d, g in entry_scored.groupby(entry_scored["Datetime"].dt.normalize()):
        if pd.Timestamp(d).normalize() not in val_days:
            continue
        times = sorted(pd.to_datetime(g["Datetime"]).unique())
        pick = None
        for feat_ts in times:
            if not (FEATURE_ENTRY_START <= pd.Timestamp(feat_ts).time() <= FEATURE_ENTRY_END):
                continue
            pick = pick_max_ratio_wing(
                g.loc[g["Datetime"] == feat_ts],
                wing_k_min=wing_k_min,
                wing_k_max=wing_k_max,
                min_pred_pnl=min_pred_pnl,
            )
            if pick is not None:
                break
        if pick is not None:
            picks.append(pick)
    if not picks:
        raise RuntimeError("No val-day ratio picks for cutoff tuning")

    rows = []
    for tau in grid:
        rets = []
        n_exit = 0
        for pick in picks:
            path = recovery_rows_for_entry(rec_scored, pick)
            eod = float(pick.get("eod_return_pct", np.nan))
            if not np.isfinite(eod) and not path.empty and "eod_return_pct" in path.columns:
                eod = float(path["eod_return_pct"].iloc[0])
            realized = eod if np.isfinite(eod) else 0.0
            for _, r in path.iterrows():
                if float(r["pred_recovery_proba"]) < float(tau):
                    realized = float(r["return_pct_now"])
                    n_exit += 1
                    break
            rets.append(realized)
        rows.append(
            {
                "cutoff": float(tau),
                "n_picks": len(picks),
                "n_exits": int(n_exit),
                "exit_rate": n_exit / max(1, len(picks)),
                "mean_proxy_return_pct": float(np.mean(rets)),
                "median_proxy_return_pct": float(np.median(rets)),
                "win_rate": float(np.mean(np.asarray(rets) > 0)),
            }
        )
    grid_df = pd.DataFrame(rows).sort_values(
        ["mean_proxy_return_pct", "median_proxy_return_pct"], ascending=False
    )
    best = float(grid_df.iloc[0]["cutoff"])
    return best, grid_df.reset_index(drop=True)


def simulate_day_ratio_recovery(
    day_df: pd.DataFrame,
    trade_date: pd.Timestamp,
    pick: pd.Series,
    rec_wing: pd.DataFrame,
    *,
    recovery_proba_cutoff: float | None,
    stop_loss_pct: float | None = DEFAULT_STOP_LOSS_PCT,
    return_stop_pct: float | None = DEFAULT_RETURN_STOP_PCT,
    fill_ts: pd.Timestamp | None = None,
    fill_info: dict | None = None,
) -> dict:
    empty = {
        "trade_date": trade_date.date(),
        "traded": False,
        "skip_reason": "no_option_rows",
    }
    if day_df.empty:
        return empty

    feature_ts = pd.Timestamp(pick["Datetime"])
    pe_strike = float(pick["pe_strike"])
    ce_strike = float(pick["ce_strike"])
    expiry = pd.Timestamp(pick["ExpiryDate"]).normalize()
    wing_k = float(pick.get("wing_k", np.nan))

    expected_fill = feature_ts + pd.Timedelta(minutes=DECISION_LAG_MIN)
    if fill_ts is None:
        fill_ts = expected_fill
    fill_ts = pd.Timestamp(fill_ts)
    if fill_ts != expected_fill:
        return {
            **empty,
            "skip_reason": f"lag_mismatch feature={feature_ts} fill={fill_ts}",
            "feature_datetime": feature_ts,
        }
    if not _time_in_fill_window(fill_ts):
        return {
            **empty,
            "skip_reason": "fill_outside_0946_1030",
            "feature_datetime": feature_ts,
            "entry_datetime": fill_ts,
        }

    day_near = filter_nearest_expiry(day_df, expiry)
    if day_near.empty:
        day_near = day_df.copy()
        if "_exp_norm" not in day_near.columns:
            day_near["_exp_norm"] = pd.to_datetime(day_near["ExpiryDate"]).dt.normalize()
        day_near = day_near.loc[day_near["_exp_norm"] == expiry].copy()
    if day_near.empty:
        return {**empty, "skip_reason": "no_expiry_rows"}

    minutes = sorted(pd.to_datetime(day_near["Datetime"]).unique())
    fill_info = fill_info or {}
    if "pe_entry_mid" in fill_info and "ce_entry_mid" in fill_info:
        pe_entry_mid = float(fill_info["pe_entry_mid"])
        ce_entry_mid = float(fill_info["ce_entry_mid"])
        spot_entry = float(fill_info.get("spot_entry", np.nan))
    else:
        mdf = day_near.loc[day_near["Datetime"] == fill_ts]
        pe_entry_mid = price_at(mdf, "PE", expiry, pe_strike)
        ce_entry_mid = price_at(mdf, "CE", expiry, ce_strike)
        if not (np.isfinite(pe_entry_mid) and np.isfinite(ce_entry_mid)):
            return {
                **empty,
                "skip_reason": "no_fill_prices",
                "feature_datetime": feature_ts,
                "entry_datetime": fill_ts,
                "pe_strike": pe_strike,
                "ce_strike": ce_strike,
                "wing_k": wing_k,
            }
        spot_entry = float(mdf["Spot_Close"].iloc[0]) if "Spot_Close" in mdf.columns else np.nan

    pe_entry = _entry_px_live(pe_entry_mid)
    ce_entry = _entry_px_live(ce_entry_mid)

    use_prem_sl = stop_loss_pct is not None and float(stop_loss_pct) > 0
    use_ret_sl = return_stop_pct is not None and float(return_stop_pct) > 0
    use_rec = recovery_proba_cutoff is not None and np.isfinite(float(recovery_proba_cutoff))
    pe_sl = pe_entry_mid * (1.0 + float(stop_loss_pct) / 100.0) if use_prem_sl else float("nan")
    ce_sl = ce_entry_mid * (1.0 + float(stop_loss_pct) / 100.0) if use_prem_sl else float("nan")

    hold_minutes = [
        pd.Timestamp(m)
        for m in minutes
        if pd.Timestamp(m) > fill_ts and pd.Timestamp(m).time() <= SESSION_END
    ]

    exit_ts = None
    exit_reason = "eod"
    pe_exit_mid = ce_exit_mid = float("nan")
    spot_exit = float("nan")
    exit_proba = float("nan")
    exit_signal_ts = None
    exit_mtm_at_signal = float("nan")
    exit_mtm_return = float("nan")

    for t in hold_minutes:
        mdf = day_near.loc[day_near["Datetime"] == t]
        pe_px = price_at(mdf, "PE", expiry, pe_strike)
        ce_px = price_at(mdf, "CE", expiry, ce_strike)
        if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
            continue
        pe_exit_mid, ce_exit_mid = pe_px, ce_px
        spot_exit = float(mdf["Spot_Close"].iloc[0]) if "Spot_Close" in mdf.columns else np.nan
        exit_ts = t

        pe_x = _exit_px_live(pe_px)
        ce_x = _exit_px_live(ce_px)
        mtm_ret = return_pct_from_points((pe_entry - pe_x) + (ce_entry - ce_x))
        exit_mtm_return = mtm_ret

        # 1) both-leg premium stop (raw mids vs entry mid)
        if use_prem_sl and pe_px >= pe_sl and ce_px >= ce_sl:
            exit_reason = "stop_loss"
            break

        # 2) capital return stop (after slippage)
        if use_ret_sl and mtm_ret <= -float(return_stop_pct):
            exit_reason = "return_stop"
            break

        # 3) recovery model: exit if P(recover) < cutoff (signal lagged 1m)
        if use_rec:
            asof = t - pd.Timedelta(minutes=DECISION_LAG_MIN)
            proba, sig_ts, ret_now = latest_recovery_signal(rec_wing, asof)
            if np.isfinite(proba) and proba < float(recovery_proba_cutoff):
                exit_reason = "recovery_exit"
                exit_proba = proba
                exit_signal_ts = sig_ts
                exit_mtm_at_signal = ret_now
                break

        if t.time() >= SESSION_END:
            exit_reason = "eod"
            break

    if exit_ts is None or not (np.isfinite(pe_exit_mid) and np.isfinite(ce_exit_mid)):
        return {
            **empty,
            "skip_reason": "no_exit_prices",
            "feature_datetime": feature_ts,
            "entry_datetime": fill_ts,
            "pe_strike": pe_strike,
            "ce_strike": ce_strike,
            "wing_k": wing_k,
        }

    pe_exit = _exit_px_live(pe_exit_mid)
    ce_exit = _exit_px_live(ce_exit_mid)
    points = (pe_entry - pe_exit) + (ce_entry - ce_exit)
    ret_pct = return_pct_from_points(points)

    return {
        "trade_date": trade_date.date(),
        "traded": True,
        "skip_reason": "",
        "feature_datetime": feature_ts,
        "entry_datetime": fill_ts,
        "exit_datetime": exit_ts,
        "exit_reason": exit_reason,
        "hold_mins": (exit_ts - fill_ts).total_seconds() / 60.0,
        "expiry": expiry.date(),
        "dte_days": float((expiry - pd.Timestamp(trade_date).normalize()).days),
        "wing_k": wing_k,
        "pe_strike": pe_strike,
        "ce_strike": ce_strike,
        "spot_entry": spot_entry,
        "spot_exit": spot_exit,
        "pe_entry_mid": pe_entry_mid,
        "ce_entry_mid": ce_entry_mid,
        "pe_entry": pe_entry,
        "ce_entry": ce_entry,
        "pe_exit_mid": pe_exit_mid,
        "ce_exit_mid": ce_exit_mid,
        "pe_exit": pe_exit,
        "ce_exit": ce_exit,
        "entry_credit_pts": pe_entry + ce_entry,
        "exit_debit_pts": pe_exit + ce_exit,
        "premium_points_delta": points,
        "pnl_rupees": points * LOT_SIZE,
        "return_pct": ret_pct,
        "exit_mtm_return_pct": exit_mtm_return,
        "pred_eod_return_q50": float(pick["pred_eod_return_q50"]),
        "pred_max_loss_q90": float(pick["pred_max_loss_q90"]),
        "pred_pnl_over_maxloss": float(pick["pred_pnl_over_maxloss"]),
        "actual_eod_return_pct": float(pick.get("eod_return_pct", np.nan)),
        "recovery_proba_cutoff": (
            float(recovery_proba_cutoff) if recovery_proba_cutoff is not None else None
        ),
        "stop_loss_pct": float(stop_loss_pct) if use_prem_sl else None,
        "return_stop_pct": float(return_stop_pct) if use_ret_sl else None,
        "pe_sl_level": pe_sl if use_prem_sl else None,
        "ce_sl_level": ce_sl if use_prem_sl else None,
        "exit_recovery_proba": exit_proba,
        "exit_signal_monitor": exit_signal_ts,
        "exit_mtm_return_at_signal": exit_mtm_at_signal,
        "n_recovery_monitors": int(len(rec_wing)),
        "decision_lag_min": DECISION_LAG_MIN,
        "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
        "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
        "lot_size": LOT_SIZE,
        "capital_base": CAPITAL_BASE,
    }


def format_trades_display(trades: pd.DataFrame) -> pd.DataFrame:
    """Compact per-trade table for notebook / console."""
    if trades is None or len(trades) == 0:
        return pd.DataFrame()
    t = trades.copy()
    t["entry_datetime"] = pd.to_datetime(t.get("entry_datetime"), errors="coerce")
    t["exit_datetime"] = pd.to_datetime(t.get("exit_datetime"), errors="coerce")
    t["feature_datetime"] = pd.to_datetime(t.get("feature_datetime"), errors="coerce")

    def _hhmm(s):
        return s.dt.strftime("%H:%M")

    out = pd.DataFrame(
        {
            "date": pd.to_datetime(t["trade_date"]).dt.strftime("%Y-%m-%d"),
            "wing_k": t["wing_k"].astype(float).round(0).astype("Int64"),
            "PE": t["pe_strike"].astype(float).round(0).astype("Int64"),
            "CE": t["ce_strike"].astype(float).round(0).astype("Int64"),
            "feat_time": _hhmm(t["feature_datetime"]),
            "entry_time": _hhmm(t["entry_datetime"]),
            "exit_time": _hhmm(t["exit_datetime"]),
            "hold_mins": pd.to_numeric(t.get("hold_mins"), errors="coerce").round(0),
            "exit_reason": t["exit_reason"],
            "return_pct": pd.to_numeric(t["return_pct"], errors="coerce").round(4),
            "pred_ratio": pd.to_numeric(t.get("pred_pnl_over_maxloss"), errors="coerce").round(3),
            "pred_pnl": pd.to_numeric(t.get("pred_eod_return_q50"), errors="coerce").round(3),
            "pred_maxloss_q90": pd.to_numeric(t.get("pred_max_loss_q90"), errors="coerce").round(3),
            "exit_rec_proba": pd.to_numeric(t.get("exit_recovery_proba"), errors="coerce").round(3),
            "pnl_rs": pd.to_numeric(t.get("pnl_rupees"), errors="coerce").round(0),
        }
    )
    return out


def week_performance_summary(trades: pd.DataFrame, summary: dict | None = None) -> dict:
    """Overall week stats from traded rows."""
    summary = summary or {}
    if trades is None or len(trades) == 0:
        return {
            "n_trades": 0,
            "week_return_pct": 0.0,
            "mean_return_pct": None,
            "win_rate": None,
            "n_wins": 0,
            "n_losses": 0,
            "exit_reason_counts": {},
        }
    r = pd.to_numeric(trades["return_pct"], errors="coerce")
    wins = int((r > 0).sum())
    losses = int((r <= 0).sum())
    return {
        "n_trades": int(len(trades)),
        "week_return_pct": float(r.sum()),
        "mean_return_pct": float(r.mean()),
        "win_rate": float((r > 0).mean()),
        "n_wins": wins,
        "n_losses": losses,
        "best_trade_pct": float(r.max()),
        "worst_trade_pct": float(r.min()),
        "exit_reason_counts": (
            trades["exit_reason"].value_counts().to_dict()
            if "exit_reason" in trades.columns
            else {}
        ),
        "recovery_proba_cutoff": summary.get("recovery_proba_cutoff"),
        "stop_loss_pct": summary.get("stop_loss_pct"),
        "return_stop_pct": summary.get("return_stop_pct"),
    }


def print_trades_report(trades: pd.DataFrame, summary: dict | None = None) -> pd.DataFrame:
    """Print week summary + trade table; return display frame."""
    disp = format_trades_display(trades)
    perf = week_performance_summary(trades, summary)
    print("\n=== OOT W1 / June-W2 WEEK PERFORMANCE ===")
    print(f"  Trades     : {perf['n_trades']}  (wins={perf['n_wins']}, losses={perf['n_losses']})")
    print(f"  Week return: {perf['week_return_pct']:+.4f}%")
    if perf["mean_return_pct"] is not None:
        print(f"  Mean/trade : {perf['mean_return_pct']:+.4f}%")
    if perf["win_rate"] is not None:
        print(f"  Win rate   : {100.0 * perf['win_rate']:.1f}%")
    if perf.get("best_trade_pct") is not None:
        print(f"  Best/Worst : {perf['best_trade_pct']:+.4f}% / {perf['worst_trade_pct']:+.4f}%")
    print(f"  Exit mix   : {perf['exit_reason_counts']}")
    print(
        f"  Knobs      : prem_sl={perf.get('stop_loss_pct')} | "
        f"return_sl={perf.get('return_stop_pct')} | "
        f"rec_cutoff={perf.get('recovery_proba_cutoff')}"
    )
    print("\n=== TRADES ===")
    if disp.empty:
        print("  (no trades)")
    else:
        print(disp.to_string(index=False))
    return disp


def attach_eod(entry_df: pd.DataFrame, eod_df: pd.DataFrame) -> pd.DataFrame:
    """Attach eod_return_pct onto entry rows via entry keys (for cutoff proxy)."""
    if entry_df.empty or eod_df.empty or "eod_return_pct" not in eod_df.columns:
        return entry_df
    keys = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
    eod_map = eod_df[keys + ["eod_return_pct"]].drop_duplicates(keys).copy()
    return entry_df.drop(columns=["eod_return_pct"], errors="ignore").merge(
        eod_map, on=keys, how="left"
    )


def run(
    *,
    recovery_proba_cutoff: float | None = DEFAULT_RECOVERY_PROBA_CUTOFF,
    stop_loss_pct: float | None = DEFAULT_STOP_LOSS_PCT,
    return_stop_pct: float | None = DEFAULT_RETURN_STOP_PCT,
    wing_k_min: float | None = DEFAULT_WING_K_MIN,
    wing_k_max: float | None = DEFAULT_WING_K_MAX,
    min_pred_pnl: float | None = DEFAULT_MIN_PRED_PNL,
    cutoff: float | None = None,  # alias for recovery_proba_cutoff
    entry_run: Path | None = None,
    recovery_run: Path | None = None,
    out_dir: Path = OUT_DIR,
) -> dict:
    entry_run = entry_run or latest_run_dir(ENTRY_MODEL_ROOT)
    recovery_run = recovery_run or latest_run_dir(RECOVERY_MODEL_ROOT)
    out_dir.mkdir(parents=True, exist_ok=True)
    if cutoff is not None:
        recovery_proba_cutoff = cutoff
    use_recovery = (
        recovery_proba_cutoff is not None and np.isfinite(float(recovery_proba_cutoff))
    )
    if not use_recovery:
        recovery_proba_cutoff = None

    print("=" * 72)
    print("Ratio entry + recovery exit | OOT W1 backtest")
    print(f"  Entry models: {entry_run}")
    print(f"  Recovery model: {recovery_run if use_recovery else '(disabled)'}")
    print(
        f"  Fill window {FILL_ENTRY_START.strftime('%H:%M')}-{FILL_ENTRY_END.strftime('%H:%M')} "
        f"| decision lag {DECISION_LAG_MIN}m (features T-{DECISION_LAG_MIN}) "
        f"| EOD {SESSION_END.strftime('%H:%M')}"
    )
    print(f"  OOT W1 (= Feb W1): {OOT_W1_MON.date()} -> {OOT_W1_FRI.date()}")
    print(f"  OOT W2 (next): {OOT_W2_MON.date()} -> {OOT_W2_FRI.date()}")
    print(
        f"  Exits: prem_sl={stop_loss_pct}% | return_sl={return_stop_pct}% | "
        f"recovery_cutoff={recovery_proba_cutoff if use_recovery else 'OFF'}"
    )
    print(f"  Wings allowed: wing_k in [{wing_k_min}, {wing_k_max}]")
    print(f"  Min pred PnL: {min_pred_pnl} (pred_eod_return_q50 >= this)")
    print("=" * 72)

    ret_art = load_pickle(entry_run / "lgbm_return_q50.pkl")
    ml_art = load_pickle(entry_run / "lgbm_maxloss_q90.pkl")
    rec_art = None
    if use_recovery:
        rec_art = load_pickle(recovery_run / "lgbm_recovery_binary.pkl")

    # ── Load features for train+OOT W1 ──
    print("Loading combine + EOD targets" + (" + recovery" if use_recovery else "") + "...")
    combine = load_combine_range(TRAIN_START, OOT_W2_FRI)
    eod_tgt = load_target_eod_range(TRAIN_START, OOT_W2_FRI)
    recovery = pd.DataFrame()
    if use_recovery:
        recovery = load_recovery_range(TRAIN_START, OOT_W2_FRI)
    print(
        f"  combine={len(combine):,} recovery={len(recovery):,} eod_tgt={len(eod_tgt):,}"
    )
    if combine.empty:
        raise RuntimeError("Missing combine features for requested range")
    if use_recovery and recovery.empty:
        raise RuntimeError("Missing recovery features for requested range")

    entry_win = filter_feature_entry_window(combine)
    print(
        f"  feature-window candidates "
        f"{FEATURE_ENTRY_START.strftime('%H:%M')}-{FEATURE_ENTRY_END.strftime('%H:%M')}: "
        f"{len(entry_win):,}"
    )

    print("Scoring entry dual-head" + (" + recovery..." if use_recovery else "..."))
    entry_scored = score_entry_frame(entry_win, ret_art, ml_art)
    entry_scored = attach_eod(entry_scored, eod_tgt)
    rec_scored = pd.DataFrame()
    if use_recovery:
        rec_scored = score_recovery_frame(recovery, rec_art)
        if not eod_tgt.empty:
            rec_scored = attach_eod(rec_scored, eod_tgt)

    # Fit/val days by entry TradeDate (same calendar idea as training)
    train_mask = (entry_scored["Datetime"].dt.normalize() >= pd.Timestamp(TRAIN_START).normalize()) & (
        entry_scored["Datetime"].dt.normalize() <= TRAIN_END
    )
    train_days = entry_scored.loc[train_mask, "Datetime"].dt.normalize().unique()
    fit_days, val_days = chronological_fit_val_days(train_days)
    print(f"  train days={len(train_days)} fit={len(fit_days)} val={len(val_days)}")

    grid_df = None
    if use_recovery:
        cutoff_source = "fixed"
        recovery_proba_cutoff = float(recovery_proba_cutoff)
        print(f"\nUsing fixed recovery exit cutoff: {recovery_proba_cutoff:.2f}")
    else:
        cutoff_source = "disabled"
        print("\nRecovery exits DISABLED (BT_RECOVERY_PROBA_CUTOFF is None)")

    # ── OOT W1 simulation on option tape ──
    dates = trading_dates_for_years(
        FEATURES_DIR,
        int(OOT_W1_MON.year),
        int(OOT_W1_FRI.year),
        start_date=OOT_W1_MON,
        end_date=OOT_W1_FRI,
    )
    print(f"\nOOT W1 sessions: {len(dates)}")
    rows = []
    picks_log = []
    for td in dates:
        day_cands = entry_scored.loc[entry_scored["Datetime"].dt.normalize() == td.normalize()]
        day_opt = load_option_day(FEATURES_DIR, td)
        if not day_opt.empty and "_exp_norm" not in day_opt.columns:
            day_opt = day_opt.copy()
            day_opt["_exp_norm"] = pd.to_datetime(day_opt["ExpiryDate"]).dt.normalize()
        pick, fill_ts, fill_info = choose_lagged_entry_for_day(
            day_cands,
            day_opt,
            td,
            wing_k_min=wing_k_min,
            wing_k_max=wing_k_max,
            min_pred_pnl=min_pred_pnl,
        )
        if pick is None or fill_ts is None:
            rows.append(
                {
                    "trade_date": td.date(),
                    "traded": False,
                    "skip_reason": fill_info.get("skip_reason", "no_positive_pred_wing"),
                }
            )
            print(f"  {td.date()} SKIP {fill_info.get('skip_reason')}")
            continue
        picks_log.append(
            {
                "trade_date": td.date(),
                "feature_datetime": pick["Datetime"],
                "entry_datetime": fill_ts,
                "decision_lag_min": DECISION_LAG_MIN,
                "wing_k": float(pick["wing_k"]),
                "pe_strike": float(pick["pe_strike"]),
                "ce_strike": float(pick["ce_strike"]),
                "ExpiryDate": pd.Timestamp(pick["ExpiryDate"]).date(),
                "pred_eod_return_q50": float(pick["pred_eod_return_q50"]),
                "pred_max_loss_q90": float(pick["pred_max_loss_q90"]),
                "pred_pnl_over_maxloss": float(pick["pred_pnl_over_maxloss"]),
                "actual_eod_return_pct": float(pick.get("eod_return_pct", np.nan)),
            }
        )
        rec_wing = recovery_rows_for_entry(rec_scored, pick)
        res = simulate_day_ratio_recovery(
            day_opt,
            td,
            pick,
            rec_wing,
            recovery_proba_cutoff=recovery_proba_cutoff,
            stop_loss_pct=stop_loss_pct,
            return_stop_pct=return_stop_pct,
            fill_ts=fill_ts,
            fill_info=fill_info,
        )
        rows.append(res)
        if res.get("traded"):
            print(
                f"  {td.date()} wing={res['wing_k']:.0f} "
                f"PE{res['pe_strike']:.0f}/CE{res['ce_strike']:.0f} "
                f"feat={pd.Timestamp(res['feature_datetime']).strftime('%H:%M')}→"
                f"fill={pd.Timestamp(res['entry_datetime']).strftime('%H:%M')} "
                f"exit={pd.Timestamp(res['exit_datetime']).strftime('%H:%M')} "
                f"({res['exit_reason']}) ret={res['return_pct']:+.4f}% "
                f"ratio={res['pred_pnl_over_maxloss']:.3f}"
            )
        else:
            print(f"  {td.date()} SKIP {res.get('skip_reason')}")

    all_df = pd.DataFrame(rows)
    trades = all_df.loc[all_df["traded"] == True].copy() if len(all_df) else all_df
    picks_df = pd.DataFrame(picks_log)

    summary = {
        "oot_week": f"{OOT_W1_MON.date()} -> {OOT_W1_FRI.date()}",
        "oot_w1": f"{OOT_W1_MON.date()} -> {OOT_W1_FRI.date()}",
        "oot_w2": f"{OOT_W2_MON.date()} -> {OOT_W2_FRI.date()}",
        "entry_model_run": str(entry_run),
        "recovery_model_run": str(recovery_run),
        "recovery_proba_cutoff": (
            float(recovery_proba_cutoff) if recovery_proba_cutoff is not None else None
        ),
        "cutoff_source": cutoff_source,
        "stop_loss_pct": stop_loss_pct,
        "return_stop_pct": return_stop_pct,
        "wing_k_min": wing_k_min,
        "wing_k_max": wing_k_max,
        "min_pred_pnl": min_pred_pnl,
        "n_sessions": int(len(dates)),
        "n_traded": int(len(trades)),
        "sum_return_pct": float(trades["return_pct"].sum()) if len(trades) else 0.0,
        "mean_return_pct": float(trades["return_pct"].mean()) if len(trades) else None,
        "win_rate": float((trades["return_pct"] > 0).mean()) if len(trades) else None,
        "exit_reason_counts": (
            trades["exit_reason"].value_counts().to_dict() if len(trades) else {}
        ),
        "fill_entry_start": FILL_ENTRY_START.strftime("%H:%M"),
        "fill_entry_end": FILL_ENTRY_END.strftime("%H:%M"),
        "feature_entry_start": FEATURE_ENTRY_START.strftime("%H:%M"),
        "feature_entry_end": FEATURE_ENTRY_END.strftime("%H:%M"),
        "decision_lag_minutes": DECISION_LAG_MIN,
        "notes": (
            "Fill at T uses only features at T-lag (strict). "
            "First opportunity in 09:46-10:30. "
            "Recovery: 5m underwater monitors for entered wing; "
            "1m loop uses latest score as-of t-lag."
        ),
    }

    all_df.to_csv(out_dir / "oot_w1_all_rows.csv", index=False)
    trades.to_csv(out_dir / "oot_w1_trades.csv", index=False)
    picks_df.to_csv(out_dir / "oot_w1_wing_picks.csv", index=False)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print("\n=== OOT W1 / June-W2 SUMMARY (raw) ===")
    print(json.dumps(summary, indent=2, default=str))
    disp = print_trades_report(trades, summary)
    if len(disp):
        disp.to_csv(out_dir / "oot_w1_trades_display.csv", index=False)
    print(f"\nWrote → {out_dir}")
    return {
        "summary": summary,
        "trades": trades,
        "trades_display": disp,
        "week_performance": week_performance_summary(trades, summary),
        "all": all_df,
        "cutoff_grid": grid_df,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--cutoff",
        "--recovery-proba-cutoff",
        dest="recovery_proba_cutoff",
        type=float,
        default=None,
        help="Exit when recovery proba < this; omit/None disables recovery exits",
    )
    ap.add_argument(
        "--stop-loss-pct",
        type=float,
        default=DEFAULT_STOP_LOSS_PCT,
        help="Both-leg premium stop %% vs entry mid (0 disables)",
    )
    ap.add_argument(
        "--return-stop-pct",
        type=float,
        default=DEFAULT_RETURN_STOP_PCT,
        help="Exit if MTM return_pct <= -this (0 disables)",
    )
    ap.add_argument("--wing-k-min", type=float, default=DEFAULT_WING_K_MIN)
    ap.add_argument("--wing-k-max", type=float, default=DEFAULT_WING_K_MAX)
    ap.add_argument(
        "--min-pred-pnl",
        type=float,
        default=DEFAULT_MIN_PRED_PNL,
        help="Require pred_eod_return_q50 >= this before entry",
    )
    ap.add_argument("--entry-run", type=str, default=None, help="Entry model run dir")
    ap.add_argument("--recovery-run", type=str, default=None, help="Recovery model run dir")
    ap.add_argument("--out-dir", type=str, default=str(OUT_DIR))
    args = ap.parse_args()
    run(
        recovery_proba_cutoff=args.recovery_proba_cutoff,
        stop_loss_pct=args.stop_loss_pct if args.stop_loss_pct and args.stop_loss_pct > 0 else None,
        return_stop_pct=args.return_stop_pct if args.return_stop_pct and args.return_stop_pct > 0 else None,
        wing_k_min=args.wing_k_min,
        wing_k_max=args.wing_k_max,
        min_pred_pnl=args.min_pred_pnl,
        entry_run=Path(args.entry_run) if args.entry_run else None,
        recovery_run=Path(args.recovery_run) if args.recovery_run else None,
        out_dir=Path(args.out_dir),
    )


if __name__ == "__main__":
    main()
