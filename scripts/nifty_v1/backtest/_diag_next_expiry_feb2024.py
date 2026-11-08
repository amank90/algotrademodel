"""Per-day gate breakdown: nearest vs next expiry for Feb 2024 OOT w1/w2."""
from __future__ import annotations

import pickle
import sys
from collections import Counter
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel/scripts/nifty_v1/backtest"))
import baseline_940_w7_sim as core  # noqa: E402
import rv_strangle_sim as rv  # noqa: E402

CONFIGS = [
    {
        "label": "feb2024w1",
        "oot_start": "2024-02-05",
        "oot_end": "2024-02-09",
        "max_pred": 0.006,
        "model_pkl": REPO
        / "data/models/v1/nifty/max_excursion_q90_end_20240202_feb2024w1_monfri_weeks/"
        "max_excursion_q90_end_20240202_feb2024w1_monfri_weeks_exp_6m_train_lgbm_q90_20260705_155004.pkl",
        "combine": REPO / "data/features/v1/nifty/combine_data_max_excursion_1m/NIFTY_COMBINED_MAX_EXCURSION_2024_Q1_1m.parquet",
    },
    {
        "label": "feb2024w2",
        "oot_start": "2024-02-12",
        "oot_end": "2024-02-16",
        "max_pred": 0.0062,
        "model_pkl": REPO
        / "data/models/v1/nifty/max_excursion_q90_end_20240209_feb2024w2_monfri_weeks/"
        "max_excursion_q90_end_20240209_feb2024w2_monfri_weeks_exp_6m_train_lgbm_q90_20260705_155455.pkl",
        "combine": REPO / "data/features/v1/nifty/combine_data_max_excursion_1m/NIFTY_COMBINED_MAX_EXCURSION_2024_Q1_1m.parquet",
    },
]

STRANGLE_WING_MIN = 4
STRANGLE_WING_MAX = 10
STRANGLE_WING_PICK = "median"
RANGE_BUFFER = 3
MIN_WING_IV = 0.10
ENTRY_TIME_BY_WEEKDAY = {0: dt_time(10, 0), 1: dt_time(10, 0)}


def load_scored(cfg: dict) -> pd.DataFrame:
    with cfg["model_pkl"].open("rb") as f:
        art = pickle.load(f)
    model, features, medians = art["model"], art["feature_cols"], art["median_fill"]
    raw = pd.read_parquet(cfg["combine"])
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    oot_start, oot_end = pd.Timestamp(cfg["oot_start"]), pd.Timestamp(cfg["oot_end"])
    mask = (raw["Datetime"] >= oot_start) & (raw["Datetime"] <= oot_end + pd.Timedelta(hours=23, minutes=59))
    mask &= raw["Datetime"].dt.weekday < 5
    oot = raw.loc[mask].copy()
    X = pd.DataFrame(index=oot.index)
    for col in features:
        X[col] = pd.to_numeric(oot[col], errors="coerce") if col in oot.columns else np.nan
    for col in X.columns:
        if X[col].isna().any():
            X[col] = X[col].fillna(medians[col])
    y = pd.to_numeric(oot["MaxExcursionPct"], errors="coerce")
    valid = y.notna()
    oot = oot.loc[valid].copy()
    X = X.loc[valid]
    oot["pred_q90"] = model.predict(X)
    return oot


def probe_minute_status(
    mdf: pd.DataFrame,
    ts: pd.Timestamp,
    vol_row: pd.Series,
    pred_q90: float,
    expiry_mode: str,
    max_pred: float,
) -> str:
    trade_date = pd.Timestamp(mdf["Datetime"].iloc[0]).normalize()
    entry_start = rv.entry_start_for_date(trade_date, ENTRY_TIME_BY_WEEKDAY)
    if pd.Timestamp(ts).time() < entry_start:
        return "before_entry_start"

    if pred_q90 >= max_pred:
        return "pred_excursion_gate"

    trade_exp = core.select_trade_expiry(mdf, trade_date, expiry_mode)
    if trade_exp is None:
        return "no_expiry" if expiry_mode == "nearest" else "no_next_expiry"

    tte_days = float(mdf.loc[mdf["_exp_norm"] == trade_exp, "TTE_Minutes"].min() / (24.0 * 60.0))
    if not np.isfinite(tte_days):
        return "tte_nan"
    if tte_days > core.MAX_ACTIVE_EXPIRY_DTE_DAYS:
        return f"dte_cap({tte_days:.1f}>{core.MAX_ACTIVE_EXPIRY_DTE_DAYS})"

    force_tape_iv = expiry_mode.lower() == "next"
    spot = rv.spot_from_minute_df(mdf)
    k, _, _ = rv.select_wing_offset(
        vol_row,
        pred_q90,
        min_wing_k=STRANGLE_WING_MIN,
        wing_pick=STRANGLE_WING_PICK,
        wing_max=STRANGLE_WING_MAX,
        minute_df=mdf,
        near_expiry=trade_exp,
        spot=spot,
        range_buffer=RANGE_BUFFER,
        use_rv_iv_ratio=False,
        min_wing_iv=MIN_WING_IV,
        force_tape_iv=force_tape_iv,
    )
    if k is None:
        # distinguish IV vs entry filters
        lo = max(STRANGLE_WING_MIN, rv.range_floor_wing(spot, pred_q90, STRANGLE_WING_MIN, RANGE_BUFFER))
        iv_pass = []
        for kk in range(lo, STRANGLE_WING_MAX + 1):
            if rv.wing_iv_passes_at_wing(
                vol_row, kk, MIN_WING_IV, minute_df=mdf, near_expiry=trade_exp, force_tape_iv=force_tape_iv
            ):
                iv_pass.append(kk)
        if not iv_pass:
            return "no_iv_passing_wing"
        tradeable = [kk for kk in iv_pass if rv.wing_passes_entry_filters(mdf, kk, trade_exp)]
        if not tradeable:
            return "no_tradeable_wing_credit_liq"
        return "no_wing_pick"

    picked = core._pick_strangle_legs(mdf, -k, k, trade_exp)
    if picked is None:
        return "legs_missing"
    pe_row, ce_row, _ = picked
    ok, reason = core._legs_liquid(pe_row, ce_row)
    if not ok:
        return f"liquidity:{reason}"
    legs = core._legs_from_rows(pe_row, ce_row)
    _, cred = core._sim_pack(legs, 1)
    if cred < core.MIN_ENTRY_CREDIT_RUPEES:
        return f"credit_below_min(Rs{cred:.0f})"
    if core.num_lots_from_allocation(cred) <= 0:
        return "num_lots_zero"
    return "would_trade"


def diagnose_week(cfg: dict) -> None:
    print(f"\n{'='*70}\n{cfg['label']}  pred_gate<{cfg['max_pred']}\n{'='*70}")
    scored = load_scored(cfg)
    features_dir = REPO / "data/features/v1/nifty"
    oot_start, oot_end = pd.Timestamp(cfg["oot_start"]), pd.Timestamp(cfg["oot_end"])

    for expiry_mode in ("nearest", "next"):
        trades = rv.run_rv_strangle_backtest(
            features_dir,
            scored,
            wing_k=None,
            dynamic_wing=True,
            label=STRANGLE_WING_PICK,
            min_wing_k=STRANGLE_WING_MIN,
            wing_pick=STRANGLE_WING_PICK,
            wing_max=STRANGLE_WING_MAX,
            range_buffer=RANGE_BUFFER,
            range_pred_col="pred_q90",
            use_rv_iv_ratio=False,
            min_wing_iv=MIN_WING_IV,
            entry_time_by_weekday=ENTRY_TIME_BY_WEEKDAY,
            max_pred_excursion_pct=cfg["max_pred"],
            expiry_mode=expiry_mode,
        )
        traded = trades.loc[trades.get("traded", False) == True]
        print(f"\n--- expiry_mode={expiry_mode}  traded={len(traded)}/5 ---")

        for day in pd.date_range(oot_start, oot_end, freq="B"):
            day_opts = rv.load_option_day(features_dir, day)
            if day_opts is None or day_opts.empty:
                print(f"  {day.date()}  NO_OPTION_DATA")
                continue
            sub = scored.loc[scored["Datetime"].dt.normalize() == day].sort_values("Datetime")
            near = core.select_trade_expiry(day_opts, day, "nearest")
            nxt = core.select_trade_expiry(day_opts, day, "next")
            near_dte = nxt_dte = np.nan
            if near is not None:
                near_dte = day_opts.loc[day_opts["_exp_norm"] == near, "TTE_Minutes"].min() / (24 * 60)
            if nxt is not None:
                nxt_dte = day_opts.loc[day_opts["_exp_norm"] == nxt, "TTE_Minutes"].min() / (24 * 60)

            day_trade = traded.loc[traded["trade_date"] == day.date()]
            traded_flag = len(day_trade) > 0

            reasons = Counter()
            first_trade_ts = None
            for _, row in sub.iterrows():
                ts = pd.Timestamp(row["Datetime"])
                mdf = day_opts.loc[pd.to_datetime(day_opts["Datetime"]) == ts]
                if mdf.empty:
                    continue
                st = probe_minute_status(mdf, ts, row, float(row["pred_q90"]), expiry_mode, cfg["max_pred"])
                reasons[st] += 1
                if st == "would_trade" and first_trade_ts is None:
                    first_trade_ts = ts

            pred_pass = sum(1 for _, r in sub.iterrows() if float(r["pred_q90"]) < cfg["max_pred"])
            print(
                f"  {day.date()} wd={day.weekday()}  near={near.date() if near is not None else None} "
                f"({near_dte:.1f}d)  next={nxt.date() if nxt is not None else None} "
                f"({nxt_dte:.1f}d)  pred_pass_mins={pred_pass}  sim_traded={traded_flag}"
            )
            if first_trade_ts is not None:
                print(f"    first_would_trade={first_trade_ts.time()}")
            top = reasons.most_common(5)
            print(f"    minute_status_top: {top}")


if __name__ == "__main__":
    for cfg in CONFIGS:
        diagnose_week(cfg)
