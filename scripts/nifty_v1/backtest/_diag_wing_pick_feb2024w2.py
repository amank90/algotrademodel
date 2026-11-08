"""Compare range_tightest vs median wing pick on Feb 2024 OOT w2 with failure reasons."""
from __future__ import annotations

import pickle
import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel/scripts/nifty_v1/backtest"))
import baseline_940_w7_sim as core  # noqa: E402
import rv_strangle_sim as rv  # noqa: E402

# Notebook config (train_max_excursion_q90_end_20240209_feb2024w2_monfri_weeks_v1)
MAX_PRED_EXCURSION_PCT = 0.0062
STRANGLE_WING_MIN = 4
STRANGLE_WING_MAX = 10
RANGE_BUFFER = 3
MIN_WING_IV = 0.10
ENTRY_TIME_BY_WEEKDAY = {0: dt_time(10, 0), 1: dt_time(10, 0)}
OOT_START = pd.Timestamp("2024-02-12")
OOT_END = pd.Timestamp("2024-02-16")
MODEL_PKL = REPO / (
    "data/models/v1/nifty/max_excursion_q90_end_20240209_feb2024w2_monfri_weeks/"
    "max_excursion_q90_end_20240209_feb2024w2_monfri_weeks_exp_6m_train_lgbm_q90_20260705_155455.pkl"
)
COMBINE_DIR = REPO / "data/features/v1/nifty/combine_data_max_excursion_1m"


def load_oot_scored() -> pd.DataFrame:
    with MODEL_PKL.open("rb") as f:
        art = pickle.load(f)
    model = art["model"]
    features = art["feature_cols"]
    medians = art["median_fill"]

    raw = pd.read_parquet(COMBINE_DIR / "NIFTY_COMBINED_MAX_EXCURSION_2024_Q1_1m.parquet")
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    mask = (raw["Datetime"] >= OOT_START) & (raw["Datetime"] <= OOT_END + pd.Timedelta(hours=23, minutes=59))
    mask &= raw["Datetime"].dt.weekday < 5
    oot = raw.loc[mask].copy()
    oot["TradeDay"] = oot["Datetime"].dt.dayofweek.astype(np.int8)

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
    oot["actual_excursion_pct"] = y.loc[valid].values
    return oot


def probe_minute(
    mdf: pd.DataFrame,
    ts: pd.Timestamp,
    vol_row: pd.Series,
    pred_q90: float,
    wing_pick: str,
) -> dict:
    trade_date = pd.Timestamp(mdf["Datetime"].iloc[0]).normalize()
    entry_start = rv.entry_start_for_date(trade_date, ENTRY_TIME_BY_WEEKDAY)
    if pd.Timestamp(ts).time() < entry_start:
        return {"status": "before_entry_start"}

    if pred_q90 >= MAX_PRED_EXCURSION_PCT:
        return {
            "status": "pred_excursion_gate",
            "pred_q90": pred_q90,
            "gate": MAX_PRED_EXCURSION_PCT,
        }

    trade_exp = core.select_trade_expiry(mdf, trade_date, "nearest")
    if trade_exp is None:
        return {"status": "no_expiry"}

    spot = rv.spot_from_minute_df(mdf)
    k, ratio, meta = rv.select_wing_offset(
        vol_row,
        pred_q90,
        min_wing_k=STRANGLE_WING_MIN,
        wing_pick=wing_pick,
        wing_max=STRANGLE_WING_MAX,
        minute_df=mdf,
        near_expiry=trade_exp,
        spot=spot,
        range_buffer=RANGE_BUFFER,
        use_rv_iv_ratio=False,
        min_wing_iv=MIN_WING_IV,
    )
    out = {
        "status": "ok",
        "spot": spot,
        "pred_q90": pred_q90,
        "k_range_min": meta.get("k_range_min"),
        "expected_move_pts": meta.get("expected_move_pts"),
        "wing_k": k,
        "wing_iv": np.nan,
        "credit_per_lot": np.nan,
        "num_lots": 0,
        "pe_px": np.nan,
        "ce_px": np.nan,
        "pe_oi": np.nan,
        "ce_oi": np.nan,
    }
    if k is None:
        out["status"] = "no_tradeable_wing"
        return out

    out["wing_iv"] = rv.wing_iv_at_wing(vol_row, k, minute_df=mdf, near_expiry=trade_exp)

    picked = core._pick_strangle_legs(mdf, -k, k, trade_exp)
    if picked is None:
        out["status"] = "legs_missing_on_tape"
        return out
    pe_row, ce_row, _ = picked
    out["pe_px"] = float(pe_row["Option_Close"])
    out["ce_px"] = float(ce_row["Option_Close"])
    out["pe_oi"] = float(pe_row.get("OpenInterest", np.nan))
    out["ce_oi"] = float(ce_row.get("OpenInterest", np.nan))

    legs = core._legs_from_rows(pe_row, ce_row)
    _, credit_per_lot = core._sim_pack(legs, num_lots=1)
    out["credit_per_lot"] = float(credit_per_lot)
    num_lots = core.num_lots_from_allocation(credit_per_lot)
    out["num_lots"] = int(num_lots)
    out["status"] = "would_trade"
    return out


def first_trade_minute(day_df: pd.DataFrame, scored: pd.DataFrame, wing_pick: str) -> dict | None:
    day = pd.Timestamp(day_df["Datetime"].iloc[0]).normalize()
    sub = scored.loc[scored["Datetime"].dt.normalize() == day]
    for _, row in sub.sort_values("Datetime").iterrows():
        ts = pd.Timestamp(row["Datetime"])
        mdf = day_df.loc[pd.to_datetime(day_df["Datetime"]) == ts]
        if mdf.empty:
            continue
        probe = probe_minute(mdf, ts, row, float(row["pred_q90"]), wing_pick)
        if probe["status"] == "would_trade":
            probe["entry_datetime"] = ts
            return probe
    return None


def main() -> None:
    scored = load_oot_scored()
    features_dir = REPO / "data/features/v1/nifty"

    print("=== Backtest summary (full sim) ===")
    for pick in ("range_tightest", "median"):
        trades = rv.run_rv_strangle_backtest(
            features_dir,
            scored,
            wing_k=None,
            dynamic_wing=True,
            label=pick,
            min_wing_k=STRANGLE_WING_MIN,
            wing_pick=pick,
            wing_max=STRANGLE_WING_MAX,
            range_buffer=RANGE_BUFFER,
            range_pred_col="pred_q90",
            use_rv_iv_ratio=False,
            min_wing_iv=MIN_WING_IV,
            entry_time_by_weekday=ENTRY_TIME_BY_WEEKDAY,
            max_pred_excursion_pct=MAX_PRED_EXCURSION_PCT,
            expiry_mode="nearest",
        )
        traded = trades.loc[trades.get("traded", False) == True]
        print(
            f"{pick:16s}  days_traded={len(traded)}/5  "
            f"trade_rate={100*len(traded)/5:.0f}%  wings={traded['wing_k'].tolist() if len(traded) else []}"
        )

    print("\n=== First successful minute per day (probe) ===")
    for day in pd.date_range(OOT_START, OOT_END, freq="B"):
        day_opts = rv.load_option_day(features_dir, day)
        if day_opts.empty:
            print(f"\n{day.date()}  NO OPTION TAPE")
            continue
        print(f"\n{day.date()}  weekday={day.dayofweek}")
        for pick in ("range_tightest", "median"):
            hit = first_trade_minute(day_opts, scored, pick)
            if hit is None:
                print(f"  {pick:16s}  NO TRADE (no minute passed all filters)")
                continue
            print(
                f"  {pick:16s}  entry={hit['entry_datetime']}  "
                f"pred={hit['pred_q90']:.4f}  k_floor={hit['k_range_min']}  "
                f"wing_k={hit['wing_k']}  wing_iv={hit['wing_iv']:.3f}  "
                f"credit/lot=Rs{hit['credit_per_lot']:.1f}  lots={hit['num_lots']}  "
                f"PE Rs{hit['pe_px']:.1f}+CE Rs{hit['ce_px']:.1f}  "
                f"OI PE={hit['pe_oi']:.0f} CE={hit['ce_oi']:.0f}"
            )

    # Feb 14 — day where range_tightest trades but median does not
    print("\n=== Feb 14 minute-by-minute (divergence day) ===")
    day = pd.Timestamp("2024-02-14")
    day_opts = rv.load_option_day(features_dir, day)
    sub = scored.loc[scored["Datetime"].dt.normalize() == day].sort_values("Datetime")
    for _, row in sub.iterrows():
        ts = pd.Timestamp(row["Datetime"])
        if ts.time() < dt_time(10, 0) or row["pred_q90"] >= MAX_PRED_EXCURSION_PCT:
            continue
        mdf = day_opts.loc[pd.to_datetime(day_opts["Datetime"]) == ts]
        if mdf.empty:
            continue
        parts = []
        for pick in ("range_tightest", "median"):
            p = probe_minute(mdf, ts, row, float(row["pred_q90"]), pick)
            parts.append(f"{pick}=k{p.get('wing_k')} {p['status']}")
        print(f"  {ts.time()} pred={row['pred_q90']:.4f}  " + "  |  ".join(parts))

    # Detailed k-scan at Feb 14 10:46
    print("\n=== Feb 14 10:46 per-wing breakdown ===")
    ts = pd.Timestamp("2024-02-14 10:46:00")
    row = scored.loc[scored["Datetime"] == ts].iloc[0]
    mdf = day_opts.loc[pd.to_datetime(day_opts["Datetime"]) == ts]
    spot = rv.spot_from_minute_df(mdf)
    trade_exp = core.select_trade_expiry(mdf, ts.normalize(), "nearest")
    pred = float(row["pred_q90"])
    k_floor = rv.range_floor_wing(spot, pred, STRANGLE_WING_MIN, RANGE_BUFFER)
    print(f"spot={spot:.1f} pred={pred:.4f} k_range_min={k_floor} expiry={trade_exp.date()}")
    for k in range(STRANGLE_WING_MIN, STRANGLE_WING_MAX + 1):
        wiv = rv.wing_iv_at_wing(row, k, minute_df=mdf, near_expiry=trade_exp)
        iv_ok = np.isfinite(wiv) and wiv >= MIN_WING_IV
        picked = core._pick_strangle_legs(mdf, -k, k, trade_exp)
        if picked is None:
            print(f"  k={k:2d} IV={wiv:.3f} iv={'PASS' if iv_ok else 'FAIL'} legs=MISSING")
            continue
        pe, ce, _ = picked
        ok, reason = core._legs_liquid(pe, ce)
        legs = core._legs_from_rows(pe, ce)
        _, cred = core._sim_pack(legs, 1)
        lots = core.num_lots_from_allocation(cred)
        pe_px, ce_px = float(pe["Option_Close"]), float(ce["Option_Close"])
        print(
            f"  k={k:2d} IV={wiv:.3f} iv={'PASS' if iv_ok else 'FAIL'} "
            f"PE={pe_px:.2f} CE={ce_px:.2f} liq={ok} cred=Rs{cred:.1f} "
            f"{'PASS' if cred >= core.MIN_ENTRY_CREDIT_RUPEES else 'FAIL<500'} lots={lots}"
        )

    day = pd.Timestamp("2024-02-12")
    day_opts = rv.load_option_day(features_dir, day)
    sub = scored.loc[scored["Datetime"].dt.normalize() == day].sort_values("Datetime")
    for _, row in sub.iterrows():
        if row["pred_q90"] >= MAX_PRED_EXCURSION_PCT:
            continue
        ts = pd.Timestamp(row["Datetime"])
        if pd.Timestamp(ts).time() < dt_time(10, 0):
            continue
        mdf = day_opts.loc[pd.to_datetime(day_opts["Datetime"]) == ts]
        if mdf.empty:
            continue
        spot = rv.spot_from_minute_df(mdf)
        trade_exp = core.select_trade_expiry(mdf, day, "nearest")
        print(f"Minute {ts}  spot={spot:.1f}  pred_q90={row['pred_q90']:.4f}")
        for k in range(STRANGLE_WING_MIN, STRANGLE_WING_MAX + 1):
            wiv = rv.wing_iv_at_wing(row, k, minute_df=mdf, near_expiry=trade_exp)
            iv_ok = np.isfinite(wiv) and wiv >= MIN_WING_IV
            picked = core._pick_strangle_legs(mdf, -k, k, trade_exp) if trade_exp is not None else None
            if picked is None:
                cred = liq = "—"
            else:
                pe, ce, _ = picked
                ok, reason = core._legs_liquid(pe, ce)
                legs = core._legs_from_rows(pe, ce)
                _, cred_v = core._sim_pack(legs, 1)
                cred = f"Rs{cred_v:.0f}"
                liq = "ok" if ok else reason
            print(f"  k={k:2d}  IV={wiv:.3f} {'PASS' if iv_ok else 'FAIL'}  credit/lot={cred}  liq={liq}")
        k_floor = rv.range_floor_wing(spot, row["pred_q90"], STRANGLE_WING_MIN, RANGE_BUFFER)
        print(f"  k_range_min={k_floor}  (ceil(move/50)+buffer)")
        for pick in ("range_tightest", "median"):
            p = probe_minute(mdf, ts, row, float(row["pred_q90"]), pick)
            print(f"  -> {pick}: wing_k={p.get('wing_k')} status={p['status']}")
        break


if __name__ == "__main__":
    main()
