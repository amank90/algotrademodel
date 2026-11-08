"""Diagnose entry scan minute-by-minute for Jan 2024 w2 OOT."""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[5]
BT_DIR = REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"
sys.path.insert(0, str(BT_DIR))

import backtest_pred_excursion_wing_strangle_eod as pw  # noqa: E402

importlib.reload(pw)

NIFTY_FEATURES = REPO / "data" / "features" / "v1" / "nifty"
COMBINE = REPO / "data" / "combine" / "v1" / "nifty" / "excursion_eod_close_1m"

# w2 notebook defaults (from grep)
BT = dict(
    wing_min=2,
    wing_max=6,
    wing_offset_mode="ceil",
    wing_offset_buffer=1,
    use_iv_move_floor=True,
    iv_move_k=1.28,
    strike_step=50,
    entry_last_chance=__import__("datetime").time(11, 30),
)

OOT_START = pd.Timestamp("2024-01-08")
OOT_END = pd.Timestamp("2024-01-12")


def load_oot_scored() -> pd.DataFrame:
    path = COMBINE / "NIFTY_COMBINED_EXCURSION_eod_close_2024_Q1_1m.parquet"
    df = pd.read_parquet(path)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    m = (df["Datetime"].dt.normalize() >= OOT_START) & (df["Datetime"].dt.normalize() <= OOT_END)
    m &= df["Datetime"].dt.weekday < 5
    return df.loc[m].copy()


def diag_day(trade_date: pd.Timestamp, pred_map: dict, iv_map: dict) -> pd.DataFrame:
    day = pw.load_option_day(NIFTY_FEATURES, trade_date)
    if day.empty:
        return pd.DataFrame()
    day = day.copy()
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    minutes = sorted(day["Datetime"].unique())
    entry_mins = pw._entry_scan_minutes(
        minutes,
        entry_time=pw.ENTRY_TIME,
        entry_last_chance=BT["entry_last_chance"],
    )
    expiry = None
    for m in entry_mins:
        mdf0 = day.loc[day["Datetime"] == m]
        expiry = pw.select_near_expiry(mdf0, trade_date)
        if expiry is not None:
            break
    if expiry is None:
        return pd.DataFrame()
    day_near = pw.filter_nearest_expiry(day, expiry)
    dte = float((pd.Timestamp(expiry).normalize() - trade_date.normalize()).days)
    rows = []
    for m in entry_mins:
        ts = pd.Timestamp(m)
        pred = float(pred_map.get(ts, np.nan))
        mdf = day_near.loc[day_near["Datetime"] == m]
        if mdf.empty:
            rows.append(dict(minute=ts, pred_prev=np.nan, note="no_option_row"))
            continue
        spot = float(mdf["Spot_Close"].dropna().iloc[0]) if mdf["Spot_Close"].notna().any() else np.nan
        atm_iv = float(iv_map.get(ts, np.nan))
        if not np.isfinite(atm_iv):
            atm_iv = pw._atm_iv_from_minute_df(mdf, expiry)
        if not np.isfinite(pred) or pred <= 0:
            rows.append(dict(
                minute=ts, pred_prev=pred, spot=spot, note="no_pred",
            ))
            continue
        wi = pw.wing_from_pred_excursion(
            spot, pred, atm_iv=atm_iv, tte_days=dte,
            use_iv_move_floor=BT["use_iv_move_floor"],
            iv_move_k=BT["iv_move_k"],
            strike_step=BT["strike_step"],
            wing_min=BT["wing_min"],
            wing_max=BT["wing_max"],
            wing_offset_mode=BT["wing_offset_mode"],
            wing_offset_buffer=BT["wing_offset_buffer"],
        )
        kd = int(wi["wing_k_desired"])
        in_bounds = pw.wing_k_in_bounds(kd, wing_min=BT["wing_min"], wing_max=BT["wing_max"])
        pe = pw.pick_wing_leg(mdf, "PE", expiry, kd) if in_bounds else None
        ce = pw.pick_wing_leg(mdf, "CE", expiry, kd) if in_bounds else None
        rows.append(dict(
            minute=ts,
            pred_prev=pred,
            spot=spot,
            pred_move_pts=wi["pred_move_pts"],
            iv_move_pts=wi["iv_move_pts"],
            expected_move_pts=wi["move_pts"],
            wing_k_base=wi["wing_k_base"],
            wing_k_desired=kd,
            in_bounds=in_bounds,
            has_legs=pe is not None and ce is not None,
            note="ENTER" if in_bounds and pe is not None and ce is not None else (
                "wing_above_max" if kd > BT["wing_max"] else (
                    "wing_below_min" if kd < BT["wing_min"] else "no_legs"
                )
            ),
        ))
    return pd.DataFrame(rows)


def main() -> None:
    scored = load_oot_scored()
    pred_map = pw.build_lagged_pred_map(scored, pred_col="MaxExcursionPct" if "pred_q90" not in scored.columns else "pred_q90")
    # use pred_q90 if we had model - for structure test use a placeholder; real run uses oot_scored from notebook
    print("Scored rows:", len(scored), "pred_map keys sample:", len(pred_map))
    if "pred_q90" in scored.columns:
        pred_map = pw.build_lagged_pred_map(scored, "pred_q90")
    iv_map = pw.build_lagged_column_map(scored, "near_atm_iv_mean")

    dates = sorted({pd.Timestamp(k).normalize() for k in pred_map})
    dates = [d for d in dates if OOT_START <= d <= OOT_END]
    print("OOT dates in pred_map:", [str(d.date()) for d in dates])

    for td in dates:
        df = diag_day(td, pred_map, iv_map)
        if df.empty:
            print(f"\n{td.date()}: no data")
            continue
        n_scan = len(df)
        n_pred = df["pred_prev"].notna().sum() if "pred_prev" in df else 0
        first_enter = df.loc[df["note"] == "ENTER", "minute"]
        print(f"\n=== {td.date()} scanned={n_scan} mins (09:45-11:30) ===")
        if not first_enter.empty:
            print(f"  FIRST ENTER: {first_enter.iloc[0]}")
        else:
            print("  NO ENTER all day")
        # show wing_k_desired range when pred valid
        sub = df.loc[df["pred_prev"].notna() & (df["pred_prev"] > 0)] if "pred_prev" in df else df
        if not sub.empty and "wing_k_desired" in sub.columns:
            print(
                f"  wing_k_desired min/max: {sub['wing_k_desired'].min()}-{sub['wing_k_desired'].max()} "
                f"(bounds [{BT['wing_min']},{BT['wing_max']}])"
            )
            print(f"  last minute scanned: {df['minute'].iloc[-1]}")
            # sample every 30 mins + first/last with pred
            show = sub.iloc[[0, len(sub)//2, -1]][[
                "minute", "pred_prev", "expected_move_pts", "iv_move_pts",
                "wing_k_desired", "note",
            ]]
            print(show.to_string(index=False))


if __name__ == "__main__":
    main()
