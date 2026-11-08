"""Diagnose entry scan minute-by-minute for Jan 2024 w2 OOT."""
from __future__ import annotations

import pickle
import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import backtest_pred_excursion_wing_strangle_eod as pw  # noqa: E402

MODEL = REPO / (
    "data/models/v1/nifty/excursion_eod_close_q90_end_20240105_jan2024w2_monfri_weeks/"
    "excursion_eod_close_q90_end_20240105_jan2024w2_monfri_weeks_exp_6m_train_lgbm_q90_20260830_154917.pkl"
)
COMBINE = REPO / "data/features/v1/nifty/combine_data_excursion_eod_close_1m/NIFTY_COMBINED_EXCURSION_eod_close_2024_Q1_1m.parquet"
FEAT = REPO / "data/features/v1/nifty"

with open(MODEL, "rb") as f:
    art = pickle.load(f)
model, feats, medians = art["model"], art["feature_cols"], art["median_fill"]

df = pd.read_parquet(COMBINE)
df["Datetime"] = pd.to_datetime(df["Datetime"])
oot = df[
    (df["Datetime"].dt.normalize() >= "2024-01-08") & (df["Datetime"].dt.normalize() <= "2024-01-12")
].copy()
X = pd.DataFrame(index=oot.index)
for c in feats:
    X[c] = pd.to_numeric(oot[c], errors="coerce") if c in oot.columns else np.nan
for c in X.columns:
    if X[c].isna().any():
        X[c] = X[c].fillna(medians[c])
oot["pred_q90"] = model.predict(X, num_iteration=model.num_trees())

pred_map = pw.build_lagged_pred_map(oot, "pred_q90")
iv_map = pw.build_lagged_column_map(oot, "near_atm_iv_mean")

WING_MIN, WING_MAX = 2, 6
elc = dt_time(11, 30)

for td in pd.date_range("2024-01-08", "2024-01-12", freq="B"):
    day = pw.load_option_day(FEAT, pd.Timestamp(td))
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    mins = pw._entry_scan_minutes(sorted(day["Datetime"].unique()), entry_last_chance=elc)
    exp = None
    for m in mins:
        exp = pw.select_near_expiry(day.loc[day["Datetime"] == m], td)
        if exp is not None:
            break
    if exp is None:
        print(td.date(), "no expiry")
        continue
    dn = pw.filter_nearest_expiry(day, exp)
    dte = (pd.Timestamp(exp).normalize() - pd.Timestamp(td).normalize()).days
    ks: list[tuple] = []
    for m in mins:
        ts = pd.Timestamp(m)
        p = pred_map.get(ts, np.nan)
        if not np.isfinite(p) or p <= 0:
            continue
        mdf = dn.loc[dn["Datetime"] == m]
        if mdf.empty:
            continue
        spot = float(mdf["Spot_Close"].iloc[0])
        iv = iv_map.get(ts, np.nan)
        if not np.isfinite(iv):
            iv = pw._atm_iv_from_minute_df(mdf, exp)
        wi = pw.wing_from_pred_excursion(
            spot,
            p,
            atm_iv=iv,
            tte_days=dte,
            use_iv_move_floor=True,
            iv_move_k=1.28,
            strike_step=50,
            wing_min=WING_MIN,
            wing_max=WING_MAX,
            wing_offset_mode="ceil",
            wing_offset_buffer=1,
        )
        ks.append(
            (
                ts.strftime("%H:%M"),
                int(wi["wing_k_desired"]),
                round(float(wi["pred_move_pts"]), 1),
                round(float(wi["iv_move_pts"]), 1),
            )
        )
    if not ks:
        print(td.date(), "no pred minutes")
        continue
    kvals = [k for _, k, _, _ in ks]
    enter = next((x for x in ks if WING_MIN <= x[1] <= WING_MAX), None)
    print(
        f"{td.date()} scan={len(mins)} with_pred={len(ks)} wing_k [{min(kvals)}-{max(kvals)}] "
        f"first={ks[0][0]} last={ks[-1][0]} ENTER@{enter[0] if enter else 'NONE'}"
        f" wing={enter[1] if enter else '-'}"
    )
    if not enter:
        print("  sample:", ks[0], ks[len(ks) // 2], ks[-1])
