"""Smoke-test recovery underwater features for one TradeDate."""
from __future__ import annotations

import gc
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
NIFTY = REPO / "data" / "features" / "v1" / "nifty"
COMBINE = NIFTY / "combine_data_strangle_eod_explainable_0930_1030"
SPOT = NIFTY / "NIFTY_SPOT_FEATURES.parquet"
VIX = REPO / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"
OPT = NIFTY / "NIFTY_OPTION_PROCESSED_2024.parquet"

LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5
MONITOR_LAG_MIN = 5
MONITOR_END = dt_time(14, 30)
ONLY_UNDERWATER = True

SPOT_COLS = [
    "RV_15m", "RV_1h", "RV_Mom_15m", "RV_Z_15m", "RV_Z_1h", "RV_Z_1d",
    "VolExpComp_5m_1h", "VolExpComp_15m_1d", "RangeExpComp_15m_1d",
    "NormRange_15m", "Slope_15m", "ATR_15m", "ATR_Rel_15m_1d",
    "RVarAccel_15m", "VWAP_Dist_5m",
]
VIX_COLS = [
    "VIX_MA_15m", "VIX_Mom_5m", "VIX_Mom_15m", "VIX_Mom_1h",
    "VIX_Close_Z_1d", "VIX_Exp_5m_1h", "VIX_Exp_15m_1d", "VIX_Slope_15m",
]
ENTRY_KEEP = [
    "Datetime", "pe_strike", "ce_strike", "ExpiryDate", "TradeDate",
    "pe_offset", "ce_offset", "wing_k", "Spot_Close",
    "pe_IV", "ce_IV", "pair_iv_mean", "pair_credit_pct_spot",
    "pin_dist_pe", "pin_dist_ce",
    "pe_Delta", "ce_Delta", "pe_Gamma", "ce_Gamma", "pe_Vega", "ce_Vega", "pe_Theta", "ce_Theta",
]
OPTION_READ_COLS = [
    "Datetime", "CE_PE", "ExpiryDate", "StrikePrice",
    "Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Theta", "Vega",
]


def entry_px(raw: float) -> float:
    return float(raw) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)


def exit_px(raw: float) -> float:
    return float(raw) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)


def return_pct_from_points(points: float) -> float:
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def _in_monitor_window(ts: pd.Timestamp, entry_ts: pd.Timestamp) -> bool:
    if ts < entry_ts + pd.Timedelta(minutes=MONITOR_LAG_MIN):
        return False
    return ts.time() <= MONITOR_END


def _asof_value(series: pd.Series, ts: pd.Timestamp) -> float:
    if series.empty:
        return np.nan
    if ts in series.index:
        v = series.loc[ts]
        return float(v) if np.ndim(v) == 0 else float(v.iloc[-1])
    prior = series.loc[:ts]
    if prior.empty:
        return np.nan
    return float(prior.iloc[-1])


def _chg(series: pd.Series, ts: pd.Timestamp, minutes: int) -> float:
    now = _asof_value(series, ts)
    past = _asof_value(series, ts - pd.Timedelta(minutes=minutes))
    if not np.isfinite(now) or not np.isfinite(past):
        return np.nan
    return now - past


def _pivot_field(day_opt, leg, expiry, field):
    sub = day_opt.loc[(day_opt["CE_PE"] == leg) & (day_opt["ExpiryDate"] == pd.Timestamp(expiry).normalize())]
    if sub.empty:
        return pd.DataFrame()
    return sub.pivot_table(index="Datetime", columns="StrikePrice", values=field, aggfunc="last").sort_index()


def build_path_frame(pe_px, ce_px, pe_k, ce_k, entry_ts):
    if pe_k not in pe_px.columns or ce_k not in ce_px.columns:
        return None
    times = pe_px.index.intersection(ce_px.index)
    times = times[(times.hour < 15) | ((times.hour == 15) & (times.minute <= 15))]
    times = times[times >= entry_ts]
    if len(times) == 0 or entry_ts not in times:
        return None
    pe_raw = pe_px.loc[times, pe_k].astype(float)
    ce_raw = ce_px.loc[times, ce_k].astype(float)
    ok = pe_raw.notna() & ce_raw.notna()
    pe_raw, ce_raw = pe_raw.loc[ok], ce_raw.loc[ok]
    if pe_raw.empty or entry_ts not in pe_raw.index:
        return None
    pe0, ce0 = entry_px(float(pe_raw.loc[entry_ts])), entry_px(float(ce_raw.loc[entry_ts]))
    credit = pe0 + ce0
    if not np.isfinite(credit) or credit <= 0:
        return None
    pe_x = pe_raw.map(exit_px)
    ce_x = ce_raw.map(exit_px)
    points = (pe0 - pe_x) + (ce0 - ce_x)
    rets = points.map(return_pct_from_points)
    prem = 100.0 * points / credit
    return pd.DataFrame({
        "pe_raw": pe_raw, "ce_raw": ce_raw, "pe_exit": pe_x, "ce_exit": ce_x,
        "points": points, "return_pct": rets, "premium_pnl_pct": prem,
    })


# load entries
comb = pd.read_parquet(COMBINE / "NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2024_Q1_1m.parquet", engine="pyarrow")
keep = [c for c in ENTRY_KEEP if c in comb.columns]
entries = comb[keep].copy()
entries["Datetime"] = pd.to_datetime(entries["Datetime"])
entries["ExpiryDate"] = pd.to_datetime(entries["ExpiryDate"]).dt.normalize()
if "TradeDate" not in entries.columns:
    entries["TradeDate"] = entries["Datetime"].dt.normalize()
else:
    entries["TradeDate"] = pd.to_datetime(entries["TradeDate"]).dt.normalize()
entries["pe_strike"] = entries["pe_strike"].astype(float)
entries["ce_strike"] = entries["ce_strike"].astype(float)
entries = entries.drop_duplicates(subset=["Datetime", "pe_strike", "ce_strike", "ExpiryDate"], keep="last")

day = entries["TradeDate"].min()
day_entries = entries.loc[entries["TradeDate"] == day].copy()
print("smoke day:", day.date(), "entries:", len(day_entries))

day_start, day_end = day.normalize(), day.normalize() + pd.Timedelta(days=1)
day_opt = pd.read_parquet(
    OPT, engine="pyarrow",
    filters=[("Datetime", ">=", day_start), ("Datetime", "<", day_end)],
    columns=OPTION_READ_COLS,
)
day_opt["Datetime"] = pd.to_datetime(day_opt["Datetime"])
day_opt["ExpiryDate"] = pd.to_datetime(day_opt["ExpiryDate"]).dt.normalize()
day_opt["CE_PE"] = day_opt["CE_PE"].astype(str).str.upper()
day_opt["StrikePrice"] = day_opt["StrikePrice"].astype(float)
for c in ["Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Theta", "Vega"]:
    day_opt[c] = pd.to_numeric(day_opt[c], errors="coerce")
day_opt = day_opt.loc[day_opt["Option_Close"] > 0].copy()
print("option rows:", len(day_opt))

spot_all = pd.read_parquet(SPOT, engine="pyarrow")
spot_all["Datetime"] = pd.to_datetime(spot_all["Datetime"])
spot_keep = spot_all[["Datetime"] + [c for c in SPOT_COLS if c in spot_all.columns]].drop_duplicates("Datetime")
vix_all = pd.read_parquet(VIX, engine="pyarrow")
vix_all["Datetime"] = pd.to_datetime(vix_all["Datetime"])
vix_keep = vix_all[["Datetime"] + [c for c in VIX_COLS if c in vix_all.columns]].drop_duplicates("Datetime")

spot_px = day_opt.groupby("Datetime", as_index=False)["Spot_Close"].first()
spot_feat_df = spot_keep.loc[(spot_keep["Datetime"] >= day_start) & (spot_keep["Datetime"] < day_end)].copy()
spot_day = spot_px.merge(spot_feat_df, on="Datetime", how="left")
vix_day = vix_keep.loc[(vix_keep["Datetime"] >= day_start) & (vix_keep["Datetime"] < day_end)].copy()

spot_series = spot_day.drop_duplicates("Datetime").set_index("Datetime")["Spot_Close"].astype(float)
spot_feat = spot_day.drop_duplicates("Datetime").set_index("Datetime")
vix_feat = vix_day.drop_duplicates("Datetime").set_index("Datetime") if not vix_day.empty else pd.DataFrame()

rows = []
n_path_ok = 0
n_monitor = 0
n_pos_mtm = 0
for expiry, g in day_entries.groupby("ExpiryDate", sort=False):
    exp = pd.Timestamp(expiry).normalize()
    pe_px = _pivot_field(day_opt, "PE", exp, "Option_Close")
    ce_px = _pivot_field(day_opt, "CE", exp, "Option_Close")
    pe_iv = _pivot_field(day_opt, "PE", exp, "IV")
    ce_iv = _pivot_field(day_opt, "CE", exp, "IV")
    pe_g = _pivot_field(day_opt, "PE", exp, "Gamma")
    ce_g = _pivot_field(day_opt, "CE", exp, "Gamma")
    pe_d = _pivot_field(day_opt, "PE", exp, "Delta")
    ce_d = _pivot_field(day_opt, "CE", exp, "Delta")
    pe_v = _pivot_field(day_opt, "PE", exp, "Vega")
    ce_v = _pivot_field(day_opt, "CE", exp, "Vega")
    pe_th = _pivot_field(day_opt, "PE", exp, "Theta")
    ce_th = _pivot_field(day_opt, "CE", exp, "Theta")
    if pe_px.empty or ce_px.empty:
        continue
    for _, entry in g.iterrows():
        entry_ts = pd.Timestamp(entry["Datetime"])
        pe_k, ce_k = float(entry["pe_strike"]), float(entry["ce_strike"])
        path = build_path_frame(pe_px, ce_px, pe_k, ce_k, entry_ts)
        if path is None or path.empty:
            continue
        n_path_ok += 1
        pe_iv_s = pe_iv[pe_k] if pe_k in pe_iv.columns else pd.Series(dtype=float)
        ce_iv_s = ce_iv[ce_k] if ce_k in ce_iv.columns else pd.Series(dtype=float)
        for t in path.index:
            t = pd.Timestamp(t)
            if not _in_monitor_window(t, entry_ts):
                continue
            n_monitor += 1
            so_far = path.loc[:t]
            ret_now = float(so_far["return_pct"].iloc[-1])
            if ret_now >= 0:
                n_pos_mtm += 1
                continue
            min_ret = float(so_far["return_pct"].min())
            max_ret = float(so_far["return_pct"].max())
            max_loss = float(max(0.0, -min_ret))
            trough_ts = so_far["return_pct"].idxmin()
            recovery = (ret_now - min_ret) / max_loss if max_loss > 1e-9 else np.nan
            spot_now = _asof_value(spot_series, t)
            pe_iv_now = _asof_value(pe_iv_s, t)
            ce_iv_now = _asof_value(ce_iv_s, t)
            eod_ret = float(path["return_pct"].iloc[-1])
            rows.append({
                "entry_datetime": entry_ts,
                "monitor_datetime": t,
                "wing_k": float(entry.get("wing_k", np.nan)),
                "pe_strike": pe_k,
                "ce_strike": ce_k,
                "minutes_since_entry": (t - entry_ts).total_seconds() / 60.0,
                "return_pct_now": ret_now,
                "min_return_pct_so_far": min_ret,
                "max_return_pct_so_far": max_ret,
                "max_loss_pct_so_far": max_loss,
                "recovery_from_trough": recovery,
                "underwater_depth_pct": -ret_now,
                "pair_iv_mean_now": float(np.nanmean([pe_iv_now, ce_iv_now])),
                "spot_now": spot_now,
                "eod_return_pct": eod_ret,
                "TargetClass": int(eod_ret > 0),
            })

out = pd.DataFrame(rows)
print("paths_ok:", n_path_ok)
print("monitor_candidates:", n_monitor)
print("skipped_non_underwater:", n_pos_mtm)
print("underwater_rows:", len(out))
if len(out):
    print("max return_pct_now (should be <0):", float(out["return_pct_now"].max()))
    print("min minutes_since_entry (should be >=5):", float(out["minutes_since_entry"].min()))
    print("max monitor time:", out["monitor_datetime"].dt.time.max())
    print("pos_rate TargetClass%:", round(100 * out["TargetClass"].mean(), 2))
    print(out.head(5).to_string())
    assert float(out["return_pct_now"].max()) < 0
    assert float(out["minutes_since_entry"].min()) >= 5
    assert out["monitor_datetime"].dt.time.max() <= MONITOR_END
    print("SMOKE OK")
else:
    print("SMOKE WARN: no underwater rows")
