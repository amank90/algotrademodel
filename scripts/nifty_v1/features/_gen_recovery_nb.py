"""Generate recovery-underwater feature notebook."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1\features"
    r"\combine_features_strangle_recovery_underwater_eod.ipynb"
)


def md(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip("\n").split("\n")],
    }


cells: list[dict] = []

cells.append(
    md(
        r"""# Strangle recovery model — underwater features (entry+5m → 14:30)

**Question:** given a short strangle is **currently in loss** at monitor time \(t\), what is P(EOD PnL > 0)?

### Construction
1. Take pair rows from `combine_data_strangle_eod_explainable_0930_1030` (fixed `pe_strike` / `ce_strike` / `ExpiryDate`), **subsampled to every 5m entry** (09:45, 09:50, \ldots).
2. Mark MTM return% from entry → **15:15** (same LOT=65 / CAPITAL=₹225k / 0.5% slippage as EOD target).
3. For monitor times \(t\) with:
   - \(t \in [\text{entry}+5\text{m},\ 14{:}30]\) **every 5 minutes** (entry+5, +10, +15, \ldots)
   - path MTM still uses **1m** bars for trough / max-loss / EOD label
   - `return_pct(t) < 0` (underwater only)
   build **explainable features at \(t\)** (path state, loss momentum, recovery vs trough, IV/greek changes, spot/VIX regime).
4. **Label:** `TargetClass = 1` if `eod_return_pct > 0`, else `0`.

### Outputs
`data/features/v1/nifty/combine_data_strangle_recovery_underwater_eod/NIFTY_RECOVERY_UNDERWATER_{year}_Q{q}_5m.parquet`"""
    )
)

cells.append(
    code(
        r"""from __future__ import annotations

import gc
from time import perf_counter
import json
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import display"""
    )
)

cells.append(
    code(
        r"""# ── Paths & constants ──────────────────────────────────────────────

def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("Could not find workspace root with data/features/ and algotrademodel/")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_eod_explainable_0930_1030"
SPOT_PATH = NIFTY_DIR / "NIFTY_SPOT_FEATURES.parquet"
VIX_PATH = REPO_DIR / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"
OUT_DIR = NIFTY_DIR / "combine_data_strangle_recovery_underwater_eod"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1  # combine entry grain (1m)
YEARS: list[int] | None = None  # None = all combine quarters
SAVE_OUTPUT = True
FORCE_REBUILD = False

# PnL (match target / excursion BT)
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5
SESSION_EOD = dt_time(15, 15)

# Recovery sample window
ENTRY_STEP_MIN = 5           # subsample combine entries to 5m grid (09:45, 09:50, ...)
MONITOR_LAG_MIN = 5          # first sample = entry + 5m
MONITOR_STEP_MIN = 5         # emit rows every 5m; path MTM stays 1m
MONITOR_END = dt_time(14, 30)  # last monitor minute
ONLY_UNDERWATER = True       # return_pct(t) < 0

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
ENTRY_KEEP = JOIN_KEYS + [
    "TradeDate", "pe_offset", "ce_offset", "wing_k", "is_nearest_expiry", "Spot_Close",
    "pe_IV", "ce_IV", "pair_iv_mean", "pair_credit_pct_spot",
    "pin_dist_pe", "pin_dist_ce",
    "pe_Delta", "ce_Delta", "pe_Gamma", "ce_Gamma", "pe_Vega", "ce_Vega", "pe_Theta", "ce_Theta",
]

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

OPTION_READ_COLS = [
    "Datetime", "CE_PE", "ExpiryDate", "StrikePrice",
    "Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Theta", "Vega",
]

REFERENCE_CSV_YEAR = 2024
REFERENCE_CSV_QUARTER = 1
REFERENCE_CSV_MAX_ROWS = 30_000

print("Repo:", REPO_DIR)
print("Combine:", COMBINE_DIR)
print("Out:", OUT_DIR)
print(
    f"Entry subsample: every {ENTRY_STEP_MIN}m from combine | "
    f"Monitor: entry+{MONITOR_LAG_MIN}m step={MONITOR_STEP_MIN}m -> {MONITOR_END} | "
    f"underwater_only={ONLY_UNDERWATER} | "
    f"label EOD={SESSION_EOD} | LOT={LOT_SIZE} capital={CAPITAL_BASE:,.0f}"
)"""
    )
)

cells.append(
    md("## Feature catalog (explainable groups)")
)

cells.append(
    code(
        r"""FEATURE_EXPLAINABILITY = {
    # keys / structure
    "wing_k": "ATM steps each side at entry (from options chain).",
    "is_nearest_expiry": "1 if nearest listed expiry at entry, else 0 (next expiry).",
    "minutes_since_entry": "Minutes from entry to monitor time t.",
    "minutes_to_eod": "Minutes from t until 15:15.",
    "minutes_to_monitor_end": "Minutes from t until 14:30.",
    "day_of_week": "Mon=0 .. Fri=4 at monitor time.",
    # path / PnL state
    "return_pct_now": "Capital return% MTM at t (LOT*points/capital).",
    "premium_pnl_pct_now": "PnL as % of entry credit at t.",
    "min_return_pct_so_far": "Worst (most negative) return% on path entry->t.",
    "max_return_pct_so_far": "Best return% on path entry->t.",
    "max_loss_pct_so_far": "max(0, -min_return_pct_so_far).",
    "recovery_from_trough": "(return_now - min_so_far) / max_loss_so_far; 0 at trough, ~1 near flat.",
    "drawdown_from_peak": "max_so_far - return_now (giveback after any interim profit).",
    "underwater_depth_pct": "-return_pct_now when negative (loss magnitude).",
    # loss momentum
    "return_chg_5m": "return_now - return_{t-5m}.",
    "return_chg_15m": "return_now - return_{t-15m}.",
    "return_chg_30m": "return_now - return_{t-30m}.",
    "return_chg_60m": "return_now - return_{t-60m}.",
    "loss_mom_15m": "Alias: return_chg_15m (negative = loss deepening).",
    "frac_path_underwater": "Fraction of bars entry->t with return<0.",
    "bars_since_trough": "Minutes since path minimum so far.",
    # spot / wing geometry at t
    "spot_now": "Spot at t.",
    "spot_chg_pct_from_entry": "(spot_t - spot_entry)/spot_entry.",
    "pin_dist_pe_now": "|spot - pe_strike|/spot.",
    "pin_dist_ce_now": "|spot - ce_strike|/spot.",
    "nearer_wing_is_pe_now": "1 if closer to PE wing.",
    "pe_moneyness": "spot/pe_strike - 1.",
    "ce_moneyness": "spot/ce_strike - 1.",
    # IV / greeks at t and vs entry
    "pe_IV_now": "PE IV at t.",
    "ce_IV_now": "CE IV at t.",
    "pair_iv_mean_now": "Avg PE/CE IV at t.",
    "pe_IV_chg_from_entry": "PE IV_t - PE IV_entry.",
    "ce_IV_chg_from_entry": "CE IV_t - CE IV_entry.",
    "pair_iv_chg_from_entry": "pair_iv_now - pair_iv_entry.",
    "pe_IV_Mom_15m": "PE IV_t - PE IV_{t-15}.",
    "ce_IV_Mom_15m": "CE IV_t - CE IV_{t-15}.",
    "pe_IV_Mom_30m": "PE IV_t - PE IV_{t-30}.",
    "ce_IV_Mom_30m": "CE IV_t - CE IV_{t-30}.",
    "pe_Gamma_now": "PE gamma at t.",
    "ce_Gamma_now": "CE gamma at t.",
    "pair_gamma_sum_now": "PE+CE gamma.",
    "pe_Delta_now": "PE delta at t.",
    "ce_Delta_now": "CE delta at t.",
    "pe_Vega_now": "PE vega at t.",
    "ce_Vega_now": "CE vega at t.",
    "pe_Theta_now": "PE theta at t.",
    "ce_Theta_now": "CE theta at t.",
    "pe_Gamma_chg_from_entry": "PE gamma_t - PE gamma_entry.",
    "ce_Gamma_chg_from_entry": "CE gamma_t - CE gamma_entry.",
    "pair_gamma_chg_from_entry": "(PE+CE gamma)_t - (PE+CE gamma)_entry.",
    "pe_Delta_chg_from_entry": "PE delta_t - PE delta_entry.",
    "ce_Delta_chg_from_entry": "CE delta_t - CE delta_entry.",
    "pair_delta_chg_from_entry": "(PE+CE delta)_t - (PE+CE delta)_entry.",
    "pe_Vega_chg_from_entry": "PE vega_t - PE vega_entry.",
    "ce_Vega_chg_from_entry": "CE vega_t - CE vega_entry.",
    "pair_vega_chg_from_entry": "(PE+CE vega)_t - (PE+CE vega)_entry.",
    "pe_Theta_chg_from_entry": "PE theta_t - PE theta_entry.",
    "ce_Theta_chg_from_entry": "CE theta_t - CE theta_entry.",
    "pair_theta_chg_from_entry": "(PE+CE theta)_t - (PE+CE theta)_entry.",
    "pair_delta_sum_now": "PE+CE delta (tilt).",
    "pair_delta_neutral_err_now": "|PE+CE delta|.",
    "pair_vega_sum_now": "PE+CE vega.",
    "pair_theta_sum_now": "PE+CE theta.",
    "credit_mark_pct_spot": "(pe_mid+ce_mid)/spot at t (debit to close / spot).",
    # spot / vix regime at t
    "RV_15m": "15m realized vol at t.",
    "RV_1h": "1h realized vol at t.",
    "RV_Mom_15m": "RV momentum.",
    "VolExpComp_15m_1d": "RV_15m/RV_1d expansion.",
    "VolExpComp_5m_1h": "RV_5m/RV_1h expansion.",
    "rv_iv_ratio_15m": "RV_15m / pair_iv_mean_now.",
    "VIX_MA_15m": "India VIX MA at t.",
    "VIX_Mom_15m": "VIX momentum.",
    "vix_iv_ratio": "(VIX/100)/pair_iv_mean_now.",
    # entry context
    "entry_credit": "Entry credit after slippage.",
    "entry_return_pct_ref": "0 at entry by construction (placeholder).",
    "pair_credit_pct_spot_entry": "Entry credit/spot from combine.",
    "pair_iv_mean_entry": "Entry wing IV.",
}

SIGNAL_GROUPS = {
    "time": ["minutes_since_entry", "minutes_to_eod", "minutes_to_monitor_end", "day_of_week"],
    "path_state": [
        "return_pct_now", "premium_pnl_pct_now", "min_return_pct_so_far", "max_return_pct_so_far",
        "max_loss_pct_so_far", "recovery_from_trough", "drawdown_from_peak", "underwater_depth_pct",
        "frac_path_underwater", "bars_since_trough",
    ],
    "loss_momentum": ["return_chg_5m", "return_chg_15m", "return_chg_30m", "return_chg_60m", "loss_mom_15m"],
    "geometry": [
        "wing_k", "is_nearest_expiry", "spot_now", "spot_chg_pct_from_entry", "pin_dist_pe_now", "pin_dist_ce_now",
        "nearer_wing_is_pe_now", "pe_moneyness", "ce_moneyness",
    ],
    "iv_greeks": [
        "pe_IV_now", "ce_IV_now", "pair_iv_mean_now",
        "pe_IV_chg_from_entry", "ce_IV_chg_from_entry", "pair_iv_chg_from_entry",
        "pe_IV_Mom_15m", "ce_IV_Mom_15m", "pe_IV_Mom_30m", "ce_IV_Mom_30m",
        "pe_Gamma_now", "ce_Gamma_now", "pair_gamma_sum_now",
        "pe_Delta_now", "ce_Delta_now", "pe_Vega_now", "ce_Vega_now", "pe_Theta_now", "ce_Theta_now",
        "pe_Gamma_chg_from_entry", "ce_Gamma_chg_from_entry", "pair_gamma_chg_from_entry",
        "pe_Delta_chg_from_entry", "ce_Delta_chg_from_entry", "pair_delta_chg_from_entry",
        "pe_Vega_chg_from_entry", "ce_Vega_chg_from_entry", "pair_vega_chg_from_entry",
        "pe_Theta_chg_from_entry", "ce_Theta_chg_from_entry", "pair_theta_chg_from_entry",
        "pair_delta_sum_now", "pair_delta_neutral_err_now", "pair_vega_sum_now", "pair_theta_sum_now",
        "credit_mark_pct_spot",
    ],
    "spot_vix_regime": SPOT_COLS + ["rv_iv_ratio_15m"] + VIX_COLS + ["vix_iv_ratio"],
    "entry_context": ["entry_credit", "pair_credit_pct_spot_entry", "pair_iv_mean_entry"],
}

MODEL_FEATURE_COLS = []
for g, cols in SIGNAL_GROUPS.items():
    for c in cols:
        if c not in MODEL_FEATURE_COLS:
            MODEL_FEATURE_COLS.append(c)

print(f"Model features: {len(MODEL_FEATURE_COLS)} across groups {list(SIGNAL_GROUPS)}")"""
    )
)

cells.append(md("## Helpers — MTM path + feature builder"))

cells.append(
    code(
        r"""def combine_path(year: int, quarter: int) -> Path:
    return COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def processed_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def out_path(year: int, quarter: int) -> Path:
    return OUT_DIR / f"NIFTY_RECOVERY_UNDERWATER_{year}_Q{quarter}_{MONITOR_STEP_MIN}m.parquet"


def list_combine_quarters() -> list[tuple[int, int]]:
    out = []
    for p in sorted(COMBINE_DIR.glob(f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_Q*_{SAVE_INTERVAL_MIN}m.parquet")):
        parts = p.stem.split("_")
        try:
            out.append((int(parts[-3]), int(parts[-2].replace("Q", ""))))
        except Exception:
            continue
    return out


def entry_px(raw: float) -> float:
    return float(raw) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)


def exit_px(raw: float) -> float:
    return float(raw) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)


def return_pct_from_points(points: float) -> float:
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def _in_monitor_window(ts: pd.Timestamp, entry_ts: pd.Timestamp) -> bool:
    # Keep bars on entry+LAG, +LAG+STEP, ... up to MONITOR_END.
    mins = int(round((ts - entry_ts).total_seconds() / 60.0))
    if mins < MONITOR_LAG_MIN:
        return False
    if ts.time() > MONITOR_END:
        return False
    return (mins - MONITOR_LAG_MIN) % MONITOR_STEP_MIN == 0


def load_entries_quarter(year: int, quarter: int) -> pd.DataFrame:
    path = combine_path(year, quarter)
    if not path.exists():
        return pd.DataFrame()
    df = pd.read_parquet(path, engine="pyarrow")
    keep = [c for c in ENTRY_KEEP if c in df.columns]
    df = df[keep].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    if "TradeDate" not in df.columns:
        df["TradeDate"] = df["Datetime"].dt.normalize()
    else:
        df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    df["pe_strike"] = df["pe_strike"].astype(float)
    df["ce_strike"] = df["ce_strike"].astype(float)
    # Subsample combine entries onto ENTRY_STEP_MIN grid (combine itself stays 1m).
    if ENTRY_STEP_MIN > 1:
        mins = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
        df = df.loc[(mins % ENTRY_STEP_MIN) == 0].copy()
    return df.drop_duplicates(subset=JOIN_KEYS, keep="last").sort_values(JOIN_KEYS).reset_index(drop=True)


def load_options_day(year: int, day: pd.Timestamp) -> pd.DataFrame:
    path = processed_path(year)
    if not path.exists():
        return pd.DataFrame()
    start = pd.Timestamp(day).normalize()
    end = start + pd.Timedelta(days=1)
    df = pd.read_parquet(
        path,
        engine="pyarrow",
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        columns=OPTION_READ_COLS,
    )
    if df.empty:
        return df
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df["StrikePrice"] = df["StrikePrice"].astype(float)
    for c in ["Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Theta", "Vega"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.loc[df["Option_Close"] > 0].copy()


def _pivot_field(day_opt: pd.DataFrame, leg: str, expiry: pd.Timestamp, field: str) -> pd.DataFrame:
    sub = day_opt.loc[
        (day_opt["CE_PE"] == leg) & (day_opt["ExpiryDate"] == pd.Timestamp(expiry).normalize())
    ]
    if sub.empty:
        return pd.DataFrame()
    return (
        sub.pivot_table(index="Datetime", columns="StrikePrice", values=field, aggfunc="last")
        .sort_index()
    )


def _asof_value(series: pd.Series, ts: pd.Timestamp) -> float:
    if series.empty:
        return np.nan
    if ts in series.index:
        v = series.loc[ts]
        return float(v) if np.ndim(v) == 0 else float(v.iloc[-1])
    # prior bar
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


# Load spot / VIX once
spot_all = pd.read_parquet(SPOT_PATH, engine="pyarrow")
spot_all["Datetime"] = pd.to_datetime(spot_all["Datetime"])
spot_keep = spot_all[["Datetime"] + [c for c in SPOT_COLS if c in spot_all.columns]].drop_duplicates("Datetime")
del spot_all

vix_all = pd.read_parquet(VIX_PATH, engine="pyarrow")
vix_all["Datetime"] = pd.to_datetime(vix_all["Datetime"])
vix_keep = vix_all[["Datetime"] + [c for c in VIX_COLS if c in vix_all.columns]].drop_duplicates("Datetime")
del vix_all
gc.collect()
print("Spot/VIX ready", len(spot_keep), len(vix_keep))"""
    )
)

cells.append(
    code(
        r"""def build_path_frame(
    pe_px: pd.DataFrame,
    ce_px: pd.DataFrame,
    pe_k: float,
    ce_k: float,
    entry_ts: pd.Timestamp,
) -> pd.DataFrame | None:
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
    return pd.DataFrame(
        {
            "pe_raw": pe_raw,
            "ce_raw": ce_raw,
            "pe_exit": pe_x,
            "ce_exit": ce_x,
            "points": points,
            "return_pct": rets,
            "premium_pnl_pct": prem,
        }
    )


def features_at_monitor(
    *,
    entry: pd.Series,
    path: pd.DataFrame,
    t: pd.Timestamp,
    pe_iv: pd.Series,
    ce_iv: pd.Series,
    pe_g: pd.Series,
    ce_g: pd.Series,
    pe_d: pd.Series,
    ce_d: pd.Series,
    pe_v: pd.Series,
    ce_v: pd.Series,
    pe_th: pd.Series,
    ce_th: pd.Series,
    spot_series: pd.Series,
) -> dict | None:
    if t not in path.index:
        return None
    entry_ts = pd.Timestamp(entry["Datetime"])
    pe_k = float(entry["pe_strike"])
    ce_k = float(entry["ce_strike"])

    so_far = path.loc[:t]
    ret_now = float(so_far["return_pct"].iloc[-1])
    if ONLY_UNDERWATER and not (ret_now < 0):
        return None

    min_ret = float(so_far["return_pct"].min())
    max_ret = float(so_far["return_pct"].max())
    max_loss = float(max(0.0, -min_ret))
    trough_ts = so_far["return_pct"].idxmin()
    recovery = (ret_now - min_ret) / max_loss if max_loss > 1e-9 else np.nan

    def ret_chg(mins: int) -> float:
        past_ts = t - pd.Timedelta(minutes=mins)
        past = so_far.loc[:past_ts, "return_pct"]
        if past.empty:
            return np.nan
        return ret_now - float(past.iloc[-1])

    spot_now = _asof_value(spot_series, t)
    spot_entry = float(entry.get("Spot_Close", np.nan))
    pin_pe = abs(spot_now - pe_k) / spot_now if np.isfinite(spot_now) and spot_now > 0 else np.nan
    pin_ce = abs(spot_now - ce_k) / spot_now if np.isfinite(spot_now) and spot_now > 0 else np.nan

    pe_iv_now = _asof_value(pe_iv, t)
    ce_iv_now = _asof_value(ce_iv, t)
    pair_iv_now = np.nanmean([pe_iv_now, ce_iv_now])
    pe_iv_ent = float(entry.get("pe_IV", np.nan))
    ce_iv_ent = float(entry.get("ce_IV", np.nan))
    pair_iv_ent = float(entry.get("pair_iv_mean", np.nanmean([pe_iv_ent, ce_iv_ent])))

    pe_g_now, ce_g_now = _asof_value(pe_g, t), _asof_value(ce_g, t)
    pe_d_now, ce_d_now = _asof_value(pe_d, t), _asof_value(ce_d, t)
    pe_v_now, ce_v_now = _asof_value(pe_v, t), _asof_value(ce_v, t)
    pe_th_now, ce_th_now = _asof_value(pe_th, t), _asof_value(ce_th, t)
    pe_g_ent = float(entry.get("pe_Gamma", np.nan))
    ce_g_ent = float(entry.get("ce_Gamma", np.nan))
    pe_d_ent = float(entry.get("pe_Delta", np.nan))
    ce_d_ent = float(entry.get("ce_Delta", np.nan))
    pe_v_ent = float(entry.get("pe_Vega", np.nan))
    ce_v_ent = float(entry.get("ce_Vega", np.nan))
    pe_th_ent = float(entry.get("pe_Theta", np.nan))
    ce_th_ent = float(entry.get("ce_Theta", np.nan))

    def _chg_from_entry(now: float, ent: float) -> float:
        return now - ent if np.isfinite(now) and np.isfinite(ent) else np.nan

    pe_mid = float(so_far["pe_exit"].iloc[-1])
    ce_mid = float(so_far["ce_exit"].iloc[-1])
    credit_mark = (pe_mid + ce_mid) / spot_now if np.isfinite(spot_now) and spot_now > 0 else np.nan

    eod_ret = float(path["return_pct"].iloc[-1])
    row = {
        "entry_datetime": entry_ts,
        "monitor_datetime": t,
        "TradeDate": pd.Timestamp(entry["TradeDate"]).normalize(),
        "pe_strike": pe_k,
        "ce_strike": ce_k,
        "ExpiryDate": pd.Timestamp(entry["ExpiryDate"]).normalize(),
        "pe_offset": entry.get("pe_offset", np.nan),
        "ce_offset": entry.get("ce_offset", np.nan),
        "wing_k": float(entry.get("wing_k", abs(float(entry.get("pe_offset", np.nan))))),
        "is_nearest_expiry": float(entry.get("is_nearest_expiry", np.nan)),
        # time
        "minutes_since_entry": (t - entry_ts).total_seconds() / 60.0,
        "minutes_to_eod": max(0.0, (t.normalize() + pd.Timedelta(hours=15, minutes=15) - t).total_seconds() / 60.0),
        "minutes_to_monitor_end": max(0.0, (t.normalize() + pd.Timedelta(hours=14, minutes=30) - t).total_seconds() / 60.0),
        "day_of_week": float(t.dayofweek),
        # path
        "return_pct_now": ret_now,
        "premium_pnl_pct_now": float(so_far["premium_pnl_pct"].iloc[-1]),
        "min_return_pct_so_far": min_ret,
        "max_return_pct_so_far": max_ret,
        "max_loss_pct_so_far": max_loss,
        "recovery_from_trough": float(recovery) if np.isfinite(recovery) else np.nan,
        "drawdown_from_peak": max_ret - ret_now,
        "underwater_depth_pct": -ret_now,
        "return_chg_5m": ret_chg(5),
        "return_chg_15m": ret_chg(15),
        "return_chg_30m": ret_chg(30),
        "return_chg_60m": ret_chg(60),
        "loss_mom_15m": ret_chg(15),
        "frac_path_underwater": float((so_far["return_pct"] < 0).mean()),
        "bars_since_trough": (t - pd.Timestamp(trough_ts)).total_seconds() / 60.0,
        # geometry
        "spot_now": spot_now,
        "spot_chg_pct_from_entry": (spot_now - spot_entry) / spot_entry if np.isfinite(spot_entry) and spot_entry else np.nan,
        "pin_dist_pe_now": pin_pe,
        "pin_dist_ce_now": pin_ce,
        "nearer_wing_is_pe_now": float(pin_pe <= pin_ce) if np.isfinite(pin_pe) and np.isfinite(pin_ce) else np.nan,
        "pe_moneyness": spot_now / pe_k - 1.0 if np.isfinite(spot_now) and pe_k else np.nan,
        "ce_moneyness": spot_now / ce_k - 1.0 if np.isfinite(spot_now) and ce_k else np.nan,
        # IV / greeks
        "pe_IV_now": pe_iv_now,
        "ce_IV_now": ce_iv_now,
        "pair_iv_mean_now": float(pair_iv_now),
        "pe_IV_chg_from_entry": pe_iv_now - pe_iv_ent if np.isfinite(pe_iv_now) and np.isfinite(pe_iv_ent) else np.nan,
        "ce_IV_chg_from_entry": ce_iv_now - ce_iv_ent if np.isfinite(ce_iv_now) and np.isfinite(ce_iv_ent) else np.nan,
        "pair_iv_chg_from_entry": float(pair_iv_now) - pair_iv_ent if np.isfinite(pair_iv_now) and np.isfinite(pair_iv_ent) else np.nan,
        "pe_IV_Mom_15m": _chg(pe_iv, t, 15),
        "ce_IV_Mom_15m": _chg(ce_iv, t, 15),
        "pe_IV_Mom_30m": _chg(pe_iv, t, 30),
        "ce_IV_Mom_30m": _chg(ce_iv, t, 30),
        "pe_Gamma_now": pe_g_now,
        "ce_Gamma_now": ce_g_now,
        "pair_gamma_sum_now": (pe_g_now + ce_g_now) if np.isfinite(pe_g_now) and np.isfinite(ce_g_now) else np.nan,
        "pe_Delta_now": pe_d_now,
        "ce_Delta_now": ce_d_now,
        "pe_Vega_now": pe_v_now,
        "ce_Vega_now": ce_v_now,
        "pe_Theta_now": pe_th_now,
        "ce_Theta_now": ce_th_now,
        "pe_Gamma_chg_from_entry": _chg_from_entry(pe_g_now, pe_g_ent),
        "ce_Gamma_chg_from_entry": _chg_from_entry(ce_g_now, ce_g_ent),
        "pair_gamma_chg_from_entry": (
            _chg_from_entry(
                (pe_g_now + ce_g_now) if np.isfinite(pe_g_now) and np.isfinite(ce_g_now) else np.nan,
                (pe_g_ent + ce_g_ent) if np.isfinite(pe_g_ent) and np.isfinite(ce_g_ent) else np.nan,
            )
        ),
        "pe_Delta_chg_from_entry": _chg_from_entry(pe_d_now, pe_d_ent),
        "ce_Delta_chg_from_entry": _chg_from_entry(ce_d_now, ce_d_ent),
        "pair_delta_chg_from_entry": (
            _chg_from_entry(
                (pe_d_now + ce_d_now) if np.isfinite(pe_d_now) and np.isfinite(ce_d_now) else np.nan,
                (pe_d_ent + ce_d_ent) if np.isfinite(pe_d_ent) and np.isfinite(ce_d_ent) else np.nan,
            )
        ),
        "pe_Vega_chg_from_entry": _chg_from_entry(pe_v_now, pe_v_ent),
        "ce_Vega_chg_from_entry": _chg_from_entry(ce_v_now, ce_v_ent),
        "pair_vega_chg_from_entry": (
            _chg_from_entry(
                (pe_v_now + ce_v_now) if np.isfinite(pe_v_now) and np.isfinite(ce_v_now) else np.nan,
                (pe_v_ent + ce_v_ent) if np.isfinite(pe_v_ent) and np.isfinite(ce_v_ent) else np.nan,
            )
        ),
        "pe_Theta_chg_from_entry": _chg_from_entry(pe_th_now, pe_th_ent),
        "ce_Theta_chg_from_entry": _chg_from_entry(ce_th_now, ce_th_ent),
        "pair_theta_chg_from_entry": (
            _chg_from_entry(
                (pe_th_now + ce_th_now) if np.isfinite(pe_th_now) and np.isfinite(ce_th_now) else np.nan,
                (pe_th_ent + ce_th_ent) if np.isfinite(pe_th_ent) and np.isfinite(ce_th_ent) else np.nan,
            )
        ),
        "pair_delta_sum_now": (pe_d_now + ce_d_now) if np.isfinite(pe_d_now) and np.isfinite(ce_d_now) else np.nan,
        "pair_delta_neutral_err_now": abs(pe_d_now + ce_d_now) if np.isfinite(pe_d_now) and np.isfinite(ce_d_now) else np.nan,
        "pair_vega_sum_now": (pe_v_now + ce_v_now) if np.isfinite(pe_v_now) and np.isfinite(ce_v_now) else np.nan,
        "pair_theta_sum_now": (pe_th_now + ce_th_now) if np.isfinite(pe_th_now) and np.isfinite(ce_th_now) else np.nan,
        "credit_mark_pct_spot": credit_mark,
        # entry context
        "entry_credit": entry_px(float(so_far["pe_raw"].loc[entry_ts])) + entry_px(float(so_far["ce_raw"].loc[entry_ts])),
        "pair_credit_pct_spot_entry": float(entry.get("pair_credit_pct_spot", np.nan)),
        "pair_iv_mean_entry": pair_iv_ent,
        # labels
        "eod_return_pct": eod_ret,
        "TargetClass": int(eod_ret > 0),
    }
    return row


def process_day(entries_day: pd.DataFrame, day_opt: pd.DataFrame, spot_day: pd.DataFrame, vix_day: pd.DataFrame) -> list[dict]:
    if entries_day.empty or day_opt.empty:
        return []
    if "Spot_Close" in spot_day.columns:
        spot_series = spot_day.drop_duplicates("Datetime").set_index("Datetime")["Spot_Close"].astype(float)
    else:
        spot_series = day_opt.groupby("Datetime")["Spot_Close"].first().astype(float)

    spot_feat = (
        spot_day.drop_duplicates("Datetime").set_index("Datetime")
        if not spot_day.empty else pd.DataFrame()
    )
    vix_feat = (
        vix_day.drop_duplicates("Datetime").set_index("Datetime")
        if not vix_day.empty else pd.DataFrame()
    )

    rows: list[dict] = []
    for expiry, g in entries_day.groupby("ExpiryDate", sort=False):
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

            pe_iv_s = pe_iv[pe_k] if pe_k in pe_iv.columns else pd.Series(dtype=float)
            ce_iv_s = ce_iv[ce_k] if ce_k in ce_iv.columns else pd.Series(dtype=float)
            pe_g_s = pe_g[pe_k] if pe_k in pe_g.columns else pd.Series(dtype=float)
            ce_g_s = ce_g[ce_k] if ce_k in ce_g.columns else pd.Series(dtype=float)
            pe_d_s = pe_d[pe_k] if pe_k in pe_d.columns else pd.Series(dtype=float)
            ce_d_s = ce_d[ce_k] if ce_k in ce_d.columns else pd.Series(dtype=float)
            pe_v_s = pe_v[pe_k] if pe_k in pe_v.columns else pd.Series(dtype=float)
            ce_v_s = ce_v[ce_k] if ce_k in ce_v.columns else pd.Series(dtype=float)
            pe_th_s = pe_th[pe_k] if pe_k in pe_th.columns else pd.Series(dtype=float)
            ce_th_s = ce_th[ce_k] if ce_k in ce_th.columns else pd.Series(dtype=float)

            monitor_times = [
                ts for ts in path.index
                if _in_monitor_window(pd.Timestamp(ts), entry_ts)
            ]
            for t in monitor_times:
                feat = features_at_monitor(
                    entry=entry,
                    path=path,
                    t=pd.Timestamp(t),
                    pe_iv=pe_iv_s,
                    ce_iv=ce_iv_s,
                    pe_g=pe_g_s,
                    ce_g=ce_g_s,
                    pe_d=pe_d_s,
                    ce_d=ce_d_s,
                    pe_v=pe_v_s,
                    ce_v=ce_v_s,
                    pe_th=pe_th_s,
                    ce_th=ce_th_s,
                    spot_series=spot_series,
                )
                if feat is None:
                    continue
                # join spot/vix regime at t
                if not spot_feat.empty and t in spot_feat.index:
                    for c in SPOT_COLS:
                        if c in spot_feat.columns:
                            feat[c] = float(spot_feat.at[t, c]) if np.ndim(spot_feat.at[t, c]) == 0 else float(spot_feat.loc[t, c])
                else:
                    # asof
                    prior = spot_feat.loc[:t] if not spot_feat.empty else pd.DataFrame()
                    for c in SPOT_COLS:
                        feat[c] = float(prior.iloc[-1][c]) if len(prior) and c in prior.columns else np.nan
                if not vix_feat.empty:
                    prior = vix_feat.loc[:t]
                    for c in VIX_COLS:
                        feat[c] = float(prior.iloc[-1][c]) if len(prior) and c in prior.columns else np.nan
                else:
                    for c in VIX_COLS:
                        feat[c] = np.nan

                piv = feat.get("pair_iv_mean_now", np.nan)
                rv15 = feat.get("RV_15m", np.nan)
                vix = feat.get("VIX_MA_15m", np.nan)
                feat["rv_iv_ratio_15m"] = (rv15 / piv) if np.isfinite(rv15) and np.isfinite(piv) and piv > 0 else np.nan
                feat["vix_iv_ratio"] = ((vix / 100.0) / piv) if np.isfinite(vix) and np.isfinite(piv) and piv > 0 else np.nan
                rows.append(feat)
    return rows"""
    )
)

cells.append(md("## Build one quarter"))

cells.append(
    code(
        r"""def build_quarter(year: int, quarter: int) -> pd.DataFrame | None:
    entries = load_entries_quarter(year, quarter)
    if entries.empty:
        print(f"  SKIP no combine entries: {combine_path(year, quarter).name}")
        return None
    if not processed_path(year).exists():
        print(f"  SKIP missing processed options {processed_path(year).name}")
        return None

    print(f"  entries={len(entries):,} days={entries['TradeDate'].nunique()}")
    all_rows: list[dict] = []
    entries = entries.copy()
    entries["_ym"] = entries["TradeDate"].dt.to_period("M")

    for ym, month_entries in entries.groupby("_ym", sort=True):
        t0 = perf_counter()
        month_rows: list[dict] = []
        month_entry_n = len(month_entries)
        month_days = 0
        for day, day_entries in month_entries.groupby("TradeDate", sort=True):
            day = pd.Timestamp(day)
            day_opt = load_options_day(year, day)
            if day_opt.empty:
                continue
            month_days += 1
            day_start, day_end = day.normalize(), day.normalize() + pd.Timedelta(days=1)
            spot_px = day_opt.groupby("Datetime", as_index=False)["Spot_Close"].first()
            spot_feat = spot_keep.loc[(spot_keep["Datetime"] >= day_start) & (spot_keep["Datetime"] < day_end)].copy()
            spot_day = spot_px.merge(spot_feat, on="Datetime", how="left")
            vix_day = vix_keep.loc[(vix_keep["Datetime"] >= day_start) & (vix_keep["Datetime"] < day_end)].copy()
            day_rows = process_day(day_entries, day_opt, spot_day, vix_day)
            month_rows.extend(day_rows)
            del day_opt, day_rows
            gc.collect()
        elapsed = perf_counter() - t0
        print(
            f"    {ym}: days={month_days} entries={month_entry_n:,} -> "
            f"underwater samples={len(month_rows):,} | {elapsed:.1f}s"
        )
        all_rows.extend(month_rows)
        del month_rows
        gc.collect()

    if not all_rows:
        print("  no rows")
        return None
    out = pd.DataFrame(all_rows)
    # ensure feature cols exist
    for c in MODEL_FEATURE_COLS:
        if c not in out.columns:
            out[c] = np.nan
    out = out.sort_values(["entry_datetime", "monitor_datetime", "pe_strike", "ce_strike"]).reset_index(drop=True)
    print(
        f"  result={len(out):,} | pos_rate={100*out['TargetClass'].mean():.1f}% | "
        f"mean return_now={out['return_pct_now'].mean():.4f} | mean recovery={out['recovery_from_trough'].mean():.3f}"
    )
    return out"""
    )
)

cells.append(md("## Run all quarters"))

cells.append(
    code(
        r"""quarters = list_combine_quarters()
if YEARS is not None:
    ys = set(YEARS)
    quarters = [(y, q) for y, q in quarters if y in ys]
if not quarters:
    raise FileNotFoundError(f"No combine files in {COMBINE_DIR}")

catalog = {
    "entry_subsample_minutes": ENTRY_STEP_MIN,
    "monitor_window": {"lag_minutes": MONITOR_LAG_MIN, "step_minutes": MONITOR_STEP_MIN, "end": str(MONITOR_END)},
    "label_eod": str(SESSION_EOD),
    "only_underwater": ONLY_UNDERWATER,
    "lot_size": LOT_SIZE,
    "capital_base": CAPITAL_BASE,
    "model_feature_cols": MODEL_FEATURE_COLS,
    "signal_groups": SIGNAL_GROUPS,
    "feature_explainability": FEATURE_EXPLAINABILITY,
    "target": "TargetClass = 1 if eod_return_pct > 0 else 0",
}
if SAVE_OUTPUT:
    (OUT_DIR / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    print("Wrote SIGNAL_GROUPS.json")

summaries = []
for year, quarter in quarters:
    print(f"\n=== {year} Q{quarter} ===")
    op = out_path(year, quarter)
    if op.exists() and not FORCE_REBUILD:
        print("  reuse", op.name)
        summaries.append({"year": year, "quarter": quarter, "rows": None, "reused": True})
        continue
    df = build_quarter(year, quarter)
    if df is None or df.empty:
        continue
    if SAVE_OUTPUT:
        df.to_parquet(op, index=False)
        print("  saved", op.name)
        if year == REFERENCE_CSV_YEAR and quarter == REFERENCE_CSV_QUARTER:
            csv_p = OUT_DIR / f"NIFTY_RECOVERY_UNDERWATER_{year}_Q{quarter}_{MONITOR_STEP_MIN}m.csv"
            df.head(REFERENCE_CSV_MAX_ROWS).to_csv(csv_p, index=False)
            print("  reference CSV", csv_p.name)
    summaries.append(
        {
            "year": year,
            "quarter": quarter,
            "rows": len(df),
            "pos_rate_pct": float(100 * df["TargetClass"].mean()),
            "mean_return_now": float(df["return_pct_now"].mean()),
            "mean_recovery": float(df["recovery_from_trough"].mean()),
            "reused": False,
        }
    )
    del df
    gc.collect()

summary_df = pd.DataFrame(summaries)
display(summary_df)
print("Done. Total rows:", int(summary_df["rows"].fillna(0).sum()) if len(summary_df) else 0)"""
    )
)

cells.append(md("## Sample peek"))

cells.append(
    code(
        r"""sample_path = out_path(REFERENCE_CSV_YEAR, REFERENCE_CSV_QUARTER)
if not sample_path.exists():
    cands = sorted(OUT_DIR.glob(f"NIFTY_RECOVERY_UNDERWATER_*_{MONITOR_STEP_MIN}m.parquet"))
    sample_path = cands[0] if cands else None
if sample_path is None:
    print("No output yet — run build cell first.")
else:
    sample = pd.read_parquet(sample_path, engine="pyarrow")
    print("Reading:", sample_path.name, "|", f"{len(sample):,}", "rows")
    show = [c for c in [
        "entry_datetime", "monitor_datetime", "wing_k", "is_nearest_expiry", "pe_strike", "ce_strike",
        "return_pct_now", "max_loss_pct_so_far", "recovery_from_trough",
        "return_chg_15m", "return_chg_60m", "pin_dist_pe_now", "pair_iv_mean_now",
        "pe_IV_chg_from_entry", "ce_IV_chg_from_entry",
        "pe_Delta_chg_from_entry", "ce_Delta_chg_from_entry",
        "pe_Gamma_chg_from_entry", "ce_Gamma_chg_from_entry",
        "pe_Vega_chg_from_entry", "ce_Vega_chg_from_entry",
        "pe_Theta_chg_from_entry", "ce_Theta_chg_from_entry",
        "rv_iv_ratio_15m", "VIX_MA_15m",
        "eod_return_pct", "TargetClass",
    ] if c in sample.columns]
    display(sample[show].head(12))
    print("underwater check: max return_pct_now =", float(sample["return_pct_now"].max()))
    print("pos rate =", f"{100*sample['TargetClass'].mean():.1f}%")
    display(sample[show].describe())"""
    )
)

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "cells": cells,
}
NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", NB, "cells", len(cells))
