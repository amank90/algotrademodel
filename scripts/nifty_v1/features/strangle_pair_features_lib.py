"""Strangle pair option features (from option_features_nifty_strangle_pair_1m.ipynb)."""
from __future__ import annotations

import gc
import time
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from IPython.display import display
except ImportError:  # pragma: no cover
    def display(x):  # type: ignore[misc]
        print(x)

SAVE_INTERVAL_MIN = 1
YEAR_START = 2021
YEAR_END = pd.Timestamp.now().year
SAVE_OUTPUT = True
WARMUP_PRIOR_Q_FOR_Q1 = True
BENCHMARK_QUARTER: tuple[int, int] | None = None

WING_MAX = 10  # explore ATM, ATM±1 … ATM±10 (symmetric PE −k / CE +k)
N_ENTRY_EXPIRIES = 2  # nearest expiry + next expiry at each minute


def build_strangle_pairs(max_wing: int = WING_MAX) -> list[dict[str, int]]:
    return [{"pe_offset": -k, "ce_offset": k} for k in range(max_wing + 1)]


STRANGLE_PAIRS: list[dict[str, int]] = build_strangle_pairs()
ENTRY_TIME = dt_time(9, 30)
ENTRY_LAST_CHANCE = dt_time(10, 30)

MOMENTUM_BARS = 15
SURFACE_OFFSET_RADIUS = WING_MAX

TARGET_JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]

OPTION_READ_COLS = [
    "Datetime", "CE_PE", "ExpiryDate", "StrikePrice", "Option_Close",
    "Spot_Close", "Spot_Close_Rounded", "TimeToExpiry",
    "Volume", "OpenInterest", "IV", "Delta", "Gamma", "Theta", "Vega",
]

LEG_RAW_COLS = [
    "Option_Close", "IV", "Delta", "Gamma", "Theta", "Vega",
    "Volume", "OpenInterest",
]
LEG_ENGINEERED_COLS = [
    "TTE_Minutes", "LogMoneyness", "Gamma_x_TTE_Min",
    "IV_minus_ATMIV", "IV_over_ATMIV", "IV_Slope", "IV_Curvature",
    "IV_Mom_15m", "OI_Chg_15m", "Vol_Chg_15m", "Gamma_Chg_15m", "Vega_Chg_15m",
]
LEG_FEATURE_COLS = LEG_RAW_COLS + LEG_ENGINEERED_COLS

PAIR_RANK_COLS = [
    "rank_credit_pct",
    "rank_yield_pct",
    "rank_iv_mean_pct",
    "rank_width_pct",
]

PAIR_FEATURE_COLS = [
    "pair_credit",
    "pair_iv_mean",
    "pair_iv_spread",
    "pair_iv_ratio",
    "pair_delta_sum",
    "pair_delta_diff",
    "pair_gamma_sum",
    "pair_vega_sum",
    "pair_theta_sum",
    "pair_strike_width",
    "pair_moneyness_spread",
    "pair_oi_sum",
    "pair_volume_sum",
    "pair_credit_yield",
    "pair_credit_pct_spot",
    "pair_theta_over_credit",
    "pair_vega_over_credit",
    "pair_gamma_over_credit",
    "pair_oi_imbalance",
    "pair_vol_imbalance",
    "pair_min_leg_oi",
    "pair_min_leg_volume",
    "log_pair_oi_sum",
    "log_pair_volume_sum",
    "pin_dist_pe",
    "pin_dist_ce",
    "pin_dist_min",
    "pe_ce_price_ratio",
    "pair_delta_neutral_err",
    "pair_skew_proxy",
    "pair_iv_mom_sum",
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
]

KEY_COLS = [
    "Datetime", "TradeDate", "pe_offset", "ce_offset",
    "pe_strike", "ce_strike", "ExpiryDate", "Spot_Close",
]
OUTPUT_COLS = KEY_COLS + [
    f"pe_{c}" for c in LEG_FEATURE_COLS
] + [
    f"ce_{c}" for c in LEG_FEATURE_COLS
] + PAIR_FEATURE_COLS + PAIR_RANK_COLS

MOM_TAIL_COLS = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "IV", "OpenInterest", "Volume", "Gamma", "Vega"]


def quarter_months(quarter: int) -> tuple[int, int, int]:
    m0 = (quarter - 1) * 3 + 1
    return (m0, m0 + 1, m0 + 2)


def iter_month_ranges(year: int, months: tuple[int, ...] | None = None):
    month_list = months if months is not None else tuple(range(1, 13))
    for month in month_list:
        start = pd.Timestamp(year=year, month=month, day=1)
        end = (
            pd.Timestamp(year=year + 1, month=1, day=1)
            if month == 12
            else pd.Timestamp(year=year, month=month + 1, day=1)
        )
        yield start, end


# --- cell 4 ---
def _time_ge(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() >= t


def _time_le(ts: pd.Timestamp, t: dt_time) -> bool:
    return ts.time() <= t


def _norm_expiry(exp) -> pd.Timestamp:
    return pd.Timestamp(exp).normalize()


def _normalize_option_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).astype("datetime64[ns]")
    if "Option_Type" not in out.columns and "CE_PE" in out.columns:
        out = out.rename(columns={"CE_PE": "Option_Type"})
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    if "TimeToExpiry" in out.columns:
        out["TTE_Minutes"] = out["TimeToExpiry"].astype(float) * 365.25 * 24.0 * 60.0
    out["_exp_norm"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    return out


def add_atm_offset(df: pd.DataFrame) -> pd.DataFrame:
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


def add_point_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["LogMoneyness"] = np.log(out["Spot_Close"] / out["StrikePrice"])
    out["Gamma_x_TTE_Min"] = out["Gamma"] * out["TTE_Minutes"]
    return out


def _iv_at_offset_array(x: np.ndarray, y: np.ndarray, target: float, radius: int) -> float:
    hit = np.isclose(x, target)
    if hit.any():
        return float(y[hit][0])
    for d in range(1, radius + 1):
        for off in (target + d, target - d):
            hit = np.isclose(x, off)
            if hit.any():
                return float(y[hit][0])
    return np.nan


def _batch_surface_metrics(wide: pd.DataFrame, meta_cols: list[str]) -> pd.DataFrame:
    off_cols = sorted([c for c in wide.columns if c not in meta_cols], key=float)
    iv_mat = wide[off_cols].to_numpy(dtype=np.float64)
    x_all = np.array([float(c) for c in off_cols], dtype=np.float64)
    n = iv_mat.shape[0]
    slopes = np.full(n, np.nan)
    curvs = np.full(n, np.nan)
    atm = np.full(n, np.nan)
    R = SURFACE_OFFSET_RADIUS
    for i in range(n):
        row = iv_mat[i]
        ok = np.isfinite(row)
        cnt = int(ok.sum())
        if cnt < 1:
            continue
        x, y = x_all[ok], row[ok]
        atm[i] = _iv_at_offset_array(x, y, 0.0, R)
        if cnt < 2:
            continue
        if cnt >= 3:
            c2, c1, _ = np.polyfit(x, y, 2)
            slopes[i] = c1
            curvs[i] = 2.0 * c2
        else:
            c1, _ = np.polyfit(x, y, 1)
            slopes[i] = c1
    return pd.DataFrame({"IV_ATM": atm, "IV_Slope": slopes, "IV_Curvature": curvs})


def add_surface_features(df: pd.DataFrame) -> pd.DataFrame:
    idx = ["Datetime", "ExpiryDate", "Option_Type"]
    ladder = df.loc[
        df["ATM_Offset"].notna() & df["IV"].notna(),
        idx + ["ATM_Offset", "IV"],
    ].copy()
    if ladder.empty:
        out = df.copy()
        for col in ("IV_minus_ATMIV", "IV_over_ATMIV", "IV_Slope", "IV_Curvature"):
            out[col] = np.nan
        return out
    ladder["ATM_Offset"] = ladder["ATM_Offset"].astype(int)
    ladder = ladder.loc[ladder["ATM_Offset"].between(-SURFACE_OFFSET_RADIUS, SURFACE_OFFSET_RADIUS)]
    ladder = ladder.groupby(idx + ["ATM_Offset"], as_index=False)["IV"].median()
    wide = ladder.pivot(index=idx, columns="ATM_Offset", values="IV").reset_index()
    wide.columns = [str(c) if c not in idx else c for c in wide.columns]
    metrics = _batch_surface_metrics(wide, meta_cols=idx)
    surface = pd.concat([wide[idx], metrics], axis=1)
    out = df.merge(surface, on=idx, how="left")
    out["IV_minus_ATMIV"] = out["IV"] - out["IV_ATM"]
    out["IV_over_ATMIV"] = out["IV"] / out["IV_ATM"]
    return out.drop(columns=["IV_ATM"])


def add_momentum_features(
    df: pd.DataFrame, tail: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    grp_keys = ["ExpiryDate", "StrikePrice", "Option_Type"]
    sort_cols = ["Datetime", "ExpiryDate", "StrikePrice", "Option_Type"]
    if tail is not None and not tail.empty:
        tail = tail.rename(columns={"CE_PE": "Option_Type"}) if "CE_PE" in tail.columns else tail
        combined = pd.concat([tail, df], ignore_index=True).sort_values(sort_cols)
    else:
        combined = df.sort_values(sort_cols)
    g = combined.groupby(grp_keys, sort=False)

    def _mom(series: pd.Series) -> pd.Series:
        lag = series.shift(MOMENTUM_BARS)
        out = series - lag
        out[series.isna() | lag.isna()] = np.nan
        return out

    combined["IV_Mom_15m"] = g["IV"].transform(_mom)
    combined["OI_Chg_15m"] = g["OpenInterest"].transform(_mom)
    combined["Vol_Chg_15m"] = g["Volume"].transform(_mom)
    combined["Gamma_Chg_15m"] = g["Gamma"].transform(_mom)
    combined["Vega_Chg_15m"] = g["Vega"].transform(_mom)

    if tail is not None and not tail.empty:
        out = combined.iloc[len(tail):].copy()
    else:
        out = combined.copy()
    new_tail = combined.groupby(grp_keys, sort=False).tail(MOMENTUM_BARS)
    tail_cols = ["Datetime", "ExpiryDate", "StrikePrice", "Option_Type", "IV", "OpenInterest", "Volume", "Gamma", "Vega"]
    return out, new_tail[[c for c in tail_cols if c in new_tail.columns]]


def _entry_expiries(minute_df: pd.DataFrame, n: int = N_ENTRY_EXPIRIES) -> list[pd.Timestamp]:
    """Up to n expiries at this minute: nearest TTE first, then next."""
    if minute_df.empty or minute_df["TTE_Minutes"].isna().all():
        return []
    sub = minute_df.dropna(subset=["TTE_Minutes", "_exp_norm"])
    if sub.empty:
        return []
    by_exp = (
        sub.groupby("_exp_norm", as_index=False)["TTE_Minutes"]
        .min()
        .sort_values(["TTE_Minutes", "_exp_norm"])
    )
    return [_norm_expiry(e) for e in by_exp["_exp_norm"].head(n)]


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
    minute_df: pd.DataFrame,
    pe_offset: int,
    ce_offset: int,
    expiry: pd.Timestamp,
) -> tuple[pd.Series, pd.Series, pd.Timestamp] | None:
    pe_row = _pick_leg_for_expiry(minute_df, "PE", pe_offset, expiry)
    ce_row = _pick_leg_for_expiry(minute_df, "CE", ce_offset, expiry)
    if pe_row is None or ce_row is None:
        return None
    return pe_row, ce_row, _norm_expiry(expiry)


def _safe_div(numer: float, denom: float) -> float:
    if not np.isfinite(numer) or not np.isfinite(denom) or denom == 0:
        return np.nan
    return float(numer / denom)


def add_cross_section_ranks(df: pd.DataFrame) -> pd.DataFrame:
    """Within-minute percentile ranks for pair-level contrast."""
    if df.empty:
        return df
    out = df.copy()
    rank_specs = [
        ("pair_credit", "rank_credit_pct"),
        ("pair_credit_yield", "rank_yield_pct"),
        ("pair_iv_mean", "rank_iv_mean_pct"),
        ("pair_strike_width", "rank_width_pct"),
    ]
    for src, dst in rank_specs:
        if src not in out.columns:
            out[dst] = np.nan
            continue
        out[dst] = out.groupby("Datetime", sort=False)[src].rank(pct=True, method="average")
    return out


def _leg_features(row: pd.Series, prefix: str) -> dict:
    out = {}
    for col in LEG_FEATURE_COLS:
        val = row.get(col, np.nan)
        out[f"{prefix}_{col}"] = float(val) if pd.notna(val) else np.nan
    return out


def _pair_features(pe_row: pd.Series, ce_row: pd.Series) -> dict:
    pe_px = float(pe_row["Option_Close"])
    ce_px = float(ce_row["Option_Close"])
    pe_iv = float(pe_row.get("IV", np.nan))
    ce_iv = float(ce_row.get("IV", np.nan))
    pe_delta = float(pe_row.get("Delta", np.nan))
    ce_delta = float(ce_row.get("Delta", np.nan))
    pe_lm = float(pe_row.get("LogMoneyness", np.nan))
    ce_lm = float(ce_row.get("LogMoneyness", np.nan))
    pe_oi = float(pe_row.get("OpenInterest", np.nan))
    ce_oi = float(ce_row.get("OpenInterest", np.nan))
    pe_vol = float(pe_row.get("Volume", np.nan))
    ce_vol = float(ce_row.get("Volume", np.nan))
    pe_strike = float(pe_row["StrikePrice"])
    ce_strike = float(ce_row["StrikePrice"])
    spot = float(pe_row.get("Spot_Close", ce_row.get("Spot_Close", np.nan)))
    credit = pe_px + ce_px
    iv_mean = np.nanmean([pe_iv, ce_iv])
    width = ce_strike - pe_strike
    gamma_sum = float(pe_row.get("Gamma", np.nan)) + float(ce_row.get("Gamma", np.nan))
    vega_sum = float(pe_row.get("Vega", np.nan)) + float(ce_row.get("Vega", np.nan))
    theta_sum = float(pe_row.get("Theta", np.nan)) + float(ce_row.get("Theta", np.nan))
    delta_sum = (
        pe_delta + ce_delta if np.isfinite(pe_delta) and np.isfinite(ce_delta) else np.nan
    )
    oi_sum = pe_oi + ce_oi if np.isfinite(pe_oi) and np.isfinite(ce_oi) else np.nan
    vol_sum = pe_vol + ce_vol if np.isfinite(pe_vol) and np.isfinite(ce_vol) else np.nan
    pe_skew = float(pe_row.get("IV_minus_ATMIV", np.nan))
    ce_skew = float(ce_row.get("IV_minus_ATMIV", np.nan))
    pe_iv_mom = float(pe_row.get("IV_Mom_15m", np.nan))
    ce_iv_mom = float(ce_row.get("IV_Mom_15m", np.nan))
    tte_min = float(pe_row.get("TTE_Minutes", np.nan))

    out = {
        "pair_credit": credit,
        "pair_iv_mean": iv_mean,
        "pair_iv_spread": ce_iv - pe_iv if np.isfinite(pe_iv) and np.isfinite(ce_iv) else np.nan,
        "pair_iv_ratio": ce_iv / pe_iv if np.isfinite(pe_iv) and pe_iv > 0 else np.nan,
        "pair_delta_sum": delta_sum,
        "pair_delta_diff": ce_delta - pe_delta if np.isfinite(pe_delta) and np.isfinite(ce_delta) else np.nan,
        "pair_gamma_sum": gamma_sum,
        "pair_vega_sum": vega_sum,
        "pair_theta_sum": theta_sum,
        "pair_strike_width": width,
        "pair_moneyness_spread": ce_lm - pe_lm if np.isfinite(pe_lm) and np.isfinite(ce_lm) else np.nan,
        "pair_oi_sum": oi_sum,
        "pair_volume_sum": vol_sum,
        "pair_credit_yield": _safe_div(credit, width) if width > 0 else np.nan,
        "pair_credit_pct_spot": _safe_div(credit, spot) if spot > 0 else np.nan,
        "pair_theta_over_credit": _safe_div(theta_sum, credit),
        "pair_vega_over_credit": _safe_div(vega_sum, credit),
        "pair_gamma_over_credit": _safe_div(gamma_sum, credit),
        "pair_oi_imbalance": _safe_div(pe_oi - ce_oi, oi_sum),
        "pair_vol_imbalance": _safe_div(pe_vol - ce_vol, vol_sum),
        "pair_min_leg_oi": float(np.nanmin([pe_oi, ce_oi])),
        "pair_min_leg_volume": float(np.nanmin([pe_vol, ce_vol])),
        "log_pair_oi_sum": float(np.log1p(oi_sum)) if np.isfinite(oi_sum) and oi_sum >= 0 else np.nan,
        "log_pair_volume_sum": float(np.log1p(vol_sum)) if np.isfinite(vol_sum) and vol_sum >= 0 else np.nan,
        "pin_dist_pe": _safe_div(abs(spot - pe_strike), spot) if spot > 0 else np.nan,
        "pin_dist_ce": _safe_div(abs(spot - ce_strike), spot) if spot > 0 else np.nan,
        "pe_ce_price_ratio": _safe_div(pe_px, ce_px),
        "pair_delta_neutral_err": abs(delta_sum) if np.isfinite(delta_sum) else np.nan,
        "pair_skew_proxy": (
            ce_skew - pe_skew if np.isfinite(pe_skew) and np.isfinite(ce_skew) else np.nan
        ),
        "pair_iv_mom_sum": (
            pe_iv_mom + ce_iv_mom if np.isfinite(pe_iv_mom) and np.isfinite(ce_iv_mom) else np.nan
        ),
        "tte_days": tte_min / (60.0 * 24.0) if np.isfinite(tte_min) else np.nan,
    }
    pin_pe = out["pin_dist_pe"]
    pin_ce = out["pin_dist_ce"]
    out["pin_dist_min"] = (
        float(min(pin_pe, pin_ce)) if np.isfinite(pin_pe) and np.isfinite(pin_ce) else np.nan
    )
    return out


# --- cell 6 ---
def read_processed_month(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame()
    filters = [("Datetime", ">=", start), ("Datetime", "<", end)]
    df = pd.read_parquet(path, engine="pyarrow", filters=filters, columns=OPTION_READ_COLS)
    if df.empty:
        return df
    return _normalize_option_df(df).sort_values(
        ["Datetime", "Option_Type", "ExpiryDate", "StrikePrice"]
    ).reset_index(drop=True)


def engineer_month_features(
    df: pd.DataFrame, mom_tail: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    if df.empty:
        return df, mom_tail if mom_tail is not None else pd.DataFrame()
    df = add_atm_offset(df)
    df = add_point_features(df)
    df = add_surface_features(df)
    df, mom_tail = add_momentum_features(df, mom_tail)
    df = df.loc[df["Option_Close"] > 0].copy()
    return df, mom_tail


def process_one_day(day_df: pd.DataFrame, pairs: list[dict[str, int]]) -> list[dict]:
    if day_df.empty:
        return []
    minutes_sorted = sorted(day_df["Datetime"].unique())
    minute_groups = {m: day_df.loc[day_df["Datetime"] == m] for m in minutes_sorted}
    trade_date = pd.Timestamp(minutes_sorted[0]).normalize()
    rows: list[dict] = []

    for minute in minutes_sorted:
        ts = pd.Timestamp(minute)
        if not _time_ge(ts, ENTRY_TIME) or _time_ge(ts, ENTRY_LAST_CHANCE):
            continue
        mdf = minute_groups[minute]
        expiries = _entry_expiries(mdf)
        nearest_exp = expiries[0] if expiries else None
        for expiry in expiries:
            for pair in pairs:
                pe_off, ce_off = int(pair["pe_offset"]), int(pair["ce_offset"])
                picked = _pick_strangle_legs(mdf, pe_off, ce_off, expiry)
                if picked is None:
                    continue
                pe_row, ce_row, expiry = picked
                if pe_row["Option_Close"] <= 0 or ce_row["Option_Close"] <= 0:
                    continue
                spot = pe_row.get("Spot_Close", ce_row.get("Spot_Close", np.nan))
                row = {
                    "Datetime": ts,
                    "TradeDate": trade_date,
                    "pe_offset": pe_off,
                    "ce_offset": ce_off,
                    "pe_strike": float(pe_row["StrikePrice"]),
                    "ce_strike": float(ce_row["StrikePrice"]),
                    "ExpiryDate": _norm_expiry(expiry),
                    "Spot_Close": float(spot) if pd.notna(spot) else np.nan,
                    "wing_k": float(abs(pe_off)),
                    "is_nearest_expiry": int(
                        nearest_exp is not None and _norm_expiry(expiry) == nearest_exp
                    ),
                }
                row.update(_leg_features(pe_row, "pe"))
                row.update(_leg_features(ce_row, "ce"))
                row.update(_pair_features(pe_row, ce_row))
                rows.append(row)
    return rows


MONTH_SUMMARY_NUM_COLS = [
    "pair_credit", "pair_iv_mean", "pair_iv_spread",
    "pe_IV", "ce_IV", "pe_Delta", "ce_Delta",
]
MONTH_SUMMARY_NULL_COLS = [
    "pe_IV_Slope", "ce_IV_Slope", "pe_IV_Mom_15m", "ce_IV_Mom_15m",
]
MONTH_SAMPLE_COLS = [
    "Datetime", "pe_offset", "ce_offset", "pe_strike", "ce_strike",
    "ExpiryDate", "Spot_Close",
    "pe_Option_Close", "ce_Option_Close", "pair_credit",
    "pe_IV", "ce_IV", "pair_iv_spread", "pair_delta_sum",
]


def print_month_summary(df: pd.DataFrame, label: str, indent: str = "      ") -> None:
    """Pair-row count, key feature stats, and null rates after each month."""
    if df.empty:
        print(f"{indent}{label}: no pair rows")
        return
    n_total = len(df)
    n_days = df["TradeDate"].nunique() if "TradeDate" in df.columns else df["Datetime"].dt.normalize().nunique()
    n_exp = df["ExpiryDate"].nunique() if "ExpiryDate" in df.columns else 0
    print(f"{indent}{label} — pair rows: {n_total:,}  session days: {n_days}  expiries: {n_exp}")
    for col in MONTH_SUMMARY_NUM_COLS:
        if col not in df.columns:
            continue
        s = df[col].astype(float)
        print(
            f"{indent}  {col}: mean {s.mean():8.3f}  median {s.median():8.3f}  "
            f"min {s.min():8.3f}  max {s.max():8.3f}"
        )
    null_parts = []
    for col in MONTH_SUMMARY_NULL_COLS:
        if col not in df.columns:
            continue
        null_pct = 100.0 * df[col].isna().sum() / n_total
        null_parts.append(f"{col}={null_pct:.1f}%")
    if null_parts:
        print(f"{indent}  null %: " + "  ".join(null_parts))


def print_month_samples(df: pd.DataFrame, label: str, n: int = 5, indent: str = "      ") -> None:
    """Show n example pair rows after monthly stats."""
    if df.empty:
        print(f"{indent}{label}: no samples (empty month)")
        return
    cols = [c for c in MONTH_SAMPLE_COLS if c in df.columns]
    sample = df.sort_values("Datetime").head(n)[cols]
    print(f"{indent}{label} — {min(n, len(df))} sample row(s):")
    with pd.option_context("display.max_columns", None, "display.width", None):
        display(sample.reset_index(drop=True))


def print_quarter_summary(df: pd.DataFrame, year: int, quarter: int, indent: str = "  ") -> None:
    label = f"{year} Q{quarter} quarter total"
    print_month_summary(df, label, indent=indent)
    print_month_samples(df, label, indent=indent)


def process_one_quarter(
    year: int, quarter: int, pairs: list[dict[str, int]], *, mom_tail: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    in_path = processed_path(year)
    if not in_path.exists():
        print(f"  Q{quarter}: skip (missing {in_path.name})")
        return pd.DataFrame(), mom_tail

    months = quarter_months(quarter)
    all_rows: list[dict] = []
    t_quarter = time.perf_counter()
    print(f"  Q{quarter} ({months[0]:02d}–{months[2]:02d}) <- {in_path.name}")

    for start, end in iter_month_ranges(year, months):
        t_month = time.perf_counter()
        month_label = f"{start:%Y-%m}"
        month_df = read_processed_month(in_path, start, end)
        if month_df.empty:
            print(f"    {month_label}: no option data")
            continue

        month_df, mom_tail = engineer_month_features(month_df, mom_tail)
        month_rows: list[dict] = []
        n_days = 0
        for _, day_df in month_df.groupby(month_df["Datetime"].dt.normalize(), sort=True):
            month_rows.extend(process_one_day(day_df, pairs))
            n_days += 1

        elapsed = time.perf_counter() - t_month
        print(
            f"    {month_label}: {len(month_df):,} option rows, {n_days} days, "
            f"{len(month_rows):,} pair rows, {elapsed:.1f}s"
        )
        if month_rows:
            month_out = pd.DataFrame(month_rows)
            print_month_summary(month_out, month_label)
            print_month_samples(month_out, month_label)
            all_rows.extend(month_rows)
        del month_df, month_rows
        gc.collect()

    if not all_rows:
        print(f"  Q{quarter}: no pair rows")
        return pd.DataFrame(), mom_tail

    out = pd.DataFrame(all_rows)
    out = add_cross_section_ranks(out)
    for col in OUTPUT_COLS:
        if col not in out.columns:
            out[col] = np.nan
    out = out[OUTPUT_COLS].sort_values(
        ["Datetime", "ExpiryDate", "pe_offset", "ce_offset"]
    ).reset_index(drop=True)
    print(f"  Q{quarter}: {len(out):,} pair rows in {time.perf_counter() - t_quarter:.1f}s")
    print_quarter_summary(out, year, quarter)
    return out, mom_tail


def warmup_prior_q4(year: int) -> pd.DataFrame | None:
    if year <= YEAR_START:
        return None
    prev = year - 1
    path = processed_path(prev)
    if not path.exists():
        return None
    start = pd.Timestamp(year=prev, month=10, day=1)
    end = pd.Timestamp(year=prev + 1, month=1, day=1)
    print(f"  Q1 warmup: {prev} Q4 from {path.name} (momentum tail only, not saved)")
    df = read_processed_month(path, start, end)
    if df.empty:
        return None
    df, tail = engineer_month_features(df, None)
    return tail



# ── Path helpers (bind repo once, then use 1-arg forms like the notebook) ─

_REPO_DIR: Path | None = None
NIFTY_DIR: Path | None = None
OUT_DIR: Path | None = None
TARGET_DIR: Path | None = None


def nifty_feature_dir(repo_dir: Path) -> Path:
    return repo_dir / "data" / "features" / "v1" / "nifty"


def pair_out_dir(repo_dir: Path) -> Path:
    d = nifty_feature_dir(repo_dir) / "option_features_strangle_pair_1m"
    d.mkdir(parents=True, exist_ok=True)
    return d


def bind_repo(repo_dir: Path) -> None:
    """Set module paths used by process_one_quarter / warmup_prior_q4."""
    global _REPO_DIR, NIFTY_DIR, OUT_DIR, TARGET_DIR
    _REPO_DIR = Path(repo_dir)
    NIFTY_DIR = nifty_feature_dir(_REPO_DIR)
    OUT_DIR = pair_out_dir(_REPO_DIR)
    TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl"
    OUT_DIR.mkdir(parents=True, exist_ok=True)


def _require_repo() -> Path:
    if _REPO_DIR is None or NIFTY_DIR is None:
        raise RuntimeError("Call bind_repo(repo_dir) before building pair features")
    return _REPO_DIR


def processed_path(year: int) -> Path:
    _require_repo()
    assert NIFTY_DIR is not None
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def features_path(year: int, quarter: int) -> Path:
    _require_repo()
    assert OUT_DIR is not None
    return OUT_DIR / f"NIFTY_STRANGLE_PAIR_FEATURES_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def target_path(year: int, quarter: int) -> Path:
    _require_repo()
    assert TARGET_DIR is not None
    return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def build_pair_features_quarter(
    repo_dir: Path,
    year: int,
    quarter: int,
    *,
    rebuild: bool = False,
    save: bool = True,
    pairs: list[dict[str, int]] | None = None,
    mom_tail: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Build one quarter of strangle pair features. Returns (df, mom_tail)."""
    bind_repo(repo_dir)
    out_pq = features_path(year, quarter)
    if out_pq.exists() and not rebuild:
        print(f"[pair] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow"), mom_tail
    if not processed_path(year).exists():
        print(f"[pair] SKIP missing processed options: {processed_path(year).name}")
        return None, mom_tail
    use_pairs = pairs if pairs is not None else STRANGLE_PAIRS
    print(f"[pair] building {year} Q{quarter} …")
    df, new_tail = process_one_quarter(year, quarter, use_pairs, mom_tail=mom_tail)
    if df is None or df.empty:
        return None, new_tail
    if save and SAVE_OUTPUT:
        df.to_parquet(out_pq, index=False)
        print(f"[pair] saved {out_pq.name} rows={len(df):,}")
    return df, new_tail


def build_all_pair_features(
    repo_dir: Path,
    years: list[int],
    *,
    rebuild: bool = False,
    save: bool = True,
) -> list[Path]:
    """Build pair features for all years/quarters; returns parquet paths written/reused."""
    bind_repo(repo_dir)
    pairs = build_strangle_pairs()
    written: list[Path] = []
    mom_tail: pd.DataFrame | None = None
    now = pd.Timestamp.now()
    current_q = (now.month - 1) // 3 + 1
    for year in years:
        for quarter in (1, 2, 3, 4):
            # Skip future quarters (no option data yet)
            if year > now.year or (year == now.year and quarter > current_q):
                print(f"[pair] skip future {year} Q{quarter}")
                continue
            if quarter == 1 and WARMUP_PRIOR_Q_FOR_Q1:
                try:
                    mom_tail = warmup_prior_q4(year)
                except Exception as exc:  # noqa: BLE001
                    print(f"[pair] warmup skip: {exc}")
                    mom_tail = None
            _, mom_tail = build_pair_features_quarter(
                repo_dir,
                year,
                quarter,
                rebuild=rebuild,
                save=save,
                pairs=pairs,
                mom_tail=mom_tail,
            )
            pq = features_path(year, quarter)
            if pq.exists():
                written.append(pq)
    return written


def list_available_pair_quarters(repo_dir: Path) -> list[tuple[int, int]]:
    d = pair_out_dir(repo_dir)
    out: list[tuple[int, int]] = []
    for p in sorted(d.glob(f"NIFTY_STRANGLE_PAIR_FEATURES_*_Q*_{SAVE_INTERVAL_MIN}m.parquet")):
        parts = p.stem.split("_")
        try:
            year = int(parts[-3])
            q = int(parts[-2].replace("Q", ""))
            out.append((year, q))
        except Exception:  # noqa: BLE001
            continue
    return out

def list_years_with_processed_options(repo_dir: Path) -> list[int]:
    d = nifty_feature_dir(repo_dir)
    years: list[int] = []
    for p in sorted(d.glob("NIFTY_OPTION_PROCESSED_*.parquet")):
        try:
            years.append(int(p.stem.rsplit("_", 1)[-1]))
        except Exception:  # noqa: BLE001
            continue
    return years
