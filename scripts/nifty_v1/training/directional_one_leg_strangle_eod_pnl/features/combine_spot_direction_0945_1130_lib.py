"""
Minute-level features for the spot direction (CE vs PE) model.

Window: 09:45–11:30. One row per Datetime (no wing / side).
Joins to `target_variable_spot_direction_eod_*` on Datetime.

Blocks:
  - structure (weekday, clock, expiry-day flag)
  - spot / context (gap, overnight, multi-horizon trend, VWAP, range, path)
  - VIX levels / short moves
  - option surface aggregated to the minute (nearest expiry, wings 0–3)
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(11, 30)
ANCHOR_0915 = 9 * 60 + 15
ANCHOR_0916 = 9 * 60 + 16
ANCHOR_0945 = 9 * 60 + 45
SESSION_EOD = dt_time(15, 15)
TAPE_START_MIN = 9 * 60 + 15
TAPE_END_MIN = 11 * 60 + 30
EOD_MIN = 15 * 60 + 15
WING_AGG_MAX = 3

JOIN_KEYS = ["Datetime"]
LABEL_COLS = ["spot_return_pct"]

# Selected precomputed spot / VIX feature columns (already minute-level)
SPOT_FEAT_KEEP = [
    "VWAP_Dist_1m",
    "VWAP_Dist_5m",
    "Slope_15m",
    "Slope_1h",
    "NormRange_15m",
    "RV_15m",
    "RV_1h",
    "ATR_Rel_15m_1d",
    "RangeExpComp_15m_1d",
]
VIX_FEAT_KEEP = [
    "VIX_Mom_15m",
    "VIX_Mom_1h",
    "VIX_Close_Z_1d",
    "VIX_MA_15m",
]

MODEL_STRUCTURE = [
    "day_of_week",
    "minutes_since_open",
    "is_expiry_day",
    "tte_days",
]

MODEL_SPOT = [
    "Spot_Close",
    "gap_open_pct",
    "d_spot_pct_5m",
    "d_spot_pct_15m",
    "d_spot_pct_30m",
    "d_spot_pct_0916",
    "d_spot_pct_0945",
    "d_spot_pct_prior_eod",
    "path_eff",
    "move_vs_r5",
    "range_loc",
    "day_range_pct",
] + SPOT_FEAT_KEEP

MODEL_VIX = [
    "vix_close",
    "d_vix_15m",
    "d_vix_prior_eod",
] + VIX_FEAT_KEEP

MODEL_OPTION_AGG = [
    "atm_pe_iv",
    "atm_ce_iv",
    "atm_iv_skew",
    "atm_iv_mean",
    "atm_abs_delta_sum",
    "atm_credit_pct_spot",
    "atm_pe_path_eff",
    "atm_ce_path_eff",
    "near_pe_iv_mean",
    "near_ce_iv_mean",
    "near_iv_skew",
    "near_credit_pct_mean",
    "pcr_premium_w03",
]

MODEL_FEATURE_COLS = MODEL_STRUCTURE + MODEL_SPOT + MODEL_VIX + MODEL_OPTION_AGG

SIGNAL_GROUPS = {
    "structure": MODEL_STRUCTURE,
    "spot_context": MODEL_SPOT,
    "vix": MODEL_VIX,
    "option_minute_agg": MODEL_OPTION_AGG,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "day_of_week": {"group": "structure", "why": "Monday=0 .. Friday=4"},
    "minutes_since_open": {"group": "structure", "why": "Minutes since 09:15"},
    "is_expiry_day": {"group": "structure", "why": "1 if TradeDate equals nearest expiry"},
    "tte_days": {"group": "structure", "why": "Calendar days to nearest expiry"},
    "Spot_Close": {"group": "spot", "why": "Spot close at t"},
    "gap_open_pct": {"group": "spot", "why": "(09:15 close / prior 15:15 - 1)*100"},
    "d_spot_pct_5m": {"group": "spot", "why": "Spot % change vs t-5m"},
    "d_spot_pct_15m": {"group": "spot", "why": "Spot % change vs t-15m"},
    "d_spot_pct_30m": {"group": "spot", "why": "Spot % change vs t-30m"},
    "d_spot_pct_0916": {"group": "spot", "why": "Spot % change vs 09:16"},
    "d_spot_pct_0945": {"group": "spot", "why": "Spot % change vs 09:45"},
    "d_spot_pct_prior_eod": {"group": "spot", "why": "Spot % change vs prior session 15:15 (overnight into t)"},
    "path_eff": {
        "group": "spot",
        "why": "Signed path efficiency from 09:15 to t: (spot_t-spot_0915)/sum|dSpot|; + up, - down",
    },
    "move_vs_r5": {"group": "spot", "why": "Signed move from prior 15:15 in units of recent day range"},
    "range_loc": {"group": "spot", "why": "(spot - session_low_so_far) / (session_high_so_far - session_low_so_far)"},
    "day_range_pct": {"group": "spot", "why": "Session high-low so far as % of prior EOD"},
    "VWAP_Dist_1m": {"group": "spot", "why": "Distance to session VWAP (1m feature store)"},
    "VWAP_Dist_5m": {"group": "spot", "why": "Distance to VWAP (5m feature store)"},
    "Slope_15m": {"group": "spot", "why": "15m slope from spot feature store"},
    "Slope_1h": {"group": "spot", "why": "1h slope from spot feature store"},
    "NormRange_15m": {"group": "spot", "why": "Normalized 15m range"},
    "RV_15m": {"group": "spot", "why": "Realized vol 15m"},
    "RV_1h": {"group": "spot", "why": "Realized vol 1h"},
    "ATR_Rel_15m_1d": {"group": "spot", "why": "15m ATR relative to 1d"},
    "RangeExpComp_15m_1d": {"group": "spot", "why": "Range expansion 15m vs 1d"},
    "vix_close": {"group": "vix", "why": "India VIX close at t"},
    "d_vix_15m": {"group": "vix", "why": "VIX change vs t-15m"},
    "d_vix_prior_eod": {"group": "vix", "why": "VIX change vs prior 15:15"},
    "VIX_Mom_15m": {"group": "vix", "why": "VIX 15m momentum feature"},
    "VIX_Mom_1h": {"group": "vix", "why": "VIX 1h momentum feature"},
    "VIX_Close_Z_1d": {"group": "vix", "why": "VIX z-score vs 1d"},
    "VIX_MA_15m": {"group": "vix", "why": "VIX 15m moving average"},
    "atm_pe_iv": {"group": "option_agg", "why": "Nearest-expiry ATM PE IV"},
    "atm_ce_iv": {"group": "option_agg", "why": "Nearest-expiry ATM CE IV"},
    "atm_iv_skew": {"group": "option_agg", "why": "ATM CE IV - PE IV"},
    "atm_iv_mean": {"group": "option_agg", "why": "Mean ATM CE/PE IV"},
    "atm_abs_delta_sum": {"group": "option_agg", "why": "|delta_PE|+|delta_CE| at ATM"},
    "atm_credit_pct_spot": {"group": "option_agg", "why": "(PE+CE premium)/spot at ATM"},
    "atm_pe_path_eff": {
        "group": "option_agg",
        "why": "Signed ATM PE premium path eff 09:15→t: (px_t-px_0915)/sum|dPx|; + premium up, - down",
    },
    "atm_ce_path_eff": {
        "group": "option_agg",
        "why": "Signed ATM CE premium path eff 09:15→t: (px_t-px_0915)/sum|dPx|; + premium up, - down",
    },
    "near_pe_iv_mean": {"group": "option_agg", "why": "Mean PE IV over wings 0..3 nearest expiry"},
    "near_ce_iv_mean": {"group": "option_agg", "why": "Mean CE IV over wings 0..3 nearest expiry"},
    "near_iv_skew": {"group": "option_agg", "why": "near_ce_iv_mean - near_pe_iv_mean"},
    "near_credit_pct_mean": {"group": "option_agg", "why": "Mean (premium/spot) over CE+PE wings 0..3"},
    "pcr_premium_w03": {"group": "option_agg", "why": "Sum PE premium / sum CE premium, wings 0..3"},
}


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


def out_dir(repo: Path) -> Path:
    d = repo / "data" / "features" / "v1" / "nifty" / "combine_data_spot_direction_eod_0945_1130"
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    nifty = repo / "data" / "features" / "v1" / "nifty"
    d = nifty / "target_variable_spot_direction_eod_0945_1130"
    if not d.is_dir() or not any(d.glob("NIFTY_TARGET_SPOT_DIRECTION_EOD_*_Q*_1m.parquet")):
        raise FileNotFoundError(
            f"Missing 09:45-11:30 target parquets in {d}. "
            "Run target_variable_nifty_spot_direction_eod_0945_1130_1m.ipynb first."
        )
    return d


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return target_dir(repo) / f"NIFTY_TARGET_SPOT_DIRECTION_EOD_{year}_Q{quarter}_1m.parquet"


def option_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def spot_raw_path(repo: Path) -> Path:
    return repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"


def spot_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "NIFTY_SPOT_FEATURES.parquet"


def vix_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"


def list_years(repo: Path) -> list[int]:
    years: set[int] = set()
    for fp in target_dir(repo).glob("NIFTY_TARGET_SPOT_DIRECTION_EOD_*_Q*_1m.parquet"):
        for part in fp.stem.split("_"):
            if part.isdigit() and len(part) == 4:
                y = int(part)
                if 2021 <= y <= 2026:
                    years.add(y)
    return sorted(years)


def _pct(now: float | np.floating, base: float | np.floating) -> float:
    if not np.isfinite(now) or not np.isfinite(base) or base == 0:
        return float("nan")
    return float(now / base - 1.0) * 100.0


def load_vix_close(repo: Path) -> pd.DataFrame:
    candidates = [
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2021_2022.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2023_present.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2026_present.parquet",
    ]
    frames: list[pd.DataFrame] = []
    for fp in candidates:
        csv = fp.with_suffix(".csv")
        use = fp if fp.exists() else csv if csv.exists() else None
        if use is None:
            continue
        raw = pd.read_parquet(use) if use.suffix.lower() == ".parquet" else pd.read_csv(use)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        frames.append(tmp)
    if not frames:
        raise FileNotFoundError("India VIX not found")
    vix = (
        pd.concat(frames, ignore_index=True)
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    print(f"VIX close rows={len(vix):,}")
    return vix


def load_spot_feat(repo: Path) -> pd.DataFrame:
    fp = spot_feat_path(repo)
    if not fp.exists():
        print("spot feature store missing — VWAP/slope cols will be NaN")
        return pd.DataFrame(columns=["Datetime"] + SPOT_FEAT_KEEP)
    cols = ["Datetime"] + [c for c in SPOT_FEAT_KEEP]
    df = pd.read_parquet(fp, columns=cols)
    df["Datetime"] = pd.to_datetime(df["Datetime"]).astype("datetime64[ns]")
    return df.drop_duplicates("Datetime", keep="last")


def load_vix_feat(repo: Path) -> pd.DataFrame:
    fp = vix_feat_path(repo)
    if not fp.exists():
        print("VIX feature store missing — VIX_* cols will be NaN")
        return pd.DataFrame(columns=["Datetime"] + VIX_FEAT_KEEP)
    cols = ["Datetime"] + [c for c in VIX_FEAT_KEEP]
    df = pd.read_parquet(fp, columns=cols)
    df["Datetime"] = pd.to_datetime(df["Datetime"]).astype("datetime64[ns]")
    return df.drop_duplicates("Datetime", keep="last")


def build_spot_context(repo: Path) -> pd.DataFrame:
    """Gap, overnight, horizons, path_eff, signed move_vs_r5, range location."""
    spot = pd.read_csv(spot_raw_path(repo), parse_dates=["Date"])
    spot = spot.rename(columns={"Date": "Datetime"})
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    spot["day"] = spot["Datetime"].dt.normalize()
    spot["minute"] = spot["Datetime"].dt.hour * 60 + spot["Datetime"].dt.minute
    spot["Close"] = pd.to_numeric(spot["Close"], errors="coerce")
    spot["High"] = pd.to_numeric(spot["High"], errors="coerce")
    spot["Low"] = pd.to_numeric(spot["Low"], errors="coerce")
    spot = spot.sort_values("Datetime").drop_duplicates(["day", "minute"], keep="last")

    eod = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in sorted(spot["day"].unique())]
    c_map = {pd.Timestamp(d): float(eod.loc[d]) for d in eod.index}
    high = spot.groupby("day")["High"].max()
    low = spot.groupby("day")["Low"].min()
    r_map: dict[pd.Timestamp, float] = {}
    for i, day in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[day] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan

    rows: list[dict] = []
    for day, g in spot.groupby("day", sort=True):
        day = pd.Timestamp(day)
        g = g.sort_values("minute")
        mins = g["minute"].to_numpy(dtype=int)
        closes = g["Close"].to_numpy(dtype=float)
        highs = g["High"].to_numpy(dtype=float)
        lows = g["Low"].to_numpy(dtype=float)
        by_m = {int(m): float(c) for m, c in zip(mins, closes) if np.isfinite(c)}
        if ANCHOR_0915 not in by_m:
            continue
        p0915 = by_m[ANCHOR_0915]
        p0916 = by_m.get(ANCHOR_0916, np.nan)
        p0945 = by_m.get(ANCHOR_0945, np.nan)
        i_day = days.index(day) if day in days else -1
        prior = days[i_day - 1] if i_day > 0 else None
        prior_eod = c_map.get(prior, np.nan) if prior is not None else np.nan
        r5 = r_map.get(day, np.nan)
        gap = _pct(p0915, prior_eod)

        acc = 0.0
        prev = p0915
        sess_hi = -np.inf
        sess_lo = np.inf
        for i, minute in enumerate(mins):
            minute = int(minute)
            px = float(closes[i])
            if not np.isfinite(px):
                continue
            if minute >= ANCHOR_0915:
                if i > 0 and int(mins[i - 1]) >= ANCHOR_0915:
                    acc += abs(px - prev)
                prev = px
                if np.isfinite(highs[i]):
                    sess_hi = max(sess_hi, float(highs[i]))
                if np.isfinite(lows[i]):
                    sess_lo = min(sess_lo, float(lows[i]))
            if minute < ENTRY_START.hour * 60 + ENTRY_START.minute:
                continue
            if minute > ENTRY_END.hour * 60 + ENTRY_END.minute:
                continue

            # Signed: positive when spot is above 09:15, negative when below
            er = (px - p0915) / acc if acc > 0 else np.nan
            # Signed overnight move in R5 units (keeps direction)
            mval = np.nan
            if np.isfinite(prior_eod) and prior_eod > 0 and np.isfinite(r5) and r5 > 0:
                mval = (px - float(prior_eod)) / (float(prior_eod) * float(r5))
            rng = sess_hi - sess_lo if np.isfinite(sess_hi) and np.isfinite(sess_lo) else np.nan
            range_loc = (px - sess_lo) / rng if np.isfinite(rng) and rng > 0 else np.nan
            day_range_pct = (
                (rng / float(prior_eod)) * 100.0
                if np.isfinite(rng) and np.isfinite(prior_eod) and prior_eod > 0
                else np.nan
            )
            rows.append(
                {
                    "Datetime": day + pd.Timedelta(minutes=minute),
                    "TradeDate": day,
                    "Spot_Close": px,
                    "gap_open_pct": gap,
                    "d_spot_pct_5m": _pct(px, by_m.get(minute - 5, np.nan)),
                    "d_spot_pct_15m": _pct(px, by_m.get(minute - 15, np.nan)),
                    "d_spot_pct_30m": _pct(px, by_m.get(minute - 30, np.nan)),
                    "d_spot_pct_0916": _pct(px, p0916),
                    "d_spot_pct_0945": _pct(px, p0945),
                    "d_spot_pct_prior_eod": _pct(px, prior_eod),
                    "path_eff": er,
                    "move_vs_r5": mval,
                    "range_loc": range_loc,
                    "day_range_pct": day_range_pct,
                    "minutes_since_open": float(minute - ANCHOR_0915),
                    "day_of_week": float(day.dayofweek),
                }
            )
    out = pd.DataFrame(rows)
    out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    print(f"Spot context minutes={len(out):,}")
    return out


def _signed_path_eff(px_by_min: dict[int, float], t_min: int, start_min: int = ANCHOR_0915) -> float:
    """(px_t - px_start) / sum|dPx| from start_min→t. Sign: + up, - down."""
    if t_min < start_min:
        return float("nan")
    p0 = px_by_min.get(start_min)
    pt = px_by_min.get(t_min)
    if p0 is None or pt is None or not np.isfinite(p0) or not np.isfinite(pt):
        return float("nan")
    mins = sorted(
        m for m in px_by_min if start_min <= m <= t_min and np.isfinite(px_by_min[m])
    )
    if len(mins) < 2:
        return float("nan")
    acc = 0.0
    prev = float(px_by_min[mins[0]])
    for m in mins[1:]:
        px = float(px_by_min[m])
        acc += abs(px - prev)
        prev = px
    if acc <= 0:
        return float("nan")
    return (float(pt) - float(p0)) / acc


def aggregate_options_minute(
    opt: pd.DataFrame,
    target_times_ns: set[int] | None = None,
) -> pd.DataFrame:
    """Nearest-expiry option surface + signed ATM CE/PE path efficiency → one row per Datetime.

    Path efficiency uses the full morning tape from 09:15 for the ATM strike at t
    (nearest expiry). Sign is positive when that option's premium rose since 09:15.
    """
    empty_cols = ["Datetime"] + MODEL_OPTION_AGG + ["is_expiry_day", "tte_days"]
    if opt.empty:
        return pd.DataFrame(columns=empty_cols)

    df = opt.copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"]).astype("datetime64[ns]")
    df["TradeDate"] = df["Datetime"].dt.normalize()
    df["minute"] = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["side"] = df["side"].astype(str).str.upper()

    rows: list[dict] = []
    entry_lo = ENTRY_START.hour * 60 + ENTRY_START.minute
    entry_hi = ENTRY_END.hour * 60 + ENTRY_END.minute

    for day, day_opt in df.groupby("TradeDate", sort=True):
        day = pd.Timestamp(day).normalize()
        expiries = sorted(e for e in day_opt["ExpiryDate"].unique() if pd.Timestamp(e) >= day)
        if not expiries:
            continue
        nearest = pd.Timestamp(expiries[0])
        gn = day_opt.loc[day_opt["ExpiryDate"] == nearest]
        if gn.empty:
            continue

        spot_by_min: dict[int, float] = {}
        for m, gspot in gn.groupby("minute", sort=False):
            spot = float(pd.to_numeric(gspot["Spot_Close"], errors="coerce").median())
            if np.isfinite(spot) and spot > 0:
                spot_by_min[int(m)] = spot

        # premium paths: side -> strike -> minute -> px
        pe_paths: dict[float, dict[int, float]] = {}
        ce_paths: dict[float, dict[int, float]] = {}
        # levels at minute: side -> strike -> minute -> (iv, delta, premium)
        levels: dict[tuple[str, float, int], tuple[float, float, float]] = {}
        for rec in gn.itertuples(index=False):
            m = int(rec.minute)
            strike = float(rec.strike)
            side = str(rec.side).upper()
            prem = float(rec.premium) if np.isfinite(rec.premium) else np.nan
            iv = float(rec.iv) if np.isfinite(rec.iv) else np.nan
            delta = float(rec.delta) if np.isfinite(rec.delta) else np.nan
            if np.isfinite(prem) and prem > 0:
                bucket = pe_paths if side == "PE" else ce_paths if side == "CE" else None
                if bucket is not None:
                    bucket.setdefault(strike, {})[m] = prem
                levels[(side, strike, m)] = (iv, delta, prem)

        strikes = np.sort(np.unique(np.concatenate([
            np.asarray(list(pe_paths.keys()), dtype=float) if pe_paths else np.empty(0),
            np.asarray(list(ce_paths.keys()), dtype=float) if ce_paths else np.empty(0),
        ]))) if (pe_paths or ce_paths) else np.empty(0)
        if len(strikes) < 2:
            continue
        step = float(np.median(np.diff(strikes)))
        if not np.isfinite(step) or step <= 0:
            continue

        for m, spot in spot_by_min.items():
            if m < entry_lo or m > entry_hi:
                continue
            dt = pd.Timestamp(day) + pd.Timedelta(minutes=int(m))
            if target_times_ns is not None and int(pd.Timestamp(dt).value) not in target_times_ns:
                continue
            atm = float(strikes[np.argmin(np.abs(strikes - spot))])

            def lvl(side: str, strike: float) -> tuple[float, float, float] | None:
                return levels.get((side, float(strike), int(m)))

            pe0 = lvl("PE", atm)
            ce0 = lvl("CE", atm)
            atm_pe_iv = pe0[0] if pe0 is not None else np.nan
            atm_ce_iv = ce0[0] if ce0 is not None else np.nan
            pe_px = pe0[2] if pe0 is not None else np.nan
            ce_px = ce0[2] if ce0 is not None else np.nan
            pe_ad = abs(pe0[1]) if pe0 is not None and np.isfinite(pe0[1]) else np.nan
            ce_ad = abs(ce0[1]) if ce0 is not None and np.isfinite(ce0[1]) else np.nan

            pe_ivs, ce_ivs, credits, pe_prem, ce_prem = [], [], [], [], []
            for k in range(0, WING_AGG_MAX + 1):
                pe_k = lvl("PE", atm - k * step)
                ce_k = lvl("CE", atm + k * step)
                if pe_k is not None and np.isfinite(pe_k[0]):
                    pe_ivs.append(float(pe_k[0]))
                if ce_k is not None and np.isfinite(ce_k[0]):
                    ce_ivs.append(float(ce_k[0]))
                if pe_k is not None and np.isfinite(pe_k[2]):
                    pe_prem.append(float(pe_k[2]))
                    credits.append(float(pe_k[2]) / spot)
                if ce_k is not None and np.isfinite(ce_k[2]):
                    ce_prem.append(float(ce_k[2]))
                    credits.append(float(ce_k[2]) / spot)

            pe_sum = float(np.sum(pe_prem)) if pe_prem else np.nan
            ce_sum = float(np.sum(ce_prem)) if ce_prem else np.nan
            pcr = pe_sum / ce_sum if np.isfinite(pe_sum) and np.isfinite(ce_sum) and ce_sum > 0 else np.nan
            near_pe = float(np.mean(pe_ivs)) if pe_ivs else np.nan
            near_ce = float(np.mean(ce_ivs)) if ce_ivs else np.nan

            pe_path = pe_paths.get(atm, {})
            ce_path = ce_paths.get(atm, {})
            rows.append(
                {
                    "Datetime": dt,
                    "is_expiry_day": float(day == nearest),
                    "tte_days": float((nearest - day).days),
                    "atm_pe_iv": atm_pe_iv,
                    "atm_ce_iv": atm_ce_iv,
                    "atm_iv_skew": (
                        atm_ce_iv - atm_pe_iv
                        if np.isfinite(atm_ce_iv) and np.isfinite(atm_pe_iv)
                        else np.nan
                    ),
                    "atm_iv_mean": np.nanmean([atm_pe_iv, atm_ce_iv]),
                    "atm_abs_delta_sum": (
                        pe_ad + ce_ad if np.isfinite(pe_ad) and np.isfinite(ce_ad) else np.nan
                    ),
                    "atm_credit_pct_spot": (
                        (pe_px + ce_px) / spot
                        if np.isfinite(pe_px) and np.isfinite(ce_px) and spot > 0
                        else np.nan
                    ),
                    "atm_pe_path_eff": _signed_path_eff(pe_path, int(m)),
                    "atm_ce_path_eff": _signed_path_eff(ce_path, int(m)),
                    "near_pe_iv_mean": near_pe,
                    "near_ce_iv_mean": near_ce,
                    "near_iv_skew": (
                        near_ce - near_pe if np.isfinite(near_ce) and np.isfinite(near_pe) else np.nan
                    ),
                    "near_credit_pct_mean": float(np.mean(credits)) if credits else np.nan,
                    "pcr_premium_w03": pcr,
                }
            )

    out = pd.DataFrame(rows)
    if len(out):
        out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    print(f"  option agg minutes={len(out):,}")
    return out


def load_option_window(repo: Path, year: int) -> pd.DataFrame:
    fp = option_path(repo, year)
    if not fp.exists():
        print(f"  no option file for {year}")
        return pd.DataFrame()
    df = pd.read_parquet(
        fp,
        columns=[
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Spot_Close",
            "IV",
            "Delta",
        ],
    )
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    minute = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df = df.loc[(minute >= TAPE_START_MIN) & (minute <= TAPE_END_MIN)].copy()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["strike"] = df["StrikePrice"].astype(float)
    df["side"] = df["CE_PE"].astype(str).str.upper()
    df["premium"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    df["iv"] = pd.to_numeric(df["IV"], errors="coerce")
    df["delta"] = pd.to_numeric(df["Delta"], errors="coerce")
    df = df.loc[df["premium"] > 0]
    keep = ["Datetime", "ExpiryDate", "strike", "side", "Spot_Close", "premium", "iv", "delta"]
    out = df[keep].drop_duplicates(["Datetime", "ExpiryDate", "strike", "side"], keep="last")
    print(f"  option window {year}: {len(out):,}")
    return out


def attach_features(
    target: pd.DataFrame,
    spot_ctx: pd.DataFrame,
    spot_feat: pd.DataFrame,
    vix_close: pd.DataFrame,
    vix_feat: pd.DataFrame,
    opt_agg: pd.DataFrame,
) -> pd.DataFrame:
    out = target.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    if "TradeDate" in out.columns:
        out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    else:
        out["TradeDate"] = out["Datetime"].dt.normalize()

    out = out.merge(spot_ctx, on="Datetime", how="left", suffixes=("", "_ctx"))
    if "TradeDate_ctx" in out.columns:
        out = out.drop(columns=["TradeDate_ctx"])
    if "Spot_Close_ctx" in out.columns and "Spot_Close" in out.columns:
        # prefer context Spot_Close if target did not carry it; else keep target then fill
        out["Spot_Close"] = out["Spot_Close"].fillna(out["Spot_Close_ctx"])
        out = out.drop(columns=["Spot_Close_ctx"])
    elif "Spot_Close_ctx" in out.columns:
        out = out.rename(columns={"Spot_Close_ctx": "Spot_Close"})

    out = out.merge(spot_feat, on="Datetime", how="left")
    out = out.merge(vix_close, on="Datetime", how="left")
    out = out.merge(vix_feat, on="Datetime", how="left")
    if len(opt_agg):
        out = out.merge(opt_agg, on="Datetime", how="left")

    vix_map = vix_close.drop_duplicates("Datetime").set_index("Datetime")["vix_close"]
    ts = out["Datetime"]
    v_15 = (ts - pd.Timedelta(minutes=15)).map(vix_map)
    out["vix_close"] = pd.to_numeric(out["vix_close"], errors="coerce")
    out["d_vix_15m"] = out["vix_close"] - pd.to_numeric(v_15, errors="coerce")

    vix_days = pd.DatetimeIndex(sorted(pd.to_datetime(pd.Series(vix_map.index).dt.normalize().unique())))
    prior_day = {vix_days[i]: vix_days[i - 1] for i in range(1, len(vix_days))}
    prior_ts = out["TradeDate"].map(
        lambda d: (
            pd.Timestamp(prior_day[pd.Timestamp(d)]) + pd.Timedelta(minutes=EOD_MIN)
            if pd.Timestamp(d) in prior_day
            else pd.NaT
        )
    )
    out["d_vix_prior_eod"] = out["vix_close"] - prior_ts.map(vix_map)

    # fill structure from spot_ctx if missing
    if "day_of_week" not in out.columns or out["day_of_week"].isna().all():
        out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    if "minutes_since_open" not in out.columns or out["minutes_since_open"].isna().all():
        out["minutes_since_open"] = (
            out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute - ANCHOR_0915
        ).astype(float)

    keep = ["Datetime", "TradeDate"]
    keep += [c for c in LABEL_COLS if c in out.columns]
    keep += [c for c in ("Spot_Close_eod", "exit_datetime") if c in out.columns]
    keep += [c for c in MODEL_FEATURE_COLS if c in out.columns]
    # de-dupe keep
    seen = set()
    ordered = []
    for c in keep:
        if c not in seen and c in out.columns:
            seen.add(c)
            ordered.append(c)
    return out[ordered].sort_values("Datetime").reset_index(drop=True)


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    skip_existing: bool = False,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    tdir = target_dir(repo)
    years = years or list_years(repo)
    print("Repo:", repo)
    print("Target:", tdir)
    print("Out:", odir)
    print("Years:", years)
    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Model features:", len(MODEL_FEATURE_COLS))

    spot_ctx = build_spot_context(repo)
    spot_feat = load_spot_feat(repo)
    vix_close = load_vix_close(repo)
    vix_feat = load_vix_feat(repo)

    written: list[Path] = []
    for year in years:
        print(f"\n=== {year} ===", flush=True)
        opt = load_option_window(repo, year)
        # Keep full 09:15→window tape for ATM path efficiency; emit only target minutes.
        want_ns: set[int] = set()
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if not fp.exists():
                continue
            ts = pd.to_datetime(pd.read_parquet(fp, columns=["Datetime"])["Datetime"])
            # Timestamp.value is always ns; Series.astype(int64) follows the dtype unit (us/ns).
            want_ns.update(int(pd.Timestamp(x).value) for x in ts)
        print(f"  target minutes: {len(want_ns):,} | option tape rows: {len(opt):,}")
        opt_agg = (
            aggregate_options_minute(opt, target_times_ns=want_ns if want_ns else None)
            if len(opt)
            else pd.DataFrame()
        )
        del opt

        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            dest = odir / f"NIFTY_COMBINED_SPOT_DIRECTION_EOD_{year}_Q{quarter}_1m.parquet"
            if not fp.exists():
                print(f"  Q{quarter}: no target")
                continue
            if skip_existing and dest.exists():
                print("  reuse", dest.name)
                written.append(dest)
                continue
            target = pd.read_parquet(fp)
            target["Datetime"] = pd.to_datetime(target["Datetime"])
            tmin = target["Datetime"].dt.hour * 60 + target["Datetime"].dt.minute
            lo = ENTRY_START.hour * 60 + ENTRY_START.minute
            hi = ENTRY_END.hour * 60 + ENTRY_END.minute
            target = target.loc[(tmin >= lo) & (tmin <= hi)].copy()
            featured = attach_features(target, spot_ctx, spot_feat, vix_close, vix_feat, opt_agg)
            featured.to_parquet(dest, index=False)
            written.append(dest)
            opt_cov = (
                featured["atm_iv_mean"].notna().mean() if "atm_iv_mean" in featured.columns else 0.0
            )
            vwap_cov = (
                featured["VWAP_Dist_1m"].notna().mean() if "VWAP_Dist_1m" in featured.columns else 0.0
            )
            print(
                f"  saved {dest.name} rows={len(featured):,} "
                f"target={len(target):,} atm_iv={opt_cov:.1%} vwap={vwap_cov:.1%}",
                flush=True,
            )
            del target, featured
        del opt_agg

    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "join_keys": JOIN_KEYS,
        "label_cols": LABEL_COLS,
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "One row per minute; option fields are nearest-expiry aggregates (wings 0..3).",
            "No wing_k / side column — direction model only.",
            "Futures tape not present in repo; spot used as the underlying.",
            "path_eff / atm_*_path_eff are signed: (level_t-level_0915)/sum|dLevel|.",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": name, **FEATURE_EXPLAINABILITY.get(name, {})} for name in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print(f"Done. Files: {len(written)}")
    return odir
