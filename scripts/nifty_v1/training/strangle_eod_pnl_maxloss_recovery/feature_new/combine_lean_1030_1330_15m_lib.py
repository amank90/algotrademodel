"""
Lean combine helpers for strangle EOD features in 10:30–13:30.

Fork of combine_lean_0945_1015_15m_lib with emit window 10:30–13:30.
Builds strangle pairs itself from NIFTY_OPTION_PROCESSED_* (does NOT read
option_features_strangle_pair_1m, which only covers the morning window).

Rolling 15m lookback (not a fixed morning anchor):

At each bar t (e.g. 12:00), levels + multi-horizon deltas:
  - t vs t-5m   (e.g. 11:55 -> 12:00)
  - t vs t-15m  (e.g. 11:45 -> 12:00)
  - t vs 09:16  (early open)
  - t vs prior EOD 15:15 (overnight)

Universe: wings 0..10, nearest expiry + next-nearest expiry only.
Win-rate: wing_winrate_3d / 7d dynamic per (wing_k, clock) — prior days at the same HH:MM.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOCUS_WINGS = tuple(range(0, 11))  # wing_k 0..10
ENTRY_START = dt_time(10, 30)
ENTRY_END = dt_time(13, 30)
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0916 = dt_time(9, 16)
LOOKBACK_5M = pd.Timedelta(minutes=5)
LOOKBACK_15M = pd.Timedelta(minutes=15)
N_ENTRY_EXPIRIES = 2
# Build pairs from 10:15 so 15m lookback / Chg_15m exist at 10:30
PAIR_BUILD_START = dt_time(10, 15)

# Extended tape times needed for lookbacks into the output window
TAPE_START = dt_time(9, 16)  # include 09:16
TAPE_END = ENTRY_END

JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
CONTRACT_KEYS = ["TradeDate", "wing_k", "ExpiryDate", "pe_strike", "ce_strike"]

PAIR_KEEP = [
    "Datetime",
    "TradeDate",
    "pe_strike",
    "ce_strike",
    "ExpiryDate",
    "pe_offset",
    "ce_offset",
    "Spot_Close",
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "pe_TTE_Minutes",
    "ce_TTE_Minutes",
    "pair_iv_mean",
    "pair_iv_spread",
    "pe_IV",
    "ce_IV",
    "pe_Delta",
    "ce_Delta",
    "pe_Gamma",
    "ce_Gamma",
    "pe_Vega",
    "ce_Vega",
    "pe_Vega_Chg_15m",
    "ce_Vega_Chg_15m",
    "pe_Gamma_Chg_15m",
    "ce_Gamma_Chg_15m",
    "pair_credit",
    "pair_credit_pct_spot",
]

# Metrics used for multi-horizon deltas (spot uses % change)
DELTA_METRICS = [
    ("vix_close", "vix", False),
    ("Spot_Close", "spot", True),
    ("pair_iv_mean", "pair_iv", False),
    ("pe_IV", "pe_iv", False),
    ("ce_IV", "ce_iv", False),
    ("abs_delta_sum", "abs_delta_sum", False),
    ("pe_Vega", "pe_vega", False),
    ("ce_Vega", "ce_vega", False),
    ("pe_Gamma", "pe_gamma", False),
    ("pair_credit_pct_spot", "pair_credit_pct", False),
]

HORIZONS = [
    ("5m", "t_minus_5m"),       # e.g. 11:55 vs 12:00
    ("15m", "t_minus_15m"),     # e.g. 11:45 vs 12:00 (rolling)
    ("0916", "anchor_0916"),    # 09:16 vs t
    ("prior_eod", "prior_eod"), # prior 15:15 vs t
]

MODEL_STRUCTURE = [
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "is_next_nearest_expiry",
    "day_of_week",
    "is_expiry_day",
    "minutes_left_session",  # minutes from bar clock to SESSION_EOD (15:15)
]

MODEL_LEVELS = [
    "vix_close",
    "pair_iv_mean",
    "pe_IV",
    "ce_IV",
    "abs_delta_sum",
    "pe_Vega",
    "ce_Vega",
    "pe_Gamma",
    "ce_Gamma",
    "pe_Vega_Chg_15m",
    "pe_Gamma_Chg_15m",
    "pair_credit_pct_spot",
]

MODEL_DELTAS: list[str] = []
for _src, short, _is_pct in DELTA_METRICS:
    for tag, _ in HORIZONS:
        if short == "spot":
            MODEL_DELTAS.append(f"d_spot_pct_{tag}")
        else:
            MODEL_DELTAS.append(f"d_{short}_{tag}")

MODEL_WINRATE = ["wing_winrate_3d", "wing_winrate_7d"]

MODEL_FEATURE_COLS = MODEL_STRUCTURE + MODEL_LEVELS + MODEL_DELTAS + MODEL_WINRATE

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m") and not c.endswith("_15m")],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "OTM wing distance 0..10"},
    "tte_days": {"group": "structure", "why": "Calendar days to expiry at bar"},
    "is_nearest_expiry": {"group": "structure", "why": "1 if weekly/nearest expiry wing"},
    "is_next_nearest_expiry": {"group": "structure", "why": "1 if next expiry (only two kept)"},
    "day_of_week": {"group": "structure", "why": "Mon=0..Fri=4"},
    "is_expiry_day": {"group": "structure", "why": "TradeDate == ExpiryDate"},
    "minutes_left_session": {
        "group": "structure",
        "why": "Minutes from bar clock to session EOD 15:15 (e.g. 10:30 -> 285)",
    },
    "vix_close": {"group": "levels", "why": "India VIX at t"},
    "pair_iv_mean": {"group": "levels", "why": "Mean PE/CE IV at t"},
    "pe_IV": {"group": "levels", "why": "PE IV at t"},
    "ce_IV": {"group": "levels", "why": "CE IV at t"},
    "abs_delta_sum": {"group": "levels", "why": "|dPE|+|dCE| at t"},
    "pe_Vega": {"group": "levels", "why": "PE vega at t"},
    "ce_Vega": {"group": "levels", "why": "CE vega at t"},
    "pe_Gamma": {"group": "levels", "why": "PE gamma at t"},
    "ce_Gamma": {"group": "levels", "why": "CE gamma at t"},
    "pe_Vega_Chg_15m": {"group": "levels", "why": "PE vega now minus same strike 15m earlier"},
    "pe_Gamma_Chg_15m": {"group": "levels", "why": "PE gamma now minus same strike 15m earlier"},
    "pair_credit_pct_spot": {"group": "levels", "why": "Credit / spot at t"},
    "wing_winrate_3d": {
        "group": "winrate",
        "why": "Prior 3d hit-rate for wing at the same clock (HH:MM), shift-1",
    },
    "wing_winrate_7d": {
        "group": "winrate",
        "why": "Prior 7d hit-rate for wing at the same clock (HH:MM), shift-1",
    },
}
for c in MODEL_DELTAS:
    if c.endswith("_15m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_15m",
            "why": "Value at t minus value at t-15m (e.g. 11:45 vs 12:00)",
        }
    elif c.endswith("_5m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_5m",
            "why": "Value at t minus value at t-5m (e.g. 11:55 vs 12:00)",
        }
    elif c.endswith("_0916"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0916",
            "why": "Value at t minus same-contract value at 09:16",
        }
    elif c.endswith("_prior_eod"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_prior_eod",
            "why": "Value at t minus prior trading-day 15:15 (overnight into t)",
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
    d = (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "combine_data_strangle_eod_explainable_1030_1330_lean_15m"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def spot_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "NIFTY_SPOT_FEATURES.parquet"


def vix_feat_path(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet"


def target_eod_dir(repo: Path) -> Path:
    """Afternoon-capable EOD target (entries through 14:00) for per-clock winrate."""
    return (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
    )


def option_processed_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def _quarter_bounds(year: int, quarter: int) -> tuple[pd.Timestamp, pd.Timestamp]:
    m0 = (quarter - 1) * 3 + 1
    start = pd.Timestamp(year=year, month=m0, day=1)
    if quarter == 4:
        end = pd.Timestamp(year=year + 1, month=1, day=1)
    else:
        end = pd.Timestamp(year=year, month=m0 + 3, day=1)
    return start, end


def _norm_expiry(exp) -> pd.Timestamp:
    return pd.Timestamp(exp).normalize()


def _option_type_col(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if "Option_Type" not in out.columns and "CE_PE" in out.columns:
        out = out.rename(columns={"CE_PE": "Option_Type"})
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    return out


def build_lean_pairs_from_tape(
    repo: Path,
    year: int,
    quarter: int,
    *,
    wings: Iterable[int] = FOCUS_WINGS,
) -> pd.DataFrame | None:
    """
    Build symmetric strangle pairs (wing_k 0..10) from NIFTY_OPTION_PROCESSED.

    Emits every minute from PAIR_BUILD_START..ENTRY_END so 15m Chg columns
    exist at ENTRY_START. Caller filters to ENTRY_START..ENTRY_END for model rows.
    """
    fp = option_processed_path(repo, year)
    if not fp.exists():
        print(f"  SKIP missing {fp.name}")
        return None

    start, end = _quarter_bounds(year, quarter)
    need_cols = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "CE_PE",
        "Option_Close",
        "Spot_Close",
        "Spot_Close_Rounded",
        "TimeToExpiry",
        "IV",
        "Delta",
        "Gamma",
        "Vega",
    ]
    schema = set(pq.read_schema(fp).names)
    cols = [c for c in need_cols if c in schema]
    if "CE_PE" not in cols and "Option_Type" in schema:
        cols = [c if c != "CE_PE" else "Option_Type" for c in cols]
        if "Option_Type" not in cols:
            cols.append("Option_Type")
    opt = pd.read_parquet(
        fp,
        columns=cols,
        filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        engine="pyarrow",
    )
    if opt.empty:
        print(f"  empty option tape {year} Q{quarter}")
        return None

    opt = _option_type_col(opt)
    opt["Datetime"] = pd.to_datetime(opt["Datetime"])
    opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"]).dt.normalize()
    opt["StrikePrice"] = opt["StrikePrice"].astype(float)
    t = opt["Datetime"].dt.time
    opt = opt.loc[(t >= PAIR_BUILD_START) & (t <= ENTRY_END)].copy()
    if opt.empty:
        print(f"  no bars in {PAIR_BUILD_START}-{ENTRY_END} for {year} Q{quarter}")
        return None

    opt["TradeDate"] = opt["Datetime"].dt.normalize()
    if "TimeToExpiry" in opt.columns:
        opt["TTE_Minutes"] = opt["TimeToExpiry"].astype(float) * 365.25 * 24.0 * 60.0
    else:
        opt["TTE_Minutes"] = np.nan
    opt = opt.loc[opt["Option_Close"].fillna(0) > 0].copy()

    wing_list = [int(w) for w in wings]
    rows: list[dict] = []

    for ts, mdf in opt.groupby("Datetime", sort=True):
        ts = pd.Timestamp(ts)
        trade_date = ts.normalize()
        # nearest two expiries by TTE
        sub = mdf.dropna(subset=["TTE_Minutes"])
        if sub.empty:
            continue
        by_exp = (
            sub.groupby("ExpiryDate", as_index=False)["TTE_Minutes"]
            .min()
            .sort_values(["TTE_Minutes", "ExpiryDate"])
        )
        expiries = [_norm_expiry(e) for e in by_exp["ExpiryDate"].head(N_ENTRY_EXPIRIES)]
        if not expiries:
            continue
        nearest = expiries[0]
        spot = float(mdf["Spot_Close"].dropna().iloc[0]) if mdf["Spot_Close"].notna().any() else np.nan
        if "Spot_Close_Rounded" in mdf.columns and mdf["Spot_Close_Rounded"].notna().any():
            atm = float(mdf["Spot_Close_Rounded"].dropna().iloc[0])
        else:
            atm = float(np.round(spot / 50.0) * 50.0) if np.isfinite(spot) else np.nan
        if not np.isfinite(atm):
            continue
        # strike step from listed strikes (fallback 50)
        strikes_all = np.sort(mdf["StrikePrice"].unique())
        step = float(np.median(np.diff(strikes_all))) if len(strikes_all) > 1 else 50.0
        if not np.isfinite(step) or step <= 0:
            step = 50.0

        pe = mdf.loc[mdf["Option_Type"] == "PE"]
        ce = mdf.loc[mdf["Option_Type"] == "CE"]

        for exp in expiries:
            pe_e = pe.loc[pe["ExpiryDate"] == exp]
            ce_e = ce.loc[ce["ExpiryDate"] == exp]
            if pe_e.empty or ce_e.empty:
                continue
            pe_by_k = pe_e.drop_duplicates("StrikePrice", keep="last").set_index("StrikePrice")
            ce_by_k = ce_e.drop_duplicates("StrikePrice", keep="last").set_index("StrikePrice")
            tte = float(pe_e["TTE_Minutes"].min()) if pe_e["TTE_Minutes"].notna().any() else np.nan

            for wk in wing_list:
                pe_strike = atm - wk * step
                ce_strike = atm + wk * step
                if pe_strike not in pe_by_k.index or ce_strike not in ce_by_k.index:
                    # snap to nearest available strike at that offset side
                    pe_cands = pe_by_k.index.to_numpy(dtype=float)
                    ce_cands = ce_by_k.index.to_numpy(dtype=float)
                    if len(pe_cands) == 0 or len(ce_cands) == 0:
                        continue
                    pe_strike = float(pe_cands[np.argmin(np.abs(pe_cands - pe_strike))])
                    ce_strike = float(ce_cands[np.argmin(np.abs(ce_cands - ce_strike))])
                try:
                    pe_row = pe_by_k.loc[pe_strike]
                    ce_row = ce_by_k.loc[ce_strike]
                except KeyError:
                    continue
                if isinstance(pe_row, pd.DataFrame):
                    pe_row = pe_row.iloc[-1]
                if isinstance(ce_row, pd.DataFrame):
                    ce_row = ce_row.iloc[-1]
                pe_px = float(pe_row["Option_Close"])
                ce_px = float(ce_row["Option_Close"])
                if pe_px <= 0 or ce_px <= 0:
                    continue
                credit = pe_px + ce_px
                pe_iv = float(pe_row["IV"]) if pd.notna(pe_row["IV"]) else np.nan
                ce_iv = float(ce_row["IV"]) if pd.notna(ce_row["IV"]) else np.nan
                rows.append(
                    {
                        "Datetime": ts,
                        "TradeDate": trade_date,
                        "pe_strike": float(pe_strike),
                        "ce_strike": float(ce_strike),
                        "ExpiryDate": exp,
                        "pe_offset": -int(wk),
                        "ce_offset": int(wk),
                        "Spot_Close": spot,
                        "wing_k": int(wk),
                        "tte_days": tte / (60.0 * 24.0) if np.isfinite(tte) else np.nan,
                        "is_nearest_expiry": float(exp == nearest),
                        "pe_TTE_Minutes": float(pe_row["TTE_Minutes"])
                        if pd.notna(pe_row.get("TTE_Minutes", np.nan))
                        else tte,
                        "ce_TTE_Minutes": float(ce_row["TTE_Minutes"])
                        if pd.notna(ce_row.get("TTE_Minutes", np.nan))
                        else tte,
                        "pair_iv_mean": (
                            0.5 * (pe_iv + ce_iv)
                            if np.isfinite(pe_iv) and np.isfinite(ce_iv)
                            else (pe_iv if np.isfinite(pe_iv) else ce_iv)
                        ),
                        "pair_iv_spread": (
                            pe_iv - ce_iv if np.isfinite(pe_iv) and np.isfinite(ce_iv) else np.nan
                        ),
                        "pe_IV": pe_iv,
                        "ce_IV": ce_iv,
                        "pe_Delta": float(pe_row["Delta"]) if pd.notna(pe_row["Delta"]) else np.nan,
                        "ce_Delta": float(ce_row["Delta"]) if pd.notna(ce_row["Delta"]) else np.nan,
                        "pe_Gamma": float(pe_row["Gamma"]) if pd.notna(pe_row["Gamma"]) else np.nan,
                        "ce_Gamma": float(ce_row["Gamma"]) if pd.notna(ce_row["Gamma"]) else np.nan,
                        "pe_Vega": float(pe_row["Vega"]) if pd.notna(pe_row["Vega"]) else np.nan,
                        "ce_Vega": float(ce_row["Vega"]) if pd.notna(ce_row["Vega"]) else np.nan,
                        "pair_credit": credit,
                        "pair_credit_pct_spot": (
                            credit / spot if np.isfinite(spot) and spot != 0 else np.nan
                        ),
                    }
                )

    if not rows:
        print(f"  no lean pairs for {year} Q{quarter}")
        return None

    pair = pd.DataFrame(rows)
    # 15m greek changes (current - value 15m earlier on same wing/expiry/strikes)
    lag_cols = ["pe_Vega", "ce_Vega", "pe_Gamma", "ce_Gamma"]
    right = pair[CONTRACT_KEYS + ["Datetime"] + lag_cols].copy()
    right["Datetime"] = right["Datetime"] + LOOKBACK_15M
    right = right.rename(columns={c: f"{c}_lag15" for c in lag_cols})
    pair = pair.merge(right, on=CONTRACT_KEYS + ["Datetime"], how="left")
    for c in lag_cols:
        pair[f"{c}_Chg_15m"] = pair[c] - pair[f"{c}_lag15"]
        pair.drop(columns=[f"{c}_lag15"], inplace=True)
    # rename to pe_Vega_Chg_15m style already matches f"{c}_Chg_15m" for pe_Vega -> pe_Vega_Chg_15m ✓

    pair = pair.sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  lean pairs {year} Q{quarter}: {len(pair):,} rows | "
        f"{pair['Datetime'].dt.time.min()} -> {pair['Datetime'].dt.time.max()} | "
        f"days={pair['TradeDate'].nunique()}"
    )
    return pair


def filter_output_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["Datetime"].dt.time
    return df.loc[(t >= ENTRY_START) & (t <= ENTRY_END)].copy()


def keep_nearest_two_expiries(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep only nearest + next-nearest expiry per TradeDate (and minute).
    Lean pair builder already targets N_ENTRY_EXPIRIES=2; this re-ranks defensively.
    """
    out = df.copy()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    # rank expiries within each minute
    out["_exp_rank"] = (
        out.groupby(["TradeDate", "Datetime"])["ExpiryDate"]
        .rank(method="dense", ascending=True)
        .astype(int)
    )
    out = out.loc[out["_exp_rank"] <= 2].copy()
    out["is_nearest_expiry"] = (out["_exp_rank"] == 1).astype(float)
    out["is_next_nearest_expiry"] = (out["_exp_rank"] == 2).astype(float)
    return out.drop(columns=["_exp_rank"])


def load_spot_vix(repo: Path) -> pd.DataFrame:
    spot = pd.read_parquet(spot_path(repo))
    spot["Datetime"] = pd.to_datetime(spot["Datetime"])
    keep_spot = ["Datetime"] + [c for c in ("RV_1d", "RV_1h", "RV_15m", "RV_5m") if c in spot.columns]
    spot = spot[keep_spot]

    vix_dir = repo / "data" / "raw_data" / "india_vix"
    # Prefer every INDIA_VIX*.parquet (oldest→newest by mtime); later files win on overlap.
    # Also keep known stems + CSV fallbacks for older layouts.
    candidates: list[Path] = []
    if vix_dir.is_dir():
        candidates.extend(sorted(vix_dir.glob("INDIA_VIX*.parquet"), key=lambda p: p.stat().st_mtime))
    for stem in ("INDIA_VIX_1m_2021_2022", "INDIA_VIX_1m_2023_present", "INDIA_VIX_1m_2026_present"):
        pq = vix_dir / f"{stem}.parquet"
        csv = vix_dir / f"{stem}.csv"
        if pq.exists() and pq not in candidates:
            candidates.append(pq)
        if (not pq.exists()) and csv.exists() and csv not in candidates:
            candidates.append(csv)
    if not any(p.exists() for p in candidates):
        candidates.append(vix_feat_path(repo))

    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for fp in candidates:
        if not fp.exists():
            continue
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = (
            cols.get("close")
            or cols.get("vix_close")
            or cols.get("vix")
            or cols.get("vix_ma_15m")
            or cols.get("vix_ewma_close_15m")
        )
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        frames.append(tmp)
        used.append(fp.name)

    if not frames:
        raise FileNotFoundError(f"India VIX not found under {vix_dir}")

    # Later files win on overlapping timestamps (newest path order / name order)
    vix = (
        pd.concat(frames, ignore_index=True)
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    print(f"  VIX merged from {used} rows={len(vix)} range={vix['Datetime'].min()} -> {vix['Datetime'].max()}")
    spot["Datetime"] = spot["Datetime"].astype("datetime64[ns]")
    return spot.merge(vix, on="Datetime", how="outer").sort_values("Datetime").drop_duplicates(
        "Datetime", keep="last"
    )

def load_wing_timestamp_eod(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    """
    Per-(TradeDate, wing_k, clock) EOD outcome for dynamic winrate.

    Uses nearest expiry only when multiple expiries share the same minute.
    Clocks outside ENTRY_START..ENTRY_END are dropped.
    """
    frames = []
    tdir = target_eod_dir(repo)
    need = ["Datetime", "TradeDate", "wing_k", "eod_return_pct", "ExpiryDate"]
    for y in years:
        for q in (1, 2, 3, 4):
            fp = tdir / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{y}_Q{q}_1m.parquet"
            if not fp.exists():
                continue
            schema = set(pq.read_schema(fp).names)
            cols = [c for c in need if c in schema]
            if "eod_return_pct" not in cols or "Datetime" not in cols or "wing_k" not in cols:
                continue
            df = pd.read_parquet(fp, columns=cols)
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            t = df["Datetime"].dt.time
            df = df.loc[(t >= ENTRY_START) & (t <= ENTRY_END)]
            if df.empty:
                continue
            df["TradeDate"] = (
                pd.to_datetime(df["TradeDate"]).dt.normalize()
                if "TradeDate" in df.columns
                else df["Datetime"].dt.normalize()
            )
            df["wing_k"] = df["wing_k"].astype(int)
            df["clock"] = df["Datetime"].dt.strftime("%H:%M")
            if "ExpiryDate" in df.columns:
                df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
                df = df.sort_values(["TradeDate", "wing_k", "clock", "ExpiryDate"])
            else:
                df = df.sort_values(["TradeDate", "wing_k", "clock"])
            df = df.drop_duplicates(["TradeDate", "wing_k", "clock"], keep="first")
            frames.append(df[["TradeDate", "wing_k", "clock", "eod_return_pct"]])
    if not frames:
        raise FileNotFoundError("no EOD target files for winrate")
    return (
        pd.concat(frames, ignore_index=True)
        .sort_values(["wing_k", "clock", "TradeDate"])
        .drop_duplicates(["TradeDate", "wing_k", "clock"], keep="last")
    )


def build_winrate_table(ts_eod: pd.DataFrame, windows: tuple[int, ...] = (3, 7)) -> pd.DataFrame:
    """Rolling prior-day winrate within each (wing_k, clock) series."""
    rows = []
    for _, g in ts_eod.groupby(["wing_k", "clock"], sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (g["eod_return_pct"] > 0).astype(float)
        for w in windows:
            g[f"wing_winrate_{w}d"] = g["win"].shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
        rows.append(g)
    return pd.concat(rows, ignore_index=True)


def _prior_trade_date_map(trade_dates: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, pd.Timestamp | None]:
    days = sorted({pd.Timestamp(d).normalize() for d in trade_dates})
    return {d: (days[i - 1] if i else None) for i, d in enumerate(days)}


def _in_session_tape(t: dt_time) -> bool:
    return (t == SESSION_EOD) or (TAPE_START <= t <= TAPE_END)


def load_option_tape_for_contracts(
    repo: Path,
    days: list[pd.Timestamp],
    contracts: pd.DataFrame,
) -> pd.DataFrame:
    """
    Load PE/CE IV/Delta/Gamma/Vega/Spot for contract strikes/expiries
    at prior EOD + 09:16 and 10:15..13:30 (for lookbacks).
    """
    days = [pd.Timestamp(d).normalize() for d in days]
    need_days = set(days)
    for d in days:
        for k in (1, 2, 3, 4):
            need_days.add(d - pd.Timedelta(days=k))

    strikes = set(contracts["pe_strike"].astype(int)) | set(contracts["ce_strike"].astype(int))
    expiries = set(pd.to_datetime(contracts["ExpiryDate"]).dt.normalize())
    years = sorted({d.year for d in need_days})

    opt_cols = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "CE_PE",
        "Option_Close",
        "IV",
        "Delta",
        "Gamma",
        "Vega",
        "Spot_Close",
    ]
    frames = []
    for y in years:
        fp = option_processed_path(repo, y)
        if not fp.exists():
            continue
        schema = set(pq.read_schema(fp).names)
        cols = [c for c in opt_cols if c in schema]
        df = pd.read_parquet(fp, columns=cols)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = df["Datetime"].dt.normalize()
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df = df.loc[
            df["TradeDate"].isin(need_days)
            & df["StrikePrice"].isin(strikes)
            & df["ExpiryDate"].isin(expiries)
        ]
        if df.empty:
            continue
        if "Option_Close" not in df.columns:
            df["Option_Close"] = np.nan
        df = df.loc[df["Datetime"].dt.time.map(_in_session_tape)]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    opt = pd.concat(frames, ignore_index=True)
    return opt.sort_values("Datetime").drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )


def build_contract_level_tape(
    out_bars: pd.DataFrame,
    opt: pd.DataFrame,
    spot_vix: pd.DataFrame,
) -> pd.DataFrame:
    """
    One row per (contract, Datetime) with levels needed for lookbacks.
    Includes prior-EOD rows keyed by *current* TradeDate via merge later.
    """
    if opt.empty:
        return pd.DataFrame()

    opt = opt.copy()
    opt["t"] = opt["Datetime"].dt.time
    lu = opt.set_index(["TradeDate", "ExpiryDate", "StrikePrice", "CE_PE", "t"])

    vix = spot_vix[["Datetime", "vix_close"]].dropna().copy()
    vix["Datetime"] = pd.to_datetime(vix["Datetime"])
    vix_map = dict(zip(vix["Datetime"], vix["vix_close"].astype(float)))

    def leg_at(day, exp, strike, leg, t):
        key = (pd.Timestamp(day).normalize(), pd.Timestamp(exp).normalize(), int(strike), leg, t)
        try:
            row = lu.loc[key]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        return row

    def g(row, col):
        if row is None:
            return np.nan
        val = row[col] if col in row.index else np.nan
        return float(val) if pd.notna(val) else np.nan

    def pair_mean(a, b):
        a_ok, b_ok = np.isfinite(a), np.isfinite(b)
        if a_ok and b_ok:
            return 0.5 * (a + b)
        if a_ok:
            return a
        if b_ok:
            return b
        return np.nan

    # Unique contracts from output bars
    contracts = (
        out_bars[CONTRACT_KEYS]
        .drop_duplicates()
        .assign(
            TradeDate=lambda d: pd.to_datetime(d["TradeDate"]).dt.normalize(),
            ExpiryDate=lambda d: pd.to_datetime(d["ExpiryDate"]).dt.normalize(),
        )
    )
    tape_days = sorted(pd.to_datetime(opt["TradeDate"]).dt.normalize().unique())
    prev_map = _prior_trade_date_map(tape_days)

    # Timestamps to materialize per trade day: 09:16 and every minute PAIR_BUILD_START..ENTRY_END
    # (10:15 needed for 15m lookback at 10:30; 10:25 covers 5m)
    session_times = [ANCHOR_0916] + [
        t.time()
        for t in pd.date_range(
            f"1990-01-01 {PAIR_BUILD_START.strftime('%H:%M:%S')}",
            f"1990-01-01 {ENTRY_END.strftime('%H:%M:%S')}",
            freq="1min",
        )
    ]

    def credit_pct(pe, ce, spot: float) -> float:
        pe_px, ce_px = g(pe, "Option_Close"), g(ce, "Option_Close")
        if not (
            np.isfinite(pe_px)
            and np.isfinite(ce_px)
            and np.isfinite(spot)
            and spot != 0
        ):
            return np.nan
        return float((pe_px + ce_px) / spot)

    rows: list[dict] = []
    for _, c in contracts.iterrows():
        day = pd.Timestamp(c["TradeDate"]).normalize()
        exp = pd.Timestamp(c["ExpiryDate"]).normalize()
        pe_k, ce_k = int(c["pe_strike"]), int(c["ce_strike"])
        wk = int(c["wing_k"])
        prev = prev_map.get(day)

        # prior EOD snapshot (stored under TradeDate=day for easy join)
        if prev is not None:
            pe = leg_at(prev, exp, pe_k, "PE", SESSION_EOD)
            ce = leg_at(prev, exp, ce_k, "CE", SESSION_EOD)
            spot = g(pe, "Spot_Close") if np.isfinite(g(pe, "Spot_Close")) else g(ce, "Spot_Close")
            ts_prev = pd.Timestamp.combine(prev.date(), SESSION_EOD)
            rows.append(
                {
                    "TradeDate": day,
                    "wing_k": wk,
                    "ExpiryDate": exp,
                    "pe_strike": pe_k,
                    "ce_strike": ce_k,
                    "Datetime": ts_prev,  # actual prior timestamp
                    "anchor": "prior_eod",
                    "pair_iv_mean": pair_mean(g(pe, "IV"), g(ce, "IV")),
                    "pe_IV": g(pe, "IV"),
                    "ce_IV": g(ce, "IV"),
                    "abs_delta_sum": (
                        abs(g(pe, "Delta")) + abs(g(ce, "Delta"))
                        if np.isfinite(g(pe, "Delta")) and np.isfinite(g(ce, "Delta"))
                        else np.nan
                    ),
                    "pe_Vega": g(pe, "Vega"),
                    "ce_Vega": g(ce, "Vega"),
                    "pe_Gamma": g(pe, "Gamma"),
                    "Spot_Close": spot,
                    "vix_close": float(vix_map[ts_prev]) if ts_prev in vix_map else np.nan,
                    "pair_credit_pct_spot": credit_pct(pe, ce, spot),
                }
            )

        for t in session_times:
            pe = leg_at(day, exp, pe_k, "PE", t)
            ce = leg_at(day, exp, ce_k, "CE", t)
            if pe is None and ce is None:
                continue
            spot = g(pe, "Spot_Close") if np.isfinite(g(pe, "Spot_Close")) else g(ce, "Spot_Close")
            ts = pd.Timestamp.combine(day.date(), t)
            rows.append(
                {
                    "TradeDate": day,
                    "wing_k": wk,
                    "ExpiryDate": exp,
                    "pe_strike": pe_k,
                    "ce_strike": ce_k,
                    "Datetime": ts,
                    "anchor": "session",
                    "pair_iv_mean": pair_mean(g(pe, "IV"), g(ce, "IV")),
                    "pe_IV": g(pe, "IV"),
                    "ce_IV": g(ce, "IV"),
                    "abs_delta_sum": (
                        abs(g(pe, "Delta")) + abs(g(ce, "Delta"))
                        if np.isfinite(g(pe, "Delta")) and np.isfinite(g(ce, "Delta"))
                        else np.nan
                    ),
                    "pe_Vega": g(pe, "Vega"),
                    "ce_Vega": g(ce, "Vega"),
                    "pe_Gamma": g(pe, "Gamma"),
                    "Spot_Close": spot,
                    "vix_close": float(vix_map[ts]) if ts in vix_map else np.nan,
                    "pair_credit_pct_spot": credit_pct(pe, ce, spot),
                }
            )

    return pd.DataFrame(rows)


def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """
    For each output bar at t, attach:
      d_*_5m, d_*_15m, d_*_0916, d_*_prior_eod
    Prefer pair-bar levels for current; lookbacks from tape (and pair for credit/5m/15m inside window).
    """
    df = out.sort_values(CONTRACT_KEYS + ["Datetime"]).copy()

    # Prefer current-bar credit from pair; fill tape credit from pair via merge on exact Datetime
    tape_use = tape.copy()
    if not tape_use.empty:
        credit_map = df.set_index(CONTRACT_KEYS + ["Datetime"])["pair_credit_pct_spot"]
        # update tape credit where we have pair bars
        idx = list(zip(
            tape_use["TradeDate"],
            tape_use["wing_k"],
            tape_use["ExpiryDate"],
            tape_use["pe_strike"],
            tape_use["ce_strike"],
            tape_use["Datetime"],
        ))
        # slower but clear: merge pair levels onto tape for overlapping timestamps
        pair_levels = df[
            CONTRACT_KEYS
            + [
                "Datetime",
                "pair_iv_mean",
                "pe_IV",
                "ce_IV",
                "abs_delta_sum",
                "pe_Vega",
                "ce_Vega",
                "pe_Gamma",
                "Spot_Close",
                "vix_close",
                "pair_credit_pct_spot",
            ]
        ].copy()
        tape_use = tape_use.merge(
            pair_levels,
            on=CONTRACT_KEYS + ["Datetime"],
            how="left",
            suffixes=("", "_pair"),
        )
        for col in [
            "pair_iv_mean",
            "pe_IV",
            "ce_IV",
            "abs_delta_sum",
            "pe_Vega",
            "ce_Vega",
            "pe_Gamma",
            "Spot_Close",
            "vix_close",
            "pair_credit_pct_spot",
        ]:
            pair_col = f"{col}_pair"
            if pair_col in tape_use.columns:
                tape_use[col] = tape_use[pair_col].combine_first(tape_use[col])
                tape_use.drop(columns=[pair_col], inplace=True)

    # Build lookup: contract + Datetime -> metrics
    value_cols = [m[0] for m in DELTA_METRICS]
    if tape_use.empty:
        for _, short, is_pct in DELTA_METRICS:
            for tag, _ in HORIZONS:
                name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
                df[name] = np.nan
        return df

    lu = tape_use.set_index(CONTRACT_KEYS + ["Datetime"])[value_cols]

    def lookup_row(keys_tuple, ts):
        key = keys_tuple + (ts,)
        try:
            row = lu.loc[key]
        except KeyError:
            return None
        if isinstance(row, pd.DataFrame):
            row = row.iloc[-1]
        return row

    # Precompute anchors per contract (fixed clock + prior EOD only)
    anchors = {}
    for keys, g in tape_use.groupby(CONTRACT_KEYS, sort=False):
        day = pd.Timestamp(keys[0]).normalize()
        g = g.sort_values("Datetime")
        ts_0916 = pd.Timestamp.combine(day.date(), ANCHOR_0916)
        # prior eod: tape rows with anchor==prior_eod (Datetime is previous day 15:15)
        prior_rows = g.loc[g["anchor"] == "prior_eod"] if "anchor" in g.columns else g.iloc[0:0]
        prior_ts = prior_rows["Datetime"].iloc[-1] if len(prior_rows) else None
        anchors[keys] = {"0916": ts_0916, "prior_eod": prior_ts}

    # Vectorized-ish loop over output bars
    records = {c: [] for c in MODEL_DELTAS}
    for _, r in df.iterrows():
        keys = (
            pd.Timestamp(r["TradeDate"]).normalize(),
            int(r["wing_k"]),
            pd.Timestamp(r["ExpiryDate"]).normalize(),
            int(r["pe_strike"]),
            int(r["ce_strike"]),
        )
        t_now = pd.Timestamp(r["Datetime"])
        cur = {src: r.get(src, np.nan) for src, _, _ in DELTA_METRICS}
        a = anchors.get(keys, {})

        # lookback timestamps
        ts_5m = t_now - LOOKBACK_5M
        ts_15m = t_now - LOOKBACK_15M
        ts_0916 = a.get("0916")
        ts_prior = a.get("prior_eod")

        lb_rows = {
            "5m": lookup_row(keys, ts_5m),
            "15m": lookup_row(keys, ts_15m),
            "0916": lookup_row(keys, ts_0916) if ts_0916 is not None else None,
            "prior_eod": lookup_row(keys, ts_prior) if ts_prior is not None else None,
        }

        for src, short, is_pct in DELTA_METRICS:
            now = cur.get(src, np.nan)
            now = float(now) if pd.notna(now) else np.nan
            for tag, _ in HORIZONS:
                name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
                lb = lb_rows[tag]
                if lb is None:
                    records[name].append(np.nan)
                    continue
                base = lb[src] if src in lb.index else np.nan
                base = float(base) if pd.notna(base) else np.nan
                if not (np.isfinite(now) and np.isfinite(base)):
                    records[name].append(np.nan)
                elif is_pct:
                    records[name].append((now / base - 1.0) * 100.0 if base != 0 else np.nan)
                else:
                    records[name].append(now - base)

    for name, vals in records.items():
        df[name] = vals
    return df


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    spot_vix: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = FOCUS_WINGS,
) -> pd.DataFrame | None:
    pair = build_lean_pairs_from_tape(repo, year, quarter, wings=wings)
    if pair is None or pair.empty:
        return None

    pair["Datetime"] = pd.to_datetime(pair["Datetime"])
    pair["ExpiryDate"] = pd.to_datetime(pair["ExpiryDate"]).dt.normalize()
        pair["TradeDate"] = pd.to_datetime(pair["TradeDate"]).dt.normalize()
    pair["wing_k"] = pair["wing_k"].astype(int)
    pair = pair.loc[pair["wing_k"].isin(list(wings))]
    # Drop lookback-only bars (10:15–10:29) used for Chg_15m / tape joins
    pair = filter_output_window(pair)
    if pair.empty:
        print("  empty after window/wing filter")
        return None

    pair = keep_nearest_two_expiries(pair)

    if "pe_IV" in pair.columns and "ce_IV" in pair.columns:
        pair = pair.loc[(pair["pe_IV"] > 0.01) & (pair["ce_IV"] > 0.01)]

    out = pair.merge(spot_vix[["Datetime", "vix_close"]], on="Datetime", how="left")
    out["abs_delta_sum"] = out["pe_Delta"].abs() + out["ce_Delta"].abs()
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    _eod_min = SESSION_EOD.hour * 60 + SESSION_EOD.minute
    out["minutes_left_session"] = (
        _eod_min - (out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute)
    ).astype(float)

    # option tape for 09:16 / 5m / 15m / prior EOD lookbacks
    days = sorted(out["TradeDate"].unique())
    contracts = out[CONTRACT_KEYS].drop_duplicates()
    print(f"  loading option tape for lookbacks ({len(contracts)} contracts)...")
    opt = load_option_tape_for_contracts(repo, days, contracts)
    tape = build_contract_level_tape(out, opt, spot_vix)
    out = add_multi_horizon_deltas(out, tape)
    # Pair-lag Chg_15m is NaN when ATM/strikes drift; tape same-strike deltas are reliable.
    if "d_pe_gamma_15m" in out.columns:
        out["pe_Gamma_Chg_15m"] = out["d_pe_gamma_15m"]
    if "d_pe_vega_15m" in out.columns:
        out["pe_Vega_Chg_15m"] = out["d_pe_vega_15m"]

    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    wr["clock"] = wr["clock"].astype(str)
    out = out.copy()
    out["clock"] = out["Datetime"].dt.strftime("%H:%M")
    out = out.merge(
        wr[["TradeDate", "wing_k", "clock", "wing_winrate_3d", "wing_winrate_7d"]],
        on=["TradeDate", "wing_k", "clock"],
        how="left",
    )
    out = out.drop(columns=["clock"])

    keep: list[str] = []
    for c in JOIN_KEYS + ["TradeDate", "pe_offset", "ce_offset"] + list(MODEL_FEATURE_COLS):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: rows={len(out):,} | "
        f"{out['Datetime'].min()} -> {out['Datetime'].max()} | "
        f"X={sum(c in out.columns for c in MODEL_FEATURE_COLS)} | "
        f"expiries/day~{out.groupby('TradeDate')['ExpiryDate'].nunique().median():.0f}"
    )
    return out


def list_years(repo: Path) -> list[int]:
    d = repo / "data" / "features" / "v1" / "nifty"
    years: set[int] = set()
    for p in d.glob("NIFTY_OPTION_PROCESSED_*.parquet"):
        for part in p.stem.split("_"):
            if part.isdigit() and len(part) == 4:
                years.add(int(part))
                break
    return sorted(years)


def resolve_start_year_quarter(
    start_year_quarter: tuple[int, int] | None,
) -> tuple[int, int]:
    """Inclusive start (year, quarter). None -> 2021 Q1."""
    if start_year_quarter is None:
        return (2021, 1)
    y, q = int(start_year_quarter[0]), int(start_year_quarter[1])
    if q not in (1, 2, 3, 4):
        raise ValueError(f"quarter must be 1..4, got {q}")
    return (y, q)


def iter_year_quarters(
    years: list[int],
    start_year_quarter: tuple[int, int] | None = None,
) -> list[tuple[int, int]]:
    sy, sq = resolve_start_year_quarter(start_year_quarter)
    out: list[tuple[int, int]] = []
    for y in years:
        for q in (1, 2, 3, 4):
            if (y, q) >= (sy, sq):
                out.append((y, q))
    return out


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = FOCUS_WINGS,
    start_year_quarter: tuple[int, int] | None = None,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    start_yq = resolve_start_year_quarter(start_year_quarter)
    quarters = iter_year_quarters(years, start_yq)
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Start quarter:", f"{start_yq[0]} Q{start_yq[1]}", "(inclusive)")
    print("Quarters to build:", len(quarters), "|", quarters[0] if quarters else None, "->", quarters[-1] if quarters else None)
    print("Wings:", list(wings))
    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Horizons: 5m | 15m | since 09:16 | prior EOD -> t")
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading spot+VIX...")
    spot_vix = load_spot_vix(repo)
    print("spot_vix", spot_vix.shape)

    wr_years = sorted(set(years) | {start_yq[0] - 1, min(years) - 1, 2023, 2024, 2025, 2026})
    print("Loading wing timestamp EOD for dynamic winrate (per clock)...")
    ts_eod = load_wing_timestamp_eod(repo, wr_years)
    winrate = build_winrate_table(ts_eod, windows=(3, 7))
    print(
        "winrate",
        winrate.shape,
        "| clocks",
        winrate["clock"].nunique(),
        "| range",
        winrate["clock"].min(),
        "->",
        winrate["clock"].max(),
    )

    written = []
    for y, q in quarters:
            print(f"Building {y} Q{q}...")
            df = build_quarter(repo, y, q, spot_vix=spot_vix, winrate=winrate, wings=wings)
            if df is None or df.empty:
                continue
            fp = odir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{y}_Q{q}_1m.parquet"
            df.to_parquet(fp, index=False)
            written.append(fp)
            print("  wrote", fp.name, "rows", len(df))

    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "start_year_quarter": {"year": start_yq[0], "quarter": start_yq[1]},
        "focus_wings": list(wings),
        "expiries": "nearest + next-nearest only",
        "horizons": {
            "5m": "t vs t-5m (e.g. 11:55 vs 12:00)",
            "15m": "t vs t-15m (e.g. 11:45 vs 12:00)",
            "0916": "t vs 09:16",
            "prior_eod": "t vs prior day 15:15",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Fork of 0945_1015_lean_15m with emit window 10:30–13:30",
            "Pairs built from NIFTY_OPTION_PROCESSED (not option_features_strangle_pair_1m)",
            "Levels at timestamp include IV (pe/ce/pair) and TTE",
            "Deltas are always (value_at_t - value_at_lookback)",
            "wing_winrate_3d/7d are dynamic per (wing_k, HH:MM): prior-day hit-rate at the same clock",
            "Winrate labels from target_variable_strangle_pnl_eod_maxloss_0945_1400",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print("Wrote", len(written), "quarter files + catalog")
    return odir
