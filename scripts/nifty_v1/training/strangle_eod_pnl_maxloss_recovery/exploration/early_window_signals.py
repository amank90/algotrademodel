"""
Extra early-window signals (VIX / IV / Greeks / spot) for the same durations
as Table A: prior EOD, 09:16, 09:30, 09:40 → decision (09:45).

Uses wing PE/CE/expiry fixed at decision_time (same as early_window_mtm).
"""
from __future__ import annotations

from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from early_window_mtm import (
    DEFAULT_WING_KS,
    SESSION_END,
    _prior_trading_day,
    compute_early_vs_eod,
    feb2026_weeks,
    find_repo_dir,
    load_combine,
    wing_picks_at,
)

GREEK_COLS = ["IV", "Delta", "Gamma", "Theta", "Vega"]
OPT_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE_PE",
    "Option_Close",
    "Spot_Close",
    *GREEK_COLS,
]


def load_options_rich(
    repo: Path,
    days: Iterable[pd.Timestamp],
    *,
    extra_prev_days: int = 5,
) -> pd.DataFrame:
    days = [pd.Timestamp(d).normalize() for d in days]
    keep_dates: set[pd.Timestamp] = set()
    for d in days:
        for i in range(extra_prev_days + 1):
            keep_dates.add(d - pd.Timedelta(days=i))
    years = sorted({d.year for d in keep_dates})
    frames = []
    for y in years:
        fp = repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{y}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(fp, columns=OPT_COLS)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = df["Datetime"].dt.normalize()
        df = df.loc[df["TradeDate"].isin(keep_dates) & (df["Option_Close"] > 0)]
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise FileNotFoundError("no rich option files")
    out = pd.concat(frames, ignore_index=True)
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    # collapse duplicate bars
    out = out.sort_values("Datetime").drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )
    return out


def load_india_vix(repo: Path, days: Iterable[pd.Timestamp], *, extra_prev_days: int = 5) -> pd.Series:
    """Return Series indexed by Datetime -> VIX Close."""
    days = [pd.Timestamp(d).normalize() for d in days]
    lo = min(days) - pd.Timedelta(days=extra_prev_days)
    hi = max(days) + pd.Timedelta(days=1)
    candidates = [
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2026_present.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2023_present.parquet",
        repo / "data" / "features" / "v1" / "india_vix" / "INDIA_VIX_FEATURES.parquet",
    ]
    df = None
    for fp in candidates:
        if not fp.exists():
            continue
        raw = pd.read_parquet(fp)
        # normalize column names
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime") or cols.get("date") or cols.get("timestamp")
        px_col = (
            cols.get("close")
            or cols.get("vix_close")
            or cols.get("india_vix")
            or cols.get("vix")
        )
        if dt_col is None or px_col is None:
            # try first numeric + datetime-like
            continue
        tmp = raw[[dt_col, px_col]].copy()
        tmp.columns = ["Datetime", "VIX"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"])
        tmp = tmp.loc[(tmp["Datetime"] >= lo) & (tmp["Datetime"] <= hi)]
        if tmp.empty:
            continue
        df = tmp
        break
    if df is None or df.empty:
        raise FileNotFoundError("India VIX 1m not found / empty for range")
    df = df.sort_values("Datetime").drop_duplicates("Datetime", keep="last")
    return df.set_index("Datetime")["VIX"].astype(float)


def _build_opt_lookup(opt: pd.DataFrame) -> pd.DataFrame:
    """Index option bars by (TradeDate, ExpiryDate, StrikePrice, CE_PE, time) for O(1) snaps."""
    out = opt.copy()
    out["t"] = out["Datetime"].dt.time
    out = out.sort_values("Datetime").drop_duplicates(
        ["TradeDate", "ExpiryDate", "StrikePrice", "CE_PE", "t"], keep="last"
    )
    return out.set_index(["TradeDate", "ExpiryDate", "StrikePrice", "CE_PE", "t"])


def _leg_snap(
    lookup: pd.DataFrame,
    day: pd.Timestamp,
    expiry: pd.Timestamp,
    strike: int,
    leg: str,
    t: dt_time,
) -> dict[str, float | None]:
    day = pd.Timestamp(day).normalize()
    expiry = pd.Timestamp(expiry).normalize()
    key = (day, expiry, int(strike), leg, t)
    out = {f: None for f in ["Option_Close", "Spot_Close", *GREEK_COLS]}
    try:
        row = lookup.loc[key]
    except KeyError:
        return out
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    for f in out:
        val = row.get(f) if hasattr(row, "get") else row[f]
        if pd.isna(val):
            continue
        out[f] = float(val)
    return out


def _vix_lookup(vix: pd.Series) -> dict[tuple[pd.Timestamp, dt_time], float]:
    """Map (day, time) -> VIX for exact minute matches."""
    out: dict[tuple[pd.Timestamp, dt_time], float] = {}
    for ts, val in vix.items():
        if pd.isna(val):
            continue
        day = pd.Timestamp(ts).normalize()
        out[(day, pd.Timestamp(ts).time())] = float(val)
    return out


def _vix_at(
    vix_map: dict[tuple[pd.Timestamp, dt_time], float],
    day: pd.Timestamp,
    t: dt_time,
    *,
    vix_series: pd.Series | None = None,
) -> float | None:
    day = pd.Timestamp(day).normalize()
    hit = vix_map.get((day, t))
    if hit is not None:
        return hit
    if vix_series is None or vix_series.empty:
        return None
    # nearest within ±2 minutes
    target = pd.Timestamp.combine(day.date(), t)
    if getattr(vix_series.index, "tz", None) is not None:
        target = target.tz_localize(vix_series.index.tz)
    deltas = (vix_series.index - target).total_seconds().to_numpy()
    ok = np.where(np.abs(deltas) <= 120)[0]
    if len(ok) == 0:
        return None
    j = ok[np.argmin(np.abs(deltas[ok]))]
    return float(vix_series.iloc[j])


def _delta(a: float | None, b: float | None) -> float:
    if a is None or b is None or (isinstance(a, float) and np.isnan(a)) or (
        isinstance(b, float) and np.isnan(b)
    ):
        return np.nan
    return float(b) - float(a)


def compute_early_signals(
    *,
    repo: Path | None = None,
    weeks: dict[str, list[pd.Timestamp]] | None = None,
    wing_ks: Iterable[int] = DEFAULT_WING_KS,
    decision_time: dt_time = dt_time(9, 45),
    early_times: Iterable[dt_time] | None = None,
    include_prior_eod: bool = True,
    pnl_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    One row per day x wing with levels @ decision and deltas from each early window.

    Columns include:
      spot_*, vix_*, pe_iv_*, ce_iv_*, pair_iv_*, pe_delta_*, ce_delta_*,
      pe_gamma_*, abs_delta_sum_*, ...
      d_<metric>_<tag>_to_decision
    """
    repo = repo or find_repo_dir()
    weeks = weeks or feb2026_weeks()
    wing_ks = list(wing_ks)
    early_times = list(early_times or [dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)])

    day_to_week = {pd.Timestamp(d).normalize(): w for w, ds in weeks.items() for d in ds}
    days = sorted(day_to_week)

    combine = load_combine(repo, days)
    opt = load_options_rich(repo, days)
    opt_lu = _build_opt_lookup(opt)
    vix = load_india_vix(repo, days)
    vix_map = _vix_lookup(vix)
    picks = wing_picks_at(combine, decision_time, wing_ks)

    # optional join of eod_return / early pnl
    pnl_map = None
    if pnl_df is None:
        try:
            pnl_df = compute_early_vs_eod(
                repo=repo,
                weeks=weeks,
                wing_ks=wing_ks,
                decision_time=decision_time,
                early_times=early_times,
                include_prior_eod=include_prior_eod,
            )
        except Exception:
            pnl_df = None
    if pnl_df is not None and not pnl_df.empty:
        pnl_map = pnl_df.set_index(["day", "wing_k"])

    windows: list[tuple[str, dt_time | None]] = []
    if include_prior_eod:
        windows.append(("prior_eod", None))  # special
    for t in early_times:
        windows.append((t.strftime("%H%M"), t))

    rows: list[dict] = []
    for _, r in picks.iterrows():
        day = pd.Timestamp(r["TradeDate"]).normalize()
        week = day_to_week.get(day)
        if week is None:
            continue
        pe_k, ce_k = int(r["pe_strike"]), int(r["ce_strike"])
        exp = pd.Timestamp(r["ExpiryDate"]).normalize()

        def snap(t: dt_time, which_day: pd.Timestamp | None = None) -> dict:
            d0 = day if which_day is None else which_day
            pe = _leg_snap(opt_lu, d0, exp, pe_k, "PE", t)
            ce = _leg_snap(opt_lu, d0, exp, ce_k, "CE", t)
            spot = pe["Spot_Close"] if pe["Spot_Close"] is not None else ce["Spot_Close"]
            return {
                "spot": spot,
                "vix": _vix_at(vix_map, d0, t, vix_series=vix),
                "pe_px": pe["Option_Close"],
                "ce_px": ce["Option_Close"],
                "pe_iv": pe["IV"],
                "ce_iv": ce["IV"],
                "pe_delta": pe["Delta"],
                "ce_delta": ce["Delta"],
                "pe_gamma": pe["Gamma"],
                "ce_gamma": ce["Gamma"],
                "pe_theta": pe["Theta"],
                "ce_theta": ce["Theta"],
                "pe_vega": pe["Vega"],
                "ce_vega": ce["Vega"],
            }

        dec = snap(decision_time)
        pair_iv_dec = (
            np.nan
            if dec["pe_iv"] is None or dec["ce_iv"] is None
            else 0.5 * (dec["pe_iv"] + dec["ce_iv"])
        )
        abs_delta_dec = (
            np.nan
            if dec["pe_delta"] is None or dec["ce_delta"] is None
            else abs(dec["pe_delta"]) + abs(dec["ce_delta"])
        )

        row: dict = {
            "week": week,
            "day": day.date(),
            "wing_k": int(r["wing_k"]),
            "pe_strike": pe_k,
            "ce_strike": ce_k,
            "expiry": exp.date(),
            "spot_decision": dec["spot"],
            "vix_decision": dec["vix"],
            "pe_iv_decision": dec["pe_iv"],
            "ce_iv_decision": dec["ce_iv"],
            "pair_iv_decision": pair_iv_dec,
            "pe_delta_decision": dec["pe_delta"],
            "ce_delta_decision": dec["ce_delta"],
            "abs_delta_sum_decision": abs_delta_dec,
            "pe_gamma_decision": dec["pe_gamma"],
            "ce_gamma_decision": dec["ce_gamma"],
            "pe_vega_decision": dec["pe_vega"],
            "ce_vega_decision": dec["ce_vega"],
            "pe_theta_decision": dec["pe_theta"],
            "ce_theta_decision": dec["ce_theta"],
        }

        for tag, t0 in windows:
            if tag == "prior_eod":
                prev = _prior_trading_day(opt, day)
                row["prior_trade_date"] = prev.date() if prev is not None else None
                early = snap(SESSION_END, which_day=prev) if prev is not None else {k: None for k in dec}
            else:
                early = snap(t0)  # type: ignore[arg-type]

            # levels at early
            row[f"spot_{tag}"] = early["spot"]
            row[f"vix_{tag}"] = early["vix"]
            row[f"pe_iv_{tag}"] = early["pe_iv"]
            row[f"ce_iv_{tag}"] = early["ce_iv"]
            row[f"pe_delta_{tag}"] = early["pe_delta"]
            row[f"ce_delta_{tag}"] = early["ce_delta"]
            row[f"pe_gamma_{tag}"] = early["pe_gamma"]
            row[f"ce_gamma_{tag}"] = early["ce_gamma"]

            # deltas early -> decision (decision - early)
            row[f"d_spot_{tag}"] = _delta(early["spot"], dec["spot"])
            row[f"d_spot_pct_{tag}"] = (
                np.nan
                if early["spot"] in (None, 0) or dec["spot"] is None
                else (dec["spot"] / early["spot"] - 1.0) * 100.0
            )
            row[f"d_vix_{tag}"] = _delta(early["vix"], dec["vix"])
            row[f"d_pe_iv_{tag}"] = _delta(early["pe_iv"], dec["pe_iv"])
            row[f"d_ce_iv_{tag}"] = _delta(early["ce_iv"], dec["ce_iv"])
            pe_iv_e, ce_iv_e = early["pe_iv"], early["ce_iv"]
            pair_iv_e = (
                np.nan
                if pe_iv_e is None or ce_iv_e is None
                else 0.5 * (pe_iv_e + ce_iv_e)
            )
            row[f"d_pair_iv_{tag}"] = (
                np.nan if np.isnan(pair_iv_e) or np.isnan(pair_iv_dec) else pair_iv_dec - pair_iv_e
            )
            row[f"d_pe_delta_{tag}"] = _delta(early["pe_delta"], dec["pe_delta"])
            row[f"d_ce_delta_{tag}"] = _delta(early["ce_delta"], dec["ce_delta"])
            abs_e = (
                np.nan
                if early["pe_delta"] is None or early["ce_delta"] is None
                else abs(early["pe_delta"]) + abs(early["ce_delta"])
            )
            row[f"d_abs_delta_sum_{tag}"] = (
                np.nan if np.isnan(abs_e) or np.isnan(abs_delta_dec) else abs_delta_dec - abs_e
            )
            row[f"d_pe_gamma_{tag}"] = _delta(early["pe_gamma"], dec["pe_gamma"])
            row[f"d_ce_gamma_{tag}"] = _delta(early["ce_gamma"], dec["ce_gamma"])
            row[f"d_pe_vega_{tag}"] = _delta(early["pe_vega"], dec["pe_vega"])
            row[f"d_ce_vega_{tag}"] = _delta(early["ce_vega"], dec["ce_vega"])
            # both IVs up flag
            row[f"both_iv_up_{tag}"] = int(
                (row[f"d_pe_iv_{tag}"] > 0) and (row[f"d_ce_iv_{tag}"] > 0)
                if not (np.isnan(row[f"d_pe_iv_{tag}"]) or np.isnan(row[f"d_ce_iv_{tag}"]))
                else 0
            )
            row[f"vix_up_{tag}"] = int(
                row[f"d_vix_{tag}"] > 0 if not np.isnan(row[f"d_vix_{tag}"]) else 0
            )

        if pnl_map is not None:
            key = (day.date(), int(r["wing_k"]))
            if key in pnl_map.index:
                pr = pnl_map.loc[key]
                if isinstance(pr, pd.DataFrame):
                    pr = pr.iloc[0]
                row["eod_return_pct"] = pr.get("eod_return_pct", np.nan)
                for c in pr.index:
                    if str(c).startswith("pnl_"):
                        row[str(c)] = pr[c]

        rows.append(row)

    return pd.DataFrame(rows)


def signal_lift_table(
    sig: pd.DataFrame,
    metric_col: str,
    *,
    wing_k: int = 5,
) -> pd.DataFrame:
    """Compare metric on EOD-neg vs EOD-pos days for one wing."""
    s = sig.loc[sig["wing_k"] == wing_k].dropna(subset=["eod_return_pct", metric_col]).copy()
    if s.empty:
        return pd.DataFrame()
    s["eod_neg"] = s["eod_return_pct"] < 0
    neg = s.loc[s["eod_neg"], metric_col]
    pos = s.loc[~s["eod_neg"], metric_col]
    return pd.DataFrame(
        [
            {
                "metric": metric_col,
                "wing_k": wing_k,
                "n_neg": int(len(neg)),
                "n_pos": int(len(pos)),
                "med_neg": float(neg.median()) if len(neg) else np.nan,
                "med_pos": float(pos.median()) if len(pos) else np.nan,
                "mean_neg": float(neg.mean()) if len(neg) else np.nan,
                "mean_pos": float(pos.mean()) if len(pos) else np.nan,
                "lift_med": float(neg.median() - pos.median()) if len(neg) and len(pos) else np.nan,
            }
        ]
    )


def batch_signal_lifts(
    sig: pd.DataFrame,
    metric_cols: Iterable[str],
    *,
    wing_k: int = 5,
) -> pd.DataFrame:
    frames = [signal_lift_table(sig, c, wing_k=wing_k) for c in metric_cols if c in sig.columns]
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values("lift_med", key=lambda s: s.abs(), ascending=False)


# ---------------------------------------------------------------------------
# RV / IV-RV / wing win-rate enrichment (for stress-month exploration)
# ---------------------------------------------------------------------------

SPOT_RV_COLS = ["RV_5m", "RV_15m", "RV_1h", "RV_1d"]


def load_spot_rv(repo: Path, days: Iterable[pd.Timestamp], *, extra_prev_days: int = 5) -> pd.DataFrame:
    """Load annualized decimal RV columns from NIFTY_SPOT_FEATURES (sparse days)."""
    days = [pd.Timestamp(d).normalize() for d in days]
    keep: set[pd.Timestamp] = set()
    for d in days:
        for i in range(extra_prev_days + 1):
            keep.add(d - pd.Timedelta(days=i))
    fp = repo / "data" / "features" / "v1" / "nifty" / "NIFTY_SPOT_FEATURES.parquet"
    if not fp.exists():
        raise FileNotFoundError(fp)
    df = pd.read_parquet(fp, columns=["Datetime", *SPOT_RV_COLS])
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["TradeDate"] = df["Datetime"].dt.normalize()
    df = df.loc[df["TradeDate"].isin(keep)].copy()
    return df.sort_values("Datetime").drop_duplicates("Datetime", keep="last")


def _rv_at(spot: pd.DataFrame, day: pd.Timestamp, t: dt_time) -> dict[str, float]:
    day = pd.Timestamp(day).normalize()
    target = pd.Timestamp.combine(day.date(), t)
    if getattr(spot["Datetime"].dtype, "tz", None) is not None:
        # Datetime column usually naive
        pass
    m = (spot["TradeDate"] == day) & (spot["Datetime"].dt.time == t)
    sub = spot.loc[m]
    if sub.empty:
        # nearest ±2 min
        same = spot.loc[spot["TradeDate"] == day]
        if same.empty:
            return {c: np.nan for c in SPOT_RV_COLS}
        deltas = (same["Datetime"] - target).dt.total_seconds().to_numpy()
        ok = np.where(np.abs(deltas) <= 120)[0]
        if len(ok) == 0:
            return {c: np.nan for c in SPOT_RV_COLS}
        j = ok[np.argmin(np.abs(deltas[ok]))]
        row = same.iloc[j]
    else:
        row = sub.iloc[-1]
    return {c: float(row[c]) if pd.notna(row[c]) else np.nan for c in SPOT_RV_COLS}


def load_wing_daily_eod(
    repo: Path,
    *,
    years: Iterable[int] | None = None,
    entry_time: dt_time = dt_time(9, 45),
) -> pd.DataFrame:
    """
    Daily EOD return by wing from target_variable_strangle_pnl_eod_maxloss.
    One row per (TradeDate, wing_k) at entry_time.
    """
    tdir = repo / "data" / "features" / "v1" / "nifty" / "target_variable_strangle_pnl_eod_maxloss"
    years = list(years or [2023, 2024, 2025, 2026])
    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            fp = tdir / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{y}_Q{q}_1m.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(
                fp,
                columns=["Datetime", "TradeDate", "wing_k", "eod_return_pct"],
            )
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].dt.time == entry_time].copy()
            if df.empty:
                continue
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
            df["wing_k"] = df["wing_k"].astype(int)
            frames.append(df[["TradeDate", "wing_k", "eod_return_pct"]])
    if not frames:
        raise FileNotFoundError("no target EOD files for wing win-rate")
    out = pd.concat(frames, ignore_index=True)
    out = out.sort_values(["TradeDate", "wing_k"]).drop_duplicates(
        ["TradeDate", "wing_k"], keep="last"
    )
    return out


def enrich_sig_rv_iv_winrate(
    sig: pd.DataFrame,
    *,
    repo: Path | None = None,
    decision_time: dt_time = dt_time(9, 45),
    early_time: dt_time = dt_time(9, 16),
    winrate_windows: tuple[int, ...] = (1, 7, 20),
) -> pd.DataFrame:
    """
    Add at decision (and early) :
      rv_5m, rv_15m, rv_1h, rv_1d
      rv5_over_rv15  (expansion; >1 = short-horizon vol spiking)
      pair_iv_minus_rv_1d   <-- primary IV-RV (recommended)
      pair_iv_minus_rv_1h
      overnight spot RV gap: d_rv_1d_prior_eod (prior 15:15 -> decision) if prior available

    Wing hit-rate features (no leakage: only days strictly before TradeDate):
      wing_win_yday          (1 if prior day eod>0 else 0)
      wing_winrate_7d
      wing_winrate_20d
      wing_winrate_1d_minus_7d
    """
    repo = repo or find_repo_dir()
    out = sig.copy()
    out["day"] = pd.to_datetime(out["day"]).dt.normalize()
    days = sorted(out["day"].unique())
    spot = load_spot_rv(repo, days)
    daily = load_wing_daily_eod(repo)

    # precompute rolling winrates per wing
    wr_maps: dict[int, pd.DataFrame] = {}
    for wk, g in daily.groupby("wing_k"):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (g["eod_return_pct"] > 0).astype(float)
        g["wing_win_yday"] = g["win"].shift(1)
        for w in winrate_windows:
            # mean of previous w wins (exclude today): shift then rolling
            g[f"wing_winrate_{w}d"] = g["win"].shift(1).rolling(w, min_periods=max(1, w // 2)).mean()
        if 1 in winrate_windows and 7 in winrate_windows:
            g["wing_winrate_1d_minus_7d"] = g["wing_winrate_1d"] - g["wing_winrate_7d"]
        wr_maps[int(wk)] = g.set_index("TradeDate")

    rows_rv = []
    for day in days:
        dec = _rv_at(spot, day, decision_time)
        early = _rv_at(spot, day, early_time)
        prev = _prior_trading_day(spot, day)
        prior = _rv_at(spot, prev, SESSION_END) if prev is not None else {c: np.nan for c in SPOT_RV_COLS}
        rows_rv.append(
            {
                "day": day,
                **{f"{c.lower()}_decision": dec[c] for c in SPOT_RV_COLS},
                **{f"{c.lower()}_0916": early[c] for c in SPOT_RV_COLS},
                **{f"{c.lower()}_prior_eod": prior[c] for c in SPOT_RV_COLS},
            }
        )
    rv_df = pd.DataFrame(rows_rv)
    out = out.merge(rv_df, on="day", how="left")

    # expansion + IV-RV (IV and RV both annualized decimals)
    out["rv5_over_rv15_decision"] = out["rv_5m_decision"] / out["rv_15m_decision"]
    out["rv5_over_rv15_0916"] = out["rv_5m_0916"] / out["rv_15m_0916"]
    out["d_rv5_over_rv15_0916"] = out["rv5_over_rv15_decision"] - out["rv5_over_rv15_0916"]
    out["pair_iv_minus_rv_1d"] = out["pair_iv_decision"] - out["rv_1d_decision"]
    out["pair_iv_minus_rv_1h"] = out["pair_iv_decision"] - out["rv_1h_decision"]
    out["d_rv_1d_prior_eod"] = out["rv_1d_decision"] - out["rv_1d_prior_eod"]
    out["d_rv_5m_0916"] = out["rv_5m_decision"] - out["rv_5m_0916"]
    out["d_rv_15m_0916"] = out["rv_15m_decision"] - out["rv_15m_0916"]

    # binary helpers for rule screens
    out["iv_rich_vs_rv1d"] = (out["pair_iv_minus_rv_1d"] > 0).astype(float)
    out["rv5_expands_vs_rv15"] = (out["rv5_over_rv15_decision"] > 1.0).astype(float)
    out["rv5_expands_more_0916"] = (out["d_rv5_over_rv15_0916"] > 0).astype(float)

    # win-rate join
    wr_cols = ["wing_win_yday", "wing_winrate_1d", "wing_winrate_7d", "wing_winrate_20d", "wing_winrate_1d_minus_7d"]
    for c in wr_cols:
        out[c] = np.nan
    for i, r in out.iterrows():
        wk = int(r["wing_k"])
        day = pd.Timestamp(r["day"]).normalize()
        m = wr_maps.get(wk)
        if m is None or day not in m.index:
            # use asof: last available date before day
            if m is None or m.empty:
                continue
            prev_idx = m.index[m.index < day]
            if len(prev_idx) == 0:
                continue
            row = m.loc[prev_idx[-1]]
        else:
            row = m.loc[day]
        for c in wr_cols:
            if c in row.index and pd.notna(row[c]):
                out.at[i, c] = float(row[c])

    out["wing_win_yday_flag"] = (out["wing_win_yday"] > 0.5).astype(float)
    out["wing_cold_7d"] = (out["wing_winrate_7d"] < 0.5).astype(float)
    out["wing_hot_yday_cold_7d"] = (
        (out["wing_win_yday"] > 0.5) & (out["wing_winrate_7d"] < 0.5)
    ).astype(float)
    return out
