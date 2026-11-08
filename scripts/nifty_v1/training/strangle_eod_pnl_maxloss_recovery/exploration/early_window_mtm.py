"""
Early-window MTM vs EOD for balanced wings fixed at a decision time.

Table A: short at t0, mark at decision_time (same PE/CE/expiry).
Table B: short at decision_time, hold to session EOD (15:15).

Wings are taken from combine at decision_time (balanced to spot).
"""
from __future__ import annotations

from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5
SESSION_END = dt_time(15, 15)
DEFAULT_WING_KS = (4, 5, 6, 8, 10)


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


def _slip_mults() -> tuple[float, float]:
    return 1.0 - SLIPPAGE_ENTRY_PCT / 100.0, 1.0 + SLIPPAGE_EXIT_PCT / 100.0


def return_pct_from_points(points: float | np.ndarray) -> float | np.ndarray:
    return points * LOT_SIZE / CAPITAL_BASE * 100.0


def mtm_return_pct(
    pe_entry: float,
    ce_entry: float,
    pe_mark: float,
    ce_mark: float,
) -> float:
    e_m, x_m = _slip_mults()
    points = (pe_entry * e_m - pe_mark * x_m) + (ce_entry * e_m - ce_mark * x_m)
    return float(return_pct_from_points(points))


def feb2026_weeks() -> dict[str, list[pd.Timestamp]]:
    return {
        "W1": list(pd.date_range("2026-02-02", "2026-02-06", freq="B")),
        "W2": list(pd.date_range("2026-02-09", "2026-02-13", freq="B")),
        "W3": list(pd.date_range("2026-02-16", "2026-02-20", freq="B")),
        "W4": list(pd.date_range("2026-02-23", "2026-02-27", freq="B")),
    }


def weeks_for_month(year: int, month: int, *, prefix: str | None = None) -> dict[str, list[pd.Timestamp]]:
    """Business-day weeks (Mon–Fri blocks) for a calendar month. Keys like '2026-02_W1'."""
    start = pd.Timestamp(year=year, month=month, day=1)
    end = start + pd.offsets.MonthEnd(0)
    days = list(pd.date_range(start, end, freq="B"))
    if not days:
        return {}
    # group into ISO-like calendar weeks by Monday of that week
    by_week: dict[pd.Timestamp, list[pd.Timestamp]] = {}
    for d in days:
        mon = d - pd.Timedelta(days=d.weekday())
        by_week.setdefault(mon, []).append(d)
    pref = prefix or f"{year}-{month:02d}"
    out: dict[str, list[pd.Timestamp]] = {}
    for i, mon in enumerate(sorted(by_week), start=1):
        out[f"{pref}_W{i}"] = by_week[mon]
    return out


def stress_months_weeks(
    months: list[tuple[int, int]] | None = None,
) -> dict[str, list[pd.Timestamp]]:
    """
    Default stress set for early-window exploration:
      Jan 2024, Apr 2024, Jun 2024, May 2025, Feb 2026, Mar 2026.
    """
    months = months or [
        (2024, 1),
        (2024, 4),
        (2024, 6),
        (2025, 5),
        (2026, 2),
        (2026, 3),
    ]
    out: dict[str, list[pd.Timestamp]] = {}
    for y, m in months:
        out.update(weeks_for_month(y, m))
    return out


def load_combine(
    repo: Path,
    days: Iterable[pd.Timestamp],
    years: Iterable[int] | None = None,
) -> pd.DataFrame:
    days = [pd.Timestamp(d).normalize() for d in days]
    if years is None:
        years = sorted({d.year for d in days})
    combine_dir = (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "combine_data_strangle_eod_explainable_0930_1030"
    )
    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            fp = combine_dir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{y}_Q{q}_1m.parquet"
            if not fp.exists():
                continue
            df = pd.read_parquet(
                fp,
                columns=[
                    "Datetime",
                    "pe_strike",
                    "ce_strike",
                    "ExpiryDate",
                    "wing_k",
                    "Spot_Close",
                    "is_nearest_expiry",
                ],
            )
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df["TradeDate"] = df["Datetime"].dt.normalize()
            df = df.loc[df["TradeDate"].isin(days)]
            if df.empty:
                continue
            frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no combine rows for days={days[:3]}...")
    out = pd.concat(frames, ignore_index=True)
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    if "is_nearest_expiry" in out.columns:
        out = out.loc[out["is_nearest_expiry"].astype(bool)].copy()
    return out


def load_options(
    repo: Path,
    days: Iterable[pd.Timestamp],
    years: Iterable[int] | None = None,
    *,
    extra_prev_days: int = 5,
) -> pd.DataFrame:
    """Load option tape; include a few prior calendar days for prior-EOD marks."""
    days = [pd.Timestamp(d).normalize() for d in days]
    keep_dates: set[pd.Timestamp] = set()
    for d in days:
        for i in range(extra_prev_days + 1):
            keep_dates.add(d - pd.Timedelta(days=i))
    if years is None:
        years = sorted({d.year for d in keep_dates})
    frames = []
    for y in years:
        fp = repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{y}.parquet"
        if not fp.exists():
            continue
        df = pd.read_parquet(
            fp,
            columns=[
                "Datetime",
                "ExpiryDate",
                "StrikePrice",
                "CE_PE",
                "Option_Close",
                "Spot_Close",
            ],
        )
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = df["Datetime"].dt.normalize()
        df = df.loc[df["TradeDate"].isin(keep_dates) & (df["Option_Close"] > 0)]
        if df.empty:
            continue
        frames.append(df)
    if not frames:
        raise FileNotFoundError("no option processed files for requested range")
    out = pd.concat(frames, ignore_index=True)
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    return out


def wing_picks_at(
    combine: pd.DataFrame,
    decision_time: dt_time,
    wing_ks: Iterable[int],
) -> pd.DataFrame:
    wing_ks = list(wing_ks)
    fix = combine.loc[
        (combine["Datetime"].dt.time == decision_time) & (combine["wing_k"].isin(wing_ks))
    ].copy()
    fix = fix.drop_duplicates(["TradeDate", "wing_k"], keep="last")
    fix["pe_strike"] = fix["pe_strike"].astype(int)
    fix["ce_strike"] = fix["ce_strike"].astype(int)
    fix["pe_otm"] = fix["Spot_Close"] - fix["pe_strike"]
    fix["ce_otm"] = fix["ce_strike"] - fix["Spot_Close"]
    return fix.sort_values(["TradeDate", "wing_k"]).reset_index(drop=True)


def _leg_series(
    opt: pd.DataFrame,
    day: pd.Timestamp,
    expiry: pd.Timestamp,
    strike: int,
    leg: str,
) -> pd.Series:
    m = (
        (opt["ExpiryDate"] == expiry)
        & (opt["StrikePrice"] == int(strike))
        & (opt["CE_PE"] == leg)
    )
    # allow same expiry across nearby trade dates (prior EOD)
    s = opt.loc[m, ["Datetime", "Option_Close"]].sort_values("Datetime")
    return s.set_index("Datetime")["Option_Close"]


def _build_leg_cache(opt: pd.DataFrame, picks: pd.DataFrame) -> dict[tuple, pd.Series]:
    """Pre-slice option series for all PE/CE used in wing picks (huge speedup on multi-year)."""
    keys: set[tuple] = set()
    for _, r in picks.iterrows():
        exp = pd.Timestamp(r["ExpiryDate"]).normalize()
        keys.add((exp, int(r["pe_strike"]), "PE"))
        keys.add((exp, int(r["ce_strike"]), "CE"))
    if not keys:
        return {}
    # filter tape to needed contracts only
    exp_set = {k[0] for k in keys}
    strike_set = {k[1] for k in keys}
    sub = opt.loc[
        opt["ExpiryDate"].isin(exp_set) & opt["StrikePrice"].isin(strike_set),
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close"],
    ].copy()
    cache: dict[tuple, pd.Series] = {}
    for (exp, strike, leg), g in sub.groupby(["ExpiryDate", "StrikePrice", "CE_PE"], sort=False):
        key = (pd.Timestamp(exp).normalize(), int(strike), str(leg))
        if key not in keys:
            continue
        s = g.sort_values("Datetime").drop_duplicates("Datetime", keep="last")
        cache[key] = s.set_index("Datetime")["Option_Close"]
    return cache


def _px_at(series: pd.Series, day: pd.Timestamp, t: dt_time) -> float | None:
    day = pd.Timestamp(day).normalize()
    if series.empty:
        return None
    # fast path: exact timestamp
    target = pd.Timestamp.combine(day.date(), t)
    if getattr(series.index, "tz", None) is not None and getattr(target, "tz", None) is None:
        target = target.tz_localize(series.index.tz)
    if target in series.index:
        return float(series.loc[target])
    sub = series.loc[(series.index.normalize() == day) & (series.index.time == t)]
    if sub.empty:
        return None
    return float(sub.iloc[0])


def _prior_trading_day_from_list(
    trade_days: list[pd.Timestamp], day: pd.Timestamp
) -> pd.Timestamp | None:
    day = pd.Timestamp(day).normalize()
    prev = [d for d in trade_days if d < day]
    return prev[-1] if prev else None


def _prior_trading_day(opt: pd.DataFrame, day: pd.Timestamp) -> pd.Timestamp | None:
    day = pd.Timestamp(day).normalize()
    prev = sorted(d for d in opt["TradeDate"].unique() if d < day)
    return prev[-1] if prev else None


def eod_return_from_entry(
    pe_s: pd.Series,
    ce_s: pd.Series,
    entry_day: pd.Timestamp,
    entry_time: dt_time,
) -> float | None:
    pe_e = _px_at(pe_s, entry_day, entry_time)
    ce_e = _px_at(ce_s, entry_day, entry_time)
    if pe_e is None or ce_e is None:
        return None
    e_m, x_m = _slip_mults()
    pe_ent, ce_ent = pe_e * e_m, ce_e * e_m
    day = pd.Timestamp(entry_day).normalize()
    target = pd.Timestamp.combine(day.date(), entry_time)
    if getattr(pe_s.index, "tz", None) is not None and getattr(target, "tz", None) is None:
        target = target.tz_localize(pe_s.index.tz)
    if target in pe_s.index:
        t0 = target
    else:
        start_idx = pe_s.index[(pe_s.index.normalize() == day) & (pe_s.index.time == entry_time)]
        if len(start_idx) == 0:
            return None
        t0 = start_idx[0]
    pe_path = pe_s.loc[
        (pe_s.index >= t0) & (pe_s.index.normalize() == day) & (pe_s.index.time <= SESSION_END)
    ]
    ce_path = ce_s.loc[
        (ce_s.index >= t0) & (ce_s.index.normalize() == day) & (ce_s.index.time <= SESSION_END)
    ]
    both = pe_path.to_frame("pe").join(ce_path.to_frame("ce"), how="inner")
    if both.empty:
        return None
    ret = return_pct_from_points(
        (pe_ent - both["pe"].to_numpy(float) * x_m)
        + (ce_ent - both["ce"].to_numpy(float) * x_m)
    )
    return float(ret[-1])


def compute_early_vs_eod(
    *,
    repo: Path | None = None,
    weeks: dict[str, list[pd.Timestamp]] | None = None,
    wing_ks: Iterable[int] = DEFAULT_WING_KS,
    decision_time: dt_time = dt_time(9, 45),
    early_times: Iterable[dt_time] | None = None,
    include_prior_eod: bool = True,
) -> pd.DataFrame:
    """
    For each day x wing_k:
      - pick PE/CE/expiry at decision_time (balanced wing)
      - Table A columns: pnl from each early_time (and prior EOD) -> decision_time
      - Table B: eod_return_pct from short at decision_time
    """
    repo = repo or find_repo_dir()
    weeks = weeks or feb2026_weeks()
    wing_ks = list(wing_ks)
    early_times = list(early_times or [dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)])

    day_to_week = {pd.Timestamp(d).normalize(): w for w, ds in weeks.items() for d in ds}
    days = sorted(day_to_week)

    combine = load_combine(repo, days)
    opt = load_options(repo, days)
    picks = wing_picks_at(combine, decision_time, wing_ks)
    leg_cache = _build_leg_cache(opt, picks)
    trade_days = sorted(pd.Timestamp(d).normalize() for d in opt["TradeDate"].unique())

    rows: list[dict] = []
    for _, r in picks.iterrows():
        day = pd.Timestamp(r["TradeDate"]).normalize()
        week = day_to_week.get(day)
        if week is None:
            continue
        pe_k, ce_k = int(r["pe_strike"]), int(r["ce_strike"])
        exp = pd.Timestamp(r["ExpiryDate"]).normalize()
        pe_s = leg_cache.get((exp, pe_k, "PE"), pd.Series(dtype=float))
        ce_s = leg_cache.get((exp, ce_k, "CE"), pd.Series(dtype=float))

        pe_dec = _px_at(pe_s, day, decision_time)
        ce_dec = _px_at(ce_s, day, decision_time)

        row: dict = {
            "week": week,
            "day": day.date(),
            "wing_k": int(r["wing_k"]),
            "decision_time": decision_time.strftime("%H:%M"),
            "expiry": exp.date(),
            "pe_strike": pe_k,
            "ce_strike": ce_k,
            "spot_decision": float(r["Spot_Close"]),
            "pe_otm": float(r["pe_otm"]),
            "ce_otm": float(r["ce_otm"]),
            "pe_decision": pe_dec,
            "ce_decision": ce_dec,
        }

        # Table A: prior EOD -> decision
        if include_prior_eod:
            prev = _prior_trading_day_from_list(trade_days, day)
            pe_prev = ce_prev = None
            if prev is not None:
                pe_prev = _px_at(pe_s, prev, SESSION_END)
                ce_prev = _px_at(ce_s, prev, SESSION_END)
            row["prior_trade_date"] = prev.date() if prev is not None else None
            row["pe_prior_eod"] = pe_prev
            row["ce_prior_eod"] = ce_prev
            if None not in (pe_prev, ce_prev, pe_dec, ce_dec):
                row["pnl_prior_eod_to_decision"] = mtm_return_pct(
                    pe_prev, ce_prev, pe_dec, ce_dec
                )
            else:
                row["pnl_prior_eod_to_decision"] = np.nan

        # Table A: same-day early times -> decision
        for t0 in early_times:
            tag = t0.strftime("%H%M")
            pe0 = _px_at(pe_s, day, t0)
            ce0 = _px_at(ce_s, day, t0)
            row[f"pe_{tag}"] = pe0
            row[f"ce_{tag}"] = ce0
            if None not in (pe0, ce0, pe_dec, ce_dec):
                row[f"pnl_{tag}_to_decision"] = mtm_return_pct(pe0, ce0, pe_dec, ce_dec)
            else:
                row[f"pnl_{tag}_to_decision"] = np.nan

        # Table B
        row["eod_return_pct"] = eod_return_from_entry(pe_s, ce_s, day, decision_time)
        rows.append(row)

    return pd.DataFrame(rows)


def pivot_pnl(df: pd.DataFrame, value_col: str, wing_ks: Iterable[int] | None = None) -> pd.DataFrame:
    wing_ks = list(wing_ks or DEFAULT_WING_KS)
    return (
        df.pivot_table(index=["week", "day"], columns="wing_k", values=value_col)
        .reindex(columns=wing_ks)
        .sort_index()
    )


def early_vs_eod_sign_stats(df: pd.DataFrame, early_col: str) -> pd.DataFrame:
    """Precision/recall of early_neg predicting eod_neg, by wing."""
    rows = []
    for wk, g in df.groupby("wing_k"):
        s = g.dropna(subset=[early_col, "eod_return_pct"]).copy()
        if s.empty:
            continue
        early_neg = s[early_col] < 0
        eod_neg = s["eod_return_pct"] < 0
        tp = int((early_neg & eod_neg).sum())
        fp = int((early_neg & ~eod_neg).sum())
        fn = int((~early_neg & eod_neg).sum())
        tn = int((~early_neg & ~eod_neg).sum())
        rows.append(
            {
                "wing_k": int(wk),
                "n": len(s),
                "n_eod_neg": int(eod_neg.sum()),
                "n_early_neg": int(early_neg.sum()),
                "precision": tp / max(1, tp + fp),
                "recall": tp / max(1, tp + fn),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
            }
        )
    return pd.DataFrame(rows).sort_values("wing_k")


def filter_eod_negative_days(df: pd.DataFrame, wing_k: int = 5) -> pd.DataFrame:
    """Keep all wings for days where the chosen wing's EOD return is negative."""
    neg_days = set(
        df.loc[(df["wing_k"] == wing_k) & (df["eod_return_pct"] < 0), "day"].tolist()
    )
    return df.loc[df["day"].isin(neg_days)].copy()
