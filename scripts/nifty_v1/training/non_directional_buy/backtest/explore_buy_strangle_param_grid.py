"""
Parameter sweep for buy-strangle dual-horizon backtest.

Score rolling models once, cache 1m debit paths for candidate entries, then
evaluate thr × SL × horizon-mode grid offline.

points_per_trade = mean(premium_points) = mean(pnl_rupees) / LOT_SIZE
Target ~6 points/trade.
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Paths / constants
# ---------------------------------------------------------------------------


def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
COMBINE_DIR = NIFTY_DIR / "combine_data_buy_strangle_pnl_0945_1200_lean_15m"
TARGET_DIR = NIFTY_DIR / "target_variable_buy_strangle_pnl_30m_1h_2h_0945_1200"
MODEL_DIR_BY_HORIZON = {
    "30m": REPO_DIR / "data" / "models" / "v1" / "nifty" / "buy_strangle_binary_lean_0945_1200_15m_30m_rolling",
    "1h": REPO_DIR / "data" / "models" / "v1" / "nifty" / "buy_strangle_binary_lean_0945_1200_15m_1h_rolling",
}
OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "buy_strangle_0945_1200_30m_1h_param_explore"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_DIR = OUT_DIR / "_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

HOLD_MINUTES = {"30m": 30, "1h": 60}
HORIZON_ORDER = ["30m", "1h"]
ENTRY_CLOCK_START = "09:46"
ENTRY_CLOCK_END = "12:00"
RUN_YEARS = [2022, 2023, 2024, 2025, 2026]
MAX_DAYS = None  # None = all session days in scored cache (~1112 for 2022-2026)
NEAREST_ONLY = True
LOT_SIZE = 65
SLIP_ENTRY = 0.05 / 100.0
SLIP_EXIT = 0.05 / 100.0
SESSION_EOD_T = dt_time(15, 15)
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
COMBINE_STEM = "NIFTY_COMBINED_BUY_STRANGLE_0945_1200"
TARGET_STEM = "NIFTY_TARGET_BUY_STRANGLE_PNL_30M_1H_2H_0945_1200"
PRED_COL = "pred_p_pos"

# Grid (kept modest so path build finishes)
THR_GRID = [0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85]
SL_GRID = [None, -0.5, -1.0, -1.5, -2.0, -3.0]  # premium %; None = no hard SL
# horizon_mode: which models may enter; clash prefer when both fire same minute
HORIZON_MODES = [
    "30m_only",
    "1h_only",
    "both_prefer_1h",
    "both_prefer_30m",
]

# Soft targets / filters for ranking
POINTS_TARGET = 6.0
POINTS_BAND = (3.5, 9.0)  # soft band around ~6
MAX_DD_FLOOR = -80.0  # reject worse (more negative) overall DD
MIN_TRADES = 20

SCORE_CACHE = CACHE_DIR / "scored_signals.parquet"
_CACHE_TAG = "all" if MAX_DAYS is None else f"max{MAX_DAYS}"
PATH_CACHE = CACHE_DIR / f"path_cache_{_CACHE_TAG}.pkl"
# Explore speed: SL on close only (skip raw Open join)
HARD_SL_CHECK_OPEN = False


def log(msg: str) -> None:
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# Model / data helpers
# ---------------------------------------------------------------------------


def load_bundle(week_dir: Path) -> dict:
    with open(week_dir / "lgbm_binary_pos.pkl", "rb") as f:
        bundle = pickle.load(f)
    if "model" not in bundle:
        raise KeyError(f"no model in {week_dir}")
    return bundle


def predict_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = list(bundle["features"])
    X = df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        X["day_of_week"] = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(getattr(model, "best_iteration", 0) or 0)
    return model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def list_oot_weeks() -> pd.DataFrame:
    sets = {
        k: {p.name for p in d.iterdir() if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists()}
        for k, d in MODEL_DIR_BY_HORIZON.items()
    }
    common = sorted(set.intersection(*sets.values()))
    mondays = pd.to_datetime(common)
    weeks = pd.DataFrame({"monday": mondays, "oot_monday": common})
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks["year"] = weeks["monday"].dt.year
    return weeks.loc[weeks["year"].isin(RUN_YEARS)].reset_index(drop=True)


def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def quarters_spanning(start, end) -> list[tuple[int, int]]:
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    y, q = year_quarter(start)
    ye, qe = year_quarter(end)
    while (y < ye) or (y == ye and q <= qe):
        out.append((y, q))
        q += 1
        if q == 5:
            q, y = 1, y + 1
    return out


def _names(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["pe_strike"] = df["pe_strike"].astype("float64")
    df["ce_strike"] = df["ce_strike"].astype("float64")
    return df


def load_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame | None:
    cp = COMBINE_DIR / f"{COMBINE_STEM}_{year}_Q{quarter}_1m.parquet"
    tp = TARGET_DIR / f"{TARGET_STEM}_{year}_Q{quarter}_1m.parquet"
    if not cp.exists() or not tp.exists():
        return None
    names = _names(cp)
    base = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate", "wing_k", "is_nearest_expiry", "Spot_Close"]
    cols = [c for c in dict.fromkeys([*base, *features]) if c in names]
    feat = _as_keys(pd.read_parquet(cp, columns=cols))
    if NEAREST_ONLY and "is_nearest_expiry" in feat.columns:
        feat = feat.loc[feat["is_nearest_expiry"].fillna(0).astype(int) == 1]
    if "is_nearest_expiry" in feat.columns:
        feat = feat.drop(columns=["is_nearest_expiry"])
    tnames = _names(tp)
    tkeep = [
        *JOIN_KEYS,
        "premium_pnl_30m_pct",
        "premium_pnl_1h_pct",
        "entry_debit",
        "premium_points_delta_30m",
        "premium_points_delta_1h",
    ]
    tcols = [c for c in dict.fromkeys(tkeep) if c in tnames]
    tgt = _as_keys(pd.read_parquet(tp, columns=tcols)).drop_duplicates(JOIN_KEYS, keep="last")
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    del feat, tgt
    m["TradeDate"] = m["Datetime"].dt.normalize()
    if "wing_k" in m.columns:
        m["wing_k"] = pd.to_numeric(m["wing_k"], errors="coerce")
    num = [c for c in features if c != "day_of_week" and c in m.columns]
    if num:
        m[num] = m[num].apply(pd.to_numeric, errors="coerce").astype("float32")
    return m.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Phase 1: score all weeks once
# ---------------------------------------------------------------------------


def build_scored_signals(force: bool = False) -> pd.DataFrame:
    if SCORE_CACHE.exists() and not force:
        log(f"Load scored cache: {SCORE_CACHE}")
        return pd.read_parquet(SCORE_CACHE)

    weeks = list_oot_weeks()
    log(f"Scoring {len(weeks)} OOT weeks…")
    # feature union from first week
    sample = load_bundle(MODEL_DIR_BY_HORIZON["30m"] / weeks.iloc[0]["oot_monday"])
    features = list(sample["features"])
    q_cache: dict[tuple[int, int], pd.DataFrame] = {}
    parts = []
    t0 = perf_counter()

    for i, w in weeks.iterrows():
        oot = w["oot_monday"]
        monday, friday = w["monday"], w["friday"]
        need = quarters_spanning(monday, friday)
        for yq in need:
            if yq not in q_cache:
                loaded = load_quarter(yq[0], yq[1], features)
                if loaded is not None:
                    q_cache[yq] = loaded
                    log(f"  loaded {yq[0]} Q{yq[1]}: {len(loaded):,}")
        # drop old quarters
        need_set = set(need)
        for k in list(q_cache):
            if k not in need_set and k[0] < int(pd.Timestamp(monday).year):
                # keep current year quarters
                pass
        # prune: keep only quarters that overlap recent window
        keep_years = {int(pd.Timestamp(monday).year), int(pd.Timestamp(friday).year)}
        for k in list(q_cache):
            if k[0] not in keep_years and k not in need_set:
                del q_cache[k]

        chunks = []
        for yq in need:
            if yq not in q_cache:
                continue
            part = q_cache[yq]
            mask = (part["TradeDate"] >= monday) & (part["TradeDate"] <= friday)
            if mask.any():
                chunks.append(part.loc[mask])
        if not chunks:
            continue
        rows = pd.concat(chunks, ignore_index=True)
        bundles = {h: load_bundle(MODEL_DIR_BY_HORIZON[h] / oot) for h in HORIZON_ORDER}
        out = rows[
            [
                c
                for c in [
                    "Datetime",
                    "TradeDate",
                    "wing_k",
                    "pe_strike",
                    "ce_strike",
                    "ExpiryDate",
                    "premium_pnl_30m_pct",
                    "premium_pnl_1h_pct",
                    "premium_points_delta_30m",
                    "premium_points_delta_1h",
                    "entry_debit",
                    "Spot_Close",
                ]
                if c in rows.columns
            ]
        ].copy()
        out["oot_monday"] = oot
        for h, b in bundles.items():
            out[f"{PRED_COL}_{h}"] = predict_proba(b, rows)
        parts.append(out)
        if (i + 1) % 20 == 0 or i == len(weeks) - 1:
            log(f"  scored {i + 1}/{len(weeks)} weeks ({(perf_counter() - t0) / 60:.1f} min)")
        del rows, bundles, out
        gc.collect()

    scored = pd.concat(parts, ignore_index=True)
    scored.to_parquet(SCORE_CACHE, index=False)
    log(f"Saved scored signals {len(scored):,} -> {SCORE_CACHE}")
    return scored


# ---------------------------------------------------------------------------
# Entry pick
# ---------------------------------------------------------------------------

_entry_start = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_START}")
_entry_end = pd.Timestamp(f"1990-01-01 {ENTRY_CLOCK_END}")
CLOCK_TIMES = [t.time() for t in pd.date_range(_entry_start, _entry_end, freq="1min")]


def signal_time_for_clock(clock_t: dt_time) -> dt_time:
    base = pd.Timestamp.combine(pd.Timestamp("1990-01-01").date(), clock_t)
    return (base - pd.Timedelta(minutes=1)).time()


def allowed_horizons(mode: str) -> list[str]:
    if mode == "30m_only":
        return ["30m"]
    if mode == "1h_only":
        return ["1h"]
    return ["30m", "1h"]


def clash_prefer(mode: str) -> str:
    if mode == "both_prefer_30m":
        return "30m"
    return "1h"


def _row_payload(best: pd.Series, fill_row: pd.Series, horizon: str, clock_t: dt_time, day: pd.Timestamp) -> dict:
    pcol = f"{PRED_COL}_{horizon}"
    ret_col = f"premium_pnl_{horizon}_pct"
    pts_col = f"premium_points_delta_{horizon}"
    return {
        "horizon": horizon,
        "hold_minutes": int(HOLD_MINUTES[horizon]),
        "entry_clock": clock_t.strftime("%H:%M"),
        "wing_k": int(best["wing_k"]),
        "entry_prob": float(best[pcol]),
        "pe_strike": float(fill_row["pe_strike"]),
        "ce_strike": float(fill_row["ce_strike"]),
        "ExpiryDate": pd.Timestamp(fill_row["ExpiryDate"]).normalize(),
        "TradeDate": pd.Timestamp(day).normalize(),
        "oot_monday": str(fill_row["oot_monday"]) if "oot_monday" in fill_row.index else None,
        "target_ret_pct": float(fill_row[ret_col])
        if ret_col in fill_row.index and pd.notna(fill_row[ret_col])
        else np.nan,
        "target_points": float(fill_row[pts_col])
        if pts_col in fill_row.index and pd.notna(fill_row[pts_col])
        else np.nan,
        "target_entry_debit": float(fill_row["entry_debit"])
        if "entry_debit" in fill_row.index and pd.notna(fill_row["entry_debit"])
        else np.nan,
    }


def first_entry_day_fast(by_time: dict, day: pd.Timestamp, thr: float, mode: str) -> dict | None:
    horizons = allowed_horizons(mode)
    prefer = clash_prefer(mode)
    for clock_t in CLOCK_TIMES:
        sig_t = signal_time_for_clock(clock_t)
        cand = by_time.get(sig_t)
        if cand is None or len(cand) == 0:
            continue
        picked: dict[str, int] = {}  # horizon -> iloc in cand
        for h in horizons:
            pcol = f"{PRED_COL}_{h}"
            if pcol not in cand.columns:
                continue
            probs = cand[pcol].to_numpy(dtype=float)
            mask = probs >= float(thr)
            if not mask.any():
                continue
            # idxmax among qual
            probs_q = np.where(mask, probs, -np.inf)
            picked[h] = int(np.argmax(probs_q))
        if not picked:
            continue
        if len(picked) == 1:
            horizon = next(iter(picked))
        else:
            horizon = prefer if prefer in picked else sorted(picked)[0]
        best = cand.iloc[picked[horizon]]
        wing = int(best["wing_k"])
        fill_row = best
        ent = by_time.get(clock_t)
        if ent is not None and len(ent):
            ew = ent.loc[ent["wing_k"].astype(int) == wing]
            if not ew.empty:
                fill_row = ew.iloc[0]
        return _row_payload(best, fill_row, horizon, clock_t, day)
    return None


def cap_scored_days(scored: pd.DataFrame, max_days: int | None = MAX_DAYS) -> pd.DataFrame:
    """Optional day cap. None = keep every session date in scored."""
    days = sorted(pd.to_datetime(scored["TradeDate"]).dt.normalize().unique())
    if max_days is None:
        log(
            f"Using ALL session days: {len(days)} "
            f"({pd.Timestamp(days[0]).date()} .. {pd.Timestamp(days[-1]).date()})"
        )
        return scored
    if len(days) <= max_days:
        log(f"Days={len(days)} <= MAX_DAYS={max_days} (no cap)")
        return scored
    keep = set(days[-max_days:])
    out = scored.loc[pd.to_datetime(scored["TradeDate"]).dt.normalize().isin(keep)].copy()
    log(
        f"Capped days {len(days)} -> {max_days}: "
        f"{pd.Timestamp(min(keep)).date()} .. {pd.Timestamp(max(keep)).date()}"
    )
    return out


def build_entries_for_grid(scored: pd.DataFrame) -> pd.DataFrame:
    """All thr×mode first-entries (no SL yet)."""
    rows = []
    scored = scored.copy()
    scored["bar_time"] = scored["Datetime"].dt.time
    days = scored.groupby("TradeDate", sort=True)
    n_days = scored["TradeDate"].nunique()
    log(f"Building entries for {len(THR_GRID)} thr × {len(HORIZON_MODES)} modes over {n_days} days…")
    t0 = perf_counter()
    for di, (day, gday) in enumerate(days):
        by_time = {t: sub for t, sub in gday.groupby("bar_time", sort=False)}
        for thr in THR_GRID:
            for mode in HORIZON_MODES:
                hit = first_entry_day_fast(by_time, day, thr, mode)
                if hit is None:
                    continue
                rows.append({"thr": thr, "horizon_mode": mode, **hit})
        if (di + 1) % 50 == 0 or (di + 1) == n_days:
            log(f"  entry days {di + 1}/{n_days} ({(perf_counter() - t0):.0f}s)")
    ent = pd.DataFrame(rows)
    log(f"Entry table: {len(ent):,} rows")
    return ent


# ---------------------------------------------------------------------------
# Path cache (1m debit return path up to 60m)
# ---------------------------------------------------------------------------

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def clear_leg_cache() -> None:
    _LEG_CACHE.clear()
    gc.collect()


def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(day.year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
    if raw.empty:
        return empty
    raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["StrikePrice"] = raw["StrikePrice"].astype("float64")
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    raw["Option_Open"] = pd.to_numeric(raw["Option_Open"], errors="coerce")
    return raw.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    fp = option_path(int(day.year))
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    if not fp.exists():
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need - have)
    try:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        tape = tape.loc[tape["StrikePrice"].round().astype(int).isin(strike_ints)]
    if len(tape):
        tape["Datetime"] = pd.to_datetime(tape["Datetime"])
        tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
        tape["StrikePrice"] = tape["StrikePrice"].astype("float64")
        tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
        if HARD_SL_CHECK_OPEN:
            opens = _load_option_open(day, strike_ints)
            if len(opens):
                tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left")
            else:
                tape["Option_Open"] = np.nan
        else:
            tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    _LEG_CACHE[day] = tape
    return tape


def entry_debit_from_raw(raw: float) -> float:
    if not np.isfinite(raw) or raw <= 0:
        return float("nan")
    return float(raw) * (1.0 + SLIP_ENTRY)


def exit_debit_from_raw(raw: float) -> float:
    if not np.isfinite(raw) or raw <= 0:
        return float("nan")
    return float(raw) * (1.0 - SLIP_EXIT)


def premium_return_pct(entry_debit: float, exit_debit: float) -> float:
    if not np.isfinite(entry_debit) or not np.isfinite(exit_debit) or entry_debit <= 0:
        return float("nan")
    return float((exit_debit - entry_debit) / entry_debit * 100.0)


def path_key(row: pd.Series) -> tuple:
    return (
        str(pd.Timestamp(row["TradeDate"]).date()),
        float(row["pe_strike"]),
        float(row["ce_strike"]),
        str(pd.Timestamp(row["ExpiryDate"]).date()),
        str(row["entry_clock"]),
    )


def compute_path(day, pe_strike, ce_strike, expiry, entry_clock: str, max_hold: int = 60) -> dict | None:
    """Return minute-by-minute open/close return arrays from entry+1 .. entry+max_hold."""
    day = pd.Timestamp(day).normalize()
    hh, mm = [int(x) for x in entry_clock.split(":")]
    entry_fill = pd.Timestamp.combine(day.date(), dt_time(hh, mm))
    hold_end = entry_fill + pd.Timedelta(minutes=max_hold)
    session_end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    if hold_end > session_end:
        hold_end = session_end

    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    if entry_fill not in pe.index or entry_fill not in ce.index:
        # try floor
        ef = entry_fill.floor("min")
        if ef not in pe.index or ef not in ce.index:
            return None
        entry_fill = ef

    pe0 = float(pe.at[entry_fill, "Option_Close"])
    ce0 = float(ce.at[entry_fill, "Option_Close"])
    if not (np.isfinite(pe0) and np.isfinite(ce0)):
        return None
    e_deb = entry_debit_from_raw(pe0 + ce0)
    if not np.isfinite(e_deb):
        return None

    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes > entry_fill) & (minutes <= hold_end)].sort_values()
    ret_open = []
    ret_close = []
    pts_close = []
    mins_list = []
    for m in minutes:
        mins_list.append(int((pd.Timestamp(m) - entry_fill).total_seconds() // 60))
        # open
        pe_o = float(pe.at[m, "Option_Open"]) if "Option_Open" in pe.columns else np.nan
        ce_o = float(ce.at[m, "Option_Open"]) if "Option_Open" in ce.columns else np.nan
        if np.isfinite(pe_o) and np.isfinite(ce_o):
            ret_open.append(premium_return_pct(e_deb, exit_debit_from_raw(pe_o + ce_o)))
        else:
            ret_open.append(np.nan)
        pe_c = float(pe.at[m, "Option_Close"])
        ce_c = float(ce.at[m, "Option_Close"])
        if np.isfinite(pe_c) and np.isfinite(ce_c):
            x_deb = exit_debit_from_raw(pe_c + ce_c)
            r = premium_return_pct(e_deb, x_deb)
            ret_close.append(r)
            pts_close.append(x_deb - e_deb if np.isfinite(x_deb) else np.nan)
        else:
            ret_close.append(np.nan)
            pts_close.append(np.nan)

    return {
        "entry_debit": e_deb,
        "mins": np.asarray(mins_list, dtype=np.int16),
        "ret_open": np.asarray(ret_open, dtype=np.float32),
        "ret_close": np.asarray(ret_close, dtype=np.float32),
        "pts_close": np.asarray(pts_close, dtype=np.float32),
    }


def build_path_cache(entries: pd.DataFrame, force: bool = False) -> dict:
    if PATH_CACHE.exists() and not force:
        log(f"Load path cache: {PATH_CACHE}")
        with open(PATH_CACHE, "rb") as f:
            return pickle.load(f)

    # unique keys across all thr/modes (lowest thr covers earliest entries; still need all clocks)
    uniq = entries.drop_duplicates(
        subset=["TradeDate", "pe_strike", "ce_strike", "ExpiryDate", "entry_clock"]
    ).copy()
    log(f"Building paths for {len(uniq):,} unique entries…")
    cache: dict[tuple, dict] = {}
    t0 = perf_counter()
    last_year = None
    for i, (_, row) in enumerate(uniq.iterrows()):
        day = pd.Timestamp(row["TradeDate"])
        if last_year is not None and day.year != last_year:
            clear_leg_cache()
        last_year = day.year
        key = path_key(row)
        if key in cache:
            continue
        path = compute_path(
            day, row["pe_strike"], row["ce_strike"], row["ExpiryDate"], row["entry_clock"], max_hold=60
        )
        if path is not None:
            cache[key] = path
        if (i + 1) % 50 == 0 or i == len(uniq) - 1:
            log(
                f"  paths {i + 1}/{len(uniq)} cached={len(cache)} "
                f"({(perf_counter() - t0) / 60:.1f} min)"
            )
    clear_leg_cache()
    with open(PATH_CACHE, "wb") as f:
        pickle.dump(cache, f, protocol=pickle.HIGHEST_PROTOCOL)
    log(f"Saved path cache {len(cache)} -> {PATH_CACHE}")
    return cache


def apply_sl_or_hold(path: dict | None, hold_minutes: int, sl: float | None, fallback_ret: float, fallback_pts: float) -> dict:
    if path is None or len(path["mins"]) == 0:
        return {
            "return_pct": fallback_ret,
            "premium_points": fallback_pts,
            "exit_reason": "hold_horizon_fallback",
        }
    mins = path["mins"]
    mask = mins <= int(hold_minutes)
    if not mask.any():
        return {
            "return_pct": fallback_ret,
            "premium_points": fallback_pts,
            "exit_reason": "hold_horizon_fallback",
        }
    if sl is not None:
        arrays = (path["ret_open"], path["ret_close"]) if HARD_SL_CHECK_OPEN else (path["ret_close"],)
        for i in np.where(mask)[0]:
            for arr in arrays:
                r = float(arr[i])
                if np.isfinite(r) and r < float(sl):
                    pts = float(path["pts_close"][i])
                    if arr is path["ret_open"] and np.isfinite(path["entry_debit"]):
                        pts = float(path["entry_debit"]) * r / 100.0
                    return {"return_pct": r, "premium_points": pts, "exit_reason": "stop_loss"}
    # hold to horizon: last close within hold
    idx = np.where(mask)[0]
    # prefer exact hold_minutes if present
    exact = np.where(mins == int(hold_minutes))[0]
    j = int(exact[-1]) if len(exact) else int(idx[-1])
    r = float(path["ret_close"][j])
    pts = float(path["pts_close"][j])
    if not np.isfinite(r):
        r = fallback_ret
        pts = fallback_pts
    return {"return_pct": r, "premium_points": pts, "exit_reason": "hold_horizon"}


# ---------------------------------------------------------------------------
# Evaluate grid
# ---------------------------------------------------------------------------


def max_drawdown_pct(returns: pd.Series) -> float:
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    equity = np.concatenate([[0.0], np.cumsum(values)])
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def eval_combo(entries: pd.DataFrame, path_cache: dict, thr: float, mode: str, sl: float | None) -> dict:
    sub = entries.loc[(entries["thr"] == thr) & (entries["horizon_mode"] == mode)].copy()
    if sub.empty:
        return {
            "thr": thr,
            "horizon_mode": mode,
            "sl": sl,
            "n": 0,
            "sum_return_pct": 0.0,
            "mean_return_pct": np.nan,
            "winrate": np.nan,
            "max_dd": np.nan,
            "points_per_trade": np.nan,
            "sum_return_2026": 0.0,
            "n_2026": 0,
            "max_dd_2026": np.nan,
            "points_per_trade_2026": np.nan,
            "n_sl": 0,
            "n_hold": 0,
        }
    rets = []
    pts = []
    years = []
    reasons = []
    for _, row in sub.iterrows():
        key = path_key(row)
        path = path_cache.get(key)
        out = apply_sl_or_hold(
            path,
            int(row["hold_minutes"]),
            sl,
            float(row["target_ret_pct"]) if pd.notna(row["target_ret_pct"]) else np.nan,
            float(row["target_points"]) if pd.notna(row["target_points"]) else np.nan,
        )
        rets.append(out["return_pct"])
        pts.append(out["premium_points"])
        years.append(pd.Timestamp(row["TradeDate"]).year)
        reasons.append(out["exit_reason"])

    sub = sub.assign(return_pct=rets, premium_points=pts, year=years, exit_reason=reasons)
    taken = sub.dropna(subset=["return_pct"])
    r = taken["return_pct"]
    p = taken["premium_points"]
    t2026 = taken.loc[taken["year"] == 2026]

    return {
        "thr": thr,
        "horizon_mode": mode,
        "sl": sl if sl is not None else "none",
        "n": int(len(taken)),
        "sum_return_pct": float(r.sum()) if len(taken) else 0.0,
        "mean_return_pct": float(r.mean()) if len(taken) else np.nan,
        "winrate": float((r > 0).mean()) if len(taken) else np.nan,
        "max_dd": max_drawdown_pct(r) if len(taken) else np.nan,
        "points_per_trade": float(p.mean()) if len(taken) and p.notna().any() else np.nan,
        "sum_pnl_rupees": float((p * LOT_SIZE).sum()) if len(taken) and p.notna().any() else np.nan,
        "sum_return_2026": float(t2026["return_pct"].sum()) if len(t2026) else 0.0,
        "n_2026": int(len(t2026)),
        "mean_return_2026": float(t2026["return_pct"].mean()) if len(t2026) else np.nan,
        "winrate_2026": float((t2026["return_pct"] > 0).mean()) if len(t2026) else np.nan,
        "max_dd_2026": max_drawdown_pct(t2026["return_pct"]) if len(t2026) else np.nan,
        "points_per_trade_2026": float(t2026["premium_points"].mean())
        if len(t2026) and t2026["premium_points"].notna().any()
        else np.nan,
        "n_sl": int((taken["exit_reason"] == "stop_loss").sum()) if len(taken) else 0,
        "n_hold": int(taken["exit_reason"].str.startswith("hold").sum()) if len(taken) else 0,
        "frac_30m": float((sub["horizon"] == "30m").mean()) if len(sub) else np.nan,
        "frac_1h": float((sub["horizon"] == "1h").mean()) if len(sub) else np.nan,
    }


def rank_score(row: pd.Series) -> float:
    """Higher is better: overall return + 2026 return − DD penalty − points distance from 6."""
    if row["n"] < MIN_TRADES:
        return -1e18
    if np.isfinite(row["max_dd"]) and row["max_dd"] < MAX_DD_FLOOR:
        return -1e18
    pts = row["points_per_trade"]
    pts_pen = 0.0
    if np.isfinite(pts):
        # soft: prefer near 6; hard-ish outside band
        pts_pen = abs(pts - POINTS_TARGET) * 8.0
        if pts < POINTS_BAND[0] or pts > POINTS_BAND[1]:
            pts_pen += 40.0
    dd_pen = 0.0
    if np.isfinite(row["max_dd"]):
        # penalize deep DD (max_dd is negative)
        dd_pen = max(0.0, -float(row["max_dd"]) - 25.0) * 1.5
    return (
        float(row["sum_return_pct"])
        + 1.25 * float(row["sum_return_2026"])
        - pts_pen
        - dd_pen
    )


def main() -> None:
    force = "--force" in sys.argv
    t_all = perf_counter()
    log(f"OUT: {OUT_DIR} | MAX_DAYS={MAX_DAYS}")
    scored = build_scored_signals(force=force)
    scored = cap_scored_days(scored, MAX_DAYS)

    entries_path = CACHE_DIR / f"entries_grid_{_CACHE_TAG}.parquet"
    if entries_path.exists() and not force:
        log(f"Load entries: {entries_path}")
        entries = pd.read_parquet(entries_path)
    else:
        entries = build_entries_for_grid(scored)
        entries.to_parquet(entries_path, index=False)

    path_cache = build_path_cache(entries, force=force)

    results = []
    for thr in THR_GRID:
        for mode in HORIZON_MODES:
            for sl in SL_GRID:
                results.append(eval_combo(entries, path_cache, thr, mode, sl))
    res = pd.DataFrame(results)
    res["rank_score"] = res.apply(rank_score, axis=1)
    res["points_dist_from_6"] = (res["points_per_trade"] - POINTS_TARGET).abs()
    res = res.sort_values("rank_score", ascending=False).reset_index(drop=True)
    res.to_csv(OUT_DIR / "grid_results_all.csv", index=False)

    # Filters for display
    feasible = res.loc[
        (res["n"] >= MIN_TRADES)
        & (res["max_dd"].fillna(-999) >= MAX_DD_FLOOR)
    ].copy()

    near_pts = feasible.loc[
        feasible["points_per_trade"].between(POINTS_BAND[0], POINTS_BAND[1])
    ].copy()

    top_overall = feasible.sort_values("sum_return_pct", ascending=False).head(15)
    top_2026 = feasible.sort_values("sum_return_2026", ascending=False).head(15)
    top_balanced = near_pts.sort_values("rank_score", ascending=False).head(15)
    # best pts~6 with decent return
    top_pts6 = feasible.assign(
        pts_gap=(feasible["points_per_trade"] - POINTS_TARGET).abs()
    ).sort_values(["pts_gap", "sum_return_pct"], ascending=[True, False]).head(15)

    top_overall.to_csv(OUT_DIR / "top_overall_return.csv", index=False)
    top_2026.to_csv(OUT_DIR / "top_2026_return.csv", index=False)
    top_balanced.to_csv(OUT_DIR / "top_balanced_pts_band.csv", index=False)
    top_pts6.to_csv(OUT_DIR / "top_near_6_points.csv", index=False)

    meta = {
        "thr_grid": THR_GRID,
        "sl_grid": [s if s is not None else "none" for s in SL_GRID],
        "horizon_modes": HORIZON_MODES,
        "points_target": POINTS_TARGET,
        "points_band": list(POINTS_BAND),
        "max_dd_floor": MAX_DD_FLOOR,
        "min_trades": MIN_TRADES,
        "lot_size": LOT_SIZE,
        "points_def": "mean(premium_points)=mean(pnl_rupees)/65",
        "years": RUN_YEARS,
    }
    (OUT_DIR / "explore_config.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 30)
    show_cols = [
        "thr",
        "horizon_mode",
        "sl",
        "n",
        "sum_return_pct",
        "mean_return_pct",
        "winrate",
        "max_dd",
        "points_per_trade",
        "sum_return_2026",
        "n_2026",
        "max_dd_2026",
        "points_per_trade_2026",
        "frac_1h",
        "rank_score",
    ]

    def _round(df: pd.DataFrame) -> pd.DataFrame:
        out = df[show_cols].copy()
        for c in out.columns:
            if out[c].dtype.kind == "f":
                out[c] = out[c].round(3)
        return out

    log("\n=== TOP overall sum_return (DD floor, min trades) ===")
    log(_round(top_overall).to_string(index=False))
    log("\n=== TOP 2026 sum_return ===")
    log(_round(top_2026).to_string(index=False))
    log("\n=== TOP balanced (points in 3.5–9, rank_score) ===")
    log(_round(top_balanced).to_string(index=False))
    log("\n=== Closest to ~6 points/trade ===")
    log(_round(top_pts6).to_string(index=False))

    best = res.iloc[0]
    log(
        f"\nBest rank_score: thr={best['thr']} mode={best['horizon_mode']} sl={best['sl']} | "
        f"sum={best['sum_return_pct']:+.1f} 2026={best['sum_return_2026']:+.1f} "
        f"pts/tr={best['points_per_trade']:.2f} maxDD={best['max_dd']:.1f}"
    )
    log(f"Done in {(perf_counter() - t_all) / 60:.1f} min -> {OUT_DIR}")


if __name__ == "__main__":
    main()
