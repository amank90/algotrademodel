"""
Fast parameter sweep for direction-gated one-leg CE/PE backtest.

Optimizations:
  - Score models once; cache DayPack pickle
  - Minute-indexed bars (no per-config groupby)
  - Stage0 EOD proxy on coarse+random grid
  - Stage1 full tape on top seeds
  - Stage2 exit/stop refine with entry reuse
"""
from __future__ import annotations

import gc
import itertools
import json
import pickle
import random
import traceback
from dataclasses import dataclass, field
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path(__file__).resolve())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
ENTRY_COMBINE = NIFTY_DIR / "combine_data_one_leg_directional_eod_0945_1200"
TARGET_DIR = NIFTY_DIR / "target_variable_one_leg_directional_eod"
DIRECTION_COMBINE = NIFTY_DIR / "combine_data_spot_direction_eod_0945_1130"
ENTRY_MODEL_DIR_CE = REPO_DIR / "data" / "models" / "v1" / "nifty" / "one_leg_eod_binary_0945_1200_rolling_ce"
ENTRY_MODEL_DIR_PE = REPO_DIR / "data" / "models" / "v1" / "nifty" / "one_leg_eod_binary_0945_1200_rolling_pe"
DIRECTION_MODEL_DIR = REPO_DIR / "data" / "models" / "v1" / "nifty" / "spot_direction_ternary_0945_1130_rolling"
OUT_DIR = REPO_DIR / "data" / "backtests" / "v1" / "nifty" / "one_leg_entry_0945_1200_rolling_ce_pe_direction_sweep"
OUT_DIR.mkdir(parents=True, exist_ok=True)
CACHE_PATH = OUT_DIR / "daypacks_cache.pkl"

RUN_YEARS = [2022, 2023, 2024, 2025, 2026]
START_2021 = pd.Timestamp("2021-07-05")
NEAREST_ONLY = True
DIRECTION_FREEZE_MIN = 11 * 60 + 30
EXIT_TREND_START_MIN = 13 * 60
HARD_STOP_SWITCH_MIN = 11 * 60
HARD_STOP_START_MIN = 9 * 60 + 45
SESSION_EOD_MIN = 15 * 60 + 15
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0
PRED_COL = "pred_p_pos"
JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]
DIR_JOIN_KEYS = ["Datetime"]

STAGE1_EXIT_ER = 0.10
STAGE1_EXIT_M = 1.00
STAGE1_EXIT_CONFIRM = 3
STAGE1_STOP = -0.7

FILL_WINDOWS = [
    ("09:47", "12:01"),
    ("09:47", "11:00"),
    ("09:47", "10:30"),
    ("10:00", "12:01"),
    ("10:00", "11:00"),
    ("10:30", "12:01"),
    ("09:47", "09:47"),
    ("10:00", "10:00"),
    ("10:30", "10:30"),
    ("11:00", "11:00"),
]

# Coarse stage0 grid + random extras
COARSE_THR_UP = [0.15, 0.20, 0.25, 0.30, 0.35]
COARSE_THR_DOWN = [0.30, 0.40, 0.50, 0.55]
COARSE_ENTRY_PROB = [0.45, 0.55, 0.65, 0.70]
COARSE_CONFIRM = [1, 2, 3]
N_RANDOM_EXTRA = 400
RANDOM_SEED = 42

STAGE2_EXIT_ER = [0.05, 0.10, 0.15, 0.20, 0.25]
STAGE2_EXIT_M = [0.50, 0.75, 1.00, 1.25, 1.50]
STAGE2_EXIT_CONFIRM = [2, 3, 4]
STAGE2_STOP = [-0.5, -0.7, -1.0]


def hhmm_to_min(s: str) -> int:
    h, m = s.split(":")
    return int(h) * 60 + int(m)


def min_to_time(m: int) -> dt_time:
    return dt_time(m // 60, m % 60)


# ---------------------------------------------------------------------------
# Trend maps
# ---------------------------------------------------------------------------

SPOT_PATH = RAW_OPTION_DIR / "NIFTY_SPOT.csv"
TREND_ANCHOR_MIN = 9 * 60 + 15


def _load_trend_maps():
    df = pd.read_csv(SPOT_PATH, parse_dates=["Date"])
    df = df.loc[df["Date"] >= "2021-12-01"].copy()
    df["day"] = df["Date"].dt.normalize()
    df["minute"] = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    paths = {}
    for day, g in df.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        paths[pd.Timestamp(day)] = (
            g["minute"].to_numpy(dtype=np.int32),
            g["Close"].to_numpy(dtype=np.float64),
        )
    high = df.groupby("day")["High"].max()
    low = df.groupby("day")["Low"].min()
    close = (
        df.loc[df["minute"] == SESSION_EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in high.index.sort_values()]
    c_map = {pd.Timestamp(d): float(close.loc[d]) for d in close.index}
    r_map = {}
    for i, d in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[d] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan
        if d not in c_map and len(paths[d][1]):
            c_map[d] = float(paths[d][1][-1])
    yday = {d: (c_map.get(days[i - 1]) if i else None) for i, d in enumerate(days)}
    print(f"Trend maps: {len(days)} spot days")
    return paths, r_map, yday


TREND_PATHS, TREND_R5, TREND_YDAY = _load_trend_maps()


def trend_at_min(day, sig_min: int, side: str) -> tuple[float, float]:
    day = pd.Timestamp(day).normalize()
    packed = TREND_PATHS.get(day)
    if packed is None:
        return float("nan"), float("nan")
    mins, closes = packed
    mask = (mins >= TREND_ANCHOR_MIN) & (mins <= sig_min)
    sub_m = mins[mask]
    sub_c = closes[mask]
    if len(sub_c) < 2 or int(sub_m[0]) != TREND_ANCHOR_MIN or int(sub_m[-1]) != sig_min:
        return float("nan"), float("nan")
    p0 = float(sub_c[0])
    p_t = float(sub_c[-1])
    path = float(np.abs(np.diff(sub_c)).sum())
    net = p_t - p0
    side_u = str(side).upper()
    if path <= 0:
        er = float("nan")
    elif side_u == "CE":
        er = max(0.0, net) / path
    else:
        er = max(0.0, -net) / path
    c_y = TREND_YDAY.get(day)
    r5 = TREND_R5.get(day, float("nan"))
    if not (np.isfinite(p_t) and c_y is not None and np.isfinite(r5) and c_y > 0 and r5 > 0):
        mval = float("nan")
    else:
        move = p_t - float(c_y)
        mval = (max(0.0, move) if side_u == "CE" else max(0.0, -move)) / (float(c_y) * float(r5))
    return (
        float(er) if np.isfinite(er) else float("nan"),
        float(mval) if np.isfinite(mval) else float("nan"),
    )


# ---------------------------------------------------------------------------
# Models / IO
# ---------------------------------------------------------------------------

def load_bundle(week_dir: Path) -> dict:
    with open(week_dir / "lgbm_binary_pos.pkl", "rb") as f:
        return pickle.load(f)


def load_direction_bundle(week_dir: Path) -> dict:
    with open(week_dir / "lgbm_multiclass_direction.pkl", "rb") as f:
        return pickle.load(f)


def predict_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = list(bundle["features"])
    X = df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        X["day_of_week"] = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(getattr(model, "best_iteration", 0) or 0)
    if len(X) == 0:
        return np.asarray([], dtype=float)
    return model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def predict_direction_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = list(bundle["features"])
    X = df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        X["day_of_week"] = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(getattr(model, "best_iteration", 0) or 0)
    if len(X) == 0:
        return np.zeros((0, 3), dtype=float)
    p = np.asarray(model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None), dtype=float)
    if p.ndim == 1:
        out = np.zeros((len(X), 3), dtype=float)
        out[:, 1] = 1.0
        return out
    return p


def direction_side_at(p_down: float, p_up: float, thr_down: float, thr_up: float) -> str | None:
    pe_ok = np.isfinite(p_up) and float(p_up) >= float(thr_up)
    ce_ok = np.isfinite(p_down) and float(p_down) >= float(thr_down)
    if pe_ok and not ce_ok:
        return "PE"
    if ce_ok and not pe_ok:
        return "CE"
    if pe_ok and ce_ok:
        return "PE" if float(p_up) >= float(p_down) else "CE"
    return None


def list_oot_weeks() -> pd.DataFrame:
    def weeks_in(root: Path, fname: str) -> set[str]:
        return {p.name for p in root.iterdir() if p.is_dir() and (p / fname).exists()} if root.exists() else set()

    entry_weeks = sorted(
        weeks_in(ENTRY_MODEL_DIR_CE, "lgbm_binary_pos.pkl")
        & weeks_in(ENTRY_MODEL_DIR_PE, "lgbm_binary_pos.pkl")
        & weeks_in(DIRECTION_MODEL_DIR, "lgbm_multiclass_direction.pkl")
    )
    mondays = [pd.Timestamp(w) for w in entry_weeks]
    weeks = pd.DataFrame({"monday": mondays, "oot_monday": entry_weeks})
    weeks["friday"] = weeks["monday"] + pd.Timedelta(days=4)
    weeks["year"] = weeks["monday"].dt.year
    weeks = weeks.loc[~((weeks["year"] == 2021) & (weeks["monday"] < START_2021))].reset_index(drop=True)
    print(f"OOT weeks: {len(weeks)} | {weeks['oot_monday'].iloc[0]} -> {weeks['oot_monday'].iloc[-1]}")
    return weeks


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


def combine_path(year: int, quarter: int) -> Path:
    return ENTRY_COMBINE / f"NIFTY_COMBINED_ONE_LEG_EOD_{year}_Q{quarter}_1m.parquet"


def target_path(year: int, quarter: int) -> Path:
    return TARGET_DIR / f"NIFTY_TARGET_ONE_LEG_EOD_{year}_Q{quarter}_1m.parquet"


def direction_combine_path(year: int, quarter: int) -> Path:
    return DIRECTION_COMBINE / f"NIFTY_COMBINED_SPOT_DIRECTION_EOD_{year}_Q{quarter}_1m.parquet"


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["side"] = df["side"].astype(str).str.upper()
    df["wing_k"] = df["wing_k"].astype(int)
    df["strike"] = df["strike"].astype("float64")
    return df


def _read_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame:
    cpath = combine_path(year, quarter)
    tpath = target_path(year, quarter)
    if not cpath.exists() or not tpath.exists():
        return pd.DataFrame()
    names = set(pq.read_schema(cpath).names)
    cols = [c for c in dict.fromkeys([*JOIN_KEYS, "TradeDate", "is_nearest_expiry", *features]) if c in names]
    feat = _as_keys(pd.read_parquet(cpath, columns=cols))
    if NEAREST_ONLY and "is_nearest_expiry" in feat.columns:
        feat = feat.loc[feat["is_nearest_expiry"].fillna(0).astype(int) == 1]
    if "is_nearest_expiry" in feat.columns:
        feat = feat.drop(columns=["is_nearest_expiry"])
    tgt = _as_keys(pd.read_parquet(tpath, columns=[c for c in [*JOIN_KEYS, "eod_return_pct"] if c in set(pq.read_schema(tpath).names)]))
    tgt = tgt.drop_duplicates(JOIN_KEYS, keep="last")
    if "eod_return_pct" in feat.columns:
        feat = feat.drop(columns=["eod_return_pct"])
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    m["TradeDate"] = (
        m["Datetime"].dt.normalize()
        if "TradeDate" not in m.columns
        else pd.to_datetime(m["TradeDate"]).dt.normalize()
    )
    return m


def _read_direction_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame:
    cpath = direction_combine_path(year, quarter)
    if not cpath.exists():
        return pd.DataFrame()
    names = set(pq.read_schema(cpath).names)
    cols = [c for c in dict.fromkeys([*DIR_JOIN_KEYS, "TradeDate", *features]) if c in names]
    feat = pd.read_parquet(cpath, columns=cols)
    feat["Datetime"] = pd.to_datetime(feat["Datetime"])
    feat["TradeDate"] = (
        pd.to_datetime(feat["TradeDate"]).dt.normalize()
        if "TradeDate" in feat.columns
        else feat["Datetime"].dt.normalize()
    )
    return feat.drop_duplicates(DIR_JOIN_KEYS, keep="last")


# ---------------------------------------------------------------------------
# Day packs
# ---------------------------------------------------------------------------

@dataclass
class DayPack:
    day: pd.Timestamp
    year: int
    # minute -> side -> list of (wing_k, strike, expiry_ordinal, pred, eod_ret)
    bars: dict[int, dict[str, list[tuple]]] = field(default_factory=dict)
    # minute -> (p_down, p_up)
    dir_probs: dict[int, tuple[float, float]] = field(default_factory=dict)


def build_daypacks(weeks: pd.DataFrame) -> list[DayPack]:
    use = weeks.loc[weeks["year"].isin(RUN_YEARS)].copy()
    sample = use["oot_monday"].iloc[0]
    ce_b = load_bundle(ENTRY_MODEL_DIR_CE / sample)
    pe_b = load_bundle(ENTRY_MODEL_DIR_PE / sample)
    dir_b = load_direction_bundle(DIRECTION_MODEL_DIR / sample)
    entry_feats = sorted(set(ce_b["features"]) | set(pe_b["features"]))
    dir_feats = list(dir_b["features"])

    entry_q: dict[tuple[int, int], pd.DataFrame] = {}
    dir_q: dict[tuple[int, int], pd.DataFrame] = {}

    def entry_between(start, end):
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        parts = []
        for y, q in quarters_spanning(start, end):
            key = (y, q)
            if key not in entry_q:
                entry_q[key] = _read_quarter(y, q, entry_feats)
                if len(entry_q[key]):
                    print(f"  entry {y} Q{q}: {len(entry_q[key]):,}")
            frame = entry_q[key]
            if not frame.empty:
                parts.append(frame.loc[(frame["TradeDate"] >= start) & (frame["TradeDate"] <= end)])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    def dir_between(start, end):
        start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
        parts = []
        for y, q in quarters_spanning(start, end):
            key = (y, q)
            if key not in dir_q:
                dir_q[key] = _read_direction_quarter(y, q, dir_feats)
                if len(dir_q[key]):
                    print(f"  direction {y} Q{q}: {len(dir_q[key]):,}")
            frame = dir_q[key]
            if not frame.empty:
                parts.append(frame.loc[(frame["TradeDate"] >= start) & (frame["TradeDate"] <= end)])
        return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()

    packs: dict[pd.Timestamp, DayPack] = {}
    t0 = perf_counter()
    for _, w in use.iterrows():
        oot = w["oot_monday"]
        ce_bundle = load_bundle(ENTRY_MODEL_DIR_CE / oot)
        pe_bundle = load_bundle(ENTRY_MODEL_DIR_PE / oot)
        dir_bundle = load_direction_bundle(DIRECTION_MODEL_DIR / oot)
        ef = sorted(set(ce_bundle["features"]) | set(pe_bundle["features"]))
        df_feats = list(dir_bundle["features"])
        if ef != entry_feats:
            entry_feats = ef
            entry_q.clear()
        if df_feats != dir_feats:
            dir_feats = df_feats
            dir_q.clear()

        entry_rows = entry_between(w["monday"], w["friday"])
        if entry_rows.empty:
            continue
        entry_rows = entry_rows.copy()
        entry_rows[PRED_COL] = np.nan
        mask_ce = entry_rows["side"].astype(str).str.upper() == "CE"
        mask_pe = entry_rows["side"].astype(str).str.upper() == "PE"
        if mask_ce.any():
            entry_rows.loc[mask_ce, PRED_COL] = predict_proba(ce_bundle, entry_rows.loc[mask_ce])
        if mask_pe.any():
            entry_rows.loc[mask_pe, PRED_COL] = predict_proba(pe_bundle, entry_rows.loc[mask_pe])

        entry_rows["minute"] = entry_rows["Datetime"].dt.hour * 60 + entry_rows["Datetime"].dt.minute
        for day, g in entry_rows.groupby("TradeDate", sort=False):
            day_ts = pd.Timestamp(day).normalize()
            pack = packs.get(day_ts)
            if pack is None:
                pack = DayPack(day=day_ts, year=int(day_ts.year))
                packs[day_ts] = pack
            for minute, g2 in g.groupby("minute", sort=False):
                m = int(minute)
                side_map = pack.bars.setdefault(m, {})
                for side, g3 in g2.groupby("side", sort=False):
                    side_u = str(side).upper()
                    rows = []
                    for r in g3.itertuples(index=False):
                        rows.append(
                            (
                                int(r.wing_k),
                                float(r.strike),
                                pd.Timestamp(r.ExpiryDate).normalize(),
                                float(getattr(r, PRED_COL)),
                                float(r.eod_return_pct) if np.isfinite(r.eod_return_pct) else float("nan"),
                            )
                        )
                    side_map[side_u] = rows

        dir_rows = dir_between(w["monday"], w["friday"])
        if not dir_rows.empty:
            p = predict_direction_proba(dir_bundle, dir_rows)
            dir_rows = dir_rows.copy()
            dir_rows["pred_p_down"] = p[:, 0]
            dir_rows["pred_p_up"] = p[:, 2]
            dir_rows["minute"] = dir_rows["Datetime"].dt.hour * 60 + dir_rows["Datetime"].dt.minute
            for day, g in dir_rows.groupby("TradeDate", sort=False):
                day_ts = pd.Timestamp(day).normalize()
                pack = packs.get(day_ts)
                if pack is None:
                    pack = DayPack(day=day_ts, year=int(day_ts.year))
                    packs[day_ts] = pack
                for r in g.itertuples(index=False):
                    pack.dir_probs[int(r.minute)] = (float(r.pred_p_down), float(r.pred_p_up))

        if len(packs) % 40 == 0:
            print(f"  packs={len(packs)} ({(perf_counter()-t0)/60:.1f} min)")
        del ce_bundle, pe_bundle, dir_bundle

    out = [packs[k] for k in sorted(packs)]
    print(f"DayPacks: {len(out)} days in {(perf_counter()-t0)/60:.1f} min")
    entry_q.clear()
    dir_q.clear()
    gc.collect()
    return out


def load_or_build_daypacks(weeks: pd.DataFrame) -> list[DayPack]:
    if CACHE_PATH.exists():
        print(f"Loading cache {CACHE_PATH}")
        with open(CACHE_PATH, "rb") as f:
            packs = pickle.load(f)
        print(f"  loaded {len(packs)} days")
        return packs
    packs = build_daypacks(weeks)
    with open(CACHE_PATH, "wb") as f:
        pickle.dump(packs, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"Cached -> {CACHE_PATH}")
    return packs


# ---------------------------------------------------------------------------
# Fast entry
# ---------------------------------------------------------------------------

def resolve_direction_side_min(sig_min: int, dir_probs: dict, thr_down: float, thr_up: float) -> str | None:
    look = DIRECTION_FREEZE_MIN if sig_min > DIRECTION_FREEZE_MIN else sig_min
    if look not in dir_probs:
        earlier = [m for m in dir_probs if m <= look]
        if not earlier:
            return None
        look = max(earlier)
    p_down, p_up = dir_probs[look]
    return direction_side_at(p_down, p_up, thr_down, thr_up)


def first_entry_pack(
    pack: DayPack,
    thr_down: float,
    thr_up: float,
    entry_prob: float,
    confirm: int,
    fill_start_min: int,
    fill_end_min: int,
) -> dict | None:
    confirm = max(1, int(confirm))
    bars = pack.bars
    dir_probs = pack.dir_probs
    for fill_m in range(fill_start_min, fill_end_min + 1):
        sig_mins = [fill_m - k for k in range(1, confirm + 1)]
        if any(m not in bars for m in sig_mins):
            continue
        allowed = resolve_direction_side_min(sig_mins[0], dir_probs, thr_down, thr_up)
        if allowed is None:
            continue
        # Build wing -> prob on each confirm bar
        latest_map = {wing: pred for wing, _s, _e, pred, _r in bars[sig_mins[0]].get(allowed, [])}
        if not latest_map:
            continue
        ok_wings = {w for w, p in latest_map.items() if np.isfinite(p) and p >= entry_prob}
        for sm in sig_mins[1:]:
            older = {wing: pred for wing, _s, _e, pred, _r in bars[sm].get(allowed, [])}
            ok_wings = {w for w in ok_wings if w in older and np.isfinite(older[w]) and older[w] >= entry_prob}
        if not ok_wings:
            continue
        best_wing = max(ok_wings, key=lambda w: latest_map[w])
        # recover strike/expiry/eod from latest bar
        for wing, strike, expiry, pred, eod in bars[sig_mins[0]].get(allowed, []):
            if wing == best_wing:
                return {
                    "fill_min": fill_m,
                    "side": allowed,
                    "wing_k": wing,
                    "strike": strike,
                    "ExpiryDate": expiry,
                    "eod_return_pct": eod,
                    "entry_prob": pred,
                }
    return None


def collect_entries_fast(
    packs: list[DayPack],
    *,
    thr_up: float,
    thr_down: float,
    entry_prob: float,
    confirm: int,
    fill_start: str,
    fill_end: str,
) -> list[dict]:
    fs = hhmm_to_min(fill_start)
    fe = hhmm_to_min(fill_end)
    rows = []
    for pack in packs:
        chosen = first_entry_pack(pack, thr_down, thr_up, entry_prob, confirm, fs, fe)
        if chosen is None:
            continue
        rows.append(
            {
                "TradeDate": pack.day,
                "year": pack.year,
                "entry_fill_dt": pd.Timestamp.combine(pack.day.date(), min_to_time(chosen["fill_min"])),
                "ExpiryDate": chosen["ExpiryDate"],
                "strike": chosen["strike"],
                "side": chosen["side"],
                "eod_return_pct": chosen["eod_return_pct"],
            }
        )
    return rows


# ---------------------------------------------------------------------------
# Option tape / exits
# ---------------------------------------------------------------------------

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def clear_leg_cache() -> None:
    _LEG_CACHE.clear()


def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(pd.Timestamp(day).year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", pd.Timestamp(day).normalize()),
                ("Datetime", "<", pd.Timestamp(day).normalize() + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw = pd.read_parquet(fp, columns=cols)
        day0 = pd.Timestamp(day).normalize()
        raw = raw.loc[
            (pd.to_datetime(raw["Datetime"]) >= day0)
            & (pd.to_datetime(raw["Datetime"]) < day0 + pd.Timedelta(days=1))
            & (raw["StrikePrice"].isin(strike_ints))
        ]
    if raw.empty:
        return empty
    raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    return raw.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    strike_ints = sorted({int(round(float(s))) for s in strikes if np.isfinite(s)})
    if day in _LEG_CACHE:
        tape = _LEG_CACHE[day]
        return tape.loc[tape["StrikePrice"].isin(strike_ints)].copy() if not tape.empty else tape
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    fp = option_path(int(day.year))
    if not fp.exists() or not strike_ints:
        _LEG_CACHE[day] = empty
        return empty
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
            fp, columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"]
        )
        tape = tape.loc[
            (pd.to_datetime(tape["Datetime"]) >= day)
            & (pd.to_datetime(tape["Datetime"]) < day + pd.Timedelta(days=1))
            & (tape["StrikePrice"].isin(strike_ints))
        ]
    if tape.empty:
        _LEG_CACHE[day] = empty
        return empty
    tape = tape.copy()
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
    tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
    opens = _load_option_open(day, strike_ints)
    tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left") if not opens.empty else tape.assign(Option_Open=np.nan)
    _LEG_CACHE[day] = tape
    return tape.loc[tape["StrikePrice"].isin(strike_ints)].copy()


def leg_quote(day, when, expiry, strike, side: str) -> tuple[float, float]:
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return float("nan"), float("nan")
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["CE_PE"] == str(side).upper())
        & (np.isclose(tape["StrikePrice"], float(strike)))
        & (tape["ExpiryDate"] == exp)
        & (tape["Datetime"] <= when)
    ]
    if sub.empty:
        return float("nan"), float("nan")
    row = sub.sort_values("Datetime").iloc[-1]
    if pd.Timestamp(row["Datetime"]).floor("min") != when.floor("min"):
        return float("nan"), float("nan")
    return float(row["Option_Close"]), float(row["Spot_Close"])


def fill_quote(day, when, expiry, strike, side) -> dict:
    px, spot = leg_quote(day, when, expiry, strike, side)
    return {"credit": px, "spot": spot}


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def hard_stop_scan(entry_fill_dt, expiry, strike, side, stop_before, stop_after):
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, strike, side)
    if not np.isfinite(entry_q["credit"]):
        return None
    start = max(pd.Timestamp(entry_fill_dt).floor("min"), pd.Timestamp.combine(day.date(), min_to_time(HARD_STOP_START_MIN)))
    end = pd.Timestamp.combine(day.date(), min_to_time(SESSION_EOD_MIN))
    tape = day_option_tape(day, [strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[
        (tape["ExpiryDate"] == exp)
        & (tape["CE_PE"] == str(side).upper())
        & np.isclose(tape["StrikePrice"], float(strike))
    ].copy()
    if sub.empty:
        return None
    sub["minute"] = sub["Datetime"].dt.floor("min")
    sub = sub.drop_duplicates("minute", keep="last").set_index("minute")
    for m in sub.index[(sub.index >= start) & (sub.index <= end)].sort_values():
        mmin = pd.Timestamp(m).hour * 60 + pd.Timestamp(m).minute
        limit = stop_before if mmin < HARD_STOP_SWITCH_MIN else stop_after
        if limit is None:
            continue
        hit = None
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in sub.columns:
                continue
            px = float(sub.at[m, px_col])
            if not np.isfinite(px):
                continue
            ret = capital_return(float(entry_q["credit"]), px)
            if np.isfinite(ret) and ret < float(limit):
                hit = (px, ret)
                break
        if hit is None:
            continue
        return {"return_pct": hit[1], "exit_reason": "stop_loss", "exit_datetime": pd.Timestamp(m)}
    return None


def trend_exit_scan(entry_fill_dt, expiry, strike, side, exit_er, exit_m, exit_confirm):
    if exit_er is None or exit_m is None:
        return None
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, strike, side)
    if not np.isfinite(entry_q["credit"]):
        return None
    packed = TREND_PATHS.get(day)
    if packed is None:
        return None
    mins, _ = packed
    entry_m = pd.Timestamp(entry_fill_dt).hour * 60 + pd.Timestamp(entry_fill_dt).minute
    start_m = max(entry_m, EXIT_TREND_START_MIN)
    confirm = max(1, int(exit_confirm))
    streak = 0
    for sig in mins:
        sig = int(sig)
        if sig < start_m or sig >= SESSION_EOD_MIN:
            continue
        er_val, m_val = trend_at_min(day, sig, side)
        fill_m = sig + 1
        ok = (
            fill_m <= SESSION_EOD_MIN
            and np.isfinite(er_val)
            and np.isfinite(m_val)
            and er_val >= float(exit_er)
            and m_val >= float(exit_m)
        )
        exit_q = None
        fill_ts = None
        if ok:
            fill_ts = pd.Timestamp.combine(day.date(), min_to_time(fill_m))
            exit_q = fill_quote(day, fill_ts, expiry, strike, side)
            ok = np.isfinite(exit_q["credit"])
        streak = streak + 1 if ok else 0
        if streak < confirm or exit_q is None or fill_ts is None:
            continue
        ret = capital_return(float(entry_q["credit"]), float(exit_q["credit"]))
        return {"return_pct": ret, "exit_reason": "trend_exit", "exit_datetime": fill_ts}
    return None


def resolve_exit(entry_fill_dt, expiry, strike, side, eod_ret, stop, exit_er, exit_m, exit_confirm):
    day = pd.Timestamp(entry_fill_dt).normalize()
    eod_dt = pd.Timestamp.combine(day.date(), min_to_time(SESSION_EOD_MIN))
    entry_q = fill_quote(day, entry_fill_dt, expiry, strike, side)
    eod_q = fill_quote(day, eod_dt, expiry, strike, side)
    if np.isfinite(entry_q["credit"]) and np.isfinite(eod_q["credit"]):
        hold_ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    else:
        hold_ret = float(eod_ret) if np.isfinite(eod_ret) else float("nan")
    hold = {"return_pct": hold_ret, "exit_reason": "hold_to_eod", "exit_datetime": eod_dt}
    hard = hard_stop_scan(entry_fill_dt, expiry, strike, side, stop, stop)
    trend = trend_exit_scan(entry_fill_dt, expiry, strike, side, exit_er, exit_m, exit_confirm)

    def earlier(a, b):
        if a is None:
            return b
        if b is None:
            return a
        if pd.Timestamp(a["exit_datetime"]) <= pd.Timestamp(b["exit_datetime"]):
            return a if a.get("exit_reason") == "stop_loss" or pd.Timestamp(a["exit_datetime"]) < pd.Timestamp(b["exit_datetime"]) else b
        return b

    chosen = earlier(hard, trend)
    return hold if chosen is None else chosen


def entries_to_eod_trades(entries: list[dict]) -> pd.DataFrame:
    rows = [
        {
            "TradeDate": e["TradeDate"],
            "year": e["year"],
            "return_pct": e["eod_return_pct"],
            "exit_reason": "hold_to_eod",
            "side": e["side"],
        }
        for e in entries
        if np.isfinite(e["eod_return_pct"])
    ]
    return pd.DataFrame(rows)


def entries_to_full_trades(entries: list[dict], *, stop: float, exit_er: float, exit_m: float, exit_confirm: int) -> pd.DataFrame:
    rows = []
    by_day: dict[pd.Timestamp, list[dict]] = {}
    for e in entries:
        by_day.setdefault(e["TradeDate"], []).append(e)
    for day_ts, day_entries in by_day.items():
        for e in day_entries:
            exit_info = resolve_exit(
                e["entry_fill_dt"], e["ExpiryDate"], e["strike"], e["side"], e["eod_return_pct"],
                stop, exit_er, exit_m, exit_confirm,
            )
            rows.append(
                {
                    "TradeDate": e["TradeDate"],
                    "year": e["year"],
                    "return_pct": exit_info["return_pct"],
                    "exit_reason": exit_info["exit_reason"],
                    "side": e["side"],
                }
            )
        clear_leg_cache()
    return pd.DataFrame(rows)


def _max_dd(values) -> float:
    if len(values) == 0:
        return float("nan")
    eq = np.concatenate([[0.0], np.cumsum(np.asarray(values, dtype=float))])
    return float((eq - np.maximum.accumulate(eq)).min())


def summarize(trades: pd.DataFrame) -> dict:
    if trades is None or trades.empty:
        return {
            "trades": 0,
            "total": 0.0,
            "y2026": 0.0,
            "score": 0.0,
            "worst_dd": float("nan"),
            "all_pos": 0,
            **{f"y{y}": 0.0 for y in RUN_YEARS},
            **{f"n{y}": 0 for y in RUN_YEARS},
            **{f"dd{y}": float("nan") for y in RUN_YEARS},
        }
    taken = trades.loc[trades["exit_reason"].isin(["stop_loss", "hold_to_eod", "trend_exit"])].copy()
    taken = taken.loc[np.isfinite(taken["return_pct"])]
    out = {
        "trades": int(len(taken)),
        "total": float(taken["return_pct"].sum()) if len(taken) else 0.0,
        "worst_dd": _max_dd(taken.sort_values("TradeDate")["return_pct"].tolist()) if len(taken) else float("nan"),
    }
    year_rets = {}
    for y in RUN_YEARS:
        g = taken.loc[taken["year"] == y].sort_values("TradeDate")
        year_rets[y] = float(g["return_pct"].sum()) if len(g) else 0.0
        out[f"y{y}"] = year_rets[y]
        out[f"n{y}"] = int(len(g))
        out[f"dd{y}"] = _max_dd(g["return_pct"].tolist()) if len(g) else float("nan")
    out["y2026"] = year_rets.get(2026, 0.0)
    out["score"] = out["total"] + out["y2026"]
    out["all_pos"] = int(all(year_rets.get(y, 0.0) > 0 for y in RUN_YEARS))
    return out


def _pick_seeds(df: pd.DataFrame, n: int) -> pd.DataFrame:
    pos = df.loc[df["all_pos"] == 1].copy()
    if len(pos):
        pos["dd_rank"] = pos["worst_dd"].fillna(-1e9)
        return pos.sort_values(["score", "dd_rank", "total"], ascending=[False, False, False]).head(n)
    tmp = df.copy()
    tmp["min_year"] = tmp[[f"y{y}" for y in RUN_YEARS]].min(axis=1)
    return tmp.sort_values(["min_year", "score"], ascending=[False, False]).head(n)


def build_stage0_combos():
    coarse = list(itertools.product(COARSE_THR_UP, COARSE_THR_DOWN, COARSE_ENTRY_PROB, COARSE_CONFIRM, FILL_WINDOWS))
    rng = random.Random(RANDOM_SEED)
    # denser pools for random
    thr_up_r = [round(x, 2) for x in np.arange(0.12, 0.41, 0.03)]
    thr_dn_r = [round(x, 2) for x in np.arange(0.25, 0.61, 0.05)]
    ep_r = [round(x, 2) for x in np.arange(0.40, 0.76, 0.05)]
    conf_r = [1, 2, 3]
    extras = set()
    while len(extras) < N_RANDOM_EXTRA:
        extras.add(
            (
                rng.choice(thr_up_r),
                rng.choice(thr_dn_r),
                rng.choice(ep_r),
                rng.choice(conf_r),
                rng.choice(FILL_WINDOWS),
            )
        )
    # unique
    seen = set()
    out = []
    for c in list(coarse) + list(extras):
        # normalize fill window tuple
        key = (c[0], c[1], c[2], c[3], c[4][0], c[4][1])
        if key in seen:
            continue
        seen.add(key)
        out.append(c)
    return out


def main():
    print("OUT:", OUT_DIR)
    weeks = list_oot_weeks()
    packs = load_or_build_daypacks(weeks)

    combos = build_stage0_combos()
    stage0_path = OUT_DIR / "stage0_entry_eod_proxy.csv"
    results0 = []
    print(f"Stage 0 (fast EOD proxy): {len(combos)} configs")
    t0 = perf_counter()
    for i, (thr_up, thr_down, entry_prob, confirm, (fs, fe)) in enumerate(combos):
        entries = collect_entries_fast(
            packs,
            thr_up=thr_up,
            thr_down=thr_down,
            entry_prob=entry_prob,
            confirm=confirm,
            fill_start=fs,
            fill_end=fe,
        )
        summ = summarize(entries_to_eod_trades(entries))
        results0.append(
            {
                "thr_up": thr_up,
                "thr_down": thr_down,
                "entry_prob": entry_prob,
                "confirm": confirm,
                "fill_start": fs,
                "fill_end": fe,
                "stop": STAGE1_STOP,
                "exit_er": STAGE1_EXIT_ER,
                "exit_m": STAGE1_EXIT_M,
                "exit_confirm": STAGE1_EXIT_CONFIRM,
                "mode": "eod_proxy",
                **summ,
            }
        )
        if (i + 1) % 50 == 0 or i == 0:
            elapsed = (perf_counter() - t0) / 60
            rate = (i + 1) / max(elapsed, 1e-9)
            eta = (len(combos) - i - 1) / max(rate, 1e-9)
            pos = sum(1 for r in results0 if r["all_pos"])
            best = max(results0, key=lambda r: (r["all_pos"], r["score"]))
            print(
                f"  [{i+1}/{len(combos)}] {elapsed:.2f}m rate={rate:.1f}/m eta={eta:.1f}m "
                f"all_pos={pos} best_score={best['score']:.2f} total={best['total']:.2f}"
            )
            pd.DataFrame(results0).to_csv(stage0_path, index=False)

    s0 = pd.DataFrame(results0)
    s0.to_csv(stage0_path, index=False)
    seeds0 = _pick_seeds(s0, 60)
    print(f"Stage 0 done in {(perf_counter()-t0)/60:.1f}m | promote {len(seeds0)}")

    # Stage 1 full
    stage1_path = OUT_DIR / "stage1_entry_full.csv"
    results1 = []
    t1 = perf_counter()
    for i, seed in enumerate(seeds0.itertuples(index=False)):
        entries = collect_entries_fast(
            packs,
            thr_up=float(seed.thr_up),
            thr_down=float(seed.thr_down),
            entry_prob=float(seed.entry_prob),
            confirm=int(seed.confirm),
            fill_start=str(seed.fill_start),
            fill_end=str(seed.fill_end),
        )
        trades = entries_to_full_trades(
            entries,
            stop=STAGE1_STOP,
            exit_er=STAGE1_EXIT_ER,
            exit_m=STAGE1_EXIT_M,
            exit_confirm=STAGE1_EXIT_CONFIRM,
        )
        summ = summarize(trades)
        results1.append(
            {
                "thr_up": float(seed.thr_up),
                "thr_down": float(seed.thr_down),
                "entry_prob": float(seed.entry_prob),
                "confirm": int(seed.confirm),
                "fill_start": str(seed.fill_start),
                "fill_end": str(seed.fill_end),
                "stop": STAGE1_STOP,
                "exit_er": STAGE1_EXIT_ER,
                "exit_m": STAGE1_EXIT_M,
                "exit_confirm": STAGE1_EXIT_CONFIRM,
                "mode": "full",
                **summ,
            }
        )
        if (i + 1) % 3 == 0 or i == 0:
            elapsed = (perf_counter() - t1) / 60
            best = max(results1, key=lambda r: (r["all_pos"], r["score"], r.get("worst_dd", -1e9)))
            print(
                f"  full [{i+1}/{len(seeds0)}] {elapsed:.1f}m "
                f"best_score={best['score']:.2f} y26={best['y2026']:.2f} all_pos={best['all_pos']} dd={best['worst_dd']:.2f}"
            )
            pd.DataFrame(results1).to_csv(stage1_path, index=False)

    s1 = pd.DataFrame(results1)
    s1.to_csv(stage1_path, index=False)
    seeds1 = _pick_seeds(s1, 20)
    print(f"Stage 1 done | all_pos={(s1['all_pos']==1).sum()} | exit seeds={len(seeds1)}")

    # Stage 2
    stage2_path = OUT_DIR / "stage2_exit_sweep.csv"
    results2 = []
    exit_combos = list(itertools.product(STAGE2_EXIT_ER, STAGE2_EXIT_M, STAGE2_EXIT_CONFIRM, STAGE2_STOP))
    print(f"Stage 2: {len(seeds1)} x {len(exit_combos)} = {len(seeds1)*len(exit_combos)}")
    t2 = perf_counter()
    n2 = 0
    for _, seed in seeds1.iterrows():
        entries = collect_entries_fast(
            packs,
            thr_up=float(seed["thr_up"]),
            thr_down=float(seed["thr_down"]),
            entry_prob=float(seed["entry_prob"]),
            confirm=int(seed["confirm"]),
            fill_start=str(seed["fill_start"]),
            fill_end=str(seed["fill_end"]),
        )
        for exit_er, exit_m, exit_confirm, stop in exit_combos:
            n2 += 1
            trades = entries_to_full_trades(
                entries, stop=float(stop), exit_er=float(exit_er), exit_m=float(exit_m), exit_confirm=int(exit_confirm)
            )
            summ = summarize(trades)
            results2.append(
                {
                    "thr_up": float(seed["thr_up"]),
                    "thr_down": float(seed["thr_down"]),
                    "entry_prob": float(seed["entry_prob"]),
                    "confirm": int(seed["confirm"]),
                    "fill_start": str(seed["fill_start"]),
                    "fill_end": str(seed["fill_end"]),
                    "stop": float(stop),
                    "exit_er": float(exit_er),
                    "exit_m": float(exit_m),
                    "exit_confirm": int(exit_confirm),
                    "mode": "full",
                    **summ,
                }
            )
            if n2 % 30 == 0:
                elapsed = (perf_counter() - t2) / 60
                pd.DataFrame(results2).to_csv(stage2_path, index=False)
                best = max(results2, key=lambda r: (r["all_pos"], r["score"], r.get("worst_dd", -1e9)))
                print(f"  stage2 [{n2}] {elapsed:.1f}m best_score={best['score']:.2f} all_pos={best['all_pos']}")

    s2 = pd.DataFrame(results2)
    s2.to_csv(stage2_path, index=False)

    all_rows = pd.concat([s1, s2], ignore_index=True).drop_duplicates(
        subset=["thr_up", "thr_down", "entry_prob", "confirm", "fill_start", "fill_end", "stop", "exit_er", "exit_m", "exit_confirm"]
    )
    all_rows.to_csv(OUT_DIR / "sweep_all.csv", index=False)
    allyears = all_rows.loc[all_rows["all_pos"] == 1].copy()
    if len(allyears):
        allyears["dd_rank"] = allyears["worst_dd"].fillna(-1e9)
        allyears = allyears.sort_values(["score", "dd_rank", "total", "y2026"], ascending=[False, False, False, False])
        allyears.to_csv(OUT_DIR / "sweep_allyears_pos.csv", index=False)
        top = allyears.head(15)
    else:
        all_rows["min_year"] = all_rows[[f"y{y}" for y in RUN_YEARS]].min(axis=1)
        top = all_rows.sort_values(["min_year", "score"], ascending=[False, False]).head(15)
        top.to_csv(OUT_DIR / "sweep_allyears_pos.csv", index=False)

    cols = [
        "thr_up", "thr_down", "entry_prob", "confirm", "fill_start", "fill_end",
        "stop", "exit_er", "exit_m", "exit_confirm", "trades", "total", "y2026",
        "score", "worst_dd", "all_pos", "y2022", "y2023", "y2024", "y2025",
    ]
    print("\n" + "=" * 72)
    print(f"ALL-YEARS-POS: {len(allyears) if len(allyears) else 0}")
    print(top[cols].to_string(index=False))
    best = top.iloc[0]
    print("\nBEST:")
    for c in cols:
        print(f"  {c}: {best[c]}")
    # also write a small best.json for the notebook
    best_dict = {c: (None if (isinstance(best[c], float) and not np.isfinite(best[c])) else best[c]) for c in cols}
    (OUT_DIR / "best_config.json").write_text(json.dumps(best_dict, indent=2, default=str), encoding="utf-8")
    print("saved", OUT_DIR)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        raise
