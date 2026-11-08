"""
One-leg recovery features: freeze the short call or put at entry, then MTM
that same contract on later monitor bars.

Companion to combine_one_leg_0945_1200_lib (entry) and to the strangle
recovery book combine_lean_1000_1400_lib.

Entry grid (default 5m): 09:45 … 12:00. For each entry minute, freeze
side / wing_k / strike / ExpiryDate from the one-leg target, then emit
monitor rows with Datetime >= entry_datetime inside MONITOR_START–END.

Horizons on the locked leg: 5m, 15m, 30m, 1h (fallback 09:16), since entry,
09:16, prior EOD. Also path_eff and move_vs_r5 at the monitor minute.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

FOCUS_WINGS = tuple(range(0, 11))

TRADE_ENTRY_START = dt_time(9, 45)
TRADE_ENTRY_END = dt_time(12, 0)
ENTRY_STEP_MIN = 5

MONITOR_START = dt_time(10, 0)
MONITOR_END = dt_time(14, 45)
MONITOR_STEP_MIN = 5
KEEP_NEGATIVE_RETURN_ONLY = True

LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0

SESSION_EOD = dt_time(15, 15)
ANCHOR_0915 = 9 * 60 + 15
ANCHOR_0916 = dt_time(9, 16)
ANCHOR_0945 = dt_time(9, 45)
EOD_MIN = 15 * 60 + 15

TAPE_KEYS = ["TradeDate", "ExpiryDate", "side", "strike"]
ENTRY_KEYS = ["TradeDate", "entry_datetime", "side", "wing_k", "strike", "ExpiryDate"]
JOIN_KEYS = ["Datetime", "entry_datetime", "side", "wing_k", "strike", "ExpiryDate"]

LEVEL_METRICS = [
    ("vix_close", "vix", False),
    ("Spot_Close", "spot", True),
    ("iv", "iv", False),
    ("abs_delta", "abs_delta", False),
    ("vega", "vega", False),
    ("gamma", "gamma", False),
    ("credit_pct_spot", "credit_pct", False),
]
HORIZONS = ["5m", "15m", "30m", "1h", "entry", "0916", "prior_eod"]
HORIZON_OFFSET = {"5m": 5, "15m": 15, "30m": 30, "1h": 60}

MODEL_STRUCTURE = [
    "wing_k",
    "tte_days",
    "is_nearest_expiry",
    "day_of_week",
    "is_expiry_day",
    "is_call",
]
MODEL_LEVELS = [
    "vix_close",
    "iv",
    "abs_delta",
    "vega",
    "gamma",
    "vega_chg_15m",
    "gamma_chg_15m",
    "credit_pct_spot",
    "Spot_Close",
    "entry_spot",
    "path_eff",
    "move_vs_r5",
]
MODEL_DELTAS: list[str] = []
for _src, short, is_pct in LEVEL_METRICS:
    for tag in HORIZONS:
        MODEL_DELTAS.append(f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}")
MODEL_WINRATE = ["wing_winrate_3d", "wing_winrate_7d"]
MODEL_FEATURE_COLS = MODEL_STRUCTURE + MODEL_LEVELS + MODEL_DELTAS + MODEL_WINRATE

SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m")],
    "delta_15m": [c for c in MODEL_DELTAS if c.endswith("_15m") and not c.endswith("_015m")],
    "delta_30m": [c for c in MODEL_DELTAS if c.endswith("_30m")],
    "delta_1h": [c for c in MODEL_DELTAS if c.endswith("_1h")],
    "delta_since_entry": [c for c in MODEL_DELTAS if c.endswith("_entry")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "Wing at entry_datetime; strike is frozen afterward"},
    "tte_days": {"group": "structure", "why": "Calendar days from the session date to expiry"},
    "is_nearest_expiry": {"group": "structure", "why": "Always 1. This book keeps only the nearest expiry"},
    "day_of_week": {"group": "structure", "why": "Monday = 0 through Friday = 4"},
    "is_expiry_day": {"group": "structure", "why": "1 when the session date is the expiry date"},
    "is_call": {"group": "structure", "why": "1 for the call, 0 for the put (frozen at entry)"},
    "vix_close": {"group": "levels", "why": "India VIX at the monitor minute"},
    "iv": {"group": "levels", "why": "IV of the locked leg at the monitor minute"},
    "abs_delta": {"group": "levels", "why": "Absolute delta of the locked leg at t"},
    "vega": {"group": "levels", "why": "Vega of the locked leg at t"},
    "gamma": {"group": "levels", "why": "Gamma of the locked leg at t"},
    "vega_chg_15m": {"group": "levels", "why": "Vega now minus vega 15 minutes earlier"},
    "gamma_chg_15m": {"group": "levels", "why": "Gamma now minus gamma 15 minutes earlier"},
    "credit_pct_spot": {"group": "levels", "why": "Locked leg price / spot at t"},
    "Spot_Close": {"group": "levels", "why": "Spot at the monitor minute"},
    "entry_spot": {"group": "levels", "why": "Spot at entry_datetime"},
    "path_eff": {"group": "levels", "why": "Path efficiency from 09:15 to the monitor minute"},
    "move_vs_r5": {"group": "levels", "why": "Move from yesterday 15:15, in units of a normal day"},
    "wing_winrate_3d": {"group": "winrate", "why": "Prior 3-session hit rate of this side and wing at 09:45"},
    "wing_winrate_7d": {"group": "winrate", "why": "Prior 7-session hit rate of this side and wing at 09:45"},
}
for _col in MODEL_DELTAS:
    if _col.endswith("_entry"):
        _why, _group = "Value at t minus the same locked leg at entry_datetime", "delta_entry"
    elif _col.endswith("_30m"):
        _why, _group = "Value at t minus the same leg 30 minutes earlier", "delta_30m"
    elif _col.endswith("_15m"):
        _why, _group = "Value at t minus the same leg 15 minutes earlier", "delta_15m"
    elif _col.endswith("_5m"):
        _why, _group = "Value at t minus the same leg 5 minutes earlier", "delta_5m"
    elif _col.endswith("_1h"):
        _why, _group = "Value at t minus t-1h; if missing, use 09:16", "delta_1h"
    elif _col.endswith("_0916"):
        _why, _group = "Value at t minus the same leg at 09:16", "delta_0916"
    else:
        _why, _group = "Value at t minus the same leg at the previous session 15:15", "delta_prior_eod"
    FEATURE_EXPLAINABILITY[_col] = {"group": _group, "why": _why}


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path.cwd()).resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


def out_dir(repo: Path) -> Path:
    d = repo / "data" / "features" / "v1" / "nifty" / "combine_data_one_leg_directional_eod_1000_1400_lean_recovery"
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "target_variable_one_leg_directional_eod"


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return target_dir(repo) / f"NIFTY_TARGET_ONE_LEG_EOD_{year}_Q{quarter}_1m.parquet"


def option_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def entry_grid_times() -> list[dt_time]:
    step = max(1, int(ENTRY_STEP_MIN))
    return [
        t.time()
        for t in pd.date_range(
            f"1990-01-01 {TRADE_ENTRY_START.strftime('%H:%M:%S')}",
            f"1990-01-01 {TRADE_ENTRY_END.strftime('%H:%M:%S')}",
            freq=f"{step}min",
        )
    ]


def monitor_grid_times() -> list[dt_time]:
    step = max(1, int(MONITOR_STEP_MIN))
    return [
        t.time()
        for t in pd.date_range(
            f"1990-01-01 {MONITOR_START.strftime('%H:%M:%S')}",
            f"1990-01-01 {MONITOR_END.strftime('%H:%M:%S')}",
            freq=f"{step}min",
        )
    ]


def list_years(repo: Path) -> list[int]:
    years: set[int] = set()
    for fp in target_dir(repo).glob("NIFTY_TARGET_ONE_LEG_EOD_*_Q*_1m.parquet"):
        for part in fp.stem.split("_"):
            if part.isdigit() and len(part) == 4:
                years.add(int(part))
                break
    return sorted(years)


def load_vix(repo: Path) -> pd.DataFrame:
    candidates = [
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2021_2022.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2023_present.parquet",
        repo / "data" / "raw_data" / "india_vix" / "INDIA_VIX_1m_2026_present.parquet",
    ]
    for stem in ("INDIA_VIX_1m_2021_2022", "INDIA_VIX_1m_2023_present", "INDIA_VIX_1m_2026_present"):
        pq = repo / "data" / "raw_data" / "india_vix" / f"{stem}.parquet"
        csv = repo / "data" / "raw_data" / "india_vix" / f"{stem}.csv"
        if not pq.exists() and csv.exists():
            candidates.append(csv)
    frames: list[pd.DataFrame] = []
    for fp in candidates:
        if not fp.exists():
            continue
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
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
    print(f"VIX rows={len(vix):,} {vix['Datetime'].min()} -> {vix['Datetime'].max()}")
    return vix


def build_trend(repo: Path) -> pd.DataFrame:
    """Path efficiency and move versus a normal day through the monitor window."""
    spot = pd.read_csv(repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv", parse_dates=["Date"])
    spot = spot.loc[spot["Date"] >= "2020-11-01"].copy()
    spot["day"] = spot["Date"].dt.normalize()
    spot["minute"] = spot["Date"].dt.hour * 60 + spot["Date"].dt.minute
    paths: dict[pd.Timestamp, tuple[np.ndarray, np.ndarray]] = {}
    for day, g in spot.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        paths[pd.Timestamp(day)] = (
            g["minute"].to_numpy(dtype=np.int32),
            g["Close"].to_numpy(dtype=np.float64),
        )
    high = spot.groupby("day")["High"].max()
    low = spot.groupby("day")["Low"].min()
    close = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in high.index.sort_values()]
    c_map = {pd.Timestamp(d): float(close.loc[d]) for d in close.index}
    r_map: dict[pd.Timestamp, float] = {}
    for i, day in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[day] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan
    yday = {day: (c_map.get(days[i - 1]) if i else None) for i, day in enumerate(days)}

    mon_end_min = MONITOR_END.hour * 60 + MONITOR_END.minute
    mon_start_min = min(
        TRADE_ENTRY_START.hour * 60 + TRADE_ENTRY_START.minute,
        MONITOR_START.hour * 60 + MONITOR_START.minute,
    )
    rows = []
    for day, (mins, closes) in paths.items():
        if not np.any(mins == ANCHOR_0915):
            continue
        i0 = int(np.flatnonzero(mins == ANCHOR_0915)[0])
        p0 = float(closes[i0])
        acc = 0.0
        prev = p0
        c_y = yday.get(day)
        r5 = r_map.get(day, np.nan)
        for i in range(i0, len(mins)):
            minute = int(mins[i])
            px = float(closes[i])
            if i > i0:
                acc += abs(px - prev)
            prev = px
            if minute < mon_start_min or minute > mon_end_min:
                continue
            er = abs(px - p0) / acc if i > i0 and acc > 0 else np.nan
            mval = np.nan
            if np.isfinite(px) and c_y is not None and np.isfinite(r5) and c_y > 0 and r5 > 0:
                mval = abs(px - float(c_y)) / (float(c_y) * float(r5))
            rows.append((pd.Timestamp(day) + pd.Timedelta(minutes=minute), er, mval))
    out = pd.DataFrame(rows, columns=["Datetime", "path_eff", "move_vs_r5"])
    out["Datetime"] = out["Datetime"].astype("datetime64[ns]")
    print(f"Trend minutes={len(out):,}")
    return out


def build_winrate(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    frames = []
    for year in years:
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if not fp.exists():
                continue
            df = pd.read_parquet(fp, columns=["Datetime", "TradeDate", "side", "wing_k", "eod_return_pct"])
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].dt.time == ANCHOR_0945]
            frames.append(df)
    if not frames:
        raise FileNotFoundError("no one-leg target files for winrate")
    daily = pd.concat(frames, ignore_index=True)
    daily["TradeDate"] = pd.to_datetime(daily["TradeDate"]).dt.normalize()
    daily["wing_k"] = daily["wing_k"].astype(int)
    daily["side"] = daily["side"].astype(str).str.upper()
    daily = daily.drop_duplicates(["TradeDate", "side", "wing_k"], keep="last")
    parts = []
    for _, g in daily.groupby(["side", "wing_k"], sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (g["eod_return_pct"] > 0).astype(float)
        for window in (3, 7):
            g[f"wing_winrate_{window}d"] = (
                g["win"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    print(f"Winrate rows={len(out):,}")
    return out[["TradeDate", "side", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]]


def extract_entry_contracts(target: pd.DataFrame, wings: Iterable[int]) -> pd.DataFrame:
    """Freeze side/wing/strike/expiry on the entry grid from the one-leg target."""
    t = target["Datetime"].dt.time
    entry_times = set(entry_grid_times())
    entry = target.loc[t.isin(entry_times)].copy()
    if entry.empty:
        return entry
    entry["wing_k"] = entry["wing_k"].astype(int)
    entry = entry.loc[entry["wing_k"].isin(list(wings))]
    entry["side"] = entry["side"].astype(str).str.upper()
    entry["strike"] = entry["strike"].astype(float)
    entry["ExpiryDate"] = pd.to_datetime(entry["ExpiryDate"]).dt.normalize()
    entry["TradeDate"] = pd.to_datetime(entry["TradeDate"]).dt.normalize()
    entry = entry.rename(columns={"Datetime": "entry_datetime", "Spot_Close": "entry_spot"})
    keep = [
        "TradeDate",
        "entry_datetime",
        "side",
        "wing_k",
        "strike",
        "ExpiryDate",
        "entry_spot",
        "atm_strike",
    ]
    keep = [c for c in keep if c in entry.columns]
    return (
        entry[keep]
        .sort_values(ENTRY_KEYS)
        .drop_duplicates(ENTRY_KEYS, keep="last")
        .reset_index(drop=True)
    )


def build_monitor_skeleton(entry_contracts: pd.DataFrame) -> pd.DataFrame:
    if entry_contracts.empty:
        return entry_contracts.copy()
    grid_times = monitor_grid_times()
    rows: list[pd.DataFrame] = []
    for day, g in entry_contracts.groupby("TradeDate", sort=False):
        day = pd.Timestamp(day).normalize()
        day_dts = [pd.Timestamp.combine(day.date(), tm) for tm in grid_times]
        for entry_dt, eg in g.groupby("entry_datetime", sort=False):
            entry_ts = pd.Timestamp(entry_dt)
            valid_dts = [d for d in day_dts if d >= entry_ts]
            if not valid_dts:
                continue
            base = eg.reset_index(drop=True)
            rep = pd.concat([base] * len(valid_dts), ignore_index=True)
            rep["Datetime"] = np.repeat(valid_dts, len(base))
            rows.append(rep)
    if not rows:
        return entry_contracts.iloc[0:0].copy()
    out = pd.concat(rows, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["entry_datetime"] = pd.to_datetime(out["entry_datetime"])
    return out


def _prior_trade_date_map(trade_dates: Iterable[pd.Timestamp]) -> dict[pd.Timestamp, pd.Timestamp | None]:
    days = sorted({pd.Timestamp(d).normalize() for d in trade_dates})
    return {d: (days[i - 1] if i else None) for i, d in enumerate(days)}


def load_option_tape_for_contracts(
    repo: Path,
    days: list[pd.Timestamp],
    contracts: pd.DataFrame,
) -> pd.DataFrame:
    days = [pd.Timestamp(d).normalize() for d in days]
    prev_map = _prior_trade_date_map(days)
    need_days = set(days)
    for d in days:
        p = prev_map.get(d)
        if p is not None:
            need_days.add(p)

    strikes = sorted(set(contracts["strike"].astype(float)))
    expiries = sorted(set(pd.to_datetime(contracts["ExpiryDate"]).dt.normalize()))
    sides = sorted(set(contracts["side"].astype(str).str.upper()))
    day_min = min(need_days)
    day_max = max(need_days) + pd.Timedelta(hours=16)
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
        fp = option_path(repo, y)
        if not fp.exists():
            continue
        schema = set(pq.read_schema(fp).names)
        cols = [c for c in opt_cols if c in schema]
        filters = [
            ("Datetime", ">=", pd.Timestamp(day_min)),
            ("Datetime", "<=", pd.Timestamp(day_max)),
            ("StrikePrice", "in", strikes),
            ("ExpiryDate", "in", [pd.Timestamp(e) for e in expiries]),
        ]
        try:
            df = pd.read_parquet(fp, columns=cols, filters=filters)
        except Exception:
            df = pd.read_parquet(fp, columns=cols)
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["TradeDate"] = df["Datetime"].dt.normalize()
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df["side"] = df["CE_PE"].astype(str).str.upper()
        df["strike"] = df["StrikePrice"].astype(float)
        df = df.loc[
            df["TradeDate"].isin(need_days)
            & df["strike"].isin(strikes)
            & df["ExpiryDate"].isin(expiries)
            & df["side"].isin(sides)
        ]
        if df.empty:
            continue
        t = df["Datetime"].dt.time
        tape_start = min(TRADE_ENTRY_START, ANCHOR_0916, MONITOR_START)
        tape_end = max(MONITOR_END, TRADE_ENTRY_END)
        df = df.loc[(t == SESSION_EOD) | ((t >= tape_start) & (t <= tape_end))]
        for col in ("Option_Close", "IV", "Delta", "Gamma", "Vega", "Spot_Close"):
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
        df = df.loc[df["Option_Close"] > 0]
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    opt = pd.concat(frames, ignore_index=True)
    return opt.sort_values("Datetime").drop_duplicates(
        ["Datetime", "ExpiryDate", "strike", "side"], keep="last"
    )


LEVEL_COLS = ["Spot_Close", "vix_close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot", "Option_Close"]


def build_leg_tape(
    contracts: pd.DataFrame,
    opt: pd.DataFrame,
    vix: pd.DataFrame,
) -> pd.DataFrame:
    if opt.empty or contracts.empty:
        return pd.DataFrame()

    contracts = (
        contracts[TAPE_KEYS]
        .drop_duplicates()
        .assign(
            TradeDate=lambda d: pd.to_datetime(d["TradeDate"]).dt.normalize(),
            ExpiryDate=lambda d: pd.to_datetime(d["ExpiryDate"]).dt.normalize(),
            side=lambda d: d["side"].astype(str).str.upper(),
            strike=lambda d: d["strike"].astype(float),
        )
    )
    opt = opt.copy()
    opt["Datetime"] = pd.to_datetime(opt["Datetime"])
    opt["TradeDate"] = pd.to_datetime(opt["TradeDate"]).dt.normalize()
    opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"]).dt.normalize()
    opt["side"] = opt["side"].astype(str).str.upper()
    opt["strike"] = opt["strike"].astype(float)

    session = contracts.merge(
        opt.loc[opt["Datetime"].dt.time != SESSION_EOD],
        on=["TradeDate", "ExpiryDate", "side", "strike"],
        how="inner",
    )
    session["iv"] = session["IV"]
    session["abs_delta"] = session["Delta"].abs()
    session["vega"] = session["Vega"]
    session["gamma"] = session["Gamma"]
    session["credit_pct_spot"] = session["Option_Close"] / session["Spot_Close"]
    session["anchor"] = "session"

    parts = [session]
    prev_map = _prior_trade_date_map(contracts["TradeDate"].unique())
    cmap = pd.DataFrame(
        {"TradeDate": list(prev_map.keys()), "PrevTradeDate": [prev_map[k] for k in prev_map.keys()]}
    ).dropna(subset=["PrevTradeDate"])
    if not cmap.empty:
        cmap["PrevTradeDate"] = pd.to_datetime(cmap["PrevTradeDate"]).dt.normalize()
        c_prev = contracts.merge(cmap, on="TradeDate", how="inner")
        eod = opt.loc[opt["Datetime"].dt.time == SESSION_EOD].rename(columns={"TradeDate": "PrevTradeDate"})
        prior = c_prev.merge(
            eod,
            left_on=["PrevTradeDate", "ExpiryDate", "side", "strike"],
            right_on=["PrevTradeDate", "ExpiryDate", "side", "strike"],
            how="inner",
        )
        if not prior.empty:
            prior["iv"] = prior["IV"]
            prior["abs_delta"] = prior["Delta"].abs()
            prior["vega"] = prior["Vega"]
            prior["gamma"] = prior["Gamma"]
            prior["credit_pct_spot"] = prior["Option_Close"] / prior["Spot_Close"]
            prior["anchor"] = "prior_eod"
            parts.append(prior)

    tape = pd.concat(parts, ignore_index=True)
    tape = tape.merge(vix, on="Datetime", how="left")
    keep = TAPE_KEYS + ["Datetime", "anchor"] + LEVEL_COLS
    for c in keep:
        if c not in tape.columns:
            tape[c] = np.nan
    return tape[keep].drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last").reset_index(drop=True)


def attach_levels_from_tape(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    df = out.copy()
    if tape.empty:
        for c in LEVEL_COLS:
            if c not in df.columns:
                df[c] = np.nan
        return df
    session = tape.loc[tape["anchor"] != "prior_eod", TAPE_KEYS + ["Datetime"] + LEVEL_COLS]
    session = session.drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
    df = df.drop(columns=[c for c in LEVEL_COLS if c in df.columns], errors="ignore")
    return df.merge(session, on=TAPE_KEYS + ["Datetime"], how="left")


def attach_return_since_entry(df: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """Capital return of the short one-leg from entry_datetime to this bar."""
    out = df.copy()
    if tape.empty or out.empty or "Option_Close" not in out.columns:
        out["entry_premium"] = np.nan
        out["return_since_entry_pct"] = np.nan
        return out
    entry_px = tape.loc[tape["anchor"] != "prior_eod", TAPE_KEYS + ["Datetime", "Option_Close"]].copy()
    entry_px["Datetime"] = pd.to_datetime(entry_px["Datetime"]).dt.floor("min")
    entry_px = (
        entry_px.drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
        .rename(columns={"Datetime": "_entry_min", "Option_Close": "entry_premium"})
    )
    out = out.drop(columns=["entry_premium", "_entry_min"], errors="ignore")
    out["_entry_min"] = pd.to_datetime(out["entry_datetime"]).dt.floor("min")
    out = out.merge(entry_px, on=TAPE_KEYS + ["_entry_min"], how="left").drop(columns=["_entry_min"])
    entry_c = out["entry_premium"].to_numpy(dtype=float)
    now_c = out["Option_Close"].to_numpy(dtype=float)
    points = entry_c * (1.0 - SLIP_ENTRY) - now_c * (1.0 + SLIP_EXIT)
    ret = points * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0
    out["return_since_entry_pct"] = np.where(
        np.isfinite(entry_c) & np.isfinite(now_c) & (entry_c > 0),
        ret,
        np.nan,
    )
    return out


def _delta(now: np.ndarray, base: np.ndarray, is_pct: bool) -> np.ndarray:
    if is_pct:
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(
                np.isfinite(now) & np.isfinite(base) & (base != 0),
                (now / base - 1.0) * 100.0,
                np.nan,
            )
    return np.where(np.isfinite(now) & np.isfinite(base), now - base, np.nan)


def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    df = out.sort_values(ENTRY_KEYS + ["Datetime"]).reset_index(drop=True).copy()
    value_cols = [m[0] for m in LEVEL_METRICS]
    if tape.empty:
        for _, short, is_pct in LEVEL_METRICS:
            for tag in HORIZONS:
                df[f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"] = np.nan
        df["vega_chg_15m"] = np.nan
        df["gamma_chg_15m"] = np.nan
        return df

    tape_lv = (
        tape[TAPE_KEYS + ["Datetime", "anchor"] + value_cols]
        .drop_duplicates(TAPE_KEYS + ["Datetime"], keep="last")
        .copy()
    )
    tape_lv["Datetime"] = pd.to_datetime(tape_lv["Datetime"])

    def merge_lag(tag: str, lb_ts: pd.Series) -> None:
        nonlocal df
        tmp = df[TAPE_KEYS].copy()
        tmp["_lb_ts"] = pd.to_datetime(lb_ts)
        base = tape_lv.rename(columns={"Datetime": "_lb_ts"})
        ren = {c: f"_b_{c}" for c in value_cols}
        base = base.rename(columns=ren)
        joined = tmp.merge(
            base[TAPE_KEYS + ["_lb_ts"] + list(ren.values())],
            on=TAPE_KEYS + ["_lb_ts"],
            how="left",
        )
        for src, short, is_pct in LEVEL_METRICS:
            name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
            df[name] = _delta(
                df[src].to_numpy(dtype=float),
                joined[f"_b_{src}"].to_numpy(dtype=float),
                is_pct,
            )
        if tag == "15m":
            df["vega_chg_15m"] = _delta(
                df["vega"].to_numpy(dtype=float),
                joined["_b_vega"].to_numpy(dtype=float),
                False,
            )
            df["gamma_chg_15m"] = _delta(
                df["gamma"].to_numpy(dtype=float),
                joined["_b_gamma"].to_numpy(dtype=float),
                False,
            )

    for tag, minutes in HORIZON_OFFSET.items():
        merge_lag(tag, df["Datetime"] - pd.Timedelta(minutes=minutes))
    merge_lag("entry", df["entry_datetime"])
    open_ts = df["TradeDate"].map(lambda d: pd.Timestamp.combine(pd.Timestamp(d).date(), ANCHOR_0916))
    merge_lag("0916", open_ts)

    prior = tape_lv.loc[tape_lv["anchor"] == "prior_eod", TAPE_KEYS + value_cols].drop_duplicates(
        TAPE_KEYS, keep="last"
    )
    if prior.empty:
        for src, short, is_pct in LEVEL_METRICS:
            df[f"d_spot_pct_prior_eod" if is_pct else f"d_{short}_prior_eod"] = np.nan
    else:
        ren = {c: f"_b_{c}" for c in value_cols}
        joined = df[TAPE_KEYS].merge(prior.rename(columns=ren), on=TAPE_KEYS, how="left")
        for src, short, is_pct in LEVEL_METRICS:
            name = f"d_spot_pct_prior_eod" if is_pct else f"d_{short}_prior_eod"
            df[name] = _delta(
                df[src].to_numpy(dtype=float),
                joined[f"_b_{src}"].to_numpy(dtype=float),
                is_pct,
            )

    for src, short, is_pct in LEVEL_METRICS:
        name_1h = f"d_spot_pct_1h" if is_pct else f"d_{short}_1h"
        name_0916 = f"d_spot_pct_0916" if is_pct else f"d_{short}_0916"
        if name_1h in df.columns and name_0916 in df.columns:
            df[name_1h] = df[name_1h].combine_first(df[name_0916])

    if "vega_chg_15m" not in df.columns:
        df["vega_chg_15m"] = np.nan
    if "gamma_chg_15m" not in df.columns:
        df["gamma_chg_15m"] = np.nan
    return df


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = FOCUS_WINGS,
) -> pd.DataFrame | None:
    fp = target_path(repo, year, quarter)
    if not fp.exists():
        print(f"  SKIP missing {fp.name}")
        return None

    cols = [
        "Datetime",
        "TradeDate",
        "side",
        "wing_k",
        "strike",
        "ExpiryDate",
        "Spot_Close",
        "atm_strike",
    ]
    schema = set(pq.read_schema(fp).names)
    cols = [c for c in cols if c in schema]
    target = pd.read_parquet(fp, columns=cols)
    target["Datetime"] = pd.to_datetime(target["Datetime"])
    target["TradeDate"] = pd.to_datetime(target["TradeDate"]).dt.normalize()
    target["ExpiryDate"] = pd.to_datetime(target["ExpiryDate"]).dt.normalize()
    target["side"] = target["side"].astype(str).str.upper()
    target["wing_k"] = target["wing_k"].astype(int)
    target["strike"] = target["strike"].astype(float)

    entry = extract_entry_contracts(target, wings)
    if entry.empty:
        print("  empty entry contracts on entry grid")
        return None
    print(
        f"  entry contracts={len(entry):,} "
        f"(frozen @ {entry['entry_datetime'].dt.time.nunique()} times in "
        f"{TRADE_ENTRY_START}-{TRADE_ENTRY_END} / {ENTRY_STEP_MIN}m)"
    )

    out = build_monitor_skeleton(entry)
    if out.empty:
        print("  empty monitor skeleton")
        return None

    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    out["tte_days"] = (out["ExpiryDate"] - out["TradeDate"]).dt.days.astype(float)
    out["is_nearest_expiry"] = 1.0
    out["is_call"] = out["side"].eq("CE").astype(float)

    days = sorted(out["TradeDate"].unique())
    contracts = out[TAPE_KEYS].drop_duplicates()
    print(f"  loading option tape for locked legs ({len(contracts):,} paths)...")
    opt = load_option_tape_for_contracts(repo, days, contracts)
    tape = build_leg_tape(contracts, opt, vix)
    out = attach_levels_from_tape(out, tape)
    out = attach_return_since_entry(out, tape)
    if KEEP_NEGATIVE_RETURN_ONLY:
        n0 = len(out)
        out = out.loc[out["return_since_entry_pct"] < 0].copy()
        print(f"  keep return since entry < 0: {len(out):,} / {n0:,}")
        if out.empty:
            print("  no negative-return monitor rows")
            return None

    out = out.drop(columns=["vix_close"], errors="ignore").merge(
        vix[["Datetime", "vix_close"]], on="Datetime", how="left"
    )
    out = add_multi_horizon_deltas(out, tape)
    out = out.merge(trend, on="Datetime", how="left")

    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["side"] = wr["side"].astype(str).str.upper()
    wr["wing_k"] = wr["wing_k"].astype(int)
    out = out.merge(wr, on=["TradeDate", "side", "wing_k"], how="left")

    keep: list[str] = []
    extra = [
        "TradeDate",
        "entry_datetime",
        "entry_spot",
        "entry_premium",
        "Option_Close",
        "return_since_entry_pct",
        "atm_strike",
    ]
    for c in JOIN_KEYS + extra + list(MODEL_FEATURE_COLS):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: rows={len(out):,} | "
        f"{out['Datetime'].min()} -> {out['Datetime'].max()} | "
        f"sides={sorted(out['side'].unique())} | "
        f"entry_times={sorted(out['entry_datetime'].dt.time.unique())[:5]}..."
    )
    return out


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = FOCUS_WINGS,
    skip_existing: bool = False,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Wings (at entry):", list(wings))
    print(
        "Entry freeze grid:",
        TRADE_ENTRY_START,
        "->",
        TRADE_ENTRY_END,
        f"every {ENTRY_STEP_MIN}m",
        entry_grid_times()[:3],
        "...",
        entry_grid_times()[-1],
    )
    print(
        "Monitor:",
        MONITOR_START,
        "->",
        MONITOR_END,
        f"(emit every {MONITOR_STEP_MIN}m, only t >= entry_datetime)",
    )
    print(
        "Row filter:",
        "return since entry < 0" if KEEP_NEGATIVE_RETURN_ONLY else "none (keep every monitor bar)",
    )
    print("Horizons: 5m | 15m | 30m | 1h | since entry | 09:16 | prior EOD")
    print("Model features:", len(MODEL_FEATURE_COLS))

    vix = load_vix(repo)
    trend = build_trend(repo)
    wr_years = sorted(set(years) | {min(years) - 1})
    winrate = build_winrate(repo, wr_years)

    written: list[Path] = []
    for y in years:
        for q in (1, 2, 3, 4):
            dest = odir / f"NIFTY_COMBINED_ONE_LEG_EOD_RECOVERY_{y}_Q{q}_{int(MONITOR_STEP_MIN)}m.parquet"
            if skip_existing and dest.exists():
                print("  reuse", dest.name)
                written.append(dest)
                continue
            print(f"Building {y} Q{q}...")
            df = build_quarter(repo, y, q, vix=vix, trend=trend, winrate=winrate, wings=wings)
            if df is None or df.empty:
                continue
            df.to_parquet(dest, index=False)
            written.append(dest)
            print("  wrote", dest.name, "rows", len(df))

    catalog = {
        "trade_entry": {
            "window_start": str(TRADE_ENTRY_START),
            "window_end": str(TRADE_ENTRY_END),
            "step_minutes": int(ENTRY_STEP_MIN),
            "grid": [str(t) for t in entry_grid_times()],
            "note": "side/wing_k/strike frozen at entry_datetime from one-leg target; not re-ranked at t",
        },
        "monitor_window": {
            "start": str(MONITOR_START),
            "end": str(MONITOR_END),
            "emit_step_minutes": int(MONITOR_STEP_MIN),
            "keep_negative_return_only": bool(KEEP_NEGATIVE_RETURN_ONLY),
        },
        "join_keys": JOIN_KEYS,
        "horizons": {
            "5m": "t vs t-5m on locked leg",
            "15m": "t vs t-15m on locked leg",
            "30m": "t vs t-30m on locked leg",
            "1h": "t vs t-1h; if missing, fall back to 09:16",
            "entry": "t vs entry_datetime on same leg",
            "0916": "t vs 09:16 on locked leg",
            "prior_eod": "t vs prior day 15:15 on locked leg",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "explainability": FEATURE_EXPLAINABILITY,
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": name, **FEATURE_EXPLAINABILITY.get(name, {})} for name in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print(f"Done. Files: {len(written)}")
    return odir
