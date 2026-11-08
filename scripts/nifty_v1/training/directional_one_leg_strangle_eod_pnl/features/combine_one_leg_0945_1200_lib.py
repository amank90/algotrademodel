"""
One-leg features for the 09:45–12:00 short call / short put target.

Each output row is one side (CE or PE) at one wing, and it joins to
`target_variable_one_leg_directional_eod` on Datetime, side, wing_k,
strike, and ExpiryDate. Only the nearest expiry is in that target.

Levels and changes follow the lean 15m strangle book, reduced to the
single leg. Horizons are 5m, 15m, 30m, 09:16, and the prior 15:15.
Path efficiency and the move versus a normal day are scored at the
entry minute from the spot tape.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(12, 0)
ANCHOR_0915 = 9 * 60 + 15
ANCHOR_0916 = dt_time(9, 16)
SESSION_EOD = dt_time(15, 15)
TAPE_START_MIN = 9 * 60 + 15
TAPE_END_MIN = 12 * 60
EOD_MIN = 15 * 60 + 15

JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]
LABEL_COLS = ["eod_return_pct", "max_loss_return_pct"]

LEVEL_METRICS = [
    ("vix_close", "vix", False),
    ("Spot_Close", "spot", True),
    ("iv", "iv", False),
    ("abs_delta", "abs_delta", False),
    ("vega", "vega", False),
    ("gamma", "gamma", False),
    ("credit_pct_spot", "credit_pct", False),
]
HORIZONS = ["5m", "15m", "30m", "0916", "prior_eod"]
HORIZON_OFFSET = {"5m": 5, "15m": 15, "30m": 30}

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
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {
    "wing_k": {"group": "structure", "why": "Steps from the at-the-money strike, 0 to 10"},
    "tte_days": {"group": "structure", "why": "Calendar days from the session date to expiry"},
    "is_nearest_expiry": {"group": "structure", "why": "Always 1. This book keeps only the nearest expiry"},
    "day_of_week": {"group": "structure", "why": "Monday = 0 through Friday = 4"},
    "is_expiry_day": {"group": "structure", "why": "1 when the session date is the expiry date"},
    "is_call": {"group": "structure", "why": "1 for the call, 0 for the put"},
    "vix_close": {"group": "levels", "why": "India VIX at the entry minute"},
    "iv": {"group": "levels", "why": "Implied volatility of this leg at the entry minute"},
    "abs_delta": {"group": "levels", "why": "Absolute delta of this leg"},
    "vega": {"group": "levels", "why": "Vega of this leg"},
    "gamma": {"group": "levels", "why": "Gamma of this leg"},
    "vega_chg_15m": {"group": "levels", "why": "Vega now minus vega 15 minutes earlier"},
    "gamma_chg_15m": {"group": "levels", "why": "Gamma now minus gamma 15 minutes earlier"},
    "credit_pct_spot": {"group": "levels", "why": "This leg's option price divided by the spot"},
    "path_eff": {"group": "levels", "why": "Path efficiency from the 09:15 close to this minute"},
    "move_vs_r5": {"group": "levels", "why": "Move from yesterday's 15:15 close, in units of a normal day"},
    "wing_winrate_3d": {"group": "winrate", "why": "Prior 3-session hit rate of this side and wing at 09:45"},
    "wing_winrate_7d": {"group": "winrate", "why": "Prior 7-session hit rate of this side and wing at 09:45"},
}
for _col in MODEL_DELTAS:
    if _col.endswith("_30m"):
        _why = "Value at t minus the same leg 30 minutes earlier"
        _group = "delta_30m"
    elif _col.endswith("_15m"):
        _why = "Value at t minus the same leg 15 minutes earlier"
        _group = "delta_15m"
    elif _col.endswith("_5m"):
        _why = "Value at t minus the same leg 5 minutes earlier"
        _group = "delta_5m"
    elif _col.endswith("_0916"):
        _why = "Value at t minus the same leg at 09:16"
        _group = "delta_0916"
    else:
        _why = "Value at t minus the same leg at the previous session 15:15"
        _group = "delta_prior_eod"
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
    d = repo / "data" / "features" / "v1" / "nifty" / "combine_data_one_leg_directional_eod_0945_1200"
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / "target_variable_one_leg_directional_eod"


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return target_dir(repo) / f"NIFTY_TARGET_ONE_LEG_EOD_{year}_Q{quarter}_1m.parquet"


def option_path(repo: Path, year: int) -> Path:
    return repo / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def list_years(repo: Path) -> list[int]:
    years: set[int] = set()
    for fp in target_dir(repo).glob("NIFTY_TARGET_ONE_LEG_EOD_*_Q*_1m.parquet"):
        parts = fp.stem.split("_")
        for part in parts:
            if part.isdigit() and len(part) == 4:
                years.add(int(part))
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
    """Path efficiency and move versus a normal day at each entry minute."""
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
            if minute < TAPE_START_MIN or minute > TAPE_END_MIN:
                continue
            if minute < ENTRY_START.hour * 60 + ENTRY_START.minute:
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


def load_option_window(repo: Path, year: int) -> pd.DataFrame:
    fp = option_path(repo, year)
    df = pd.read_parquet(
        fp,
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close", "IV", "Delta", "Gamma", "Vega"],
    )
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    minute = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df = df.loc[((minute >= TAPE_START_MIN) & (minute <= TAPE_END_MIN)) | (minute == EOD_MIN)].copy()
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["strike"] = df["StrikePrice"].astype(float)
    df["side"] = df["CE_PE"].astype(str).str.upper()
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    for col in ("IV", "Delta", "Gamma", "Vega"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.loc[df["Option_Close"] > 0]
    df["iv"] = df["IV"]
    df["abs_delta"] = df["Delta"].abs()
    df["vega"] = df["Vega"]
    df["gamma"] = df["Gamma"]
    df["credit_pct_spot"] = df["Option_Close"] / df["Spot_Close"]
    keep = ["Datetime", "ExpiryDate", "strike", "side", "Spot_Close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    out = df[keep].drop_duplicates(["Datetime", "ExpiryDate", "strike", "side"], keep="last")
    print(f"  option window {year}: {len(out):,} rows")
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
            df = df.loc[df["Datetime"].dt.time == ENTRY_START]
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
            g[f"wing_winrate_{window}d"] = g["win"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    print(f"Winrate rows={len(out):,}")
    return out[["TradeDate", "side", "wing_k", "wing_winrate_3d", "wing_winrate_7d"]]


def _as_lookup(tape: pd.DataFrame) -> pd.DataFrame:
    cols = ["Datetime", "ExpiryDate", "strike", "side", "Spot_Close", "vix_close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    return tape[cols].drop_duplicates(["Datetime", "ExpiryDate", "strike", "side"], keep="last")


def _attach_horizon(base: pd.DataFrame, lookup: pd.DataFrame, ts: pd.Series, tag: str) -> pd.DataFrame:
    key = f"_ts_{tag}"
    left = base.copy()
    left[key] = ts.astype("datetime64[ns]")
    right = lookup.rename(columns={"Datetime": key})
    value_cols = ["Spot_Close", "vix_close", "iv", "abs_delta", "vega", "gamma", "credit_pct_spot"]
    right = right[[key, "ExpiryDate", "strike", "side"] + value_cols]
    right = right.rename(columns={c: f"{c}__{tag}" for c in value_cols})
    return left.merge(right, on=[key, "ExpiryDate", "strike", "side"], how="left").drop(columns=[key])


def _delta(now: pd.Series, base: pd.Series, is_pct: bool) -> pd.Series:
    now_v = pd.to_numeric(now, errors="coerce")
    base_v = pd.to_numeric(base, errors="coerce")
    if is_pct:
        return (now_v / base_v - 1.0) * 100.0
    return now_v - base_v


def attach_features(
    target: pd.DataFrame,
    lookup: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    prior_day: dict[pd.Timestamp, pd.Timestamp],
) -> pd.DataFrame:
    out = target.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["side"] = out["side"].astype(str).str.upper()
    out["wing_k"] = out["wing_k"].astype(int)
    out["strike"] = out["strike"].astype(float)
    out = _attach_horizon(out, lookup, out["Datetime"], "now")
    for tag, minutes in HORIZON_OFFSET.items():
        out = _attach_horizon(out, lookup, out["Datetime"] - pd.Timedelta(minutes=minutes), tag)
    anchor_0916 = out["TradeDate"] + pd.to_timedelta(ANCHOR_0916.hour * 60 + ANCHOR_0916.minute, unit="m")
    out = _attach_horizon(out, lookup, anchor_0916, "0916")
    prior_date = out["TradeDate"].map(lambda d: prior_day.get(pd.Timestamp(d), pd.NaT))
    prior_ts = pd.to_datetime(prior_date) + pd.to_timedelta(EOD_MIN, unit="m")
    out = _attach_horizon(out, lookup, prior_ts, "prior_eod")

    rename_now = {
        "Spot_Close__now": "Spot_Close",
        "vix_close__now": "vix_close",
        "iv__now": "iv",
        "abs_delta__now": "abs_delta",
        "vega__now": "vega",
        "gamma__now": "gamma",
        "credit_pct_spot__now": "credit_pct_spot",
    }
    overlap = [name for name in rename_now.values() if name in out.columns]
    if overlap:
        out = out.drop(columns=overlap)
    out = out.rename(columns=rename_now)
    for src, short, is_pct in LEVEL_METRICS:
        now_col = "Spot_Close" if src == "Spot_Close" else src
        for tag in HORIZONS:
            name = f"d_spot_pct_{tag}" if is_pct else f"d_{short}_{tag}"
            out[name] = _delta(out[now_col], out[f"{src}__{tag}"], is_pct)
    out["vega_chg_15m"] = out["d_vega_15m"]
    out["gamma_chg_15m"] = out["d_gamma_15m"]
    out["tte_days"] = (out["ExpiryDate"] - out["TradeDate"]).dt.days.astype(float)
    out["is_nearest_expiry"] = 1.0
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    out["is_call"] = out["side"].eq("CE").astype(float)
    out = out.merge(trend, on="Datetime", how="left")
    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["side"] = wr["side"].astype(str).str.upper()
    wr["wing_k"] = wr["wing_k"].astype(int)
    out = out.merge(wr, on=["TradeDate", "side", "wing_k"], how="left")

    keep = ["Datetime", "TradeDate", "side", "wing_k", "strike", "ExpiryDate", "atm_strike", "Spot_Close"]
    keep += [c for c in LABEL_COLS if c in out.columns]
    keep += [c for c in MODEL_FEATURE_COLS if c not in keep]
    keep = [c for c in keep if c in out.columns]
    return out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)


def run_all(repo: Path | None = None, *, years: list[int] | None = None, skip_existing: bool = False) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Model features:", len(MODEL_FEATURE_COLS))

    vix = load_vix(repo)
    trend = build_trend(repo)
    winrate = build_winrate(repo, years)
    session_days = pd.DatetimeIndex(
        pd.to_datetime(trend["Datetime"]).dt.normalize().unique()
    ).sort_values()
    prior_day = {
        pd.Timestamp(session_days[i]): (pd.Timestamp(session_days[i - 1]) if i else pd.NaT)
        for i in range(len(session_days))
    }
    prior_eod = pd.DataFrame()
    written: list[Path] = []
    for year in years:
        print(f"\n=== {year} ===", flush=True)
        tape = load_option_window(repo, year)
        wanted = []
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if fp.exists():
                wanted.append(pd.read_parquet(fp, columns=["ExpiryDate", "strike", "side"]))
        if wanted:
            keys = pd.concat(wanted, ignore_index=True)
            keys["ExpiryDate"] = pd.to_datetime(keys["ExpiryDate"]).dt.normalize()
            keys["strike"] = keys["strike"].astype(float)
            keys["side"] = keys["side"].astype(str).str.upper()
            keys = keys.drop_duplicates(["ExpiryDate", "strike", "side"])
            tape = tape.merge(keys, on=["ExpiryDate", "strike", "side"], how="inner")
            print(f"  contracts in target: {len(keys):,} | tape after filter: {len(tape):,}")
        tape = tape.merge(vix, on="Datetime", how="left")
        eod = tape.loc[tape["Datetime"].dt.hour * 60 + tape["Datetime"].dt.minute == EOD_MIN]
        morning = tape.loc[tape["Datetime"].dt.hour * 60 + tape["Datetime"].dt.minute <= TAPE_END_MIN]
        lookup = _as_lookup(pd.concat([morning, prior_eod, eod], ignore_index=True))
        del tape, morning
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            dest = odir / f"NIFTY_COMBINED_ONE_LEG_EOD_{year}_Q{quarter}_1m.parquet"
            if not fp.exists():
                print(f"  Q{quarter}: no target")
                continue
            if skip_existing and dest.exists():
                print("  reuse", dest.name)
                written.append(dest)
                continue
            target = pd.read_parquet(fp)
            featured = attach_features(target, lookup, trend, winrate, prior_day)
            featured.to_parquet(dest, index=False)
            written.append(dest)
            print(
                f"  saved {dest.name} rows={len(featured):,} "
                f"target={len(target):,} iv={featured['iv'].notna().mean():.1%} "
                f"path_eff={featured['path_eff'].notna().mean():.1%}",
                flush=True,
            )
            del target, featured
        prior_eod = eod
        del lookup, eod
    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "join_keys": JOIN_KEYS,
        "horizons": {
            "5m": "t versus t-5m",
            "15m": "t versus t-15m",
            "30m": "t versus t-30m",
            "0916": "t versus 09:16",
            "prior_eod": "t versus prior session 15:15",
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
