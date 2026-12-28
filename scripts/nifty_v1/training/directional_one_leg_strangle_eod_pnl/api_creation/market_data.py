"""
Auto-load morning anchors + priors from disk into DayCache.

Sources (repo root):
  data/raw_data/nifty/NIFTY_SPOT.csv
  data/raw_data/india_vix/INDIA_VIX_1m_*.parquet|csv
  data/features/v1/nifty/target_variable_… → wing_winrates
  data/features/v1/nifty/NIFTY_OPTION_PROCESSED_{year}.parquet → prior_eod_wings

Used by POST /session/prepare so clients need not call /cache/upsert for morning history.
"""
from __future__ import annotations

from datetime import date, time as dt_time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import REPO_DIR, STRATEGY
from day_cache import DayCache

EOD_MIN = 15 * 60 + 15  # 15:15
MORNING_START = 9 * 60 + 15
MORNING_END = 9 * 60 + 44  # hydrate through just before live feed
ENTRY_0945 = dt_time(9, 45)

TARGET_DIR_REL = Path(
    "data/features/v1/nifty/target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"
)
TARGET_STEM = "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400"

_SPOT: pd.DataFrame | None = None
_VIX: pd.DataFrame | None = None
_WINRATE: pd.DataFrame | None = None
_STAMPS: dict[str, tuple] = {}


def _stamp(paths) -> tuple:
    out = []
    for p in paths:
        try:
            st = Path(p).stat()
            out.append((str(p), st.st_mtime_ns, st.st_size))
        except OSError:
            continue
    return tuple(out)


def _fresh(name: str, paths) -> bool:
    """True while the cached copy still matches the files on disk."""
    now = _stamp(paths)
    if _STAMPS.get(name) == now:
        return True
    _STAMPS[name] = now
    return False


def _india_vix_dirs(repo: Path) -> list[Path]:
    return [
        repo / "data" / "raw_data" / "india_vix",
        repo / "algotrademodel" / "data" / "raw_data" / "india_vix",
    ]


def _discover_india_vix_files(repo: Path) -> list[Path]:
    best: dict[str, Path] = {}
    for d in _india_vix_dirs(repo):
        if not d.is_dir():
            continue
        for fp in sorted(d.glob("INDIA_VIX_1m_*.parquet")) + sorted(d.glob("INDIA_VIX_1m_*.csv")):
            stem = fp.stem
            prev = best.get(stem)
            if prev is None:
                best[stem] = fp
                continue
            prev_pq = prev.suffix.lower() == ".parquet"
            cur_pq = fp.suffix.lower() == ".parquet"
            if cur_pq and not prev_pq:
                best[stem] = fp
            elif cur_pq == prev_pq and fp.stat().st_mtime >= prev.stat().st_mtime:
                best[stem] = fp
    return sorted(best.values(), key=lambda p: p.stat().st_mtime)


def load_spot(repo: Path | None = None, *, force: bool = False) -> pd.DataFrame:
    global _SPOT
    root = repo or REPO_DIR
    fp = root / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
    if _fresh("spot", [fp]) and _SPOT is not None and not force:
        return _SPOT
    if not fp.is_file():
        raise FileNotFoundError(f"NIFTY spot not found: {fp}")
    s = pd.read_csv(fp, parse_dates=["Date"])
    s = s.rename(columns={"Date": "Datetime"})
    s["Datetime"] = pd.to_datetime(s["Datetime"]).astype("datetime64[ns]")
    s["day"] = s["Datetime"].dt.normalize()
    s["minute"] = s["Datetime"].dt.hour * 60 + s["Datetime"].dt.minute
    for c in ("Open", "High", "Low", "Close"):
        s[c] = pd.to_numeric(s[c], errors="coerce")
    _SPOT = s
    return _SPOT


def load_vix(repo: Path | None = None, *, force: bool = False) -> pd.DataFrame:
    global _VIX
    root = repo or REPO_DIR
    files = _discover_india_vix_files(root)
    if _fresh("vix", files) and _VIX is not None and not force:
        return _VIX
    frames: list[pd.DataFrame] = []
    for fp in files:
        raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
        cols = {c.lower(): c for c in raw.columns}
        dt_col = cols.get("datetime")
        close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
        if dt_col is None or close_col is None:
            continue
        tmp = raw[[dt_col, close_col]].copy()
        tmp.columns = ["Datetime", "vix_close"]
        tmp["Datetime"] = pd.to_datetime(tmp["Datetime"]).astype("datetime64[ns]")
        tmp["vix_close"] = pd.to_numeric(tmp["vix_close"], errors="coerce")
        frames.append(tmp)
    if not frames:
        raise FileNotFoundError(
            "India VIX not found under data/raw_data/india_vix (INDIA_VIX_1m_*.parquet/csv)"
        )
    vix = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["Datetime", "vix_close"])
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    vix["day"] = vix["Datetime"].dt.normalize()
    vix["minute"] = vix["Datetime"].dt.hour * 60 + vix["Datetime"].dt.minute
    _VIX = vix
    return _VIX


def compute_priors(trade_date: date, *, repo: Path | None = None) -> dict[str, float]:
    """Match combine_one_leg build_trend: prior EOD @15:15, prior range, r5_norm."""
    spot = load_spot(repo)
    vix = load_vix(repo)
    td = pd.Timestamp(trade_date).normalize()
    days = [pd.Timestamp(d) for d in sorted(spot["day"].unique())]
    if td not in days:
        # allow prepare for a day that exists only as request if priors from prior sessions;
        # still need today's morning bars separately — raise clear error if no prior session
        before = [d for d in days if d < td]
        if not before:
            raise ValueError(f"no spot history before trade_date={trade_date}")
        i = len(before)  # index as if td were next after before[-1]
        # synthesize days list for indexing: before + [td]
        days_for_prior = before
    else:
        i = days.index(td)
        if i < 1:
            raise ValueError(f"no prior session before trade_date={trade_date}")
        days_for_prior = days[:i]

    eod = (
        spot.loc[spot["minute"] == EOD_MIN, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    hi = spot.groupby("day")["High"].max()
    lo = spot.groupby("day")["Low"].min()
    c_map = {pd.Timestamp(d): float(eod.loc[d]) for d in eod.index if pd.Timestamp(d) in eod.index}

    prior = days_for_prior[-1]
    if prior not in c_map:
        raise ValueError(f"prior session {prior.date()} missing 15:15 EOD spot")
    prior_eod_spot = float(c_map[prior])
    prior_day_range = float(hi.loc[prior] - lo.loc[prior])

    # r5: mean of (day_high-day_low)/prev_eod over up to 5 completed sessions before td
    ratios: list[float] = []
    completed = days_for_prior[-5:] if len(days_for_prior) >= 1 else []
    for k, d in enumerate(completed):
        # need previous EOD before d
        idx = days.index(d) if d in days else -1
        if idx < 1:
            continue
        prev_c = c_map.get(days[idx - 1])
        if prev_c and prev_c > 0 and d in hi.index:
            ratios.append((float(hi.loc[d]) - float(lo.loc[d])) / prev_c)
    r5_norm = float(np.mean(ratios)) if len(ratios) >= 3 else float("nan")

    ve = vix.loc[(vix["day"] == prior) & (vix["minute"] == EOD_MIN), "vix_close"]
    prior_eod_vix = float(ve.iloc[-1]) if len(ve) else float("nan")

    return {
        "prior_eod_spot": prior_eod_spot,
        "prior_eod_vix": prior_eod_vix,
        "prior_day_range": prior_day_range,
        "r5_norm": r5_norm,
    }


def _prior_session_day(trade_date: date, *, repo: Path | None = None) -> pd.Timestamp:
    spot = load_spot(repo)
    td = pd.Timestamp(trade_date).normalize()
    days = [pd.Timestamp(d) for d in sorted(spot["day"].unique())]
    before = [d for d in days if d < td]
    if not before:
        raise ValueError(f"no prior session before trade_date={trade_date}")
    return before[-1]


def _atm_strike(spot: float, step: float | None = None) -> float:
    step = float(STRATEGY["strike_step"] if step is None else step)
    return float(np.ceil(float(spot) / step - 0.5) * step)


def _wing_strike(spot: float, side: str, wing_k: int, step: float | None = None) -> float:
    step = float(STRATEGY["strike_step"] if step is None else step)
    atm = _atm_strike(spot, step)
    k = int(wing_k)
    return atm + k * step if str(side).upper() == "CE" else atm - k * step


def _target_path(repo: Path, year: int, quarter: int) -> Path:
    return repo / TARGET_DIR_REL / f"{TARGET_STEM}_{year}_Q{quarter}_1m.parquet"


def load_winrate_table(repo: Path | None = None, *, force: bool = False) -> pd.DataFrame:
    """Full (TradeDate, side, wing_k) winrate table — same formula as combine build_winrate."""
    global _WINRATE
    root = repo or REPO_DIR
    tdir = root / TARGET_DIR_REL
    if not tdir.is_dir():
        raise FileNotFoundError(f"target dir missing: {tdir}")
    files = sorted(tdir.glob(f"{TARGET_STEM}_*_Q*_1m.parquet"))
    if _fresh("winrate", files) and _WINRATE is not None and not force:
        return _WINRATE
    frames: list[pd.DataFrame] = []
    for fp in files:
        cols_base = ["Datetime", "TradeDate", "side", "wing_k"]
        ret_col = None
        df = None
        for cand in ("return_30m_pct", "eod_return_pct"):
            try:
                df = pd.read_parquet(fp, columns=cols_base + [cand])
                ret_col = cand
                break
            except Exception:
                continue
        if df is None or ret_col is None:
            continue
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df = df.loc[df["Datetime"].dt.time == ENTRY_0945]
        df = df.rename(columns={ret_col: "_ret"})
        frames.append(df[["Datetime", "TradeDate", "side", "wing_k", "_ret"]])
    if not frames:
        raise FileNotFoundError(f"no target files for winrate under {tdir}")
    daily = pd.concat(frames, ignore_index=True)
    daily["TradeDate"] = pd.to_datetime(daily["TradeDate"]).dt.normalize()
    daily["wing_k"] = daily["wing_k"].astype(int)
    daily["side"] = daily["side"].astype(str).str.upper()
    daily = daily.drop_duplicates(["TradeDate", "side", "wing_k"], keep="last")
    parts: list[pd.DataFrame] = []
    for _, g in daily.groupby(["side", "wing_k"], sort=False):
        g = g.sort_values("TradeDate").copy()
        g["win"] = (pd.to_numeric(g["_ret"], errors="coerce") > 0).astype(float)
        for window in (3, 7):
            g[f"wing_winrate_{window}d"] = (
                g["win"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    _WINRATE = out[["TradeDate", "side", "wing_k", "win", "wing_winrate_3d", "wing_winrate_7d"]]
    return _WINRATE


def build_wing_winrates(trade_date: date, *, repo: Path | None = None) -> list[dict[str, Any]]:
    """Winrates for trade_date (uses only prior sessions via shift(1))."""
    wr = load_winrate_table(repo)
    td = pd.Timestamp(trade_date).normalize()
    day = wr.loc[wr["TradeDate"] == td]
    if day.empty:
        # Live day: no target row yet, so average the latest completed sessions.
        hist = wr.loc[wr["TradeDate"] < td].sort_values("TradeDate")
        if hist.empty:
            return []
        rows = []
        for (side, k), g in hist.groupby(["side", "wing_k"], sort=False):
            row = {"side": side, "wing_k": k}
            for window in (3, 7):
                last = g["win"].tail(window)
                row[f"wing_winrate_{window}d"] = (
                    float(last.mean()) if len(last) >= max(1, window // 2) else float("nan")
                )
            rows.append(row)
        day = pd.DataFrame(rows)
    out: list[dict[str, Any]] = []
    for _, r in day.iterrows():
        out.append(
            {
                "side": str(r["side"]).upper(),
                "wing_k": int(r["wing_k"]),
                "wing_winrate_3d": float(r["wing_winrate_3d"]) if pd.notna(r["wing_winrate_3d"]) else None,
                "wing_winrate_7d": float(r["wing_winrate_7d"]) if pd.notna(r["wing_winrate_7d"]) else None,
            }
        )
    return out


def build_prior_eod_wings(
    trade_date: date,
    expiry: str,
    *,
    repo: Path | None = None,
    prior_eod_spot: float | None = None,
    prior_eod_vix: float | None = None,
) -> list[dict[str, Any]]:
    """
    Prior session 15:15 option snap for CE/PE wing_k 0..10 of `expiry`.
    Strikes mapped from ATM(prior_eod_spot) the same way as live wing_strike.
    """
    root = repo or REPO_DIR
    prior = _prior_session_day(trade_date, repo=root)
    if prior_eod_spot is None or not np.isfinite(prior_eod_spot):
        priors = compute_priors(trade_date, repo=root)
        prior_eod_spot = float(priors["prior_eod_spot"])
        prior_eod_vix = float(priors["prior_eod_vix"])
    if prior_eod_vix is None:
        prior_eod_vix = float("nan")

    opt_fp = root / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{prior.year}.parquet"
    if not opt_fp.is_file():
        raise FileNotFoundError(f"option tape missing: {opt_fp}")

    start = prior
    end = prior + pd.Timedelta(days=1)
    cols = [
        "Datetime",
        "ExpiryDate",
        "StrikePrice",
        "CE_PE",
        "Option_Close",
        "Spot_Close",
        "IV",
        "Delta",
        "Gamma",
        "Vega",
    ]
    try:
        raw = pd.read_parquet(
            opt_fp,
            columns=cols,
            filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        )
    except Exception:
        # older pyarrow / engines without filters
        raw = pd.read_parquet(opt_fp, columns=cols)
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw = raw.loc[(raw["Datetime"] >= start) & (raw["Datetime"] < end)]

    if raw.empty:
        raise ValueError(f"no option rows for prior session {prior.date()}")

    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["minute"] = raw["Datetime"].dt.hour * 60 + raw["Datetime"].dt.minute
    eod = raw.loc[raw["minute"] == EOD_MIN].copy()
    if eod.empty:
        raise ValueError(f"no option bars @15:15 on prior session {prior.date()}")

    eod["ExpiryDate"] = pd.to_datetime(eod["ExpiryDate"]).dt.normalize()
    exp = pd.Timestamp(expiry).normalize()
    eod = eod.loc[eod["ExpiryDate"] == exp]
    if eod.empty:
        raise ValueError(
            f"no prior EOD options for expiry={expiry} on {prior.date()} — "
            "check expiry is listed that day"
        )

    eod["side"] = eod["CE_PE"].astype(str).str.upper()
    eod["strike"] = pd.to_numeric(eod["StrikePrice"], errors="coerce")
    eod = eod.drop_duplicates(["side", "strike"], keep="last")
    by_key = {(str(r.side), float(r.strike)): r for r in eod.itertuples()}

    spot = float(prior_eod_spot)
    out: list[dict[str, Any]] = []
    for side in ("CE", "PE"):
        for k in range(0, 11):
            strike = _wing_strike(spot, side, k)
            r = by_key.get((side, float(strike)))
            if r is None:
                # nearest strike within 1 step if ATM drifted
                step = float(STRATEGY["strike_step"])
                candidates = [
                    (abs(s - strike), row)
                    for (sd, s), row in by_key.items()
                    if sd == side and abs(s - strike) <= step
                ]
                r = min(candidates, key=lambda x: x[0])[1] if candidates else None
            if r is None:
                continue
            oc = float(r.Option_Close) if pd.notna(r.Option_Close) else float("nan")
            sp = float(r.Spot_Close) if pd.notna(r.Spot_Close) else spot
            credit = oc / sp if np.isfinite(oc) and np.isfinite(sp) and sp > 0 else float("nan")
            delta = float(r.Delta) if pd.notna(r.Delta) else float("nan")
            out.append(
                {
                    "side": side,
                    "wing_k": int(k),
                    "strike": float(r.strike),
                    "iv": float(r.IV) if pd.notna(r.IV) else None,
                    "abs_delta": abs(delta) if np.isfinite(delta) else None,
                    "vega": float(r.Vega) if pd.notna(r.Vega) else None,
                    "gamma": float(r.Gamma) if pd.notna(r.Gamma) else None,
                    "credit_pct_spot": float(credit) if np.isfinite(credit) else None,
                    "option_close": float(oc) if np.isfinite(oc) else None,
                    "spot": float(sp),
                    "vix_close": float(prior_eod_vix) if np.isfinite(prior_eod_vix) else None,
                }
            )
    if not out:
        raise ValueError(f"could not map any prior EOD wings for expiry={expiry} on {prior.date()}")
    return out


def morning_bars(
    trade_date: date,
    *,
    repo: Path | None = None,
    until_minute: int = MORNING_END,
) -> list[dict[str, Any]]:
    """Spot (+ VIX when available) bars from 09:15 through until_minute (default 09:44)."""
    spot = load_spot(repo)
    vix = load_vix(repo)
    td = pd.Timestamp(trade_date).normalize()
    day_spot = spot.loc[spot["day"] == td].sort_values("Datetime")
    if day_spot.empty:
        raise ValueError(
            f"no NIFTY_SPOT bars for trade_date={trade_date} — "
            "update data/raw_data/nifty/NIFTY_SPOT.csv or POST /cache/upsert manually"
        )
    day_vix = (
        vix.loc[vix["day"] == td, ["Datetime", "vix_close"]]
        .assign(Datetime=lambda x: x["Datetime"].dt.floor("min"))
        .drop_duplicates("Datetime", keep="last")
        .set_index("Datetime")["vix_close"]
    )
    bars: list[dict[str, Any]] = []
    for _, r in day_spot.loc[day_spot["minute"].between(MORNING_START, until_minute)].iterrows():
        ts = pd.Timestamp(r["Datetime"]).floor("min")
        vx = day_vix.get(ts, np.nan)
        bars.append(
            {
                "datetime": str(ts),
                "spot_close": float(r["Close"]),
                "spot_high": float(r["High"]),
                "spot_low": float(r["Low"]),
                "vix_close": float(vx) if pd.notna(vx) else None,
            }
        )
    # require anchors
    mins = {pd.Timestamp(b["datetime"]).time() for b in bars}
    if dt_time(9, 15) not in mins or dt_time(9, 16) not in mins:
        raise ValueError(
            f"spot@09:15/09:16 missing for trade_date={trade_date} in NIFTY_SPOT.csv"
        )
    return bars


def hydrate_cache_from_disk(
    cache: DayCache,
    trade_date: date,
    *,
    expiry: str | None = None,
    repo: Path | None = None,
    overwrite_priors: bool = True,
    overwrite_bars: bool = True,
) -> dict[str, Any]:
    """
    Fill DayCache with morning bars + spot priors + wing_winrates + prior_eod_wings.
    When overwrite_*=False, only fill fields that are still missing.
    """
    if not expiry:
        raise ValueError("expiry required to hydrate prior_eod_wings")
    cache.set_day(trade_date, expiry=expiry)
    priors = compute_priors(trade_date, repo=repo)

    wing_notes: dict[str, Any] = {}
    try:
        wr = build_wing_winrates(trade_date, repo=repo)
        priors["wing_winrates"] = wr
        wing_notes["n_wing_winrates"] = len(wr)
    except Exception as e:
        wing_notes["wing_winrates_error"] = str(e)
        wr = []

    try:
        pew = build_prior_eod_wings(
            trade_date,
            str(expiry),
            repo=repo,
            prior_eod_spot=float(priors["prior_eod_spot"]),
            prior_eod_vix=float(priors["prior_eod_vix"]) if np.isfinite(priors["prior_eod_vix"]) else None,
        )
        priors["prior_eod_wings"] = pew
        wing_notes["n_prior_eod_wings"] = len(pew)
    except Exception as e:
        wing_notes["prior_eod_wings_error"] = str(e)
        pew = []

    wrote_priors = False
    if overwrite_priors or not np.isfinite(cache.prior_eod_spot):
        cache.set_priors(priors)
        wrote_priors = True
    else:
        # still fill wing lists if empty
        if not cache.wing_winrates and wr:
            cache.set_priors({"wing_winrates": wr})
        if not cache.prior_eod_wings and pew:
            cache.set_priors({"prior_eod_wings": pew})

    missing_0916 = not np.isfinite(cache.spot_at(dt_time(9, 16)))
    n = 0
    n_morning = 0
    if overwrite_bars or missing_0916:
        bars = morning_bars(trade_date, repo=repo)
        n_morning = len(bars)
        n = cache.upsert_bars(bars)

    a = cache.anchors_0915_0916()
    return {
        "source": "disk",
        "trade_date": str(trade_date),
        "expiry": str(expiry),
        "wrote_priors": wrote_priors,
        "n_bars_upserted": n,
        "n_morning_bars": n_morning,
        "priors": {
            "prior_eod_spot": float(cache.prior_eod_spot) if np.isfinite(cache.prior_eod_spot) else None,
            "prior_eod_vix": float(cache.prior_eod_vix) if np.isfinite(cache.prior_eod_vix) else None,
            "prior_day_range": float(cache.prior_day_range) if np.isfinite(cache.prior_day_range) else None,
            "r5_norm": float(cache.r5_norm) if np.isfinite(cache.r5_norm) else None,
        },
        "spot_0915": a["spot_0915"],
        "spot_0916": a["spot_0916"],
        "vix_0916": a["vix_0916"],
        **wing_notes,
    }
