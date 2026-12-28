"""On-the-fly strangle entry (114) and path (237) features.

Uses the same math as offline `combine_lean_0945_1315_5m_lib` and
`combine_lean_path_hourly_0945_1400_5m_lib`.

historical:  PROCESSED option tape + raw spot/VIX.
live_hybrid: same-day minutes stored by /decide from 09:15, OI from Upstox,
             prior sessions from PROCESSED + raw spot/VIX.
"""
from __future__ import annotations

import sys
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from config import ENTRY_MODEL_DIR, REPO_DIR

_FEATURE_LIB = (
    REPO_DIR
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_new_strategy_model"
    / "feature"
)

_C = None
_VIX: pd.DataFrame | None = None
_TREND: pd.DataFrame | None = None
_WINRATE: pd.DataFrame | None = None
_ENTRY_FEATS: list[str] | None = None
_P = None
_LOCK = threading.RLock()
_DAY_CACHE: dict[tuple, Any] = {}


def _lib():
    global _C
    if _C is None:
        if str(_FEATURE_LIB) not in sys.path:
            sys.path.insert(0, str(_FEATURE_LIB))
        import combine_lean_0945_1315_5m_lib as C  # noqa: WPS433

        _C = C
    return _C


def _path_lib():
    global _P
    if _P is None:
        _lib()
        import combine_lean_path_hourly_0945_1400_5m_lib as P  # noqa: WPS433

        _P = P
    return _P


@contextmanager
def _feature_window(end):
    """Temporarily move the combine lib's emit/tape end (path features run to 14:15)."""
    C = _lib()
    with _LOCK:
        saved = (C.ENTRY_END, C.TAPE_END_MIN)
        C.ENTRY_END = end
        C.TAPE_END_MIN = end.hour * 60 + end.minute
        try:
            yield
        finally:
            C.ENTRY_END, C.TAPE_END_MIN = saved


def _cached(key: tuple, fn):
    with _LOCK:
        if key not in _DAY_CACHE:
            _DAY_CACHE[key] = fn()
        return _DAY_CACHE[key]


def clear_day_cache() -> None:
    with _LOCK:
        _DAY_CACHE.clear()


def entry_feature_cols() -> list[str]:
    """Prefer active model features.csv (114); else MODEL_FEATURE_COLS minus known drops."""
    global _ENTRY_FEATS
    if _ENTRY_FEATS is not None:
        return _ENTRY_FEATS
    # try latest / any week features.csv
    drops = {
        "is_nearest_expiry",
        "minutes_to_eod",
        "mins_above_resist_30",
        "mins_below_support_30",
        "wing_winrate_3d_180m",
        "wing_winrate_7d_180m",
    }
    weeks = sorted(
        [p for p in Path(ENTRY_MODEL_DIR).iterdir() if p.is_dir()],
        reverse=True,
    )
    for week_dir in weeks:
        fp = week_dir / "features.csv"
        if fp.is_file():
            _ENTRY_FEATS = pd.read_csv(fp).iloc[:, 0].astype(str).tolist()
            return _ENTRY_FEATS
    C = _lib()
    _ENTRY_FEATS = [c for c in C.MODEL_FEATURE_COLS if c not in drops]
    return _ENTRY_FEATS


def _ensure_priors(*, years: list[int] | None = None) -> None:
    """Load VIX + trend SR + winrate once (shared across decides).

    Always cover the full combine span for winrate. Locking to the first
    decide's years (e.g. [2023,2024]) made later years merge NaN winrates
    and drifted p120 vs BT.
    """
    global _VIX, _TREND, _WINRATE
    C = _lib()
    repo = REPO_DIR
    if _VIX is None:
        _VIX = C.load_vix(repo)
    if _TREND is None:
        _TREND = C.build_trend_sr(repo)
    full_years = list(range(2021, int(pd.Timestamp.today().year) + 1))
    if years:
        # still allow expand, never shrink below full span
        ys = sorted(set(full_years) | set(int(y) for y in years))
    else:
        ys = full_years
    if _WINRATE is None:
        _WINRATE = C.build_winrate_table(repo, ys)
    else:
        # if an older warm missed later years, rebuild once
        have = set(pd.to_datetime(_WINRATE["TradeDate"]).dt.year.unique().tolist())
        need = set(ys)
        if not need.issubset(have):
            _WINRATE = C.build_winrate_table(repo, sorted(have | need))


def warm_feature_priors(*, years: list[int] | None = None) -> dict[str, Any]:
    """Optional warm at prepare / server start (trend+winrate are heavy)."""
    _ensure_priors(years=years)
    return {
        "ok": True,
        "n_trend_rows": int(len(_TREND)) if _TREND is not None else 0,
        "n_winrate_rows": int(len(_WINRATE)) if _WINRATE is not None else 0,
        "n_entry_features": len(entry_feature_cols()),
    }


def build_candidate_features(
    candidates: list[dict[str, Any]],
    *,
    datetime: pd.Timestamp | str,
    expiry: str,
    spot_close: float | None = None,
    live: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """
    Compute full entry feature rows on the fly for each candidate wing.

    Returns (rows, meta). Each row keeps request premiums/strikes and adds 114 feats.
    """
    C = _lib()
    ts = pd.Timestamp(datetime).floor("min")
    td = ts.normalize()
    exp = pd.Timestamp(expiry).normalize()
    if not live:
        _ensure_priors(years=[td.year, td.year - 1])

    if not candidates:
        return [], {"ok": False, "note": "no candidates"}

    rows_tgt = []
    kept: list[dict[str, Any]] = []
    for c in candidates:
        try:
            wing_k = int(c["wing_k"])
            pe_strike = float(c["pe_strike"])
            ce_strike = float(c["ce_strike"])
        except Exception:
            # Missing wing fields — leave the wing out; do not invent strikes.
            continue
        kept.append(c)
        rows_tgt.append(
            {
                "Datetime": ts,
                "TradeDate": td,
                "ExpiryDate": exp,
                "wing_k": wing_k,
                "pe_strike": pe_strike,
                "ce_strike": ce_strike,
                "pe_offset": float(c.get("pe_offset", np.nan)),
                "ce_offset": float(c.get("ce_offset", np.nan)),
                "Spot_Close": float(
                    spot_close
                    if spot_close is not None
                    else c.get("spot_close", np.nan)
                ),
                # labels unused
                "return_90m_pct": np.nan,
                "return_120m_pct": np.nan,
                "return_180m_pct": np.nan,
                "max_adverse_return_pct_90m": np.nan,
                "max_adverse_return_pct_120m": np.nan,
                "hold_minutes_90m": np.nan,
                "hold_minutes_120m": np.nan,
                "direct_eod": np.nan,
                "remaining_to_session_end_min": np.nan,
                "y_pos_90m": np.nan,
                "y_pos_120m": np.nan,
            }
        )
    if not rows_tgt:
        return [], {"ok": False, "note": "no complete wings in input"}
    candidates = kept
    tgt = pd.DataFrame(rows_tgt)
    # Models are trained on the nearest expiry only.
    tgt["is_nearest_expiry"] = 1.0
    tgt["is_next_nearest_expiry"] = 0.0
    tgt["tte_days"] = (exp - td).days

    if live:
        tape, vix, trend, live_meta = _live_inputs(tgt, ts, exp)
        wr = _day_winrate(td, path=False)
    else:
        contracts = tgt[C.CONTRACT_KEYS].drop_duplicates()
        tape = C.load_option_tape_for_contracts(REPO_DIR, [td], contracts)
        if tape.empty:
            return [], {
                "ok": False,
                "note": f"no PROCESSED tape for contracts at {td.date()}",
                "feature_source": "onthefly_failed",
            }
        vix, trend, wr, live_meta = _VIX, _TREND, _WINRATE, {}

    out = _assemble(tgt, tape, vix, trend, wr)
    if live and (out["pe_OI"].isna().any() or out["ce_OI"].isna().any()):
        raise ValueError(f"Upstox OI missing for some wings at {ts}")

    feats = entry_feature_cols()
    meta = {
        "ok": True,
        "feature_source": "live_feed_upstox_oi" if live else "onthefly_processed",
        "n_features": len(feats),
        "n_rows": int(len(out)),
        "n_tape_rows": int(len(tape)),
        **live_meta,
    }

    built: list[dict[str, Any]] = []
    for i, c in enumerate(candidates):
        # match by wing_k (+ strikes)
        sub = out.loc[out["wing_k"].astype(int) == int(c["wing_k"])]
        if len(sub) > 1 and c.get("pe_strike") is not None:
            hit = sub.loc[
                (sub["pe_strike"].astype(float) == float(c["pe_strike"]))
                & (sub["ce_strike"].astype(float) == float(c["ce_strike"]))
            ]
            if not hit.empty:
                sub = hit
        if sub.empty:
            continue
        r = sub.iloc[0]
        row = dict(c)
        for col in feats:
            if col in r.index:
                val = r[col]
                row[col] = float(val) if pd.notna(val) else float("nan")
            else:
                row.setdefault(col, float("nan"))
        # keep live premiums for trade
        for k in (
            "pe_close",
            "ce_close",
            "pe_strike",
            "ce_strike",
            "wing_k",
            "expiry",
        ):
            if k in c and c[k] is not None:
                row[k] = c[k]
        # trend filters for strategy gate (subset of SR)
        for k in (
            "broke_sess_high",
            "broke_sess_low",
            "broke_roll15_high",
            "broke_roll15_low",
            "mins_below_support_15",
            "mins_above_resist_15",
        ):
            if k in r.index and pd.notna(r[k]):
                row[k] = float(r[k])
        row.pop("p120", None)
        row.pop("p90", None)
        built.append(row)

    meta["n_built"] = len(built)
    return built, meta


def _assemble(tgt, tape, vix, trend, wr) -> pd.DataFrame:
    C = _lib()
    out = C.enrich_levels_and_deltas(tgt, tape, vix)
    out = out.merge(trend, on="Datetime", how="left")
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    eod_min = C.SESSION_EOD.hour * 60 + C.SESSION_EOD.minute
    out["minutes_left_session"] = (
        eod_min - (out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute)
    ).astype(float)
    out["minutes_to_eod"] = out["minutes_left_session"]
    wr = wr.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    wr["clock"] = wr["clock"].astype(str)
    out["clock"] = out["Datetime"].dt.strftime("%H:%M")
    out = out.merge(wr, on=["TradeDate", "wing_k", "clock"], how="left")
    return out.drop(columns=["clock"], errors="ignore")


def _day_winrate(td: pd.Timestamp, *, path: bool) -> pd.DataFrame:
    """Wing winrate for ``td`` from the labelled sessions before it (works on a live day)."""
    def build():
        C = _lib()
        P = _path_lib()
        in_window = P._in_entry_window if path else C._in_emit_window
        horizons = (90, 120, 180) + (tuple(P.PATH_HORIZONS_MIN) if path else ())
        want = [f"return_{h}m_pct" for h in dict.fromkeys(horizons)]
        q = pd.Period(td, freq="Q")
        frames = []
        for per in (q - 1, q):
            fp = C.target_path(REPO_DIR, per.year, per.quarter)
            if not fp.exists():
                continue
            schema = set(pq.read_schema(fp).names)
            df = pd.read_parquet(fp, columns=["Datetime", "TradeDate", "wing_k"] + [c for c in want if c in schema])
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
            df = df.loc[(df["TradeDate"] < td) & df["Datetime"].map(in_window)]
            frames.append(df)
        cols = ["TradeDate", "wing_k", "clock"] + list(C.MODEL_WINRATE)
        if not frames or all(f.empty for f in frames):
            return pd.DataFrame(columns=cols)
        daily = pd.concat(frames, ignore_index=True)
        daily["wing_k"] = daily["wing_k"].astype(int)
        daily["clock"] = daily["Datetime"].dt.strftime("%H:%M")
        rets = [c for c in want if c in daily.columns]
        wins = {c: (pd.to_numeric(daily[c], errors="coerce") > C.POS_THRESHOLD).astype(float) for c in rets}
        any_win = pd.concat(list(wins.values()), axis=1).mean(axis=1) if path and wins else np.nan
        for h in (90, 120, 180):
            daily[f"win{h}"] = wins.get(f"return_{h}m_pct", any_win)
        daily = daily.drop_duplicates(["TradeDate", "wing_k", "clock"], keep="last").sort_values("TradeDate")
        rows = []
        for (wing, clock), g in daily.groupby(["wing_k", "clock"], sort=False):
            row = {"TradeDate": td, "wing_k": int(wing), "clock": clock}
            for h in (90, 120, 180):
                for window in (3, 7):
                    tail = g[f"win{h}"].tail(window).dropna()
                    row[f"wing_winrate_{window}d_{h}m"] = (
                        float(tail.mean()) if len(tail) >= max(1, window // 2) else np.nan
                    )
            rows.append(row)
        return pd.DataFrame(rows, columns=cols)

    return _cached(("winrate", td, path), build)


def _prior_market(td: pd.Timestamp) -> dict[str, Any]:
    """Prior-session spot (last ~8 days) and VIX; live-saved days fill gaps after raw data."""
    def build():
        global _VIX
        from live_tape import read_bars, stored_days
        from market_data import load_spot

        C = _lib()
        spot = load_spot()
        spot = spot.loc[spot["day"] < td]
        last_raw = spot["day"].max()
        extra = [d for d in stored_days() if last_raw < d < td]
        days = sorted(spot["day"].unique())[-8:]
        sp = spot.loc[spot["day"].isin(days), ["Datetime", "High", "Low", "Close"]].rename(columns={"Datetime": "Date"})
        if _VIX is None:
            _VIX = C.load_vix(REPO_DIR)
        vx = _VIX.loc[(_VIX["Datetime"] < td) & (_VIX["Datetime"] >= td - pd.Timedelta(days=15))]
        for d in extra:
            s = read_bars(d)
            if s.empty:
                continue
            sp = pd.concat([sp, s[["Date", "High", "Low", "Close"]]], ignore_index=True)
            if vx.empty or vx["Datetime"].max() < d:
                add = s[["Date", "vix_close"]].rename(columns={"Date": "Datetime"}).dropna()
                vx = pd.concat([vx, add], ignore_index=True)
        sp = sp.copy()
        sp["Date"] = pd.to_datetime(sp["Date"]).astype("datetime64[ns]")
        vx = vx.copy()
        vx["Datetime"] = pd.to_datetime(vx["Datetime"]).astype("datetime64[ns]")
        return {"spot": sp, "vix": vx}

    return _cached(("prior", td), build)


def _prior_eod_tape(td: pd.Timestamp, exp: pd.Timestamp, legs: set[tuple[float, str]]) -> pd.DataFrame:
    """15:15 option rows of the latest session before ``td`` for these legs."""
    def build():
        C = _lib()
        frames = []
        for k in range(1, 5):
            ts = td - pd.Timedelta(days=k) + pd.Timedelta(minutes=C.EOD_MIN)
            fp = C.option_path(REPO_DIR, ts.year)
            if not fp.exists():
                continue
            cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close",
                    "IV", "Delta", "Gamma", "Vega", "OpenInterest", "TimeToExpiry"]
            raw = pd.read_parquet(fp, columns=cols, filters=[("Datetime", "==", ts)])
            if raw.empty:
                continue
            raw = C._option_type_col(raw)
            raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
            raw["StrikePrice"] = raw["StrikePrice"].astype(float)
            raw["Datetime"] = pd.to_datetime(raw["Datetime"]).astype("datetime64[ns]")
            frames.append(raw.loc[raw["ExpiryDate"] == exp])
        return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

    C = _lib()
    base = _cached(("prior_eod", td, exp), build)
    if not base.empty:
        mask = [(k, s) in legs for k, s in zip(base["StrikePrice"], base["Option_Type"])]
        hit = base.loc[mask]
    else:
        hit = base

    # Prior session not processed yet: use the 15:15 prices stored by /decide that day.
    prior_spot = _prior_market(td)["spot"]
    if prior_spot.empty:
        return hit
    prev_day = pd.Timestamp(prior_spot["Date"].max()).normalize()
    if not base.empty and base["Datetime"].max().normalize() >= prev_day:
        return hit
    eod_ts = prev_day + pd.Timedelta(minutes=C.EOD_MIN)

    def stored():
        from live_tape import LiveTape

        tape = LiveTape()
        tape.load_day(prev_day.date(), prune=False)
        return tape

    tape = _cached(("prior_stored", prev_day), stored)
    rows = tape.option_frame(exp, legs, eod_ts)
    rows = rows.loc[rows["Datetime"] == eod_ts]
    have = set(zip(rows["StrikePrice"], rows["Option_Type"]))
    missing = legs - have
    spot_row = prior_spot.loc[prior_spot["Date"] == eod_ts, "Close"]
    if missing and not spot_row.empty:
        from upstox_oi import OI

        extra = []
        for (k, s), f in OI.candles(exp, missing, eod_ts).items():
            r = f.loc[f["Datetime"] == eod_ts]
            if not r.empty:
                extra.append({"Datetime": eod_ts, "ExpiryDate": exp, "StrikePrice": k, "Option_Type": s,
                              "Option_Close": float(r["Option_Close"].iloc[-1]),
                              "Spot_Close": float(spot_row.iloc[-1])})
        if extra:
            rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True) if not rows.empty else pd.DataFrame(extra)
    if rows.empty:
        return hit
    from option_greeks import add_tape_greeks

    return add_tape_greeks(rows.assign(OpenInterest=np.nan))


def _live_inputs(tgt: pd.DataFrame, upto: pd.Timestamp, exp: pd.Timestamp):
    from live_tape import LIVE_TAPE
    from option_greeks import add_tape_greeks
    from upstox_oi import OI

    C = _lib()
    P = _path_lib()
    td = upto.normalize()
    LIVE_TAPE.load_day(td.date())
    spot_today = LIVE_TAPE.spot_frame(upto)
    open_ts = td + pd.Timedelta(minutes=C.ANCHOR_0915)
    if spot_today.empty or not (spot_today["Date"] == open_ts).any():
        raise ValueError("spot@09:15 missing: call /decide every minute from 09:15")
    for t in tgt["Datetime"]:
        if pd.Timestamp(t) not in LIVE_TAPE.bars:
            raise ValueError(f"no stored input for {pd.Timestamp(t)}")

    legs = {(float(k), "PE") for k in tgt["pe_strike"]} | {(float(k), "CE") for k in tgt["ce_strike"]}
    fed = LIVE_TAPE.option_frame(exp, legs, upto)
    spot_map = spot_today.set_index("Date")["Close"]
    candles = OI.candles(exp, legs, upto)

    # Prices from /decide; Upstox close only fills minutes that were not sent.
    parts = []
    for (k, s), f in candles.items():
        mine = fed.loc[(fed["StrikePrice"] == k) & (fed["Option_Type"] == s)].set_index("Datetime")
        f = f.loc[(f["Datetime"] >= open_ts) & f["Datetime"].isin(spot_map.index)].set_index("Datetime")
        idx = mine.index.union(f.index)
        px = mine["Option_Close"].reindex(idx).fillna(f["Option_Close"].reindex(idx))
        oi = f["OpenInterest"].reindex(idx).ffill()
        parts.append(pd.DataFrame({
            "Datetime": idx, "ExpiryDate": exp, "StrikePrice": k, "Option_Type": s,
            "Option_Close": px.to_numpy(dtype=float), "Spot_Close": spot_map.reindex(idx).to_numpy(dtype=float),
            "OpenInterest": oi.to_numpy(dtype=float),
        }))
    today = pd.concat(parts, ignore_index=True)
    today["Datetime"] = pd.to_datetime(today["Datetime"]).astype("datetime64[ns]")
    today = add_tape_greeks(today)
    prior = _prior_eod_tape(td, exp, legs)
    tape = pd.concat([prior, today], ignore_index=True) if not prior.empty else today

    mkt = _prior_market(td)
    vix = pd.concat([mkt["vix"], LIVE_TAPE.vix_frame(upto)], ignore_index=True)
    vix["Datetime"] = pd.to_datetime(vix["Datetime"]).astype("datetime64[ns]")
    spot_today = spot_today.copy()
    spot_today["Date"] = pd.to_datetime(spot_today["Date"]).astype("datetime64[ns]")
    spot = pd.concat([mkt["spot"], spot_today], ignore_index=True)
    with _feature_window(P.FEATURE_END):
        trend = C.build_trend_sr(REPO_DIR, spot=spot, only_days=[td])
    meta = {
        "oi_source": "upstox",
        "n_feed_minutes": int(len(spot_today)),
    }
    return tape, vix, trend, meta


def warm_live_day(td: pd.Timestamp, exp: pd.Timestamp) -> dict[str, Any]:
    """Load prior-session inputs for a live day at /session/prepare."""
    global _VIX
    clear_day_cache()
    _VIX = _lib().load_vix(REPO_DIR)
    td, exp = pd.Timestamp(td).normalize(), pd.Timestamp(exp).normalize()
    mkt = _prior_market(td)
    wr = _day_winrate(td, path=False)
    _day_winrate(td, path=True)
    _prior_eod_tape(td, exp, set())
    last = mkt["spot"]["Date"].max() if not mkt["spot"].empty else pd.NaT
    return {"prior_session": str(last.date()) if pd.notna(last) else None, "n_winrate_rows": int(len(wr))}


def _leg_px(tape: pd.DataFrame, ts: pd.Timestamp, strike: float, side: str) -> float:
    hit = tape.loc[(tape["Datetime"] == ts) & (tape["StrikePrice"] == strike) & (tape["Option_Type"] == side), "Option_Close"]
    return float(hit.iloc[-1]) if len(hit) else float("nan")


def build_path_features(trade, pred_ts: pd.Timestamp, exit_ts: pd.Timestamp, horizon: int) -> dict[str, float]:
    """Path-model row for an open trade at one checkpoint (same layout as the path combine)."""
    C = _lib()
    P = _path_lib()
    entry_ts = pd.Timestamp(trade.entry_ts).floor("min")
    pred_ts, exit_ts = pd.Timestamp(pred_ts), pd.Timestamp(exit_ts)
    td = entry_ts.normalize()
    exp = pd.Timestamp(trade.expiry).normalize()
    pe_k, ce_k = float(trade.pe_strike), float(trade.ce_strike)
    skel = pd.DataFrame([
        {"Datetime": t, "TradeDate": td, "ExpiryDate": exp, "wing_k": int(trade.wing_k),
         "pe_strike": pe_k, "ce_strike": ce_k, "Spot_Close": float(trade.entry_spot),
         "is_nearest_expiry": 1.0, "is_next_nearest_expiry": 0.0}
        for t in (entry_ts, pred_ts)
    ])
    tape, vix, trend, _ = _live_inputs(skel, pred_ts, exp)
    feat = _assemble(skel, tape, vix, trend, _day_winrate(td, path=True)).set_index("Datetime")

    row: dict[str, float] = {}
    for prefix, t in (("entry__", entry_ts), ("pred__", pred_ts)):
        r = feat.loc[t]
        for c in P.BASE_FEATURE_COLS:
            v = r.get(c, np.nan)
            row[prefix + c] = float(v) if pd.notna(v) else float("nan")

    # return_to_pred: MTM at the latest labelled horizon exit <= pred, else at pred.
    eod = td + pd.Timedelta(minutes=C.EOD_MIN)
    marks = [min(entry_ts + pd.Timedelta(minutes=h), eod) for h in (90, 120) + tuple(P.PATH_HORIZONS_MIN)]
    before = [m for m in marks if m <= pred_ts]
    mark_ts = max(before) if before else pred_ts
    today = tape.loc[(tape["Datetime"] >= td) & (pd.to_datetime(tape["ExpiryDate"]).dt.normalize() == exp)]
    pe0, ce0 = float(trade.entry_pe), float(trade.entry_ce)
    ret = P._mtm_return_pct(pe0, ce0, _leg_px(today, mark_ts, pe_k, "PE"), _leg_px(today, mark_ts, ce_k, "CE"))
    row.update({
        "horizon_min": float(horizon),
        "minutes_entry_to_pred": (pred_ts - entry_ts).total_seconds() / 60.0,
        "minutes_pred_to_exit": (exit_ts - pred_ts).total_seconds() / 60.0,
        "minutes_entry_to_exit": (exit_ts - entry_ts).total_seconds() / 60.0,
        "is_eod_horizon": float(exit_ts == eod),
        "return_to_pred_pct": float(ret),
        "y_pos_to_pred": float(ret > P.POS_THRESHOLD) if np.isfinite(ret) else float("nan"),
    })
    return row
