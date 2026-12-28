"""Build live session rings from the minutes /decide has stored today."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from feature_builder import build_candidate_features
from live_tape import LIVE_TAPE
from option_greeks import _load_processed_minute, clear_processed_minute_cache, compute_greeks_row
from session_state import SessionState, WingSnap

_LAGS = (5, 15, 30)
_METRICS = (
    ("vix_close", "vix"),
    ("iv", "iv"),
    ("abs_delta", "abs_delta"),
    ("vega", "vega"),
    ("gamma", "gamma"),
    ("credit_pct_spot", "credit_pct"),
)

# (ts, expiry, strike, side) -> (option_close, spot, greeks)
_GREEKS: dict[tuple, tuple[float, float, dict[str, float]]] = {}
# (trade_date, expiry) -> {(side, strike): prior EOD snap}
_PRIOR: dict[tuple, dict[tuple[str, float], dict[str, float]]] = {}


def _push(state: SessionState, ts: pd.Timestamp, bar: dict[str, float]) -> None:
    vix = bar["vix"]
    state.update_spot_vix(
        ts,
        spot_close=bar["close"],
        spot_high=bar["high"],
        spot_low=bar["low"],
        vix_close=vix if np.isfinite(vix) else None,
    )


def sync_spot(state: SessionState, upto: pd.Timestamp | None = None) -> None:
    """Bring STATE spot/VIX rings in line with the stored minutes up to ``upto``."""
    bars = LIVE_TAPE.bars_until(upto)
    last = state.spot_bars[-1] if state.spot_bars else None
    if last is not None:
        stored = LIVE_TAPE.bars.get(last.ts)
        same = (
            stored is not None
            and (upto is None or last.ts <= upto)
            and stored["close"] == last.close
            and stored["high"] == last.high
            and stored["low"] == last.low
            and state.vix_by_min.get(last.ts, -1.0) == (stored["vix"] if np.isfinite(stored["vix"]) else -1.0)
        )
        n_before = sum(1 for ts, _ in bars if ts <= last.ts)
        if same and n_before == len(state.spot_bars):
            for ts, bar in bars:
                if ts > last.ts:
                    _push(state, ts, bar)
            return
    state.reset_rings()
    for ts, bar in bars:
        _push(state, ts, bar)


def start_day(state: SessionState) -> None:
    _GREEKS.clear()
    _PRIOR.clear()
    clear_processed_minute_cache()
    state.reset_rings()
    sync_spot(state)


def _greeks(ts: pd.Timestamp, exp: pd.Timestamp, strike: float, side: str, px: float) -> dict[str, float]:
    spot = LIVE_TAPE.bars[ts]["close"]
    key = (ts, exp, strike, side)
    hit = _GREEKS.get(key)
    if hit is not None and hit[0] == px and hit[1] == spot:
        return hit[2]
    g = compute_greeks_row(option_close=px, spot_close=spot, strike=strike, side=side, datetime=ts, expiry=exp)
    _GREEKS[key] = (px, spot, g)
    return g


def _prior_ts(state: SessionState) -> pd.Timestamp:
    from market_data import _prior_session_day

    return _prior_session_day(state.trade_date) + pd.Timedelta(hours=15, minutes=15)


def _prior_eod(state: SessionState, exp: pd.Timestamp) -> dict[tuple[str, float], dict[str, float]]:
    key = (state.trade_date, exp)
    if key in _PRIOR:
        return _PRIOR[key]
    out: dict[tuple[str, float], dict[str, float]] = {}
    try:
        ts = _prior_ts(state)
        df = _load_processed_minute(int(ts.year), str(ts))
        if not df.empty:
            df = df.loc[(df["ExpiryDate"].dt.normalize() == exp) & (df["Option_Close"] > 0)]
            vix = float(state.prior_eod_vix)
            for r in df.itertuples():
                spot = float(r.Spot_Close)
                out[(str(r.CE_PE).upper(), float(r.StrikePrice))] = {
                    "iv": float(r.IV),
                    "abs_delta": abs(float(r.Delta)),
                    "vega": float(r.Vega),
                    "gamma": float(r.Gamma),
                    "credit_pct_spot": float(r.Option_Close) / spot,
                    "vix_close": vix,
                    "spot": spot,
                }
    except Exception:
        out = {}
    _PRIOR[key] = out
    return out


def warm_prior_eod(state: SessionState) -> int:
    return len(_prior_eod(state, pd.Timestamp(state.expiry).normalize()))


def _upstox_at(exp: pd.Timestamp, wanted: dict[tuple[float, str], list[pd.Timestamp]], now) -> dict[tuple, float]:
    """Exact-minute closes from Upstox for prices /decide never received."""
    if not wanted:
        return {}
    from upstox_price import PRICE

    got = PRICE.series(exp, {leg: max(ts) for leg, ts in wanted.items()}, now=now)
    out = {}
    for leg, stamps in wanted.items():
        by_ts = dict(got.get(leg, ()))
        for t in stamps:
            px = by_ts.get(t)
            if px is not None and np.isfinite(px) and px > 0:
                out[(t, *leg)] = float(px)
    return out


def _prior_from_upstox(state: SessionState, exp: pd.Timestamp, legs) -> dict[tuple[str, float], dict[str, float]]:
    """Prior-session 15:15 snaps from Upstox when PROCESSED has none for this expiry."""
    ts = _prior_ts(state)
    spot, vix = float(state.prior_eod_spot), float(state.prior_eod_vix)
    out = {}
    for (_, strike, side), px in _upstox_at(exp, {leg: [ts] for leg in legs}, ts).items():
        g = compute_greeks_row(option_close=px, spot_close=spot, strike=strike, side=side, datetime=ts, expiry=exp)
        out[(side, strike)] = {
            **{m: g[m] for m in ("iv", "abs_delta", "vega", "gamma")},
            "credit_pct_spot": px / spot,
            "vix_close": vix,
            "spot": spot,
        }
    return out


def _level(ts: pd.Timestamp, exp: pd.Timestamp, strike: float, side: str, px: float) -> dict[str, float]:
    bar = LIVE_TAPE.bars[ts]
    g = _greeks(ts, exp, strike, side, px)
    return {
        **{m: g[m] for m in ("iv", "abs_delta", "vega", "gamma")},
        "credit_pct_spot": px / bar["close"],
        "vix_close": bar["vix"],
        "spot": bar["close"],
    }


def price_at(ts: pd.Timestamp, expiry, strike: float, side: str) -> float:
    """Close of this strike at exactly ``ts``: stored minute, else Upstox."""
    exp = pd.Timestamp(expiry).normalize()
    px = LIVE_TAPE.option_at(ts, exp, strike, side)
    if np.isfinite(px):
        return px
    leg = (float(strike), str(side).upper())
    return _upstox_at(exp, {leg: [ts]}, ts).get((ts, *leg), float("nan"))


def build_features(state: SessionState, ts: pd.Timestamp, expiry: str, wings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Candidate features at ``ts``, with deltas against the same strike at exact earlier minutes."""
    exp = pd.Timestamp(expiry).normalize()
    tags = {f"{m}m": ts - pd.Timedelta(minutes=m) for m in _LAGS}
    tags["0916"] = ts.normalize() + pd.Timedelta(hours=9, minutes=16)

    prices: dict[tuple, float] = {}
    wanted: dict[tuple[float, str], list[pd.Timestamp]] = {}
    for w in wings:
        leg = (float(w["strike"]), w["side"])
        for t in set(tags.values()):
            if t not in LIVE_TAPE.bars:
                continue
            px = LIVE_TAPE.option_at(t, exp, *leg)
            if np.isfinite(px):
                prices[(t, *leg)] = px
            else:
                wanted.setdefault(leg, []).append(t)
    prices.update(_upstox_at(exp, wanted, ts))

    prior = _prior_eod(state, exp)
    if not prior:
        prior = _prior_from_upstox(state, exp, [(float(w["strike"]), w["side"]) for w in wings])

    state.wing_hist = {}
    deltas: dict[tuple[str, int], dict[str, float]] = {}
    for w in wings:
        side, k, strike, px = w["side"], int(w["wing_k"]), float(w["strike"]), float(w["option_close"])
        now = _level(ts, exp, strike, side, px)
        state.wing_hist[(side, k)] = [
            WingSnap(
                ts=ts, side=side, wing_k=k, strike=strike, option_close=px,
                iv=now["iv"], abs_delta=now["abs_delta"], vega=now["vega"], gamma=now["gamma"],
            )
        ]
        bases = {}
        for tag, t in tags.items():
            old = prices.get((t, strike, side))
            bases[tag] = _level(t, exp, strike, side, old) if old is not None else {}
        bases["prior_eod"] = prior.get((side, strike), {})
        d: dict[str, float] = {}
        for tag, base in bases.items():
            for m, name in _METRICS:
                d[f"d_{name}_{tag}"] = float(now[m] - base.get(m, np.nan))
            d[f"d_spot_pct_{tag}"] = float((now["spot"] / base.get("spot", np.nan) - 1.0) * 100.0)
        d["vega_chg_15m"] = d["d_vega_15m"]
        d["gamma_chg_15m"] = d["d_gamma_15m"]
        deltas[(side, k)] = d

    rows = build_candidate_features(state, ts, expiry=expiry, input_wings=wings)
    for r in rows:
        r.update(deltas[(r["side"], int(r["wing_k"]))])
    return rows


