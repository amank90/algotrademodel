"""
Fill STATE spot/VIX/wing rings for minutes between prepare and the current /decide bar.

Live clients normally POST /feed/minute every bar. Historical (and mid-session
restart) can jump to a later datetime; without this gap-fill, 5m/15m option lags
and path/SR features are NaN or wrong → andgate_not_met.
"""
from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
import pandas as pd

from feature_builder import wing_strike
from market_data import MORNING_START, load_spot, load_vix
from option_greeks import processed_path_for_year
from session_state import SessionState

_WING_KS = list(range(0, 11))
_SIDES = ("CE", "PE")


def _minute_of(ts: pd.Timestamp) -> int:
    return int(ts.hour * 60 + ts.minute)


def spot_vix_bars_between(
    trade_date: date,
    *,
    after_ts: pd.Timestamp | None,
    until_ts: pd.Timestamp,
) -> list[dict[str, Any]]:
    """Spot+VIX bars with after_ts < Datetime < until_ts on trade_date (open→until)."""
    until_ts = pd.Timestamp(until_ts).floor("min")
    day = pd.Timestamp(trade_date).normalize()
    spot = load_spot()
    vix = load_vix()
    day_spot = spot.loc[spot["day"] == day].sort_values("Datetime")
    if day_spot.empty:
        return []

    vix_map: dict[pd.Timestamp, float] = {}
    if not vix.empty and "Datetime" in vix.columns:
        vcol = "vix_close" if "vix_close" in vix.columns else "Close"
        day_vix = vix.loc[vix["Datetime"].dt.normalize() == day].copy()
        day_vix["Datetime"] = pd.to_datetime(day_vix["Datetime"]).dt.floor("min")
        for _, r in day_vix.iterrows():
            if pd.notna(r.get(vcol)):
                vix_map[pd.Timestamp(r["Datetime"])] = float(r[vcol])

    after = pd.Timestamp(after_ts).floor("min") if after_ts is not None else None
    out: list[dict[str, Any]] = []
    for _, r in day_spot.iterrows():
        ts = pd.Timestamp(r["Datetime"]).floor("min")
        if _minute_of(ts) < MORNING_START:
            continue
        if ts >= until_ts:
            continue
        if after is not None and ts <= after:
            continue
        vx = vix_map.get(ts, np.nan)
        out.append(
            {
                "datetime": str(ts),
                "spot_close": float(r["Close"]),
                "spot_high": float(r["High"]) if pd.notna(r.get("High")) else float(r["Close"]),
                "spot_low": float(r["Low"]) if pd.notna(r.get("Low")) else float(r["Close"]),
                "vix_close": float(vx) if pd.notna(vx) else None,
            }
        )
    return out


def _load_processed_range(
    *,
    year: int,
    start: pd.Timestamp,
    end: pd.Timestamp,
    expiry: pd.Timestamp,
) -> pd.DataFrame:
    fp = processed_path_for_year(year)
    if not fp.is_file():
        return pd.DataFrame()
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
        "Volume",
        "OpenInterest",
    ]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        )
    except Exception:
        raw = pd.read_parquet(fp, columns=cols)
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw = raw.loc[(raw["Datetime"] >= start) & (raw["Datetime"] < end)]
    if raw.empty:
        return raw
    raw = raw.copy()
    raw["Datetime"] = pd.to_datetime(raw["Datetime"]).dt.floor("min")
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"])
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    exp = pd.Timestamp(expiry).normalize()
    return raw.loc[raw["ExpiryDate"].dt.normalize() == exp]


def _row_to_wing(row: pd.Series, *, side: str, wing_k: int) -> dict[str, Any]:
    delta = float(row["Delta"]) if pd.notna(row["Delta"]) else float("nan")
    return {
        "side": side,
        "wing_k": int(wing_k),
        "strike": float(row["StrikePrice"]),
        "option_close": float(row["Option_Close"])
        if pd.notna(row["Option_Close"])
        else float("nan"),
        "oi": float(row["OpenInterest"]) if pd.notna(row.get("OpenInterest")) else 0.0,
        "volume": float(row["Volume"]) if pd.notna(row.get("Volume")) else 0.0,
        "iv": float(row["IV"]) if pd.notna(row["IV"]) else float("nan"),
        "delta": delta,
        "abs_delta": abs(delta) if np.isfinite(delta) else float("nan"),
        "vega": float(row["Vega"]) if pd.notna(row["Vega"]) else float("nan"),
        "gamma": float(row["Gamma"]) if pd.notna(row["Gamma"]) else float("nan"),
        "greek_source": "processed",
    }


def wings_from_processed_minute(
    df_min: pd.DataFrame,
    *,
    spot_close: float,
    anchor_wings: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """
    Wings at one PROCESSED minute.

    If anchor_wings is set (decide-bar CE/PE 0..10), look up those **fixed strikes**
    so lag features track the same contract as training — not a drifting ATM wing_k.
    """
    if df_min.empty:
        return []
    wings: list[dict[str, Any]] = []
    if anchor_wings:
        for w in anchor_wings:
            side = str(w["side"]).upper()
            wing_k = int(w["wing_k"])
            strike = float(w["strike"])
            hit = df_min.loc[
                (df_min["CE_PE"] == side) & (df_min["StrikePrice"].astype(float) == strike)
            ]
            if hit.empty:
                continue
            wings.append(_row_to_wing(hit.iloc[0], side=side, wing_k=wing_k))
        return wings

    for side in _SIDES:
        sub = df_min.loc[df_min["CE_PE"] == side]
        if sub.empty:
            continue
        strike_map = {float(r["StrikePrice"]): r for _, r in sub.iterrows()}
        for k in _WING_KS:
            strike = wing_strike(float(spot_close), side, k)
            row = strike_map.get(float(strike))
            if row is None:
                strikes = np.array(list(strike_map.keys()), dtype=float)
                if len(strikes) == 0:
                    continue
                strike = float(strikes[np.argmin(np.abs(strikes - float(strike)))])
                row = strike_map[strike]
            wings.append(_row_to_wing(row, side=side, wing_k=k))
    return wings


def _refresh_prior_eod_fixed_strikes(
    state: SessionState,
    *,
    until_ts: pd.Timestamp,
    expiry: pd.Timestamp,
    anchor_wings: list[dict[str, Any]],
) -> None:
    """Overwrite prior_eod_wing with fixed-strike greeks at prior session 15:15 (combine parity)."""
    from market_data import compute_priors, load_spot
    from option_greeks import lookup_processed_greeks

    td = state.trade_date or until_ts.date()
    try:
        priors = compute_priors(td)
        prior_spot = float(priors.get("prior_eod_spot", np.nan))
        prior_vix = float(priors.get("prior_eod_vix", np.nan))
    except Exception:
        prior_spot = float(state.prior_eod_spot)
        prior_vix = float(state.prior_eod_vix)

    spot = load_spot()
    prior_days = spot.loc[spot["Datetime"] < pd.Timestamp(td), "day"].unique()
    if len(prior_days) == 0:
        return
    prior_day = pd.Timestamp(sorted(prior_days)[-1]).date()
    prior_ts = pd.Timestamp.combine(prior_day, pd.Timestamp("15:15").time())

    for w in anchor_wings:
        side = str(w["side"]).upper()
        wing_k = int(w["wing_k"])
        strike = float(w["strike"])
        g = lookup_processed_greeks(
            datetime=prior_ts, expiry=expiry, strike=strike, side=side
        )
        if g is None:
            continue
        opt = g.get("option_close_processed", np.nan)
        credit = (
            float(opt) / prior_spot
            if np.isfinite(opt) and np.isfinite(prior_spot) and prior_spot > 0
            else float("nan")
        )
        state.prior_eod_wing[(side, wing_k)] = {
            "iv": float(g["iv"]),
            "abs_delta": float(g["abs_delta"]),
            "vega": float(g["vega"]),
            "gamma": float(g["gamma"]),
            "credit_pct_spot": credit,
            "vix_close": prior_vix if np.isfinite(prior_vix) else float("nan"),
            "spot": prior_spot if np.isfinite(prior_spot) else float("nan"),
        }


def _wing_hist_last_ts(state: SessionState) -> pd.Timestamp | None:
    last = None
    for hist in state.wing_hist.values():
        if not hist:
            continue
        t = hist[-1].ts
        if last is None or t > last:
            last = t
    return last


def hydrate_state_gap_to(
    state: SessionState,
    *,
    until_ts: pd.Timestamp,
    expiry: str | date | None = None,
    include_wings: bool = True,
    wing_lookback_min: int = 45,
    anchor_wings: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    Replay missing spot/VIX (+ optional PROCESSED wings) into STATE for
    minutes before until_ts. Does not ingest until_ts itself (caller body owns that bar).

    Wing history is backfilled for up to wing_lookback_min before until_ts so
    early feed bars (e.g. 09:49) still get 5m/15m option lags from morning tape.
    When anchor_wings is provided, lag series use those fixed strikes (BT parity).
    """
    until_ts = pd.Timestamp(until_ts).floor("min")
    td = state.trade_date or until_ts.date()
    exp = pd.Timestamp(expiry or state.expiry or td).normalize()

    after = state.spot_bars[-1].ts if state.spot_bars else None
    bars = spot_vix_bars_between(td, after_ts=after, until_ts=until_ts)

    # Fixed-strike backfill replaces any ATM-drifted wing ring for this decide
    if include_wings and anchor_wings:
        state.wing_hist.clear()

    wing_by_ts: dict[pd.Timestamp, list[dict[str, Any]]] = {}
    n_wings = 0
    if include_wings:
        day_open = pd.Timestamp.combine(td, pd.Timestamp("09:15").time())
        # Fixed-strike decide path needs 09:16 (+ prior EOD) like combine attach_horizon.
        # Continuous ATM feed only needs short lag lookback.
        if anchor_wings:
            wing_start = day_open
        else:
            lookback_start = until_ts - pd.Timedelta(minutes=int(wing_lookback_min))
            wing_start = max(lookback_start, day_open)
            wing_after = _wing_hist_last_ts(state)
            if wing_after is not None:
                wing_start = max(wing_start, wing_after + pd.Timedelta(minutes=1))
        if wing_start < until_ts:
            pdf = _load_processed_range(
                year=int(until_ts.year), start=wing_start, end=until_ts, expiry=exp
            )
            if not pdf.empty:
                for ts, g in pdf.groupby("Datetime", sort=True):
                    ts = pd.Timestamp(ts).floor("min")
                    if ts >= until_ts:
                        continue
                    spot_px = (
                        float(g["Spot_Close"].iloc[0])
                        if pd.notna(g["Spot_Close"].iloc[0])
                        else np.nan
                    )
                    if not np.isfinite(spot_px) and not anchor_wings:
                        continue
                    ww = wings_from_processed_minute(
                        g,
                        spot_close=float(spot_px) if np.isfinite(spot_px) else 0.0,
                        anchor_wings=anchor_wings,
                    )
                    if ww:
                        wing_by_ts[ts] = ww

        if anchor_wings:
            _refresh_prior_eod_fixed_strikes(state, until_ts=until_ts, expiry=exp, anchor_wings=anchor_wings)

    # Apply spot gap first (path/SR), attaching wings when present
    for b in bars:
        ts = pd.Timestamp(b["datetime"]).floor("min")
        state.update_spot_vix(
            ts,
            spot_close=float(b["spot_close"]),
            spot_high=b.get("spot_high"),
            spot_low=b.get("spot_low"),
            vix_close=b.get("vix_close"),
        )
        ww = wing_by_ts.pop(ts, None)
        if ww:
            state.update_wings(ts, ww)
            n_wings += 1

    # Morning / lookback wing minutes that did not need a new spot bar
    for ts in sorted(wing_by_ts.keys()):
        state.update_wings(ts, wing_by_ts[ts])
        n_wings += 1

    return {
        "n_spot_bars_added": len(bars),
        "n_wing_minutes": n_wings,
        "after_ts": str(after) if after is not None else None,
        "until_ts": str(until_ts),
        "first_added": bars[0]["datetime"] if bars else None,
        "last_added": bars[-1]["datetime"] if bars else None,
    }
