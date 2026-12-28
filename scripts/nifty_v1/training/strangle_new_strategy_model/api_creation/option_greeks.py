"""Black–Scholes IV / Greeks for one-leg API (same formulas as process_nifty_option_data).

Wing inputs on the wire are raw-style (strike / price only). This module fills
IV, delta, gamma, vega either from NIFTY_OPTION_PROCESSED_* (historical) or by
computing on the fly (live / missing rows).
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from config import REPO_DIR

RISK_FREE_RATE = 0.10
NSE_EXPIRY_HOUR = 15
NSE_EXPIRY_MINUTE = 30
IV_MAX_ITER = 25
IV_TOL = 1e-6

PROCESSED_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"

# Client must not drive greeks — always overwrite these keys.
_GREEK_KEYS = ("iv", "delta", "abs_delta", "vega", "gamma", "theta")


def _expiry_ts(expiry: pd.Timestamp | str | Any) -> pd.Timestamp:
    d = pd.Timestamp(expiry).normalize()
    return d + pd.Timedelta(hours=NSE_EXPIRY_HOUR, minutes=NSE_EXPIRY_MINUTE)


def _tte_years(now: pd.Timestamp, expiry: pd.Timestamp | str | Any) -> float:
    tte_seconds = (_expiry_ts(expiry) - pd.Timestamp(now)).total_seconds()
    min_t = 60.0 / (365.25 * 24.0 * 3600.0)
    return float(max(tte_seconds / (365.25 * 24.0 * 3600.0), min_t))


def _bs_d1_d2(S, K, t, r, sigma):
    sqrt_t = np.sqrt(t)
    vol_sqrt_t = sigma * sqrt_t
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * t) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return d1, d2, sqrt_t


def _bs_price(S, K, t, r, sigma, is_call: np.ndarray) -> np.ndarray:
    d1, d2, _ = _bs_d1_d2(S, K, t, r, sigma)
    disc = np.exp(-r * t)
    call = S * norm.cdf(d1) - K * disc * norm.cdf(d2)
    put = K * disc * norm.cdf(-d2) - S * norm.cdf(-d1)
    return np.where(is_call, call, put)


def _bs_vega(S, K, t, r, sigma) -> np.ndarray:
    d1, _, _ = _bs_d1_d2(S, K, t, r, sigma)
    return S * norm.pdf(d1) * np.sqrt(t)


def _bs_greeks(S, K, t, r, sigma, is_call: np.ndarray):
    d1, d2, sqrt_t = _bs_d1_d2(S, K, t, r, sigma)
    disc = np.exp(-r * t)
    pdf_d1 = norm.pdf(d1)
    delta = np.where(is_call, norm.cdf(d1), norm.cdf(d1) - 1.0)
    gamma = pdf_d1 / (S * sigma * sqrt_t)
    vega = S * pdf_d1 * sqrt_t
    theta_call = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) - r * K * disc * norm.cdf(d2)
    theta_put = -(S * pdf_d1 * sigma) / (2.0 * sqrt_t) + r * K * disc * norm.cdf(-d2)
    theta = np.where(is_call, theta_call, theta_put)
    return delta, gamma, theta, vega


def _implied_volatility(price, S, K, t, r, is_call: np.ndarray) -> np.ndarray:
    sigma = np.full_like(price, 0.2, dtype=float)
    for _ in range(IV_MAX_ITER):
        model = _bs_price(S, K, t, r, sigma, is_call)
        diff = model - price
        if np.max(np.abs(diff)) < IV_TOL:
            break
        vega = _bs_vega(S, K, t, r, sigma)
        vega = np.where(vega < 1e-12, 1e-12, vega)
        sigma = sigma - diff / vega
        sigma = np.clip(sigma, 1e-6, 5.0)
    return sigma


def compute_greeks_row(
    *,
    option_close: float,
    spot_close: float,
    strike: float,
    side: str,
    datetime: pd.Timestamp | str,
    expiry: pd.Timestamp | str,
) -> dict[str, float]:
    """Single-leg BS IV + greeks (matches process_nifty_option_data notebook)."""
    price = float(option_close)
    S = float(spot_close)
    K = float(strike)
    t = _tte_years(datetime, expiry)
    r = float(RISK_FREE_RATE)
    is_call = np.array([str(side).upper() == "CE"], dtype=bool)
    if not (np.isfinite(price) and np.isfinite(S) and np.isfinite(K) and price > 0 and S > 0 and K > 0):
        return {
            "iv": float("nan"),
            "delta": float("nan"),
            "abs_delta": float("nan"),
            "gamma": float("nan"),
            "vega": float("nan"),
            "theta": float("nan"),
            "source": "compute_invalid",
        }
    iv = float(
        _implied_volatility(
            np.array([price]), np.array([S]), np.array([K]), np.array([t]), np.array([r]), is_call
        )[0]
    )
    d, g, th, v = _bs_greeks(
        np.array([S]), np.array([K]), np.array([t]), np.array([r]), np.array([iv]), is_call
    )
    delta = float(d[0])
    return {
        "iv": iv,
        "delta": delta,
        "abs_delta": abs(delta),
        "gamma": float(g[0]),
        "vega": float(v[0]),
        "theta": float(th[0]),
        "source": "compute",
    }


def add_tape_greeks(tape: pd.DataFrame) -> pd.DataFrame:
    """Fill TimeToExpiry / IV / Delta / Gamma / Vega on an option tape (PROCESSED layout)."""
    out = tape.copy()
    exp_ts = pd.to_datetime(out["ExpiryDate"]).dt.normalize() + pd.Timedelta(
        hours=NSE_EXPIRY_HOUR, minutes=NSE_EXPIRY_MINUTE
    )
    year_s = 365.25 * 24.0 * 3600.0
    tte = (exp_ts - pd.to_datetime(out["Datetime"])).dt.total_seconds().to_numpy()
    t = np.maximum(tte / year_s, 60.0 / year_s)
    out["TimeToExpiry"] = t
    S = out["Spot_Close"].to_numpy(dtype=float)
    K = out["StrikePrice"].to_numpy(dtype=float)
    price = out["Option_Close"].to_numpy(dtype=float)
    r = np.full(len(out), RISK_FREE_RATE, dtype=float)
    is_call = out["Option_Type"].astype(str).str.upper().eq("CE").to_numpy()
    ok = np.isfinite(price) & np.isfinite(S) & np.isfinite(K) & (price > 0) & (S > 0) & (K > 0)
    cols = {c: np.full(len(out), np.nan) for c in ("IV", "Delta", "Gamma", "Vega")}
    if ok.any():
        iv = _implied_volatility(price[ok], S[ok], K[ok], t[ok], r[ok], is_call[ok])
        d, g, _, v = _bs_greeks(S[ok], K[ok], t[ok], r[ok], iv, is_call[ok])
        cols["IV"][ok], cols["Delta"][ok], cols["Gamma"][ok], cols["Vega"][ok] = iv, d, g, v
    for c, arr in cols.items():
        out[c] = arr
    return out


def processed_path_for_year(year: int) -> Path:
    return PROCESSED_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


@lru_cache(maxsize=8)
def _load_processed_minute(year: int, minute_iso: str) -> pd.DataFrame:
    """Cache one minute of PROCESSED options for a calendar year file."""
    fp = processed_path_for_year(year)
    if not fp.is_file():
        return pd.DataFrame()
    ts = pd.Timestamp(minute_iso)
    start = ts
    end = ts + pd.Timedelta(minutes=1)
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
        "Theta",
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
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"])
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    return raw


def lookup_processed_greeks(
    *,
    datetime: pd.Timestamp | str,
    expiry: pd.Timestamp | str,
    strike: float,
    side: str,
) -> dict[str, float] | None:
    ts = pd.Timestamp(datetime).floor("min")
    exp = pd.Timestamp(expiry).normalize()
    df = _load_processed_minute(int(ts.year), str(ts))
    if df.empty:
        return None
    side_u = str(side).upper()
    hit = df.loc[
        (df["ExpiryDate"].dt.normalize() == exp)
        & (df["StrikePrice"].astype(float) == float(strike))
        & (df["CE_PE"] == side_u)
    ]
    if hit.empty:
        return None
    row = hit.iloc[0]
    delta = float(row["Delta"])
    return {
        "iv": float(row["IV"]),
        "delta": delta,
        "abs_delta": abs(delta),
        "gamma": float(row["Gamma"]),
        "vega": float(row["Vega"]),
        "theta": float(row["Theta"]) if "Theta" in row.index and pd.notna(row["Theta"]) else float("nan"),
        "source": "processed",
        "option_close_processed": float(row["Option_Close"])
        if pd.notna(row["Option_Close"])
        else float("nan"),
        "spot_close_processed": float(row["Spot_Close"])
        if pd.notna(row["Spot_Close"])
        else float("nan"),
    }


def strip_client_greeks(wing: dict[str, Any]) -> dict[str, Any]:
    out = dict(wing)
    for k in _GREEK_KEYS:
        out.pop(k, None)
    return out


def enrich_wings_with_greeks(
    wings: list[dict[str, Any]],
    *,
    datetime: pd.Timestamp | str,
    expiry: pd.Timestamp | str,
    spot_close: float,
    prefer_processed: bool = True,
) -> list[dict[str, Any]]:
    """
    Fill IV/greeks on raw-style wings.

    prefer_processed=True (historical): try NIFTY_OPTION_PROCESSED first, else compute.
    prefer_processed=False (live_hybrid): always compute from spot + option_close.
    """
    out: list[dict[str, Any]] = []
    for w in wings:
        base = strip_client_greeks(w)
        side = str(base.get("side", "")).upper()
        strike = float(base["strike"])
        px = float(base["option_close"])
        greeks = None
        if prefer_processed:
            greeks = lookup_processed_greeks(
                datetime=datetime, expiry=expiry, strike=strike, side=side
            )
        if greeks is None:
            greeks = compute_greeks_row(
                option_close=px,
                spot_close=float(spot_close),
                strike=strike,
                side=side,
                datetime=datetime,
                expiry=expiry,
            )
        base["iv"] = float(greeks["iv"])
        base["delta"] = float(greeks["delta"])
        base["abs_delta"] = float(greeks["abs_delta"])
        base["vega"] = float(greeks["vega"])
        base["gamma"] = float(greeks["gamma"])
        if "theta" in greeks:
            base["theta"] = float(greeks["theta"])
        base["greek_source"] = greeks.get("source", "unknown")
        out.append(base)
    return out


def clear_processed_minute_cache() -> None:
    _load_processed_minute.cache_clear()


# Client must not drive pair greeks on strangle candidates.
_PAIR_GREEK_KEYS = (
    "pe_IV",
    "ce_IV",
    "pair_iv_mean",
    "abs_delta_sum",
    "pe_Vega",
    "ce_Vega",
    "pe_Gamma",
    "ce_Gamma",
    "pe_Delta",
    "ce_Delta",
    "iv",
    "delta",
    "abs_delta",
    "vega",
    "gamma",
    "theta",
)


def strip_pair_client_greeks(cand: dict[str, Any]) -> dict[str, Any]:
    out = dict(cand)
    for k in _PAIR_GREEK_KEYS:
        out.pop(k, None)
    return out


def enrich_strangle_candidate(
    cand: dict[str, Any],
    *,
    datetime: pd.Timestamp | str,
    expiry: pd.Timestamp | str | None = None,
    spot_close: float | None = None,
    prefer_processed: bool = True,
) -> dict[str, Any]:
    """
    Fill pe/ce IV + greeks on a raw strangle candidate.

    Required raw fields: pe_strike, ce_strike, pe_close, ce_close.
    """
    row = strip_pair_client_greeks(cand)
    exp = expiry or row.get("expiry") or row.get("ExpiryDate")
    if exp is None:
        raise KeyError("expiry required to enrich strangle candidate greeks")
    spot = float(spot_close if spot_close is not None else row.get("spot_close") or np.nan)
    pe_strike = float(row["pe_strike"])
    ce_strike = float(row["ce_strike"])
    pe_close = float(row.get("pe_close") if row.get("pe_close") is not None else row.get("pe_option_close"))
    ce_close = float(row.get("ce_close") if row.get("ce_close") is not None else row.get("ce_option_close"))
    if not np.isfinite(spot):
        # try PROCESSED spot from PE leg
        g0 = lookup_processed_greeks(
            datetime=datetime, expiry=exp, strike=pe_strike, side="PE"
        )
        if g0 and np.isfinite(g0.get("spot_close_processed", float("nan"))):
            spot = float(g0["spot_close_processed"])
    if not np.isfinite(spot):
        raise KeyError("spot_close required to enrich strangle candidate greeks")

    pe = None
    ce = None
    if prefer_processed:
        pe = lookup_processed_greeks(
            datetime=datetime, expiry=exp, strike=pe_strike, side="PE"
        )
        ce = lookup_processed_greeks(
            datetime=datetime, expiry=exp, strike=ce_strike, side="CE"
        )
    if pe is None:
        pe = compute_greeks_row(
            option_close=pe_close,
            spot_close=spot,
            strike=pe_strike,
            side="PE",
            datetime=datetime,
            expiry=exp,
        )
    if ce is None:
        ce = compute_greeks_row(
            option_close=ce_close,
            spot_close=spot,
            strike=ce_strike,
            side="CE",
            datetime=datetime,
            expiry=exp,
        )

    row["pe_close"] = pe_close
    row["ce_close"] = ce_close
    row["pe_strike"] = pe_strike
    row["ce_strike"] = ce_strike
    row["spot_close"] = spot
    row["expiry"] = str(pd.Timestamp(exp).date())
    row["pe_IV"] = float(pe["iv"])
    row["ce_IV"] = float(ce["iv"])
    row["pair_iv_mean"] = float(np.nanmean([pe["iv"], ce["iv"]]))
    row["abs_delta_sum"] = float(abs(pe["delta"]) + abs(ce["delta"]))
    row["pe_Vega"] = float(pe["vega"])
    row["ce_Vega"] = float(ce["vega"])
    row["pe_Gamma"] = float(pe["gamma"])
    row["ce_Gamma"] = float(ce["gamma"])
    row["pair_credit_pct_spot"] = float((pe_close + ce_close) / spot) if spot > 0 else float("nan")
    row["greek_source"] = f"{pe.get('source','?')}+{ce.get('source','?')}"
    return row


def enrich_strangle_candidates(
    candidates: list[dict[str, Any]],
    *,
    datetime: pd.Timestamp | str,
    expiry: pd.Timestamp | str | None = None,
    spot_close: float | None = None,
    prefer_processed: bool = True,
) -> list[dict[str, Any]]:
    return [
        enrich_strangle_candidate(
            c,
            datetime=datetime,
            expiry=expiry,
            spot_close=spot_close,
            prefer_processed=prefer_processed,
        )
        for c in candidates
    ]
