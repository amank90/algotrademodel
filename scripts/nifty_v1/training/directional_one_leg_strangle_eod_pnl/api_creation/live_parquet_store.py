"""
Append live 1m market data to parquet for weekly training.

Layout under LIVE_PARQUET_DIR (see config):
  spot/days/YYYY-MM-DD.parquet          # fast per-day writes
  vix/days/YYYY-MM-DD.parquet
  options/YYYY/days/YYYY-MM-DD.parquet  # year + day
  spot/NIFTY_SPOT_1m.parquet            # compacted single file (weekly job)
  vix/INDIA_VIX_1m.parquet              # compacted single file
  options/NIFTY_OPTION_1m_YYYY.parquet  # compacted year file

Schemas align with historical raw/processed loaders where possible.
"""
from __future__ import annotations

import threading
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import LIVE_PARQUET_DIR, REPO_DIR, STRATEGY


_lock = threading.Lock()


def _day_paths(trade_date: date) -> dict[str, Path]:
    root = Path(LIVE_PARQUET_DIR)
    y = trade_date.year
    d = trade_date.isoformat()
    return {
        "spot_day": root / "spot" / "days" / f"{d}.parquet",
        "vix_day": root / "vix" / "days" / f"{d}.parquet",
        "opt_day": root / "options" / str(y) / "days" / f"{d}.parquet",
        "spot_all": root / "spot" / "NIFTY_SPOT_1m.parquet",
        "vix_all": root / "vix" / "INDIA_VIX_1m.parquet",
        "opt_year": root / "options" / f"NIFTY_OPTION_1m_{y}.parquet",
    }


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _upsert_day_frame(path: Path, new_df: pd.DataFrame, ts_col: str) -> pd.DataFrame:
    new_df = new_df.copy()
    new_df[ts_col] = pd.to_datetime(new_df[ts_col])
    if path.is_file():
        old = pd.read_parquet(path)
        old[ts_col] = pd.to_datetime(old[ts_col])
        # drop overlapping timestamps from old, then concat
        keys = set(new_df[ts_col].tolist())
        if "StrikePrice" in new_df.columns and "CE_PE" in new_df.columns:
            # option rows: key on Datetime+Expiry+Strike+CE_PE
            def _k(df: pd.DataFrame) -> pd.Series:
                return (
                    df[ts_col].astype(str)
                    + "|"
                    + pd.to_datetime(df["ExpiryDate"]).dt.strftime("%Y-%m-%d")
                    + "|"
                    + df["StrikePrice"].astype(str)
                    + "|"
                    + df["CE_PE"].astype(str)
                )

            new_keys = set(_k(new_df))
            old = old.loc[~_k(old).isin(new_keys)]
        else:
            old = old.loc[~old[ts_col].isin(keys)]
        out = pd.concat([old, new_df], ignore_index=True)
    else:
        out = new_df
    out = out.sort_values(ts_col).reset_index(drop=True)
    _atomic_write_parquet(out, path)
    return out


def _spot_row(ts: pd.Timestamp, spot_close: float, spot_high: float, spot_low: float) -> pd.DataFrame:
    # Historical NIFTY_SPOT.csv uses Date, Open, High, Low, Close
    return pd.DataFrame(
        [
            {
                "Date": pd.Timestamp(ts),
                "Open": float(spot_close),
                "High": float(spot_high),
                "Low": float(spot_low),
                "Close": float(spot_close),
            }
        ]
    )


def _vix_row(ts: pd.Timestamp, vix_close: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "Datetime": pd.Timestamp(ts),
                "Open": float(vix_close),
                "High": float(vix_close),
                "Low": float(vix_close),
                "Close": float(vix_close),
                "Volume": 0,
            }
        ]
    )


def _option_rows(
    ts: pd.Timestamp,
    *,
    expiry: str,
    spot_close: float,
    wings: list[dict[str, Any]],
) -> pd.DataFrame:
    step = float(STRATEGY.get("strike_step", 50.0))
    atm = round(float(spot_close) / step) * step
    exp = pd.Timestamp(expiry).normalize()
    tte = (exp.date() - ts.date()).days
    rows = []
    for w in wings or []:
        side = str(w.get("side", "")).upper()
        if side not in ("CE", "PE"):
            continue
        strike = float(w["strike"])
        oc = float(w.get("option_close", np.nan))
        delta = w.get("abs_delta")
        # processed uses signed-ish abs already as abs_delta; store as Delta magnitude with sign by side
        if delta is not None and np.isfinite(float(delta)):
            dlt = float(delta) if side == "CE" else -float(delta)
        else:
            dlt = np.nan
        rows.append(
            {
                "Datetime": pd.Timestamp(ts),
                "ExpiryDate": exp,
                "StrikePrice": strike,
                "CE_PE": side,
                "date": ts.date().isoformat(),
                "Option_Close": oc,
                "Spot_Close": float(spot_close),
                "Spot_Close_Rounded": float(atm),
                "Volume": float(w.get("volume", np.nan)),
                "OpenInterest": float(w.get("oi", np.nan)),
                "TimeToExpiry": float(tte),
                "IV": float(w["iv"]) if w.get("iv") is not None else np.nan,
                "Delta": dlt,
                "Gamma": float(w["gamma"]) if w.get("gamma") is not None else np.nan,
                "Theta": np.nan,
                "Vega": float(w["vega"]) if w.get("vega") is not None else np.nan,
                # raw-compatible aliases
                "Open": oc,
                "High": oc,
                "Low": oc,
                "Close": oc,
            }
        )
    return pd.DataFrame(rows)


def append_minute(
    *,
    datetime: str | pd.Timestamp,
    expiry: str,
    spot_close: float,
    vix_close: float,
    wings: list[dict[str, Any]],
    spot_high: float | None = None,
    spot_low: float | None = None,
) -> dict[str, Any]:
    """Upsert one minute into day-level parquet shards (spot + vix + options)."""
    ts = pd.Timestamp(datetime).floor("min")
    td = ts.date()
    hi = float(spot_high) if spot_high is not None else float(spot_close)
    lo = float(spot_low) if spot_low is not None else float(spot_close)
    paths = _day_paths(td)

    spot_df = _spot_row(ts, float(spot_close), hi, lo)
    vix_df = _vix_row(ts, float(vix_close))
    opt_df = _option_rows(ts, expiry=expiry, spot_close=float(spot_close), wings=wings)

    with _lock:
        _upsert_day_frame(paths["spot_day"], spot_df, "Date")
        _upsert_day_frame(paths["vix_day"], vix_df, "Datetime")
        if not opt_df.empty:
            _upsert_day_frame(paths["opt_day"], opt_df, "Datetime")

    return {
        "ok": True,
        "trade_date": str(td),
        "datetime": str(ts),
        "spot_day": str(paths["spot_day"]),
        "vix_day": str(paths["vix_day"]),
        "options_day": str(paths["opt_day"]),
        "n_option_rows": int(len(opt_df)),
        "live_parquet_dir": str(LIVE_PARQUET_DIR),
    }


def _concat_day_dir(day_dir: Path, ts_col: str) -> pd.DataFrame | None:
    if not day_dir.is_dir():
        return None
    files = sorted(day_dir.glob("*.parquet"))
    if not files:
        return None
    frames = [pd.read_parquet(fp) for fp in files]
    df = pd.concat(frames, ignore_index=True)
    df[ts_col] = pd.to_datetime(df[ts_col])
    return df.sort_values(ts_col).drop_duplicates().reset_index(drop=True)


def compact_live_parquets(*, years: list[int] | None = None) -> dict[str, Any]:
    """
    Merge day shards into:
      - single spot file
      - single vix file
      - year-level option file(s)
    Safe to run from the weekly training job.
    """
    root = Path(LIVE_PARQUET_DIR)
    out: dict[str, Any] = {"ok": True, "wrote": []}

    spot = _concat_day_dir(root / "spot" / "days", "Date")
    if spot is not None and not spot.empty:
        spot = spot.drop_duplicates(subset=["Date"], keep="last")
        path = root / "spot" / "NIFTY_SPOT_1m.parquet"
        _atomic_write_parquet(spot, path)
        out["wrote"].append({"path": str(path), "rows": int(len(spot))})

    vix = _concat_day_dir(root / "vix" / "days", "Datetime")
    if vix is not None and not vix.empty:
        vix = vix.drop_duplicates(subset=["Datetime"], keep="last")
        path = root / "vix" / "INDIA_VIX_1m.parquet"
        _atomic_write_parquet(vix, path)
        out["wrote"].append({"path": str(path), "rows": int(len(vix))})

    opt_root = root / "options"
    year_dirs = []
    if years:
        year_dirs = [opt_root / str(y) / "days" for y in years]
    elif opt_root.is_dir():
        year_dirs = [p / "days" for p in sorted(opt_root.glob("*")) if p.is_dir() and p.name.isdigit()]

    for day_dir in year_dirs:
        if not day_dir.is_dir():
            continue
        y = int(day_dir.parent.name)
        opt = _concat_day_dir(day_dir, "Datetime")
        if opt is None or opt.empty:
            continue
        # de-dupe option keys
        opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"])
        opt = opt.drop_duplicates(
            subset=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
        )
        path = root / "options" / f"NIFTY_OPTION_1m_{y}.parquet"
        _atomic_write_parquet(opt, path)
        out["wrote"].append({"path": str(path), "rows": int(len(opt)), "year": y})

    out["repo"] = str(REPO_DIR)
    return out


def status() -> dict[str, Any]:
    root = Path(LIVE_PARQUET_DIR)
    return {
        "live_parquet_dir": str(root),
        "spot_days": len(list((root / "spot" / "days").glob("*.parquet")))
        if (root / "spot" / "days").is_dir()
        else 0,
        "vix_days": len(list((root / "vix" / "days").glob("*.parquet")))
        if (root / "vix" / "days").is_dir()
        else 0,
        "option_year_dirs": [
            p.name for p in sorted((root / "options").glob("*")) if p.is_dir() and p.name.isdigit()
        ]
        if (root / "options").is_dir()
        else [],
        "compacted": {
            "spot": (root / "spot" / "NIFTY_SPOT_1m.parquet").is_file(),
            "vix": (root / "vix" / "INDIA_VIX_1m.parquet").is_file(),
            "options_years": [
                p.name
                for p in sorted((root / "options").glob("NIFTY_OPTION_1m_*.parquet"))
            ],
        },
    }
