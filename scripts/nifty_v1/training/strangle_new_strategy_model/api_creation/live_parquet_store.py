"""Append live 1m spot/vix/option day shards for strangle feed."""
from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import LIVE_PARQUET_DIR

_lock = threading.Lock()


def _atomic_write_parquet(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _upsert(path: Path, new_df: pd.DataFrame, ts_col: str) -> None:
    new_df = new_df.copy()
    new_df[ts_col] = pd.to_datetime(new_df[ts_col])
    if path.is_file():
        old = pd.read_parquet(path)
        old[ts_col] = pd.to_datetime(old[ts_col])
        keys = set(new_df[ts_col].tolist())
        old = old.loc[~old[ts_col].isin(keys)]
        out = pd.concat([old, new_df], ignore_index=True)
    else:
        out = new_df
    _atomic_write_parquet(out.sort_values(ts_col).reset_index(drop=True), path)


def append_minute(
    *,
    datetime: str | pd.Timestamp,
    expiry: str,
    spot_close: float,
    vix_close: float,
    pe_close: float | None = None,
    ce_close: float | None = None,
    pe_strike: float | None = None,
    ce_strike: float | None = None,
    spot_high: float | None = None,
    spot_low: float | None = None,
) -> dict[str, Any]:
    ts = pd.Timestamp(datetime).floor("min")
    td = ts.date()
    root = Path(LIVE_PARQUET_DIR)
    spot_fp = root / "spot" / "days" / f"{td.isoformat()}.parquet"
    vix_fp = root / "vix" / "days" / f"{td.isoformat()}.parquet"
    opt_fp = root / "options" / str(td.year) / "days" / f"{td.isoformat()}.parquet"
    hi = float(spot_high) if spot_high is not None else float(spot_close)
    lo = float(spot_low) if spot_low is not None else float(spot_close)
    with _lock:
        _upsert(
            spot_fp,
            pd.DataFrame(
                [{"Date": ts, "Open": float(spot_close), "High": hi, "Low": lo, "Close": float(spot_close)}]
            ),
            "Date",
        )
        _upsert(
            vix_fp,
            pd.DataFrame(
                [
                    {
                        "Datetime": ts,
                        "Open": float(vix_close),
                        "High": float(vix_close),
                        "Low": float(vix_close),
                        "Close": float(vix_close),
                        "Volume": 0,
                    }
                ]
            ),
            "Datetime",
        )
        rows = []
        exp = pd.Timestamp(expiry).normalize()
        if pe_close is not None and pe_strike is not None:
            rows.append(
                {
                    "Datetime": ts,
                    "ExpiryDate": exp,
                    "StrikePrice": float(pe_strike),
                    "CE_PE": "PE",
                    "Option_Close": float(pe_close),
                    "Spot_Close": float(spot_close),
                }
            )
        if ce_close is not None and ce_strike is not None:
            rows.append(
                {
                    "Datetime": ts,
                    "ExpiryDate": exp,
                    "StrikePrice": float(ce_strike),
                    "CE_PE": "CE",
                    "Option_Close": float(ce_close),
                    "Spot_Close": float(spot_close),
                }
            )
        if rows:
            _upsert(opt_fp, pd.DataFrame(rows), "Datetime")
    return {
        "ok": True,
        "trade_date": str(td),
        "datetime": str(ts),
        "spot_day": str(spot_fp),
        "vix_day": str(vix_fp),
        "options_day": str(opt_fp),
    }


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
    }
