"""Incremental NIFTY_OPTION_PROCESSED update from raw options (latest year only).

Mirrors `process_nifty_option_data.ipynb`: join minute options + spot, BS IV/greeks,
append only rows newer than the current PROCESSED max Datetime.
"""
from __future__ import annotations

import gc
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.stats import norm

from config import REPO_DIR

RAW_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
OUT_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
SPOT_PATH = RAW_DIR / "NIFTY_SPOT.csv"

RISK_FREE_RATE = 0.10
NSE_EXPIRY_HOUR = 15
NSE_EXPIRY_MINUTE = 30
IV_MAX_ITER = 25
IV_TOL = 1e-6

OPTION_KEY_COLS = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"]
GREEK_COLS = [
    "Volume",
    "OpenInterest",
    "TimeToExpiry",
    "IV",
    "Delta",
    "Gamma",
    "Theta",
    "Vega",
]
FINAL_COLS = OPTION_KEY_COLS + [
    "date",
    "Option_Close",
    "Spot_Close",
    "Spot_Close_Rounded",
] + GREEK_COLS


def year_output_path(year: int) -> Path:
    return OUT_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def options_path_for_year(year: int) -> Path:
    return RAW_DIR / f"NIFTY_OPTION_{year}.parquet"


def latest_raw_option_year() -> int | None:
    years: list[int] = []
    for fp in RAW_DIR.glob("NIFTY_OPTION_*.parquet"):
        stem = fp.stem  # NIFTY_OPTION_2026
        parts = stem.split("_")
        if len(parts) >= 3 and parts[-1].isdigit() and len(parts[-1]) == 4:
            years.append(int(parts[-1]))
    return max(years) if years else None


def _parquet_max_datetime(path: Path) -> pd.Timestamp | None:
    """Max Datetime using row-group stats when present; else scan the column."""
    if not path.exists():
        return None
    pf = pq.ParquetFile(path)
    schema_names = [pf.schema_arrow.field(i).name for i in range(len(pf.schema_arrow))]
    if "Datetime" not in schema_names:
        return None
    col_idx = schema_names.index("Datetime")
    mx: pd.Timestamp | None = None
    used_stats = False
    for rg in range(pf.num_row_groups):
        try:
            stats = pf.metadata.row_group(rg).column(col_idx).statistics
        except Exception:
            stats = None
        if stats is not None and getattr(stats, "has_max", False) and stats.max is not None:
            used_stats = True
            cand = pd.Timestamp(stats.max)
            if mx is None or cand > mx:
                mx = cand
    if used_stats and mx is not None:
        return mx
    # fallback: load Datetime only
    s = pd.read_parquet(path, columns=["Datetime"])["Datetime"]
    if s.empty:
        return None
    return pd.Timestamp(pd.to_datetime(s).max())


def iter_month_ranges(year: int, start_from: pd.Timestamp | None = None):
    """Yield (start, end) month windows; optionally skip months fully before start_from."""
    for month in range(1, 13):
        start = pd.Timestamp(year=year, month=month, day=1)
        if month == 12:
            end = pd.Timestamp(year=year + 1, month=1, day=1)
        else:
            end = pd.Timestamp(year=year, month=month + 1, day=1)
        if start_from is not None and end <= start_from:
            continue
        batch_start = start
        if start_from is not None and start < start_from < end:
            batch_start = start_from
        yield batch_start, end


def read_options_batch(path: Path, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    filters = [
        ("Datetime", ">=", start),
        ("Datetime", "<", end),
    ]
    batch = pd.read_parquet(path, engine="pyarrow", filters=filters)
    if batch.empty:
        return batch
    batch["Datetime"] = pd.to_datetime(batch["Datetime"])
    batch["ExpiryDate"] = pd.to_datetime(batch["ExpiryDate"])
    if "CE/PE" in batch.columns:
        batch = batch.rename(columns={"CE/PE": "CE_PE"})
    return batch[
        [
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Close",
            "Volume",
            "OpenInterest",
        ]
    ].rename(columns={"Close": "Option_Close"})


def load_spot_for_year(year: int) -> pd.DataFrame:
    if not SPOT_PATH.exists():
        raise FileNotFoundError(f"Spot file not found: {SPOT_PATH}")
    spot = pd.read_csv(SPOT_PATH, parse_dates=["Date"], usecols=["Date", "Close"])
    spot = spot.rename(columns={"Date": "Datetime", "Close": "Spot_Close"})
    mask = spot["Datetime"].dt.year == year
    return spot.loc[mask].drop_duplicates(subset=["Datetime"], keep="last")


def strike_step_from_spot(strikes: np.ndarray, spot: float) -> float:
    strikes = np.sort(np.unique(strikes))
    if len(strikes) < 2:
        return 50.0
    if spot <= strikes[0]:
        return float(strikes[1] - strikes[0])
    if spot >= strikes[-1]:
        return float(strikes[-1] - strikes[-2])
    below = strikes[strikes <= spot][-1]
    above = strikes[strikes > spot][0]
    if below < above:
        return float(above - below)
    idx = int(np.searchsorted(strikes, spot))
    left = float(strikes[idx] - strikes[idx - 1]) if idx > 0 else np.inf
    right = float(strikes[idx + 1] - strikes[idx]) if idx < len(strikes) - 1 else np.inf
    return float(min(left, right))


def round_spot_to_strike_step(spot: float, step: float) -> float:
    return float(np.round(spot / step) * step)


def add_rounded_spot_close(df: pd.DataFrame) -> pd.DataFrame:
    keys = ["Datetime", "ExpiryDate"]
    lookup = df.groupby(keys, as_index=False)["Spot_Close"].first().merge(
        df.groupby(keys)["StrikePrice"].unique().reset_index(),
        on=keys,
    )
    rounded = np.empty(len(lookup), dtype=float)
    for i, (strikes, spot) in enumerate(
        zip(lookup["StrikePrice"], lookup["Spot_Close"], strict=True)
    ):
        if pd.isna(spot):
            rounded[i] = np.nan
        else:
            step = strike_step_from_spot(strikes, float(spot))
            rounded[i] = round_spot_to_strike_step(float(spot), step)
    lookup["Spot_Close_Rounded"] = rounded
    return df.merge(lookup[keys + ["Spot_Close_Rounded"]], on=keys, how="left")


def _expiry_timestamps(expiry: pd.Series) -> pd.Series:
    return pd.to_datetime(expiry).dt.normalize() + pd.Timedelta(
        hours=NSE_EXPIRY_HOUR, minutes=NSE_EXPIRY_MINUTE
    )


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


def add_option_greeks(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    expiry_ts = _expiry_timestamps(out["ExpiryDate"])
    tte_seconds = (expiry_ts - out["Datetime"]).dt.total_seconds().to_numpy()
    min_t = 60.0 / (365.25 * 24.0 * 3600.0)
    out["TimeToExpiry"] = np.maximum(tte_seconds / (365.25 * 24.0 * 3600.0), min_t)

    S = out["Spot_Close"].to_numpy(dtype=float)
    K = out["StrikePrice"].to_numpy(dtype=float)
    t = out["TimeToExpiry"].to_numpy(dtype=float)
    r = np.full(len(out), RISK_FREE_RATE, dtype=float)
    price = out["Option_Close"].to_numpy(dtype=float)
    is_call = out["CE_PE"].str.upper().eq("CE").to_numpy()

    valid = (
        np.isfinite(price)
        & np.isfinite(S)
        & np.isfinite(K)
        & (price > 0)
        & (S > 0)
        & (K > 0)
        & (t > 0)
    )

    iv = np.full(len(out), np.nan, dtype=float)
    delta = np.full(len(out), np.nan, dtype=float)
    gamma = np.full(len(out), np.nan, dtype=float)
    theta = np.full(len(out), np.nan, dtype=float)
    vega = np.full(len(out), np.nan, dtype=float)

    if valid.any():
        iv_v = _implied_volatility(
            price[valid], S[valid], K[valid], t[valid], r[valid], is_call[valid]
        )
        d, g, th, v = _bs_greeks(
            S[valid], K[valid], t[valid], r[valid], iv_v, is_call[valid]
        )
        iv[valid] = iv_v
        delta[valid] = d
        gamma[valid] = g
        theta[valid] = th
        vega[valid] = v

    out["IV"] = iv
    out["Delta"] = delta
    out["Gamma"] = gamma
    out["Theta"] = theta
    out["Vega"] = vega
    return out


def merge_batch(
    options_batch: pd.DataFrame,
    spot_df: pd.DataFrame,
    batch_start: pd.Timestamp,
    batch_end: pd.Timestamp,
) -> pd.DataFrame:
    spot_slice = spot_df.loc[
        (spot_df["Datetime"] >= batch_start) & (spot_df["Datetime"] < batch_end)
    ]
    merged = options_batch.merge(spot_slice, on="Datetime", how="left")
    # notebook parity: date = normalize(Datetime) + 1 day
    merged["date"] = merged["Datetime"].dt.normalize() + pd.Timedelta(days=1)
    merged = add_rounded_spot_close(merged)
    merged = add_option_greeks(merged)
    return merged[FINAL_COLS]


def _rewrite_year_with_append(out_path: Path, new_tables: list[pa.Table]) -> int:
    """Stream existing year parquet + new tables into a temp file, then replace."""
    if not new_tables:
        return 0
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".parquet.tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    writer: pq.ParquetWriter | None = None
    total_new = 0
    try:
        if out_path.exists():
            pf = pq.ParquetFile(out_path)
            for rg in range(pf.num_row_groups):
                table = pf.read_row_group(rg)
                if writer is None:
                    writer = pq.ParquetWriter(tmp_path, table.schema, compression="snappy")
                writer.write_table(table)
                del table

        for table in new_tables:
            if writer is None:
                writer = pq.ParquetWriter(tmp_path, table.schema, compression="snappy")
            # align schema if needed
            if writer.schema != table.schema:
                table = table.cast(writer.schema)
            writer.write_table(table)
            total_new += table.num_rows
    finally:
        if writer is not None:
            writer.close()

    if total_new == 0 and not out_path.exists():
        if tmp_path.exists():
            tmp_path.unlink()
        return 0

    if tmp_path.exists():
        if out_path.exists():
            out_path.unlink()
        tmp_path.replace(out_path)
    return total_new


def update_processed_latest_year(*, year: int | None = None) -> dict[str, Any]:
    """
    Append only raw minutes strictly newer than PROCESSED max Datetime.

    No-op (no write) when raw has nothing new — never duplicates existing bars.
    Only the latest calendar year (or explicit `year`) is touched.
    """
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    y = int(year) if year is not None else latest_raw_option_year()
    if y is None:
        return {
            "ok": True,
            "skipped": True,
            "appended_rows": 0,
            "note": f"no NIFTY_OPTION_*.parquet under {RAW_DIR}",
        }

    opt_path = options_path_for_year(y)
    if not opt_path.exists():
        return {
            "ok": True,
            "skipped": True,
            "appended_rows": 0,
            "note": f"raw options missing: {opt_path}",
        }

    out_path = year_output_path(y)
    raw_max = _parquet_max_datetime(opt_path)
    proc_max = _parquet_max_datetime(out_path)

    result: dict[str, Any] = {
        "ok": True,
        "year": y,
        "raw_path": str(opt_path),
        "processed_path": str(out_path),
        "raw_max_datetime": str(raw_max) if raw_max is not None else None,
        "processed_max_datetime": str(proc_max) if proc_max is not None else None,
        "appended_rows": 0,
        "skipped": False,
        "wrote": False,
    }

    if raw_max is None:
        result["skipped"] = True
        result["note"] = "raw options have no Datetime — nothing to process"
        return result

    # Gate: no newer raw than PROCESSED → do not run / do not rewrite
    if proc_max is not None and raw_max <= proc_max:
        result["skipped"] = True
        result["note"] = "no latest raw data beyond PROCESSED — skipped (no write)"
        return result

    if proc_max is None:
        start_from = pd.Timestamp(year=y, month=1, day=1)
        result["mode"] = "create_year"
    else:
        start_from = pd.Timestamp(proc_max) + pd.Timedelta(minutes=1)
        result["mode"] = "append_new_only"

    spot_df = load_spot_for_year(y)
    new_tables: list[pa.Table] = []
    batches: list[dict[str, Any]] = []
    try:
        for batch_start, batch_end in iter_month_ranges(y, start_from=start_from):
            options_batch = read_options_batch(opt_path, batch_start, batch_end)
            if options_batch.empty:
                continue
            # Strictly after previous PROCESSED max — never re-ingest overlap
            if proc_max is not None:
                options_batch = options_batch.loc[options_batch["Datetime"] > proc_max]
            if options_batch.empty:
                continue
            # Dedupe raw keys inside the batch (same minute/strike/side)
            options_batch = options_batch.drop_duplicates(
                subset=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"],
                keep="last",
            )
            merged = merge_batch(options_batch, spot_df, batch_start, batch_end)
            merged = merged.drop_duplicates(subset=OPTION_KEY_COLS, keep="last")
            if merged.empty:
                continue
            table = pa.Table.from_pandas(merged, preserve_index=False)
            new_tables.append(table)
            batches.append(
                {
                    "start": str(batch_start),
                    "end": str(batch_end),
                    "rows": int(len(merged)),
                }
            )
            del options_batch, merged
    finally:
        del spot_df
        gc.collect()

    if not new_tables:
        result["skipped"] = True
        result["note"] = "no new raw rows after filter — skipped (no write)"
        return result

    appended = _rewrite_year_with_append(out_path, new_tables)
    result["appended_rows"] = int(appended)
    result["batches"] = batches
    result["wrote"] = appended > 0
    result["processed_max_datetime_after"] = str(_parquet_max_datetime(out_path))
    return result
