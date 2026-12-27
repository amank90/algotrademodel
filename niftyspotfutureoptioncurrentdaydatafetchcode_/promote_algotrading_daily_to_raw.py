"""Promote the latest algotrading daily CSVs into canonical raw files.

Reads the newest dated file in:
  data/algotrading/nifty_option_data/
  data/algotrading/nifty_spot_data/
  data/algotrading/indiavix_spot_data/

Then:
  - appends NIFTY options into data/raw_data/nifty/NIFTY_OPTION_{year}.parquet
    (creates the year file when the calendar year changes)
  - appends NIFTY spot into data/raw_data/nifty/NIFTY_SPOT.csv
  - writes India VIX as a new daily CSV + parquet under data/raw_data/india_vix/
    with a Volume column, without appending into older VIX files

If a source folder has no daily CSV, that series is skipped.
If the latest trade date is already in the destination, the series is skipped
so a second run cannot duplicate rows.

  python promote_algotrading_daily_to_raw.py
  python promote_algotrading_daily_to_raw.py --date 2026-12-24   # that day's files only
"""
from __future__ import annotations

import os
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

IST = ZoneInfo("Asia/Kolkata")
REPO_DIR = Path(__file__).resolve().parents[2]
ALGOTRADING_DIR = REPO_DIR / "data" / "algotrading"
RAW_NIFTY_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
RAW_VIX_DIR = REPO_DIR / "data" / "raw_data" / "india_vix"
SPOT_PATH = RAW_NIFTY_DIR / "NIFTY_SPOT.csv"

OPTION_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE/PE",
    "Open",
    "High",
    "Low",
    "Close",
    "Volume",
    "OpenInterest",
]
SPOT_COLS = ["Date", "Open", "High", "Low", "Close"]
VIX_COLS = ["Datetime", "Open", "High", "Low", "Close", "Volume"]


TARGET_DAY: date | None = None  # set by --date: promote that day's file only


def latest_daily_csv(folder: Path) -> Path | None:
    if not folder.is_dir():
        return None
    if TARGET_DAY is not None:
        fp = folder / f"{TARGET_DAY.isoformat()}.csv"
        return fp if fp.is_file() else None
    dated: list[tuple[date, Path]] = []
    for fp in folder.glob("*.csv"):
        try:
            dated.append((date.fromisoformat(fp.stem), fp))
        except ValueError:
            continue
    if not dated:
        return None
    dated.sort(key=lambda x: x[0])
    return dated[-1][1]


def _parse_minute(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.floor("min")


def _trade_dates(series: pd.Series) -> set[date]:
    return set(_parse_minute(series).dt.date.unique())


def load_option_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in OPTION_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = df[OPTION_COLS].copy()
    out["Datetime"] = _parse_minute(out["Datetime"])
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    out["StrikePrice"] = pd.to_numeric(out["StrikePrice"], errors="coerce").astype("int64")
    out["CE/PE"] = out["CE/PE"].astype(str).str.upper()
    for col in ("Open", "High", "Low", "Close"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    out["Volume"] = pd.to_numeric(out["Volume"], errors="coerce").fillna(0).astype("int64")
    out["OpenInterest"] = pd.to_numeric(out["OpenInterest"], errors="coerce").fillna(0).astype("int64")
    out = out.dropna(subset=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Close"])
    out = out.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE/PE"], keep="last")
    return out.sort_values(["Datetime", "ExpiryDate", "StrikePrice", "CE/PE"]).reset_index(drop=True)


def load_spot_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt_col = "Datetime" if "Datetime" in df.columns else "Date"
    need = [dt_col, "Open", "High", "Low", "Close"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    out = pd.DataFrame(
        {
            "Date": _parse_minute(df[dt_col]),
            "Open": pd.to_numeric(df["Open"], errors="coerce"),
            "High": pd.to_numeric(df["High"], errors="coerce"),
            "Low": pd.to_numeric(df["Low"], errors="coerce"),
            "Close": pd.to_numeric(df["Close"], errors="coerce"),
        }
    )
    out = out.dropna(subset=["Date", "Close"]).drop_duplicates("Date", keep="last")
    return out.sort_values("Date").reset_index(drop=True)


def load_vix_day(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    dt_col = "Datetime" if "Datetime" in df.columns else "Date"
    need = [dt_col, "Open", "High", "Low", "Close"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{path} missing columns: {missing}")
    volume = (
        pd.to_numeric(df["Volume"], errors="coerce").fillna(0).astype("int64")
        if "Volume" in df.columns
        else pd.Series(0, index=df.index, dtype="int64")
    )
    out = pd.DataFrame(
        {
            "Datetime": _parse_minute(df[dt_col]),
            "Open": pd.to_numeric(df["Open"], errors="coerce"),
            "High": pd.to_numeric(df["High"], errors="coerce"),
            "Low": pd.to_numeric(df["Low"], errors="coerce"),
            "Close": pd.to_numeric(df["Close"], errors="coerce"),
            "Volume": volume,
        }
    )
    out = out.dropna(subset=["Datetime", "Close"]).drop_duplicates("Datetime", keep="last")
    return out.sort_values("Datetime").reset_index(drop=True)[VIX_COLS]


def option_year_path(year: int) -> Path:
    return RAW_NIFTY_DIR / f"NIFTY_OPTION_{year}.parquet"


def option_dates_present(path: Path, days: set[date]) -> set[date]:
    if not path.is_file() or not days:
        return set()
    present: set[date] = set()
    for day in sorted(days):
        start = pd.Timestamp(day)
        end = start + pd.Timedelta(days=1)
        table = pq.read_table(
            path,
            columns=["Datetime"],
            filters=[("Datetime", ">=", start), ("Datetime", "<", end)],
        )
        if table.num_rows:
            present.add(day)
    return present


def append_option_parquet(path: Path, new_df: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    new_table = pa.Table.from_pandas(new_df[OPTION_COLS], preserve_index=False)
    tmp = path.with_name(path.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    try:
        if not path.is_file():
            pq.write_table(new_table, tmp)
        else:
            src = pq.ParquetFile(path)
            target_schema = src.schema_arrow.remove_metadata()
            writer = pq.ParquetWriter(tmp, target_schema, compression="snappy")
            try:
                for i in range(src.num_row_groups):
                    writer.write_table(src.read_row_group(i).replace_schema_metadata(None))
                writer.write_table(new_table.cast(target_schema, safe=False))
            finally:
                writer.close()
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise


def promote_options() -> None:
    src = latest_daily_csv(ALGOTRADING_DIR / "nifty_option_data")
    if src is None:
        print("options: no daily file in data/algotrading/nifty_option_data; skip")
        return
    day_df = load_option_day(src)
    if day_df.empty:
        print(f"options: {src.name} is empty; skip")
        return
    days = _trade_dates(day_df["Datetime"])
    print(f"options: latest file {src.name} dates={sorted(str(d) for d in days)} rows={len(day_df)}")
    for year in sorted({d.year for d in days}):
        year_df = day_df.loc[day_df["Datetime"].dt.year == year].copy()
        year_days = _trade_dates(year_df["Datetime"])
        dest = option_year_path(year)
        already = option_dates_present(dest, year_days)
        pending_days = year_days - already
        if not pending_days:
            print(f"options: {dest.name} already has {sorted(str(d) for d in year_days)}; skip")
            continue
        append_df = year_df.loc[year_df["Datetime"].dt.date.isin(pending_days)].copy()
        created = not dest.is_file()
        append_option_parquet(dest, append_df)
        action = "created" if created else "appended"
        print(
            f"options: {action} {dest} dates={sorted(str(d) for d in pending_days)} "
            f"rows={len(append_df)}"
        )


def promote_spot() -> None:
    src = latest_daily_csv(ALGOTRADING_DIR / "nifty_spot_data")
    if src is None:
        print("spot: no daily file in data/algotrading/nifty_spot_data; skip")
        return
    day_df = load_spot_day(src)
    if day_df.empty:
        print(f"spot: {src.name} is empty; skip")
        return
    days = _trade_dates(day_df["Date"])
    print(f"spot: latest file {src.name} dates={sorted(str(d) for d in days)} rows={len(day_df)}")
    if SPOT_PATH.is_file():
        existing = pd.read_csv(SPOT_PATH)
        existing["Date"] = _parse_minute(existing["Date"])
        have = set(existing["Date"])
        pending = day_df.loc[~day_df["Date"].isin(have)].copy()
        if pending.empty:
            print(f"spot: NIFTY_SPOT.csv already has {sorted(str(d) for d in days)}; skip")
            return
        out = pd.concat([existing[SPOT_COLS], pending[SPOT_COLS]], ignore_index=True)
    else:
        pending = day_df
        out = pending[SPOT_COLS].copy()
    out["Date"] = pd.to_datetime(out["Date"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    tmp = SPOT_PATH.with_name(SPOT_PATH.name + ".tmp")
    RAW_NIFTY_DIR.mkdir(parents=True, exist_ok=True)
    out.to_csv(tmp, index=False)
    os.replace(tmp, SPOT_PATH)
    print(f"spot: appended {SPOT_PATH} rows={len(pending)}")


def existing_vix_dates() -> set[date]:
    dates: set[date] = set()
    if not RAW_VIX_DIR.is_dir():
        return dates
    files = sorted(RAW_VIX_DIR.glob("INDIA_VIX_1m_*.parquet")) + sorted(
        RAW_VIX_DIR.glob("INDIA_VIX_1m_*.csv")
    )
    seen_stems: set[str] = set()
    for fp in files:
        if fp.stem in seen_stems:
            continue
        seen_stems.add(fp.stem)
        try:
            raw = pd.read_parquet(fp, columns=["Datetime"]) if fp.suffix == ".parquet" else pd.read_csv(
                fp, usecols=["Datetime"]
            )
        except Exception:
            continue
        if raw.empty:
            continue
        dates.update(_trade_dates(raw["Datetime"]))
    return dates


def write_vix_daily(df: pd.DataFrame) -> tuple[Path, Path]:
    RAW_VIX_DIR.mkdir(parents=True, exist_ok=True)
    first_day = df["Datetime"].min().date()
    last_day = df["Datetime"].max().date()
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    stem = f"INDIA_VIX_1m_{first_day:%Y%m%d}_to_{last_day:%Y%m%d}_run{stamp}"
    parquet_path = RAW_VIX_DIR / f"{stem}.parquet"
    csv_path = RAW_VIX_DIR / f"{stem}.csv"
    out = df[VIX_COLS].copy()
    csv_out = out.copy()
    csv_out["Datetime"] = pd.to_datetime(csv_out["Datetime"]).dt.strftime("%Y-%m-%d %H:%M:%S")
    out.to_parquet(parquet_path, index=False)
    csv_out.to_csv(csv_path, index=False)
    return parquet_path, csv_path


def promote_vix() -> None:
    src = latest_daily_csv(ALGOTRADING_DIR / "indiavix_spot_data")
    if src is None:
        print("vix: no daily file in data/algotrading/indiavix_spot_data; skip")
        return
    day_df = load_vix_day(src)
    if day_df.empty:
        print(f"vix: {src.name} is empty; skip")
        return
    days = _trade_dates(day_df["Datetime"])
    print(f"vix: latest file {src.name} dates={sorted(str(d) for d in days)} rows={len(day_df)}")
    already = existing_vix_dates()
    pending_days = days - already
    if not pending_days:
        print(f"vix: raw india_vix already has {sorted(str(d) for d in days)}; skip")
        return
    pending = day_df.loc[day_df["Datetime"].dt.date.isin(pending_days)].copy()
    parquet_path, csv_path = write_vix_daily(pending)
    print(f"vix: wrote {parquet_path.name} and {csv_path.name} rows={len(pending)}")


def main() -> int:
    global TARGET_DAY
    import argparse

    ap = argparse.ArgumentParser(description="Promote data/algotrading daily CSVs into raw files.")
    ap.add_argument("--date", default=None, help="Promote this trade date's files only (default: latest file per folder)")
    args = ap.parse_args()
    if args.date:
        TARGET_DAY = date.fromisoformat(args.date)
    print(f"repo {REPO_DIR}")
    print(f"algotrading {ALGOTRADING_DIR}")
    print(f"trade date: {TARGET_DAY or 'latest file per folder'}")
    promote_options()
    promote_spot()
    promote_vix()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
