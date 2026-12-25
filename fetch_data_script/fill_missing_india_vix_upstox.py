"""Fill missing India VIX 1-minute bars from Upstox into a new raw file.

Scans data/raw_data/india_vix for INDIA_VIX_1m_* files, compares them with
NIFTY session minutes, and downloads only the missing minutes.

If every expected minute is already present, no new file is written.
Existing files are left unchanged.

    python fill_missing_india_vix_upstox.py --check-only
    python fill_missing_india_vix_upstox.py

The Upstox token is read from UPSTOX_ACCESS_TOKEN in the .env file
next to this script: fetch_data_script/.env
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen
from zoneinfo import ZoneInfo

import pandas as pd

IST = ZoneInfo("Asia/Kolkata")
INSTRUMENT_KEY = "NSE_INDEX|India VIX"
UPSTOX_BASE = "https://api.upstox.com"
HOLIDAY_URL = "https://api.upstox.com/v2/market/holidays/"
VIX_START = pd.Timestamp("2022-01-01")  # Upstox 1-minute history starts here
SESSION_OPEN = 9 * 60 + 15
SESSION_CLOSE = 15 * 60 + 30
FETCH_RETRIES = 4
REQUEST_PAUSE_SEC = 0.25

OUT_COLS = ["Datetime", "Open", "High", "Low", "Close", "Volume"]


def find_repo_dir(start: Path | None = None) -> Path:
    p = (start or Path(__file__).resolve()).resolve()
    while True:
        if (p / "data" / "models").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir()
VIX_DIR = REPO_DIR / "data" / "raw_data" / "india_vix"
SPOT_PATH = REPO_DIR / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"


def _load_env_file(path: Path) -> None:
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_local_env() -> None:
    _load_env_file(ENV_PATH)


def vix_scan_dirs() -> list[Path]:
    dirs = [
        VIX_DIR,
        REPO_DIR / "algotrademodel" / "data" / "raw_data" / "india_vix",
    ]
    out: list[Path] = []
    seen: set[Path] = set()
    for d in dirs:
        resolved = d.resolve() if d.exists() else d
        if resolved in seen:
            continue
        seen.add(resolved)
        out.append(d)
    return out


def discover_vix_files() -> list[Path]:
    best: dict[str, Path] = {}
    for folder in vix_scan_dirs():
        if not folder.is_dir():
            continue
        for fp in sorted(folder.glob("INDIA_VIX_1m_*.parquet")) + sorted(folder.glob("INDIA_VIX_1m_*.csv")):
            prev = best.get(fp.stem)
            if prev is None:
                best[fp.stem] = fp
                continue
            prev_pq = prev.suffix.lower() == ".parquet"
            cur_pq = fp.suffix.lower() == ".parquet"
            if cur_pq and not prev_pq:
                best[fp.stem] = fp
            elif cur_pq == prev_pq and fp.stat().st_mtime >= prev.stat().st_mtime:
                best[fp.stem] = fp
    return sorted(best.values(), key=lambda p: p.stat().st_mtime)


def _read_vix_file(fp: Path) -> pd.DataFrame:
    raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
    cols = {c.lower(): c for c in raw.columns}
    dt_col = cols.get("datetime")
    if dt_col is None:
        raise ValueError(f"No Datetime column in {fp}")
    close_col = cols.get("close") or cols.get("vix_close") or cols.get("vix")
    if close_col is None:
        raise ValueError(f"No Close column in {fp}")
    out = pd.DataFrame({"Datetime": pd.to_datetime(raw[dt_col])})
    for src, dst in (("open", "Open"), ("high", "High"), ("low", "Low"), ("close", "Close"), ("volume", "Volume")):
        col = cols.get(src) or (close_col if dst == "Close" else None)
        out[dst] = pd.to_numeric(raw[col], errors="coerce") if col else pd.NA
    out["Datetime"] = out["Datetime"].dt.tz_localize(None) if getattr(out["Datetime"].dt, "tz", None) is not None else out["Datetime"]
    out["Datetime"] = pd.to_datetime(out["Datetime"]).dt.floor("min")
    return out


def load_existing_vix() -> tuple[pd.DataFrame, list[str]]:
    files = discover_vix_files()
    frames: list[pd.DataFrame] = []
    used: list[str] = []
    for fp in files:
        frames.append(_read_vix_file(fp))
        used.append(str(fp))
    if not frames:
        return pd.DataFrame(columns=OUT_COLS), used
    vix = (
        pd.concat(frames, ignore_index=True)
        .dropna(subset=["Datetime"])
        .sort_values("Datetime")
        .drop_duplicates("Datetime", keep="last")
    )
    return vix, used


def load_spot_minutes() -> pd.Series:
    if not SPOT_PATH.is_file():
        raise FileNotFoundError(SPOT_PATH)
    spot = pd.read_csv(SPOT_PATH, usecols=["Date"])
    spot["Date"] = pd.to_datetime(spot["Date"]).dt.floor("min")
    return spot["Date"]


def _minute_of_day(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def expected_minutes_for_spot_day(day_minutes: pd.Series) -> pd.DatetimeIndex:
    """VIX session minutes implied by that day's NIFTY spot bars."""
    mins = pd.to_datetime(day_minutes).drop_duplicates().sort_values()
    if mins.empty:
        return pd.DatetimeIndex([])
    tod = _minute_of_day(mins)
    if int(tod.min()) > SESSION_CLOSE:
        # Muhurat or other evening session: keep the spot minutes themselves.
        return pd.DatetimeIndex(mins)
    keep = mins[(tod >= SESSION_OPEN) & (tod <= SESSION_CLOSE)]
    return pd.DatetimeIndex(keep)


def full_session_index(day: date) -> pd.DatetimeIndex:
    start = pd.Timestamp(datetime(day.year, day.month, day.day, 9, 15))
    end = pd.Timestamp(datetime(day.year, day.month, day.day, 15, 30))
    return pd.date_range(start, end, freq="min")


def fetch_nse_closed_holidays() -> set[str] | None:
    """Return NSE closed dates, or None when the holiday list cannot be read."""
    try:
        req = Request(
            HOLIDAY_URL,
            headers={
                "Accept": "application/json",
                "User-Agent": "algotrade-india-vix-fill/1.0",
            },
        )
        with urlopen(req, timeout=20) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
    except (HTTPError, URLError, TimeoutError, json.JSONDecodeError) as exc:
        print(f"holiday list unavailable ({exc}); later weekdays will not be assumed missing")
        return None
    closed: set[str] = set()
    for holiday in payload.get("data") or []:
        if "NSE" in (holiday.get("closed_exchanges") or []):
            closed.add(str(holiday.get("date")))
    return closed


def missing_vix_minutes(
    vix: pd.DataFrame,
    spot: pd.Series,
    *,
    today: date,
    closed_holidays: set[str] | None,
) -> pd.DatetimeIndex:
    present = set()
    if not vix.empty:
        ok = vix["Close"].notna()
        present = set(pd.to_datetime(vix.loc[ok, "Datetime"]).dt.floor("min"))

    spot = pd.to_datetime(spot).dt.floor("min")
    spot = spot[spot >= VIX_START]
    expected: set[pd.Timestamp] = set()

    if not spot.empty:
        spot_days = spot.groupby(spot.dt.normalize())
        for day, mins in spot_days:
            if pd.Timestamp(day) < VIX_START:
                continue
            expected.update(expected_minutes_for_spot_day(mins))

    if not vix.empty:
        vix_days = pd.to_datetime(vix["Datetime"])
        vix_days = vix_days[vix_days >= VIX_START]
        for _day, mins in vix_days.groupby(vix_days.dt.normalize()):
            day_mins = pd.to_datetime(mins).dt.floor("min")
            if day_mins.empty:
                continue
            # Interior holes between the first and last stored VIX minute.
            span = pd.date_range(day_mins.min(), day_mins.max(), freq="min")
            expected.update(span)

    last_known = None
    if not spot.empty:
        last_known = spot.max().date()
    if not vix.empty:
        vix_last = pd.to_datetime(vix["Datetime"]).max().date()
        last_known = vix_last if last_known is None else max(last_known, vix_last)

    if last_known is not None and closed_holidays is not None:
        day = last_known + timedelta(days=1)
        while day <= today:
            iso = day.isoformat()
            if day.weekday() < 5 and iso not in closed_holidays:
                expected.update(full_session_index(day))
            day += timedelta(days=1)

    missing = sorted(ts for ts in expected if ts not in present and ts >= VIX_START)
    # Do not ask for minutes that have not happened yet today.
    now = datetime.now(IST).replace(tzinfo=None, second=0, microsecond=0)
    missing = [ts for ts in missing if ts <= now]
    return pd.DatetimeIndex(missing)


def resolve_token() -> str:
    token = (os.environ.get("UPSTOX_ACCESS_TOKEN") or "").strip()
    if not token:
        raise SystemExit(
            f"UPSTOX_ACCESS_TOKEN is missing in {ENV_PATH}. "
            "Update that .env before running. No file was written."
        )
    return token


def _upstox_get(token: str, path: str) -> dict[str, Any]:
    url = UPSTOX_BASE + path
    last_err: Exception | None = None
    for attempt in range(1, FETCH_RETRIES + 1):
        req = Request(
            url,
            headers={
                "Accept": "application/json",
                "Authorization": f"Bearer {token}",
            },
        )
        try:
            with urlopen(req, timeout=30) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")[:300]
            if exc.code == 401:
                raise SystemExit("Upstox rejected the token. No file was written.") from exc
            last_err = RuntimeError(f"Upstox HTTP {exc.code}: {body}")
        except (URLError, TimeoutError, json.JSONDecodeError) as exc:
            last_err = exc
        if attempt < FETCH_RETRIES:
            time.sleep(REQUEST_PAUSE_SEC * attempt * 2)
    raise RuntimeError(f"Upstox request failed for {path}: {last_err}")


def candles_to_frame(candles: list[Any]) -> pd.DataFrame:
    rows = []
    for candle in candles or []:
        if not candle or len(candle) < 5:
            continue
        ts = pd.Timestamp(candle[0])
        if ts.tzinfo is not None:
            ts = ts.tz_convert(IST).tz_localize(None)
        rows.append(
            {
                "Datetime": ts.floor("min"),
                "Open": candle[1],
                "High": candle[2],
                "Low": candle[3],
                "Close": candle[4],
                "Volume": candle[5] if len(candle) > 5 else 0,
            }
        )
    if not rows:
        return pd.DataFrame(columns=OUT_COLS)
    out = pd.DataFrame(rows)
    for col in ("Open", "High", "Low", "Close", "Volume"):
        out[col] = pd.to_numeric(out[col], errors="coerce")
    return out.dropna(subset=["Datetime", "Close"]).sort_values("Datetime").drop_duplicates("Datetime", keep="last")


def fetch_range(token: str, start: date, end: date) -> pd.DataFrame:
    key = quote(INSTRUMENT_KEY, safe="")
    path = f"/v3/historical-candle/{key}/minutes/1/{end.isoformat()}/{start.isoformat()}"
    payload = _upstox_get(token, path)
    candles = ((payload.get("data") or {}).get("candles")) or []
    time.sleep(REQUEST_PAUSE_SEC)
    return candles_to_frame(candles)


def fetch_intraday(token: str) -> pd.DataFrame:
    key = quote(INSTRUMENT_KEY, safe="")
    path = f"/v3/historical-candle/intraday/{key}/minutes/1"
    payload = _upstox_get(token, path)
    candles = ((payload.get("data") or {}).get("candles")) or []
    time.sleep(REQUEST_PAUSE_SEC)
    return candles_to_frame(candles)


def month_chunks(days: list[date]) -> list[tuple[date, date]]:
    """Upstox allows at most one month of 1-minute history per request."""
    if not days:
        return []
    days = sorted(set(days))
    chunks: list[tuple[date, date]] = []
    start = days[0]
    end = days[0]
    for day in days[1:]:
        if day <= start + timedelta(days=30) and day.month == start.month and day.year == start.year:
            end = day
            continue
        chunks.append((start, end))
        start = day
        end = day
    chunks.append((start, end))
    return chunks


def fetch_missing(token: str, missing: pd.DatetimeIndex, today: date) -> pd.DataFrame:
    wanted = set(pd.DatetimeIndex(missing).floor("min"))
    days = sorted({ts.date() for ts in missing})
    frames: list[pd.DataFrame] = []
    for start, end in month_chunks(days):
        print(f"fetch {start} -> {end}", flush=True)
        frames.append(fetch_range(token, start, end))
    if today in days:
        print(f"fetch intraday {today}", flush=True)
        frames.append(fetch_intraday(token))
    if not frames:
        return pd.DataFrame(columns=OUT_COLS)
    got = pd.concat(frames, ignore_index=True)
    if got.empty:
        return got
    got = got.drop_duplicates("Datetime", keep="last")
    got = got[got["Datetime"].isin(wanted)].copy()
    return got.sort_values("Datetime").reset_index(drop=True)


def write_new_file(df: pd.DataFrame) -> tuple[Path, Path]:
    VIX_DIR.mkdir(parents=True, exist_ok=True)
    first_day = df["Datetime"].min().date()
    last_day = df["Datetime"].max().date()
    stamp = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    stem = f"INDIA_VIX_1m_{first_day:%Y%m%d}_to_{last_day:%Y%m%d}_run{stamp}"
    parquet_path = VIX_DIR / f"{stem}.parquet"
    csv_path = VIX_DIR / f"{stem}.csv"
    out = df[OUT_COLS].copy()
    out.to_parquet(parquet_path, index=False)
    out.to_csv(csv_path, index=False)
    return parquet_path, csv_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fill missing India VIX minutes from Upstox.")
    parser.add_argument("--check-only", action="store_true", help="Report missing minutes and exit without fetching.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_local_env()
    today = datetime.now(IST).date()

    vix, used = load_existing_vix()
    spot = load_spot_minutes()
    closed = fetch_nse_closed_holidays()
    missing = missing_vix_minutes(vix, spot, today=today, closed_holidays=closed)

    print(f"VIX dir: {VIX_DIR}")
    print(f"VIX files scanned: {len(used)}")
    for path in used:
        print(f"  {path}")
    if vix.empty:
        print("existing VIX: none")
    else:
        print(f"existing VIX: {vix['Datetime'].min()} -> {vix['Datetime'].max()} rows={len(vix):,}")
    print(f"missing minutes: {len(missing):,}")
    if len(missing):
        by_day = pd.Series(1, index=missing).groupby(missing.normalize()).sum()
        print(f"missing days: {len(by_day)}")
        print(f"first missing: {missing.min()}")
        print(f"last missing: {missing.max()}")

    if len(missing) == 0:
        print("No missing VIX minutes. No new file generated.")
        return 0
    if args.check_only:
        print("Check only. No fetch and no new file.")
        return 0

    token = resolve_token()
    fetched = fetch_missing(token, missing, today)
    if fetched.empty:
        print("Upstox returned no candles for the missing minutes. No new file generated.")
        return 1

    parquet_path, csv_path = write_new_file(fetched)
    still_missing = len(set(missing) - set(fetched["Datetime"]))
    print(f"saved {parquet_path}")
    print(f"saved {csv_path}")
    print(f"new rows: {len(fetched):,}")
    print(f"range: {fetched['Datetime'].min()} -> {fetched['Datetime'].max()}")
    if still_missing:
        print(f"still missing after fetch: {still_missing:,}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
