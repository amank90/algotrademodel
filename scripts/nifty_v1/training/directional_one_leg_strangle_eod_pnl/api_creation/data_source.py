"""
Hybrid historical + live parquet reader for training / prepare.

Switch (config.DATA_SOURCE_MODE):
  - historical_only: ignore live parquet
  - hybrid:          use historical for dates < LIVE_CUTOVER_DATE, live for >=
  - live_only:       live parquet only

Until live production starts, leave DATA_SOURCE_MODE = "historical_only".
When API has been saving live parquet for a while, set cutover and flip to hybrid.
Eventually set live_only when the full train window is covered by live files.
"""
from __future__ import annotations

from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from config import (
    DATA_SOURCE_MODE,
    LIVE_CUTOVER_DATE,
    LIVE_PARQUET_DIR,
    REPO_DIR,
)


def _parse_cutover() -> date | None:
    if LIVE_CUTOVER_DATE is None or LIVE_CUTOVER_DATE == "":
        return None
    return pd.Timestamp(LIVE_CUTOVER_DATE).date()


def source_status() -> dict[str, Any]:
    return {
        "mode": DATA_SOURCE_MODE,
        "live_cutover_date": str(_parse_cutover()) if _parse_cutover() else None,
        "live_parquet_dir": str(LIVE_PARQUET_DIR),
        "note": (
            "historical_only until live feed has enough history; "
            "then hybrid with LIVE_CUTOVER_DATE; finally live_only."
        ),
    }


def _prefer_live(d: date) -> bool:
    mode = str(DATA_SOURCE_MODE).lower().strip()
    if mode == "historical_only":
        return False
    if mode == "live_only":
        return True
    # hybrid
    cut = _parse_cutover()
    if cut is None:
        # no cutover => use live where available, else hist (handled by callers)
        return True
    return d >= cut


def load_spot_1m(
    start: str | date | None = None,
    end: str | date | None = None,
) -> pd.DataFrame:
    """Return spot 1m bars with columns Date, Open, High, Low, Close."""
    hist_fp = REPO_DIR / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
    live_fp = Path(LIVE_PARQUET_DIR) / "spot" / "NIFTY_SPOT_1m.parquet"
    live_days = Path(LIVE_PARQUET_DIR) / "spot" / "days"

    frames: list[pd.DataFrame] = []
    mode = str(DATA_SOURCE_MODE).lower().strip()

    if mode != "live_only" and hist_fp.is_file():
        h = pd.read_csv(hist_fp, parse_dates=["Date"])
        frames.append(h)

    live_parts: list[pd.DataFrame] = []
    if mode != "historical_only":
        if live_fp.is_file():
            live_parts.append(pd.read_parquet(live_fp))
        elif live_days.is_dir():
            for fp in sorted(live_days.glob("*.parquet")):
                live_parts.append(pd.read_parquet(fp))
    if live_parts:
        frames.append(pd.concat(live_parts, ignore_index=True))

    if not frames:
        return pd.DataFrame(columns=["Date", "Open", "High", "Low", "Close"])

    df = pd.concat(frames, ignore_index=True)
    df["Date"] = pd.to_datetime(df["Date"])
    df["_d"] = df["Date"].dt.date

    if mode == "hybrid":
        cut = _parse_cutover()
        if cut is not None and len(frames) >= 1:
            # rebuild: hist before cutover, live on/after
            hist = frames[0].copy()
            hist["Date"] = pd.to_datetime(hist["Date"])
            hist = hist.loc[hist["Date"].dt.date < cut]
            live = pd.concat(live_parts, ignore_index=True) if live_parts else pd.DataFrame()
            if not live.empty:
                live["Date"] = pd.to_datetime(live["Date"])
                live = live.loc[live["Date"].dt.date >= cut]
            df = pd.concat([hist, live], ignore_index=True)
            df["Date"] = pd.to_datetime(df["Date"])

    if start is not None:
        df = df.loc[df["Date"] >= pd.Timestamp(start)]
    if end is not None:
        df = df.loc[df["Date"] <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)]

    return (
        df.drop(columns=[c for c in ["_d"] if c in df.columns], errors="ignore")
        .drop_duplicates(subset=["Date"], keep="last")
        .sort_values("Date")
        .reset_index(drop=True)
    )


def load_vix_1m(
    start: str | date | None = None,
    end: str | date | None = None,
) -> pd.DataFrame:
    """Return VIX 1m with Datetime, Open, High, Low, Close, Volume."""
    mode = str(DATA_SOURCE_MODE).lower().strip()
    frames: list[pd.DataFrame] = []

    if mode != "live_only":
        vix_dir = REPO_DIR / "data" / "raw_data" / "india_vix"
        for fp in sorted(vix_dir.glob("INDIA_VIX_1m_*.parquet")) + sorted(
            vix_dir.glob("INDIA_VIX_1m_*.csv")
        ):
            try:
                raw = pd.read_parquet(fp) if fp.suffix.lower() == ".parquet" else pd.read_csv(fp)
            except Exception:
                continue
            if "Datetime" not in raw.columns:
                continue
            frames.append(raw)

    live_parts: list[pd.DataFrame] = []
    if mode != "historical_only":
        live_fp = Path(LIVE_PARQUET_DIR) / "vix" / "INDIA_VIX_1m.parquet"
        live_days = Path(LIVE_PARQUET_DIR) / "vix" / "days"
        if live_fp.is_file():
            live_parts.append(pd.read_parquet(live_fp))
        elif live_days.is_dir():
            for fp in sorted(live_days.glob("*.parquet")):
                live_parts.append(pd.read_parquet(fp))
        if live_parts:
            frames.append(pd.concat(live_parts, ignore_index=True))

    if not frames:
        return pd.DataFrame(columns=["Datetime", "Open", "High", "Low", "Close", "Volume"])

    if mode == "hybrid":
        cut = _parse_cutover()
        hist = pd.concat(
            [f for f in frames if True], ignore_index=True
        )  # placeholder simplified below
        # rebuild cleanly
        hist_frames = []
        if mode != "live_only":
            vix_dir = REPO_DIR / "data" / "raw_data" / "india_vix"
            for fp in sorted(vix_dir.glob("INDIA_VIX_1m_*.parquet")) + sorted(
                vix_dir.glob("INDIA_VIX_1m_*.csv")
            ):
                try:
                    raw = (
                        pd.read_parquet(fp)
                        if fp.suffix.lower() == ".parquet"
                        else pd.read_csv(fp)
                    )
                except Exception:
                    continue
                if "Datetime" in raw.columns:
                    hist_frames.append(raw)
        hist = pd.concat(hist_frames, ignore_index=True) if hist_frames else pd.DataFrame()
        live = pd.concat(live_parts, ignore_index=True) if live_parts else pd.DataFrame()
        if cut is not None:
            if not hist.empty:
                hist["Datetime"] = pd.to_datetime(hist["Datetime"])
                hist = hist.loc[hist["Datetime"].dt.date < cut]
            if not live.empty:
                live["Datetime"] = pd.to_datetime(live["Datetime"])
                live = live.loc[live["Datetime"].dt.date >= cut]
            df = pd.concat([hist, live], ignore_index=True)
        else:
            df = pd.concat([hist, live], ignore_index=True)
    else:
        df = pd.concat(frames, ignore_index=True)

    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if start is not None:
        df = df.loc[df["Datetime"] >= pd.Timestamp(start)]
    if end is not None:
        df = df.loc[
            df["Datetime"] <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        ]
    return (
        df.drop_duplicates(subset=["Datetime"], keep="last")
        .sort_values("Datetime")
        .reset_index(drop=True)
    )


def load_options_1m(
    year: int,
    start: str | date | None = None,
    end: str | date | None = None,
) -> pd.DataFrame:
    """
    Option 1m for a calendar year.
    Historical: NIFTY_OPTION_PROCESSED_{year}.parquet
    Live: compacted year file and/or day shards under live parquet.
    """
    mode = str(DATA_SOURCE_MODE).lower().strip()
    hist_fp = REPO_DIR / "data" / "features" / "v1" / "nifty" / f"NIFTY_OPTION_PROCESSED_{year}.parquet"
    live_year = Path(LIVE_PARQUET_DIR) / "options" / f"NIFTY_OPTION_1m_{year}.parquet"
    live_days = Path(LIVE_PARQUET_DIR) / "options" / str(year) / "days"

    hist = pd.DataFrame()
    live = pd.DataFrame()
    if mode != "live_only" and hist_fp.is_file():
        hist = pd.read_parquet(hist_fp)
        hist["Datetime"] = pd.to_datetime(hist["Datetime"])
    if mode != "historical_only":
        parts = []
        if live_year.is_file():
            parts.append(pd.read_parquet(live_year))
        elif live_days.is_dir():
            for fp in sorted(live_days.glob("*.parquet")):
                parts.append(pd.read_parquet(fp))
        if parts:
            live = pd.concat(parts, ignore_index=True)
            live["Datetime"] = pd.to_datetime(live["Datetime"])

    cut = _parse_cutover()
    if mode == "historical_only":
        df = hist
    elif mode == "live_only":
        df = live
    else:
        if cut is None:
            df = pd.concat([hist, live], ignore_index=True)
        else:
            if not hist.empty:
                hist = hist.loc[hist["Datetime"].dt.date < cut]
            if not live.empty:
                live = live.loc[live["Datetime"].dt.date >= cut]
            df = pd.concat([hist, live], ignore_index=True)

    if df.empty:
        return df
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    if start is not None:
        df = df.loc[df["Datetime"] >= pd.Timestamp(start)]
    if end is not None:
        df = df.loc[
            df["Datetime"] <= pd.Timestamp(end) + pd.Timedelta(days=1) - pd.Timedelta(seconds=1)
        ]
    subset = ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"]
    subset = [c for c in subset if c in df.columns]
    return df.drop_duplicates(subset=subset, keep="last").sort_values("Datetime").reset_index(drop=True)


def materialize_training_overlay(out_dir: Path | None = None) -> dict[str, Any]:
    """
    Write hybrid spot/vix/option snapshots the weekly pipeline can point at.
    Does not modify historical canonical files.

    historical_only: skip heavy option rewrite (pipeline keeps using canonical paths).
    hybrid/live_only: write overlay options for years that have live shards/files.
    """
    out = Path(out_dir or (LIVE_PARQUET_DIR / "training_overlay"))
    out.mkdir(parents=True, exist_ok=True)
    mode = str(DATA_SOURCE_MODE).lower().strip()
    wrote: list[str] = []
    notes: list[str] = []

    # Spot / VIX overlays are cheap enough in all modes
    spot = load_spot_1m()
    vix = load_vix_1m()
    if not spot.empty:
        fp = out / "NIFTY_SPOT.csv"
        spot.to_csv(fp, index=False)
        wrote.append(str(fp))
    if not vix.empty:
        fp = out / "INDIA_VIX_1m_overlay.parquet"
        vix.to_parquet(fp, index=False)
        wrote.append(str(fp))

    if mode == "historical_only":
        notes.append(
            "skipped option overlay rewrite in historical_only "
            "(use canonical NIFTY_OPTION_PROCESSED_*.parquet)"
        )
    else:
        years: set[int] = set()
        opt_root = Path(LIVE_PARQUET_DIR) / "options"
        if opt_root.is_dir():
            for p in opt_root.glob("NIFTY_OPTION_1m_*.parquet"):
                try:
                    years.add(int(p.stem.split("_")[-1]))
                except Exception:
                    pass
            for p in opt_root.glob("*"):
                if p.is_dir() and p.name.isdigit():
                    years.add(int(p.name))
        for y in sorted(years):
            opt = load_options_1m(y)
            if opt.empty:
                continue
            fp = out / f"NIFTY_OPTION_PROCESSED_{y}.parquet"
            opt.to_parquet(fp, index=False)
            wrote.append(str(fp))

    return {
        "ok": True,
        "mode": DATA_SOURCE_MODE,
        "cutover": str(_parse_cutover()) if _parse_cutover() else None,
        "overlay_dir": str(out),
        "wrote": wrote,
        "notes": notes,
    }
