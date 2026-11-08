"""Build directional one-leg BUY (premium %) and SELL (capital %) horizon target notebooks."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def md(src: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}


def code(src: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def write_nb(path: Path, cells: list[dict]) -> None:
    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "cells": cells,
    }
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("Wrote", path, "cells", len(cells))


# ---------------------------------------------------------------------------
# Shared simulation core (parameterized by SIDE_MODE)
# ---------------------------------------------------------------------------

CORE_HELPERS = r'''
def processed_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def target_path(year: int, quarter: int) -> Path:
    return OUT_DIR / f"{FILE_STEM}_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"


def list_years() -> list[int]:
    years = []
    for fp in sorted(NIFTY_DIR.glob("NIFTY_OPTION_PROCESSED_*.parquet")):
        try:
            years.append(int(fp.stem.rsplit("_", 1)[-1]))
        except ValueError:
            continue
    return years


def _minute_stamp(day: pd.Timestamp, minute: int) -> pd.Timestamp:
    return pd.Timestamp(day) + pd.Timedelta(minutes=int(minute))


def _wide(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        return pd.DataFrame()
    use = frame.drop_duplicates(["minute", "StrikePrice"], keep="last")
    wide = use.pivot(index="minute", columns="StrikePrice", values="Option_Close").sort_index()
    wide.columns = wide.columns.astype(float)
    return wide


def _side_arrays(wide: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if wide.empty:
        return np.empty(0, dtype=int), np.empty(0, dtype=float), np.empty((0, 0), dtype=float)
    return (
        wide.index.to_numpy(dtype=int),
        wide.columns.to_numpy(dtype=float),
        wide.to_numpy(dtype=float),
    )


def _exit_minute_at_or_before(minutes: np.ndarray, entry_min: int, horizon_min: int) -> int | None:
    """Last path minute with entry < m <= min(entry+horizon, session end)."""
    target = int(entry_min) + int(horizon_min)
    if target > EOD_MIN:
        target = EOD_MIN
    win = minutes[(minutes > entry_min) & (minutes <= target)]
    if len(win) == 0:
        return None
    return int(win[-1])


def _leg_rows(
    day: pd.Timestamp,
    side: str,
    minutes: np.ndarray,
    strikes: np.ndarray,
    values: np.ndarray,
    entry_min: int,
    strike: float,
    wing_k: int,
    expiry: pd.Timestamp,
    spot: float,
    atm: float,
    step: float,
) -> dict | None:
    if len(minutes) == 0:
        return None
    col_hit = np.flatnonzero(np.isclose(strikes, strike))
    if len(col_hit) == 0:
        return None
    # need entry bar
    entry_hit = np.flatnonzero(minutes == entry_min)
    if len(entry_hit) == 0:
        return None
    entry_i = int(entry_hit[0])
    col = int(col_hit[0])
    raw0 = float(values[entry_i, col])
    if not (np.isfinite(raw0) and raw0 > 0):
        return None

    if SIDE_MODE == "buy":
        entry_px = raw0 * (1.0 + SLIPPAGE_ENTRY_PCT / 100.0)
    else:
        entry_px = raw0 * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)
    if not (np.isfinite(entry_px) and entry_px > 0):
        return None

    row: dict = {
        "Datetime": _minute_stamp(day, entry_min),
        "TradeDate": pd.Timestamp(day),
        "side": side,
        "wing_k": int(wing_k),
        "strike": float(strike),
        "ExpiryDate": pd.Timestamp(expiry),
        "Spot_Close": float(spot),
        "atm_strike": float(atm),
        "strike_step": float(step),
        "entry_premium": float(entry_px),
        "lot_size": LOT_SIZE,
        "slippage_entry_pct": SLIPPAGE_ENTRY_PCT,
        "slippage_exit_pct": SLIPPAGE_EXIT_PCT,
        "trade_side": SIDE_MODE,
    }
    if SIDE_MODE == "sell":
        row["capital_base"] = CAPITAL_BASE

    # index minutes for exit lookup
    min_to_i = {int(m): i for i, m in enumerate(minutes)}
    ok_all = True
    for hmin, suf in HORIZONS:
        exit_m = _exit_minute_at_or_before(minutes, entry_min, hmin)
        if exit_m is None or exit_m not in min_to_i:
            ok_all = False
            break
        raw_x = float(values[min_to_i[exit_m], col])
        if not (np.isfinite(raw_x) and raw_x > 0):
            ok_all = False
            break
        if SIDE_MODE == "buy":
            exit_px = raw_x * (1.0 - SLIPPAGE_EXIT_PCT / 100.0)
            points = exit_px - entry_px
            ret = float(100.0 * points / entry_px) if entry_px > 0 else float("nan")
        else:
            exit_px = raw_x * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)
            points = entry_px - exit_px
            ret = float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0
        row[f"exit_datetime_{suf}"] = _minute_stamp(day, exit_m)
        row[f"exit_premium_{suf}"] = float(exit_px)
        row[f"premium_points_delta_{suf}"] = float(points)
        row[f"pnl_rupees_{suf}"] = float(points) * float(LOT_SIZE)
        row[f"return_{suf}_pct"] = ret
        if SIDE_MODE == "buy":
            row[f"premium_pnl_{suf}_pct"] = ret  # alias
    if not ok_all:
        return None
    return row


def simulate_day(day: pd.Timestamp, day_opt: pd.DataFrame) -> list[dict]:
    """One row per (side=PE|CE, wing) at each entry minute — nearest expiry only."""
    if day_opt.empty:
        return []
    day = pd.Timestamp(day).normalize()
    opt = day_opt.loc[day_opt["ExpiryDate"] >= day]
    if opt.empty:
        return []
    nearest = opt["ExpiryDate"].min()
    sub = opt.loc[opt["ExpiryDate"] == nearest]
    if sub.empty:
        return []
    pe_w = _wide(sub.loc[sub["CE_PE"] == "PE", ["minute", "StrikePrice", "Option_Close"]])
    ce_w = _wide(sub.loc[sub["CE_PE"] == "CE", ["minute", "StrikePrice", "Option_Close"]])
    pe_m, pe_s, pe_v = _side_arrays(pe_w)
    ce_m, ce_s, ce_v = _side_arrays(ce_w)
    spot = sub.groupby("minute")["Spot_Close"].last()
    entry_minutes = [
        int(m)
        for m in sorted(set(pe_m.tolist()).union(ce_m.tolist()))
        if ENTRY_START_MIN <= int(m) <= ENTRY_END_MIN
    ]
    rows: list[dict] = []
    for entry_min in entry_minutes:
        spot_px = float(spot.get(entry_min, np.nan))
        if not np.isfinite(spot_px):
            continue
        listed: list[float] = []
        for minutes, strikes, values in ((pe_m, pe_s, pe_v), (ce_m, ce_s, ce_v)):
            hit = np.flatnonzero(minutes == entry_min)
            if len(hit) == 0:
                continue
            quote = values[int(hit[0])]
            listed.extend(float(s) for s, px in zip(strikes, quote) if np.isfinite(px) and px > 0)
        if not listed:
            continue
        strikes = np.unique(np.asarray(listed, dtype=float))
        atm = float(strikes[int(np.argmin(np.abs(strikes - spot_px)))])
        step = float(np.median(np.diff(strikes))) if len(strikes) > 1 else 50.0
        if not np.isfinite(step) or step <= 0:
            step = 50.0
        for wing_k in range(WING_MIN, WING_MAX + 1):
            put_row = _leg_rows(
                day, "PE", pe_m, pe_s, pe_v, entry_min, atm - wing_k * step, wing_k, nearest, spot_px, atm, step
            )
            call_row = _leg_rows(
                day, "CE", ce_m, ce_s, ce_v, entry_min, atm + wing_k * step, wing_k, nearest, spot_px, atm, step
            )
            if put_row is not None:
                rows.append(put_row)
            if call_row is not None:
                rows.append(call_row)
    return rows


def load_year(year: int) -> pd.DataFrame:
    fp = processed_path(year)
    df = pd.read_parquet(fp, columns=OPTION_COLS)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["CE_PE"] = df["CE_PE"].astype(str).str.upper()
    df["StrikePrice"] = df["StrikePrice"].astype(float)
    df["Option_Close"] = pd.to_numeric(df["Option_Close"], errors="coerce")
    df["Spot_Close"] = pd.to_numeric(df["Spot_Close"], errors="coerce")
    df = df.loc[df["Option_Close"] > 0].copy()
    # keep through session end so horizon exits past 14:00 still resolve
    minute = df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute
    df = df.loc[(minute >= ENTRY_START_MIN) & (minute <= EOD_MIN)].copy()
    df["minute"] = (df["Datetime"].dt.hour * 60 + df["Datetime"].dt.minute).astype(int)
    df["TradeDate"] = df["Datetime"].dt.normalize()
    return df
'''

RUN_CELL = r'''
years = list_years() if YEARS is None else list(YEARS)
if not years:
    raise FileNotFoundError(f"No NIFTY_OPTION_PROCESSED_*.parquet under {NIFTY_DIR}")
print("Years:", years)
print("SIDE_MODE:", SIDE_MODE, "| HORIZONS:", HORIZONS)

summaries: list[dict] = []
for year in years:
    print(f"\n=== {year} ===", flush=True)
    year_df = load_year(year)
    print(f"  option rows in window: {len(year_df):,}", flush=True)
    by_quarter: dict[int, list[dict]] = {1: [], 2: [], 3: [], 4: []}
    days = list(year_df.groupby("TradeDate", sort=True))
    for i, (day, day_opt) in enumerate(days, start=1):
        quarter = int((pd.Timestamp(day).month - 1) // 3 + 1)
        out_pq = target_path(year, quarter)
        if out_pq.exists() and not FORCE_REBUILD:
            continue
        by_quarter[quarter].extend(simulate_day(day, day_opt))
        if i % 20 == 0 or i == len(days):
            print(f"  {pd.Timestamp(day).date()} days {i}/{len(days)}", flush=True)
    del year_df
    gc.collect()
    for quarter, rows in by_quarter.items():
        out_pq = target_path(year, quarter)
        if out_pq.exists() and not FORCE_REBUILD:
            print("  reuse", out_pq.name)
            summaries.append({"year": year, "quarter": quarter, "rows": None, "path": str(out_pq), "reused": True})
            continue
        if not rows:
            print(f"  Q{quarter}: no rows")
            continue
        out = pd.DataFrame(rows).sort_values(["Datetime", "side", "wing_k"]).reset_index(drop=True)
        if SAVE_OUTPUT:
            out.to_parquet(out_pq, index=False)
            print(f"  saved {out_pq.name} rows={len(out):,}", flush=True)
            # small reference CSV once
            if year == REFERENCE_CSV_YEAR and quarter == REFERENCE_CSV_QUARTER:
                csv_path = OUT_DIR / f"{FILE_STEM}_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.csv"
                out.head(REFERENCE_CSV_MAX_ROWS).to_csv(csv_path, index=False)
                print("  reference CSV", csv_path.name)
        row_sum = {
            "year": year,
            "quarter": quarter,
            "rows": int(len(out)),
            "path": str(out_pq),
            "reused": False,
            "n_pe": int((out["side"] == "PE").sum()),
            "n_ce": int((out["side"] == "CE").sum()),
        }
        for _, suf in HORIZONS:
            col = f"return_{suf}_pct"
            row_sum[f"{suf}_mean"] = float(out[col].mean())
            row_sum[f"{suf}_winrate"] = float((out[col] > 0).mean())
        summaries.append(row_sum)
        del out
    gc.collect()

summary = pd.DataFrame(summaries)
display(summary)
built = summary.loc[~summary["reused"], "rows"].sum() if len(summary) and "rows" in summary.columns else 0
print(f"Done. Newly labelled rows: {int(built) if pd.notna(built) else 0:,}")
'''

SAMPLE_CELL = r'''
saved = sorted(OUT_DIR.glob(f"{FILE_STEM}_*_Q*_{SAVE_INTERVAL_MIN}m.parquet"))
print(f"Parquets: {len(saved)}")
if not saved:
    raise FileNotFoundError(f"No outputs under {OUT_DIR}")
sample = pd.read_parquet(saved[min(len(saved) - 1, 4)])
print("file:", saved[min(len(saved) - 1, 4)].name)
print("rows:", len(sample), "| columns:", list(sample.columns))
display(sample.head(8))
ret_cols = [f"return_{suf}_pct" for _, suf in HORIZONS]
by_side = (
    sample.groupby("side")[ret_cols]
    .agg(["count", "mean"])
    .round(4)
)
display(Markdown("### By side (PE vs CE) — sample file"))
display(by_side)
display(sample[ret_cols + ["entry_premium", "wing_k", "side"]].describe())
'''


def build_buy() -> None:
    cells = []
    cells.append(
        md(
            """# Nifty — directional **BUY** one-leg (PE / CE separate) · premium return % · **09:45→14:00**

Long **one** option at a time (either PE or CE), nearest expiry, wings **0–10**.

Entry every minute **09:45 through 14:00** inclusive. Labels are **premium return %** (debit / premium normalized — **not** ₹2,25,000 margin) at:

| Horizon | Exit |
|---------|------|
| **10m** | entry + 10 minutes |
| **15m** | entry + 15 minutes |
| **20m** | entry + 20 minutes |
| **30m** | entry + 30 minutes |

Same buy leakage style as `target_variable_nifty_buy_strangle_pnl_eod_0945_1200_1m`:

```
entry = Option_Close * (1 + 0.05/100)   # buy: pay more
exit  = Option_Close * (1 - 0.05/100)   # sell-to-close: receive less
points = exit - entry
return_pct = points / entry * 100
pnl_rupees = points * 65
```

`side` column is `PE` or `CE`. One row per `(Datetime, side, wing_k)`.

### Output
`data/features/v1/nifty/target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400/`  
`NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400_{year}_Q{q}_1m.parquet`

**Join keys:** `Datetime`, `side`, `strike`, `ExpiryDate` (also `wing_k`)
"""
        )
    )
    cells.append(
        code(
            """from __future__ import annotations

import gc
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Markdown, display
"""
        )
    )
    cells.append(
        code(
            """def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
YEARS: list[int] | None = [2021, 2022, 2023, 2024, 2025, 2026]
SAVE_OUTPUT = True
FORCE_REBUILD = True

SIDE_MODE = "buy"  # long one leg — premium return %
LOT_SIZE = 65
SLIPPAGE_ENTRY_PCT = 0.05
SLIPPAGE_EXIT_PCT = 0.05
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(14, 0)
SESSION_END = dt_time(15, 15)
WING_MIN = 0
WING_MAX = 10

HORIZONS: list[tuple[int, str]] = [(10, "10m"), (15, "15m"), (20, "20m"), (30, "30m")]

ENTRY_START_MIN = ENTRY_START.hour * 60 + ENTRY_START.minute
ENTRY_END_MIN = ENTRY_END.hour * 60 + ENTRY_END.minute
EOD_MIN = SESSION_END.hour * 60 + SESSION_END.minute

OPTION_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE_PE",
    "Option_Close",
    "Spot_Close",
]

REFERENCE_CSV_YEAR = 2024
REFERENCE_CSV_QUARTER = 1
REFERENCE_CSV_MAX_ROWS = 20_000
FILE_STEM = "NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400"

print("Repo:", REPO_DIR)
print("Out:", OUT_DIR)
print(
    f"BUY one-leg | entry {ENTRY_START.strftime('%H:%M')}-{ENTRY_END.strftime('%H:%M')} | "
    f"exits={[h[1] for h in HORIZONS]} | wings {WING_MIN}-{WING_MAX} | "
    f"return=points/entry_premium*100 | leak={SLIPPAGE_ENTRY_PCT}%/{SLIPPAGE_EXIT_PCT}%"
)
"""
        )
    )
    cells.append(md("## Helpers — nearest expiry, PE & CE wings, horizon marks"))
    cells.append(code(CORE_HELPERS.lstrip("\n")))
    cells.append(md("## Run year / quarter"))
    cells.append(code(RUN_CELL.lstrip("\n")))
    cells.append(md("## Sample"))
    cells.append(code(SAMPLE_CELL.lstrip("\n")))
    write_nb(HERE / "target_variable_nifty_directional_buy_one_leg_0945_1400_1m.ipynb", cells)


def build_sell() -> None:
    cells = []
    cells.append(
        md(
            """# Nifty — directional **SELL** one-leg (PE / CE separate) · capital return % · **09:45→14:00**

Short **one** option at a time (either PE or CE), nearest expiry, wings **0–10**.

Entry every minute **09:45 through 14:00** inclusive. Labels are **capital return % on ₹2,25,000** (same as existing sell / one-leg EOD methodology) at:

| Horizon | Exit |
|---------|------|
| **10m** | entry + 10 minutes |
| **15m** | entry + 15 minutes |
| **20m** | entry + 20 minutes |
| **30m** | entry + 30 minutes |
| **1h** | entry + 60 minutes |

```
entry = Option_Close * (1 - 0.5/100)   # sell: receive less
exit  = Option_Close * (1 + 0.5/100)   # buy-to-cover: pay more
points = entry - exit
return_pct = points * 65 / 225000 * 100
```

`side` column is `PE` or `CE`. One row per `(Datetime, side, wing_k)`.

### Output
`data/features/v1/nifty/target_variable_directional_sell_one_leg_10_15_20_30m_1h_0945_1400/`  
`NIFTY_TARGET_DIR_SELL_ONE_LEG_10_15_20_30M_1H_0945_1400_{year}_Q{q}_1m.parquet`

**Join keys:** `Datetime`, `side`, `strike`, `ExpiryDate` (also `wing_k`)
"""
        )
    )
    cells.append(
        code(
            """from __future__ import annotations

import gc
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd
from IPython.display import Markdown, display
"""
        )
    )
    cells.append(
        code(
            """def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    while True:
        if (p / "data" / "features").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise FileNotFoundError("workspace root not found")
        p = p.parent


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
OUT_DIR = NIFTY_DIR / "target_variable_directional_sell_one_leg_10_15_20_30m_1h_0945_1400"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SAVE_INTERVAL_MIN = 1
YEARS: list[int] | None = [2021, 2022, 2023, 2024, 2025, 2026]
SAVE_OUTPUT = True
FORCE_REBUILD = True

SIDE_MODE = "sell"  # short one leg — capital return % on margin
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(14, 0)
SESSION_END = dt_time(15, 15)
WING_MIN = 0
WING_MAX = 10

HORIZONS: list[tuple[int, str]] = [
    (10, "10m"),
    (15, "15m"),
    (20, "20m"),
    (30, "30m"),
    (60, "1h"),
]

ENTRY_START_MIN = ENTRY_START.hour * 60 + ENTRY_START.minute
ENTRY_END_MIN = ENTRY_END.hour * 60 + ENTRY_END.minute
EOD_MIN = SESSION_END.hour * 60 + SESSION_END.minute

OPTION_COLS = [
    "Datetime",
    "ExpiryDate",
    "StrikePrice",
    "CE_PE",
    "Option_Close",
    "Spot_Close",
]

REFERENCE_CSV_YEAR = 2024
REFERENCE_CSV_QUARTER = 1
REFERENCE_CSV_MAX_ROWS = 20_000
FILE_STEM = "NIFTY_TARGET_DIR_SELL_ONE_LEG_10_15_20_30M_1H_0945_1400"

print("Repo:", REPO_DIR)
print("Out:", OUT_DIR)
print(
    f"SELL one-leg | entry {ENTRY_START.strftime('%H:%M')}-{ENTRY_END.strftime('%H:%M')} | "
    f"exits={[h[1] for h in HORIZONS]} | wings {WING_MIN}-{WING_MAX} | "
    f"return=points*LOT/CAPITAL*100 | CAPITAL={CAPITAL_BASE:,.0f} | "
    f"leak={SLIPPAGE_ENTRY_PCT}%/{SLIPPAGE_EXIT_PCT}%"
)
"""
        )
    )
    cells.append(md("## Helpers — nearest expiry, PE & CE wings, horizon marks"))
    cells.append(code(CORE_HELPERS.lstrip("\n")))
    cells.append(md("## Run year / quarter"))
    cells.append(code(RUN_CELL.lstrip("\n")))
    cells.append(md("## Sample"))
    cells.append(code(SAMPLE_CELL.lstrip("\n")))
    write_nb(HERE / "target_variable_nifty_directional_sell_one_leg_0945_1400_1m.ipynb", cells)


if __name__ == "__main__":
    build_buy()
    build_sell()
