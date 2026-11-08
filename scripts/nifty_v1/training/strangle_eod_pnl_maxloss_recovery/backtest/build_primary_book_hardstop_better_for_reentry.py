"""Build hardstop_better first-leg trades for the reentry notebook.

Writes primary_trades_all.csv under the caller-provided OUT_DIR. Does not read any
other backtest notebook's output — only models, combine/target features, and option tape.

Hardstop_better differs from pm_exit: gate_weekly + daily model + hard stop + trend exit
(NO recovery exit model on the first leg).
"""
from __future__ import annotations

import gc
import pickle
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pyarrow.parquet as pq


def _load_trend_maps(raw_option_dir: Path):
    spot_path = raw_option_dir / "NIFTY_SPOT.csv"
    df = pd.read_csv(spot_path, parse_dates=["Date"])
    df = df.loc[df["Date"] >= "2021-12-01"].copy()
    df["day"] = df["Date"].dt.normalize()
    df["minute"] = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    paths = {}
    for day, g in df.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        paths[pd.Timestamp(day)] = (
            g["minute"].to_numpy(dtype=np.int32),
            g["Close"].to_numpy(dtype=np.float64),
        )
    high = df.groupby("day")["High"].max()
    low = df.groupby("day")["Low"].min()
    close = (
        df.loc[df["minute"] == 15 * 60 + 15, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in high.index.sort_values()]
    c_map = {pd.Timestamp(d): float(close.loc[d]) for d in close.index}
    r_map = {}
    for i, d in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[d] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan
        if d not in c_map and len(paths[d][1]):
            c_map[d] = float(paths[d][1][-1])
    yday = {}
    for i, d in enumerate(days):
        yday[d] = c_map.get(days[i - 1]) if i else None
    return paths, r_map, yday


def build_primary_trades(cfg: SimpleNamespace, *, quiet: bool = False) -> pd.DataFrame:
    """Run the hardstop_better first-leg book using cfg fields."""
    root = Path(cfg.REPO_DIR)
    backtest_dir = Path(__file__).resolve().parent

    ns = {
        "Path": Path,
        "dt_time": dt_time,
        "np": np,
        "pd": pd,
        "pq": pq,
        "gc": gc,
        "pickle": pickle,
        "perf_counter": perf_counter,
        "REPO_DIR": root,
        "NIFTY_DIR": Path(cfg.NIFTY_DIR),
        "RAW_OPTION_DIR": Path(cfg.RAW_OPTION_DIR),
        "ENTRY_COMBINE": Path(cfg.ENTRY_COMBINE),
        "RECOVERY_COMBINE": Path(cfg.RECOVERY_COMBINE),
        "TARGET_DIR": Path(cfg.PRIMARY_TARGET_DIR),
        "ENTRY_MODEL_DIR": Path(cfg.ENTRY_MODEL_DIR),
        "DAILY_MODEL_DIR": Path(cfg.DAILY_MODEL_DIR),
        "RECOVERY_MODEL_DIR": Path(cfg.RECOVERY_MODEL_DIR),
        "OUT_DIR": Path(cfg.OUT_DIR),
        "ENTRY_PROB_THR": float(cfg.ENTRY_PROB_THR),
        "ENTRY_CLOCK_START": str(cfg.ENTRY_CLOCK_START),
        "ENTRY_CLOCK_END": str(cfg.ENTRY_CLOCK_END),
        "EXIT_PROB_CANDIDATES": list(cfg.EXIT_PROB_CANDIDATES),
        "EXIT_WINRATE_MIN": float(cfg.EXIT_WINRATE_MIN),
        "EXIT_USE_LAG1": bool(cfg.EXIT_USE_LAG1),
        # Primary hard-stop names expected by cell13 / cell11.
        "HARD_STOP_SWITCH_T": cfg.PRIMARY_HARD_STOP_SWITCH_T,
        "STOP_LOSS_BEFORE": float(cfg.PRIMARY_STOP_LOSS_BEFORE)
        if cfg.PRIMARY_STOP_LOSS_BEFORE is not None
        else None,
        "STOP_LOSS_AFTER": float(cfg.PRIMARY_STOP_LOSS_AFTER)
        if cfg.PRIMARY_STOP_LOSS_AFTER is not None
        else None,
        "HARD_STOP_START_T": cfg.HARD_STOP_START_T,
        "PRICE_LAG_MIN": int(cfg.PRICE_LAG_MIN),
        "RUN_YEARS": list(cfg.RUN_YEARS) if cfg.RUN_YEARS is not None else None,
        "START_2021": pd.Timestamp(cfg.START_2021),
        "LOOKUP_LEG_PRICES": bool(cfg.LOOKUP_LEG_PRICES),
        "NEAREST_ONLY": bool(cfg.NEAREST_ONLY),
        "EXCLUDE_WINGS": list(cfg.EXCLUDE_WINGS),
        "WEEKLY_PROB_THR": float(cfg.WEEKLY_PROB_THR),
        "DAILY_PROB_THR": float(cfg.DAILY_PROB_THR),
        "COMBINE_MODE": str(cfg.COMBINE_MODE),
        "ENTRY_INTERVAL_MIN": int(cfg.ENTRY_INTERVAL_MIN),
        "RECOVERY_INTERVAL_MIN": int(cfg.RECOVERY_INTERVAL_MIN),
        "TARGET_INTERVAL_MIN": int(cfg.TARGET_INTERVAL_MIN),
        "LOT_SIZE": int(cfg.LOT_SIZE),
        "CAPITAL_BASE": float(cfg.CAPITAL_BASE),
        "SLIP_ENTRY": float(cfg.SLIP_ENTRY),
        "SLIP_EXIT": float(cfg.SLIP_EXIT),
        "MONITOR_START_T": cfg.MONITOR_START_T,
        "MONITOR_END_T": cfg.MONITOR_END_T,
        "SESSION_EOD_T": cfg.SESSION_EOD_T,
        "TREND_ER_MIN": float(cfg.TREND_ER_MIN),
        "TREND_M_MIN": float(cfg.TREND_M_MIN),
        "TREND_M_SKIP": float(cfg.TREND_M_SKIP) if cfg.TREND_M_SKIP is not None else None,
        "EXIT_TREND_ER_MIN": cfg.EXIT_TREND_ER_MIN,
        "EXIT_TREND_M_MIN": cfg.EXIT_TREND_M_MIN,
        "EXIT_TREND_CONFIRM": int(cfg.EXIT_TREND_CONFIRM),
        "EXIT_TREND_START_T": cfg.EXIT_TREND_START_T,
        "PRED_COL": str(cfg.PRED_COL),
        "TREND_ANCHOR_MIN": 9 * 60 + 15,
    }

    class _MD(str):
        pass

    def display(*_a, **_k):
        return None

    def Markdown(x):
        return _MD(x)

    ns["display"] = display
    ns["Markdown"] = Markdown

    paths, r5, yday = _load_trend_maps(ns["RAW_OPTION_DIR"])
    ns["TREND_PATHS"] = paths
    ns["TREND_R5"] = r5
    ns["TREND_YDAY"] = yday

    def trend_at(day, signal_time):
        day = pd.Timestamp(day).normalize()
        packed = ns["TREND_PATHS"].get(day)
        sig_min = int(signal_time.hour) * 60 + int(signal_time.minute)
        if packed is None:
            return float("nan"), float("nan")
        mins, closes = packed
        mask = (mins >= ns["TREND_ANCHOR_MIN"]) & (mins <= sig_min)
        sub_m = mins[mask]
        sub_c = closes[mask]
        if len(sub_c) < 2 or int(sub_m[0]) != ns["TREND_ANCHOR_MIN"] or int(sub_m[-1]) != sig_min:
            er = float("nan")
            p_t = float("nan")
        else:
            p0 = float(sub_c[0])
            p_t = float(sub_c[-1])
            path = float(np.abs(np.diff(sub_c)).sum())
            er = abs(p_t - p0) / path if path > 0 else float("nan")
        c_y = ns["TREND_YDAY"].get(day)
        r5v = ns["TREND_R5"].get(day, float("nan"))
        if not (np.isfinite(p_t) and c_y is not None and np.isfinite(r5v) and c_y > 0 and r5v > 0):
            mval = float("nan")
        else:
            mval = abs(p_t - float(c_y)) / (float(c_y) * float(r5v))
        return (
            float(er) if np.isfinite(er) else float("nan"),
            float(mval) if np.isfinite(mval) else float("nan"),
        )

    ns["trend_at"] = trend_at

    for cell_i in (7, 9, 11, 13):
        src = backtest_dir / f"_hardstop_better_primary_cell{cell_i}.py"
        code = src.read_text(encoding="utf-8")
        exec(compile(code, src.name, "exec"), ns, ns)

    run_years = ns["run_years"]
    weeks = ns["weeks"]
    run_week = ns["run_week"]
    attach_leg_prices = ns["attach_leg_prices"]
    clear_leg_cache = ns["clear_leg_cache"]
    entry_cache = ns["entry_cache"]

    all_trades = []
    t_all = perf_counter()
    for year in run_years:
        entry_cache.clear()
        clear_leg_cache()
        year_weeks = weeks.loc[weeks["year"] == year]
        if not quiet:
            print(f"\n==== {year} | {len(year_weeks)} OOT weeks ====")
        year_rows: list[dict] = []
        for _, w in year_weeks.iterrows():
            if not quiet:
                print(f"-- OOT {w['oot_monday']} -> {pd.Timestamp(w['friday']).date()}", flush=True)
            week_rows = run_week(w["monday"], w["friday"], w["oot_monday"])
            year_rows.extend(week_rows)
        year_trades = pd.DataFrame(year_rows)
        if year_trades.empty:
            continue
        year_trades = attach_leg_prices(year_trades)
        clear_leg_cache()
        all_trades.append(year_trades)
        gc.collect()

    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    if trades.empty:
        raise RuntimeError("No primary trades produced")
    if not quiet:
        print(f"Primary build done in {(perf_counter() - t_all) / 60:.1f} min | rows={len(trades)}")
    return trades


def build_and_save_primary(cfg: SimpleNamespace, out_csv: Path, *, quiet: bool = False) -> pd.DataFrame:
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    trades = build_primary_trades(cfg, quiet=quiet)
    trades.to_csv(out_csv, index=False)
    if not quiet:
        print(f"Saved primary book -> {out_csv}")
    return trades


if __name__ == "__main__":
    raise SystemExit("Import build_and_save_primary from the reentry notebook Config.")
