"""Walk-forward entry thr (no same-month peek) + clips vs locked month map.

Ideas:
  A) For each calendar month M: fit thr on last 3 months strictly before M
  B) For each OOT week: fit thr on prior 1 calendar month (or ~21/63 trading days)
  C) Same fits, then clip/floor; optional blend with weekly val_thr120

Fit objective: max sum_ret on fit window with fixed stack
  (skip wing0, S/R, path=0.45, max_n=2, cd=15). No 5m SL (speed).
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402

LOT, CAP = 65, 225_000.0
UNSEEN = {
    (2022, 2),
    (2022, 8),
    (2023, 3),
    (2023, 9),
    (2024, 4),
    (2024, 10),
    (2025, 5),
    (2025, 11),
    (2026, 9),
    (2026, 10),
    (2026, 11),
}
MONTH_LOCKED = {
    1: 0.7,
    2: 0.7185,
    3: 0.7465,
    4: 0.7675,
    5: 0.722,
    6: 0.757,
    7: 0.708,
    8: 0.75,
    9: 0.771,
    10: 0.7,
    11: 0.778,
    12: 0.736,
}
THR_GRID = np.round(np.arange(0.55, 0.86, 0.01), 2)
DEFAULT_THR = 0.75


def ppt(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def build_path_exit_cache(pack: dict, thr_path: float = 0.45) -> dict[int, dict]:
    out: dict[int, dict] = {}
    for tid, st in pack.items():
        ex = B._simulate_path_exit_pack(st, thr_path=float(thr_path), stop_loss=None)
        out[int(tid)] = {
            "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
            "return_pct": float(ex["return_pct"]),
        }
    return out


def simulate_with_row_thr(
    entries_in: pd.DataFrame,
    thr_by_index: pd.Series,
    path_exits: dict[int, dict],
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr = thr_by_index.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd = pd.Timedelta(minutes=15)
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n = 0
        for _, row in gday.iterrows():
            ts = pd.Timestamp(row["entry_datetime"])
            if ts < next_ok:
                continue
            n += 1
            pe = path_exits.get(int(row["trade_id"]))
            if pe is None:
                exit_dt = ts + pd.Timedelta(minutes=120)
                ret = np.nan
            else:
                exit_dt = pe["exit_datetime"]
                ret = pe["return_pct"]
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "return_pct": ret,
                    "exit_datetime": exit_dt,
                }
            )
            if n >= 2:
                break
            next_ok = exit_dt + cd
    return pd.DataFrame(trades)


def summ(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"n": 0, "sum": 0.0, "ppt": float("nan"), "win": float("nan")}
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = int(len(tr))
    s = float(r.sum())
    return {
        "n": n,
        "sum": round(s, 2),
        "ppt": round(ppt(s, n), 2),
        "win": round(float((r > 0).mean()), 3),
    }


def best_thr_on(entries: pd.DataFrame, path_exits: dict, min_trades: int = 8) -> float:
    """Grid thr on a fit window; return DEFAULT if too thin."""
    if entries is None or entries.empty:
        return float(DEFAULT_THR)
    best_s, best_t = -1e18, float(DEFAULT_THR)
    idx = entries.index
    for thr in THR_GRID:
        thr_s = pd.Series(float(thr), index=idx)
        tr = simulate_with_row_thr(entries, thr_s, path_exits)
        if len(tr) < int(min_trades):
            continue
        s = float(pd.to_numeric(tr["return_pct"], errors="coerce").sum())
        if s > best_s:
            best_s, best_t = s, float(thr)
    return float(best_t)


def ym_key(y: int, m: int) -> int:
    return int(y) * 12 + int(m)


def prior_months_mask(e: pd.DataFrame, y: int, m: int, n_months: int) -> np.ndarray:
    """Rows whose (year,month) are in the n_months strictly before (y,m)."""
    target = ym_key(y, m)
    keys = e["year"].astype(int) * 12 + e["month"].astype(int)
    return ((keys < target) & (keys >= target - int(n_months))).to_numpy()


def build_thr_series(entries: pd.DataFrame, thr_map_row: pd.Series) -> pd.Series:
    return thr_map_row.reindex(entries.index).astype(float)


def apply_post(
    thr: pd.Series,
    *,
    floor: float | None = None,
    hi: float | None = None,
    blend_val: pd.Series | None = None,
    blend: str = "none",
) -> pd.Series:
    t = thr.astype(float).copy()
    if blend_val is not None and blend == "max":
        t = np.maximum(t.to_numpy(), blend_val.reindex(t.index).astype(float).to_numpy())
        t = pd.Series(t, index=thr.index)
    elif blend_val is not None and blend == "mean":
        t = 0.5 * t.to_numpy() + 0.5 * blend_val.reindex(t.index).astype(float).to_numpy()
        t = pd.Series(t, index=thr.index)
    if floor is not None:
        t = np.maximum(t.to_numpy(), float(floor))
        t = pd.Series(t, index=thr.index)
    if hi is not None:
        t = np.minimum(t.to_numpy(), float(hi))
        t = pd.Series(t, index=thr.index)
    return t.astype(float)


def fit_thr_by_month(
    entries: pd.DataFrame,
    path_exits: dict,
    *,
    n_prior_months: int,
) -> pd.Series:
    """One thr per row from fit on prior n calendar months (no same month)."""
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    pairs = (
        entries[["year", "month"]]
        .drop_duplicates()
        .sort_values(["year", "month"])
        .itertuples(index=False)
    )
    cache: dict[tuple[int, int], float] = {}
    for y, m in pairs:
        y, m = int(y), int(m)
        if (y, m) not in cache:
            mask = prior_months_mask(entries, y, m, n_prior_months)
            cache[(y, m)] = best_thr_on(entries.loc[mask], path_exits)
            print(
                f"  month-fit {y}-{m:02d} prior={n_prior_months}m thr={cache[(y, m)]:.2f} "
                f"fit_rows={int(mask.sum())}",
                flush=True,
            )
        thr = cache[(y, m)]
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = thr
    return out.fillna(DEFAULT_THR)


def fit_thr_by_week(
    entries: pd.DataFrame,
    path_exits: dict,
    *,
    lookback_days: int,
) -> pd.Series:
    """One thr per OOT week from entries with TradeDate in (mon-lookback, mon)."""
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    e = entries.copy()
    e["TradeDate"] = pd.to_datetime(e["TradeDate"])
    e["oot_monday"] = pd.to_datetime(e["oot_monday"])
    weeks = sorted(e["oot_monday"].dropna().unique())
    for i, mon in enumerate(weeks):
        mon = pd.Timestamp(mon).normalize()
        start = mon - pd.Timedelta(days=int(lookback_days))
        fit = e.loc[(e["TradeDate"] >= start) & (e["TradeDate"] < mon)]
        thr = best_thr_on(fit, path_exits, min_trades=5)
        sel = e["oot_monday"] == mon
        out.loc[sel] = thr
        if (i + 1) % 20 == 0 or i == 0 or i == len(weeks) - 1:
            print(
                f"  week-fit [{i+1}/{len(weeks)}] {mon.date()} lb={lookback_days}d "
                f"thr={thr:.2f} fit_n={len(fit)}",
                flush=True,
            )
    return out.fillna(DEFAULT_THR)


def eval_scheme(
    tag: str,
    thr: pd.Series,
    entries: pd.DataFrame,
    path_exits: dict,
    unseen: np.ndarray,
) -> dict:
    tr_all = simulate_with_row_thr(entries, thr, path_exits)
    tr_t = simulate_with_row_thr(entries.loc[~unseen], thr.loc[~unseen], path_exits)
    tr_u = simulate_with_row_thr(entries.loc[unseen], thr.loc[unseen], path_exits)
    sa, st, su = map(summ, (tr_all, tr_t, tr_u))
    print(
        f"{tag:36s} ALL={sa} TUNE={st} UNSEEN={su}",
        flush=True,
    )
    return {
        "tag": tag,
        "all_sum": sa["sum"],
        "all_ppt": sa["ppt"],
        "all_n": sa["n"],
        "tune_sum": st["sum"],
        "tune_ppt": st["ppt"],
        "unseen_sum": su["sum"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "thr_mean": float(thr.mean()),
        "thr_min": float(thr.min()),
        "thr_max": float(thr.max()),
    }


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out_dir = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    pack = B._build_step_pack(pd.read_parquet(enr / "scored_path_steps_trend.parquet"))
    print("Caching path exits at thr_path=0.45 ...", flush=True)
    path_exits = build_path_exit_cache(pack, 0.45)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])
    val = entries["val_thr120"].astype(float)

    rows: list[dict] = []

    # baselines
    thr_month = entries["month"].astype(int).map(MONTH_LOCKED).astype(float)
    rows.append(eval_scheme("baseline_month_locked", thr_month, entries, path_exits, unseen))
    rows.append(eval_scheme("baseline_val_raw", val, entries, path_exits, unseen))
    rows.append(
        eval_scheme(
            "baseline_val_floor_0.75",
            apply_post(val, floor=0.75),
            entries,
            path_exits,
            unseen,
        )
    )

    print("\n=== Fit prior 3 calendar months (no same-month) ===", flush=True)
    thr_m3 = fit_thr_by_month(entries, path_exits, n_prior_months=3)
    for tag, thr in [
        ("wf_prior3m_raw", thr_m3),
        ("wf_prior3m_floor0.70", apply_post(thr_m3, floor=0.70)),
        ("wf_prior3m_floor0.75", apply_post(thr_m3, floor=0.75)),
        ("wf_prior3m_clip_0.70_0.90", apply_post(thr_m3, floor=0.70, hi=0.90)),
        ("wf_prior3m_clip_0.75_0.90", apply_post(thr_m3, floor=0.75, hi=0.90)),
        (
            "wf_prior3m_max(val)_floor0.75",
            apply_post(thr_m3, floor=0.75, blend_val=val, blend="max"),
        ),
    ]:
        rows.append(eval_scheme(tag, thr, entries, path_exits, unseen))

    print("\n=== Fit prior 1 calendar month ===", flush=True)
    thr_m1 = fit_thr_by_month(entries, path_exits, n_prior_months=1)
    for tag, thr in [
        ("wf_prior1m_raw", thr_m1),
        ("wf_prior1m_floor0.75", apply_post(thr_m1, floor=0.75)),
        ("wf_prior1m_clip_0.70_0.90", apply_post(thr_m1, floor=0.70, hi=0.90)),
        (
            "wf_prior1m_max(val)_floor0.75",
            apply_post(thr_m1, floor=0.75, blend_val=val, blend="max"),
        ),
    ]:
        rows.append(eval_scheme(tag, thr, entries, path_exits, unseen))

    print("\n=== Fit prior 6 calendar months ===", flush=True)
    thr_m6 = fit_thr_by_month(entries, path_exits, n_prior_months=6)
    for tag, thr in [
        ("wf_prior6m_floor0.75", apply_post(thr_m6, floor=0.75)),
        ("wf_prior6m_clip_0.70_0.90", apply_post(thr_m6, floor=0.70, hi=0.90)),
    ]:
        rows.append(eval_scheme(tag, thr, entries, path_exits, unseen))

    print("\n=== Fit by week: lookback 30d / 63d / 90d ===", flush=True)
    for lb in (30, 63, 90):
        print(f"-- lookback {lb}d --", flush=True)
        thr_w = fit_thr_by_week(entries, path_exits, lookback_days=lb)
        rows.append(
            eval_scheme(f"wf_week_lb{lb}d_raw", thr_w, entries, path_exits, unseen)
        )
        rows.append(
            eval_scheme(
                f"wf_week_lb{lb}d_floor0.75",
                apply_post(thr_w, floor=0.75),
                entries,
                path_exits,
                unseen,
            )
        )
        rows.append(
            eval_scheme(
                f"wf_week_lb{lb}d_clip_0.70_0.90",
                apply_post(thr_w, floor=0.70, hi=0.90),
                entries,
                path_exits,
                unseen,
            )
        )
        rows.append(
            eval_scheme(
                f"wf_week_lb{lb}d_max(val)_f0.75",
                apply_post(thr_w, floor=0.75, blend_val=val, blend="max"),
                entries,
                path_exits,
                unseen,
            )
        )

    g = pd.DataFrame(rows).sort_values(
        ["unseen_sum", "all_sum", "unseen_ppt"], ascending=False
    )
    outp = out_dir / "explore_walkforward_thr.csv"
    g.to_csv(outp, index=False)
    print("\nWrote", outp, flush=True)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "tune_sum",
        "unseen_sum",
        "unseen_ppt",
        "all_n",
        "unseen_n",
        "thr_mean",
    ]
    print("\n=== TOP 15 by unseen_sum ===", flush=True)
    print(g[cols].head(15).to_string(index=False), flush=True)
    print("\n=== vs baseline_month_locked ===", flush=True)
    base = g.loc[g["tag"] == "baseline_month_locked"].iloc[0]
    print(
        f"month_locked ALL={base.all_sum} unseen={base.unseen_sum} ppt_u={base.unseen_ppt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
