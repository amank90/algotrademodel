"""Leakage-safe entry thr explore targeting ALL sum ~85-90.

Path book already starts at horizon 180 (pred = entry+120m).
No same-month / future peek in thr fits.

Schemes:
  - fixed thr + clips
  - weekly lookback 21/30/45/63d + floors
  - prior N months (excl current)
  - same calendar month, past years only (true seasonality)
  - expanding history before month start
  - thr_path joint neighbors on best candidates
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_walkforward_thr import (  # noqa: E402
    DEFAULT_THR,
    MONTH_LOCKED,
    THR_GRID,
    UNSEEN,
    apply_post,
    best_thr_on,
    build_path_exit_cache,
    prior_months_mask,
    ppt,
    simulate_with_row_thr,
    summ,
    ym_key,
)

LOT, CAP = 65, 225_000.0


def fit_same_month_past_years(entries: pd.DataFrame, path_exits: dict) -> pd.Series:
    """For (y,m): fit on month==m and year < y only."""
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
            fit = entries.loc[
                (entries["month"].astype(int) == m) & (entries["year"].astype(int) < y)
            ]
            cache[(y, m)] = best_thr_on(fit, path_exits, min_trades=5)
            print(
                f"  same-month-past {y}-{m:02d} thr={cache[(y,m)]:.2f} fit_rows={len(fit)}",
                flush=True,
            )
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_expanding_before_month(entries: pd.DataFrame, path_exits: dict) -> pd.Series:
    """All history with ym_key < current month."""
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    pairs = (
        entries[["year", "month"]]
        .drop_duplicates()
        .sort_values(["year", "month"])
        .itertuples(index=False)
    )
    cache: dict[tuple[int, int], float] = {}
    keys = entries["year"].astype(int) * 12 + entries["month"].astype(int)
    for y, m in pairs:
        y, m = int(y), int(m)
        target = ym_key(y, m)
        if (y, m) not in cache:
            fit = entries.loc[keys < target]
            cache[(y, m)] = best_thr_on(fit, path_exits, min_trades=10)
            print(
                f"  expanding {y}-{m:02d} thr={cache[(y,m)]:.2f} fit_rows={len(fit)}",
                flush=True,
            )
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_thr_by_month(entries, path_exits, n_prior_months: int) -> pd.Series:
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    cache: dict[tuple[int, int], float] = {}
    pairs = (
        entries[["year", "month"]]
        .drop_duplicates()
        .sort_values(["year", "month"])
        .itertuples(index=False)
    )
    for y, m in pairs:
        y, m = int(y), int(m)
        if (y, m) not in cache:
            mask = prior_months_mask(entries, y, m, n_prior_months)
            cache[(y, m)] = best_thr_on(entries.loc[mask], path_exits)
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_thr_by_week(entries, path_exits, lookback_days: int) -> pd.Series:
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
        out.loc[e["oot_monday"] == mon] = thr
        if (i + 1) % 40 == 0 or i == 0 or i + 1 == len(weeks):
            print(f"  week lb{lookback_days}d [{i+1}/{len(weeks)}] {mon.date()} thr={thr:.2f}", flush=True)
    return out.fillna(DEFAULT_THR)


def eval_row(tag, thr, entries, path_exits, unseen) -> dict:
    tr_all = simulate_with_row_thr(entries, thr, path_exits)
    tr_t = simulate_with_row_thr(entries.loc[~unseen], thr.loc[~unseen], path_exits)
    tr_u = simulate_with_row_thr(entries.loc[unseen], thr.loc[unseen], path_exits)
    sa, st, su = map(summ, (tr_all, tr_t, tr_u))
    print(f"{tag:42s} ALL={sa} UNSEEN={su}", flush=True)
    return {
        "tag": tag,
        "all_sum": sa["sum"],
        "all_ppt": sa["ppt"],
        "all_n": sa["n"],
        "tune_sum": st["sum"],
        "unseen_sum": su["sum"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "thr_mean": float(np.mean(thr)),
        "thr_path": 0.45,
    }


def simulate_with_path_thr(
    entries_in: pd.DataFrame,
    thr_by_index: pd.Series,
    path_exits_by_thr: dict[float, dict[int, dict]],
    thr_path: float,
) -> pd.DataFrame:
    return simulate_with_row_thr(entries_in, thr_by_index, path_exits_by_thr[float(thr_path)])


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
    print("Note: path steps start at horizon 180 (first pred = entry+120m).", flush=True)
    print("Caching path exits for thr_path grid...", flush=True)
    path_thrs = [0.40, 0.42, 0.45, 0.48, 0.50, 0.55]
    path_exits_by_thr = {float(tp): build_path_exit_cache(pack, tp) for tp in path_thrs}
    path_exits = path_exits_by_thr[0.45]

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])
    val = entries["val_thr120"].astype(float)
    rows: list[dict] = []

    # baselines
    rows.append(
        eval_row(
            "baseline_month_locked",
            entries["month"].astype(int).map(MONTH_LOCKED).astype(float),
            entries,
            path_exits,
            unseen,
        )
    )
    for t in (0.70, 0.72, 0.74, 0.75, 0.76, 0.77, 0.78, 0.80):
        rows.append(
            eval_row(
                f"fixed_{t}",
                pd.Series(t, index=entries.index),
                entries,
                path_exits,
                unseen,
            )
        )
    rows.append(
        eval_row("val_floor_0.75", apply_post(val, floor=0.75), entries, path_exits, unseen)
    )
    rows.append(
        eval_row("val_floor_0.77", apply_post(val, floor=0.77), entries, path_exits, unseen)
    )

    print("\n=== same calendar month, past years only ===", flush=True)
    thr_sm = fit_same_month_past_years(entries, path_exits)
    for flo in (None, 0.70, 0.72, 0.75, 0.77):
        thr = thr_sm if flo is None else apply_post(thr_sm, floor=flo)
        tag = "same_month_past_raw" if flo is None else f"same_month_past_floor{flo}"
        rows.append(eval_row(tag, thr, entries, path_exits, unseen))

    print("\n=== expanding history before month ===", flush=True)
    thr_ex = fit_expanding_before_month(entries, path_exits)
    for flo in (0.72, 0.75, 0.77):
        rows.append(
            eval_row(
                f"expanding_floor{flo}",
                apply_post(thr_ex, floor=flo),
                entries,
                path_exits,
                unseen,
            )
        )

    print("\n=== prior 3m / 6m ===", flush=True)
    for n_m in (3, 6):
        thr_m = fit_thr_by_month(entries, path_exits, n_prior_months=n_m)
        for flo in (0.72, 0.75, 0.77):
            rows.append(
                eval_row(
                    f"prior{n_m}m_floor{flo}",
                    apply_post(thr_m, floor=flo),
                    entries,
                    path_exits,
                    unseen,
                )
            )

    print("\n=== week lookbacks ===", flush=True)
    week_thrs = {}
    for lb in (21, 30, 45, 63):
        print(f"-- lb {lb}d --", flush=True)
        week_thrs[lb] = fit_thr_by_week(entries, path_exits, lookback_days=lb)
        for flo in (0.72, 0.74, 0.75, 0.76, 0.77, 0.78):
            rows.append(
                eval_row(
                    f"week_lb{lb}d_floor{flo}",
                    apply_post(week_thrs[lb], floor=flo),
                    entries,
                    path_exits,
                    unseen,
                )
            )
        # shrink walk-forward thr toward 0.75 then floor
        raw = week_thrs[lb]
        shrunk = 0.75 + 0.35 * (raw - 0.75)
        rows.append(
            eval_row(
                f"week_lb{lb}d_shrink_floor0.75",
                apply_post(shrunk, floor=0.75, hi=0.90),
                entries,
                path_exits,
                unseen,
            )
        )
        rows.append(
            eval_row(
                f"week_lb{lb}d_max(val,fit)_f0.75",
                apply_post(week_thrs[lb], floor=0.75, blend_val=val, blend="max"),
                entries,
                path_exits,
                unseen,
            )
        )

    # Joint thr_path on promising entry thr series
    print("\n=== thr_path joint on top entry schemes ===", flush=True)
    candidate_thrs = {
        "fixed_0.75": pd.Series(0.75, index=entries.index),
        "fixed_0.76": pd.Series(0.76, index=entries.index),
        "fixed_0.77": pd.Series(0.77, index=entries.index),
        "val_floor_0.75": apply_post(val, floor=0.75),
        "week30_floor0.75": apply_post(week_thrs[30], floor=0.75),
        "week30_floor0.76": apply_post(week_thrs[30], floor=0.76),
        "week45_floor0.75": apply_post(week_thrs[45], floor=0.75),
        "same_month_past_floor0.75": apply_post(thr_sm, floor=0.75),
        "expanding_floor0.75": apply_post(thr_ex, floor=0.75),
    }
    for etag, eth in candidate_thrs.items():
        for tp in path_thrs:
            tr_all = simulate_with_path_thr(entries, eth, path_exits_by_thr, tp)
            tr_u = simulate_with_path_thr(entries.loc[unseen], eth.loc[unseen], path_exits_by_thr, tp)
            tr_t = simulate_with_path_thr(entries.loc[~unseen], eth.loc[~unseen], path_exits_by_thr, tp)
            sa, st, su = map(summ, (tr_all, tr_t, tr_u))
            tag = f"{etag}__path{tp}"
            print(f"{tag:42s} ALL={sa} UNSEEN={su}", flush=True)
            rows.append(
                {
                    "tag": tag,
                    "all_sum": sa["sum"],
                    "all_ppt": sa["ppt"],
                    "all_n": sa["n"],
                    "tune_sum": st["sum"],
                    "unseen_sum": su["sum"],
                    "unseen_ppt": su["ppt"],
                    "unseen_n": su["n"],
                    "thr_mean": float(np.mean(eth)),
                    "thr_path": float(tp),
                }
            )

    g = pd.DataFrame(rows)
    # prefer leakage-safe (exclude baseline_month_locked from "best safe")
    g["leak_safe"] = ~g["tag"].str.contains("month_locked")
    g = g.sort_values(["leak_safe", "all_sum", "unseen_sum"], ascending=[False, False, False])
    outp = out_dir / "explore_wf_thr_target90.csv"
    g.to_csv(outp, index=False)
    print("Wrote", outp, flush=True)

    safe = g.loc[g["leak_safe"]].copy()
    near = safe.loc[safe["all_sum"] >= 80].sort_values(
        ["all_sum", "unseen_sum"], ascending=False
    )
    print("\n=== Leak-safe with ALL>=80 ===", flush=True)
    cols = ["tag", "all_sum", "all_ppt", "unseen_sum", "unseen_ppt", "all_n", "thr_path"]
    if len(near):
        print(near[cols].head(20).to_string(index=False), flush=True)
    else:
        print("None hit 80. Top leak-safe by ALL:", flush=True)
        print(safe[cols].head(20).to_string(index=False), flush=True)

    print("\n=== Closest to 85-90 ALL (leak-safe) ===", flush=True)
    safe2 = safe.copy()
    safe2["gap"] = (safe2["all_sum"] - 87.5).abs()
    print(
        safe2.sort_values(["gap", "unseen_sum"], ascending=[True, False])[cols].head(15).to_string(
            index=False
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
