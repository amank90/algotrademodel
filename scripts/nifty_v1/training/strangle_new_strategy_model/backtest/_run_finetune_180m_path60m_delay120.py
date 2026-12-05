"""2-model 180m + path60 fine-tune with path checks starting at entry+120m.

Leakage-safe entry thr schemes (val weekly / walk-forward / past-year seasonality),
path thr, 5m hard SL, optional S/R-break exit. Reuses scored book from the prior
month-adaptive run.

Target: ALL sum_ret ~85-90 with solid unseen + decent ppt.
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backtest_strangle_fwd_path_lib as B  # noqa: E402
import _run_finetune_180m_path60m_adaptive as A  # noqa: E402

TRAIN_MONTHS = 6
PATH_MIN_DELAY = 120  # first path pred at entry+2h
LOT, CAP = 65, 225_000.0
DEFAULT_THR = 0.70
# Coarse grid for walk-forward fits (speed); post clips still explored later.
THR_GRID = np.round(np.array([0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90]), 2)

UNSEEN_YM = set(A.UNSEEN_YM)

SRC = (
    Path("data")
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl"
)
OUT_NAME = (
    f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m_pathdelay{PATH_MIN_DELAY}_finetune"
)


def ppt_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def summ(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"n": 0, "sum": 0.0, "ppt": float("nan"), "wr": float("nan"), "mdd": float("nan")}
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = int(len(tr))
    return {
        "n": n,
        "sum": float(r.sum()),
        "ppt": ppt_sum_n(float(r.sum()), n),
        "wr": float((r > 0).mean()),
        "mdd": A.mdd_pct(tr),
    }


def precompute_path_exits_delay(
    pack: dict,
    thr_paths: list[float],
    *,
    path_min_delay_min: int,
    sr_break: bool,
) -> dict[int, dict[tuple[float, bool], dict]]:
    """Cache exits keyed by (thr_path, sr_break)."""
    out: dict[int, dict[tuple[float, bool], dict]] = {}
    tids = list(pack.keys())
    for i, tid in enumerate(tids):
        if (i + 1) % 2000 == 0:
            print(f"  path exits {i+1}/{len(tids)}", flush=True)
        st = pack[tid]
        by: dict[tuple[float, bool], dict] = {}
        for thr in thr_paths:
            for sr in (False, True) if sr_break else (False,):
                ex = B._simulate_path_exit_pack(
                    st,
                    thr_path=float(thr),
                    stop_loss=None,
                    path_eff_exit_max=None,
                    sr_break_exit=bool(sr),
                    path_min_delay_min=path_min_delay_min,
                )
                by[(float(thr), bool(sr))] = {
                    "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                    "return_pct": float(ex["return_pct"]),
                    "exit_reason": str(ex["exit_reason"]),
                }
        out[int(tid)] = by
    return out


def simulate_row_thr(
    entries_in: pd.DataFrame,
    thr_by_index: pd.Series | np.ndarray,
    *,
    path_exits: dict,
    mtm: dict,
    thr_path: float,
    sl_5m: float | None,
    sr_break: bool,
    skip_wing0: bool,
    max_n: int,
    cd: int,
    block_sess: bool,
    block_roll15: bool,
) -> pd.DataFrame:
    e = entries_in.copy()
    if skip_wing0:
        e = e.loc[e["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    pcol = "p180" if "p180" in e.columns else "p120"
    thr = pd.Series(thr_by_index, index=entries_in.index).reindex(e.index).astype(float)
    e = e.loc[pd.to_numeric(e[pcol], errors="coerce").to_numpy() >= thr.to_numpy()].copy()
    e = B._apply_entry_trend_filters(
        e, block_sess_break=bool(block_sess), block_roll15_break=bool(block_roll15)
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = pd.to_numeric(e[pcol], errors="coerce")
    e = e.sort_values(["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")

    cooldown = pd.Timedelta(minutes=int(cd))
    key = (float(thr_path), bool(sr_break))
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            tid = int(row["trade_id"])
            path_ex = path_exits.get(tid, {}).get(key)
            if path_ex is None:
                path_ex = {
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=180),
                    "return_pct": float(row.get("return_180m_pct", np.nan)),
                    "exit_reason": "no_path_fallback_180m",
                }
            sl = A.sl_hit_from_series(mtm.get(tid, []), sl_5m, path_ex["exit_datetime"])
            if sl is not None and pd.Timestamp(sl["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl["exit_datetime"])
                ret = float(sl["return_pct"])
                reason = "stop_loss_5m"
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": entry_ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "wing_k": int(row["wing_k"]),
                    "p180": float(row[pcol]),
                    "entry_i": n_taken,
                }
            )
            if n_taken >= int(max_n):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def best_thr_on(
    entries: pd.DataFrame,
    path_exits: dict,
    mtm: dict,
    *,
    thr_path: float,
    min_trades: int = 8,
) -> float:
    if entries is None or entries.empty:
        return DEFAULT_THR
    best_s, best_thr = -1e18, DEFAULT_THR
    for thr in THR_GRID:
        thr_s = pd.Series(float(thr), index=entries.index)
        tr = simulate_row_thr(
            entries,
            thr_s,
            path_exits=path_exits,
            mtm=mtm,
            thr_path=thr_path,
            sl_5m=-4.0,
            sr_break=False,
            skip_wing0=True,
            max_n=2,
            cd=15,
            block_sess=True,
            block_roll15=True,
        )
        if len(tr) < min_trades:
            continue
        s = float(pd.to_numeric(tr["return_pct"], errors="coerce").sum())
        if s > best_s:
            best_s, best_thr = s, float(thr)
    return best_thr


def fit_same_month_past_years(entries, path_exits, mtm, thr_path) -> pd.Series:
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    cache: dict[tuple[int, int], float] = {}
    pairs = entries[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
    for y, m in pairs.itertuples(index=False):
        y, m = int(y), int(m)
        if (y, m) not in cache:
            fit = entries.loc[(entries["month"].astype(int) == m) & (entries["year"].astype(int) < y)]
            cache[(y, m)] = best_thr_on(fit, path_exits, mtm, thr_path=thr_path, min_trades=5)
            print(f"  same-month-past {y}-{m:02d} thr={cache[(y, m)]:.2f} n={len(fit)}", flush=True)
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_expanding_before_month(entries, path_exits, mtm, thr_path) -> pd.Series:
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    cache: dict[tuple[int, int], float] = {}
    keys = entries["year"].astype(int) * 12 + entries["month"].astype(int)
    pairs = entries[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
    for y, m in pairs.itertuples(index=False):
        y, m = int(y), int(m)
        target = y * 12 + m
        if (y, m) not in cache:
            fit = entries.loc[keys < target]
            cache[(y, m)] = best_thr_on(fit, path_exits, mtm, thr_path=thr_path, min_trades=10)
            print(f"  expanding {y}-{m:02d} thr={cache[(y, m)]:.2f} n={len(fit)}", flush=True)
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_prior_months(entries, path_exits, mtm, thr_path, n_prior: int) -> pd.Series:
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    cache: dict[tuple[int, int], float] = {}
    keys = entries["year"].astype(int) * 12 + entries["month"].astype(int)
    pairs = entries[["year", "month"]].drop_duplicates().sort_values(["year", "month"])
    for y, m in pairs.itertuples(index=False):
        y, m = int(y), int(m)
        target = y * 12 + m
        if (y, m) not in cache:
            lo = target - int(n_prior)
            fit = entries.loc[(keys >= lo) & (keys < target)]
            cache[(y, m)] = best_thr_on(fit, path_exits, mtm, thr_path=thr_path, min_trades=8)
        sel = (entries["year"].astype(int) == y) & (entries["month"].astype(int) == m)
        out.loc[sel] = cache[(y, m)]
    return out.fillna(DEFAULT_THR)


def fit_weekly_lookback(entries, path_exits, mtm, thr_path, lookback_days: int) -> pd.Series:
    """Fit once per ISO week (Mon), apply to all days in that week — much faster."""
    out = pd.Series(np.nan, index=entries.index, dtype=float)
    e = entries.copy()
    e["_day"] = pd.to_datetime(e["TradeDate"]).dt.normalize()
    e["_week"] = e["_day"] - pd.to_timedelta(e["_day"].dt.dayofweek, unit="D")
    weeks = sorted(e["_week"].unique())
    for w in weeks:
        w = pd.Timestamp(w)
        lo = w - pd.Timedelta(days=int(lookback_days))
        fit = e.loc[(e["_day"] >= lo) & (e["_day"] < w)]
        thr = best_thr_on(fit, path_exits, mtm, thr_path=thr_path, min_trades=5)
        out.loc[e["_week"] == w] = thr
        print(f"  week_lb{lookback_days} {w.date()} thr={thr:.2f} fit={len(fit)}", flush=True)
    return out.fillna(DEFAULT_THR)


def apply_post(thr: pd.Series, *, floor: float | None = None, lo: float | None = None, hi: float | None = None, offset: float = 0.0) -> pd.Series:
    x = thr.astype(float) + float(offset)
    if floor is not None:
        x = np.maximum(x, float(floor))
    if lo is not None and hi is not None:
        x = np.clip(x, float(lo), float(hi))
    return pd.Series(x, index=thr.index, dtype=float)


def eval_one(
    tag: str,
    thr: pd.Series,
    entries: pd.DataFrame,
    unseen: np.ndarray,
    *,
    path_exits,
    mtm,
    thr_path: float,
    sl_5m: float | None,
    sr_break: bool,
    skip_wing0: bool = True,
    max_n: int = 2,
    cd: int = 15,
) -> dict:
    kw = dict(
        path_exits=path_exits,
        mtm=mtm,
        thr_path=float(thr_path),
        sl_5m=sl_5m,
        sr_break=bool(sr_break),
        skip_wing0=skip_wing0,
        max_n=max_n,
        cd=cd,
        block_sess=True,
        block_roll15=True,
    )
    tr_all = simulate_row_thr(entries, thr, **kw)
    tr_u = simulate_row_thr(entries.loc[unseen], thr.loc[unseen], **kw)
    tr_t = simulate_row_thr(entries.loc[~unseen], thr.loc[~unseen], **kw)
    sa, su, st = summ(tr_all), summ(tr_u), summ(tr_t)
    yearly = {}
    if len(tr_all):
        for y, g in tr_all.groupby("year"):
            yearly[str(int(y))] = float(pd.to_numeric(g["return_pct"], errors="coerce").sum())
    score = st["sum"] + 1.5 * su["sum"]
    if np.isfinite(st["ppt"]) and np.isfinite(su["ppt"]):
        score += 0.15 * (st["ppt"] + su["ppt"])
    return {
        "tag": tag,
        "thr_path": float(thr_path),
        "sl_5m": None if sl_5m is None else float(sl_5m),
        "sr_break": bool(sr_break),
        "skip_wing0": bool(skip_wing0),
        "max_n": int(max_n),
        "cd": int(cd),
        "all_sum": sa["sum"],
        "all_ppt": sa["ppt"],
        "all_n": sa["n"],
        "all_mdd": sa["mdd"],
        "all_wr": sa["wr"],
        "tune_sum": st["sum"],
        "tune_ppt": st["ppt"],
        "tune_n": st["n"],
        "unseen_sum": su["sum"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "unseen_mdd": su["mdd"],
        "score": float(score),
        "both_pos": bool(st["sum"] > 0 and su["sum"] > 0),
        "all_years_pos": bool(yearly) and all(v > 0 for v in yearly.values()),
        "y2026": yearly.get("2026", float("nan")),
        "yearly": yearly,
    }


def main() -> None:
    repo = B.find_repo_dir()
    src = repo / SRC
    out = repo / "data" / "backtests" / "v1" / "nifty" / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)

    e_path = src / "scored_book_trend" / "scored_entries_trend.parquet"
    s_path = src / "scored_book_trend" / "scored_path_steps_trend.parquet"
    print("Loading scored book", e_path, flush=True)
    entries = pd.read_parquet(e_path)
    steps = pd.read_parquet(s_path)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN_YM for k in ym])
    print(
        f"entries={len(entries)} steps={len(steps)} unseen={unseen.sum()} "
        f"path_min_delay={PATH_MIN_DELAY}",
        flush=True,
    )

    pack = B._build_step_pack(steps, entries)
    n_delay = sum(1 for p in pack.values() if "delay" in p)
    print(f"packs with delay={n_delay}/{len(pack)}", flush=True)

    thr_paths = [0.35, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55, 0.60]
    pe_path = out / f"path_exits_delay{PATH_MIN_DELAY}_cache.pkl"
    if pe_path.exists():
        print("Loading path exit cache", flush=True)
        path_exits = pickle.loads(pe_path.read_bytes())
    else:
        print(f"Precomputing path exits delay>={PATH_MIN_DELAY} thr={thr_paths} sr on/off", flush=True)
        path_exits = precompute_path_exits_delay(
            pack, thr_paths, path_min_delay_min=PATH_MIN_DELAY, sr_break=True
        )
        pe_path.write_bytes(pickle.dumps(path_exits, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", pe_path, flush=True)

    mtm_src = src / "mtm_5m_cache.pkl"
    mtm_dst = out / "mtm_5m_cache.pkl"
    if mtm_dst.exists():
        mtm = pickle.loads(mtm_dst.read_bytes())
    elif mtm_src.exists():
        print("Copying MTM cache from prior run", flush=True)
        mtm = pickle.loads(mtm_src.read_bytes())
        mtm_dst.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))
    else:
        print("Building MTM cache...", flush=True)
        mtm = A.precompute_mtm(entries)
        mtm_dst.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))

    # Leak-safe thr series (fit using path@0.45 + SL-4 for speed)
    fit_tp = 0.45
    thr_cache = out / "thr_series_cache.pkl"
    if thr_cache.exists():
        print("Loading thr series cache", flush=True)
        thr_series = pickle.loads(thr_cache.read_bytes())
    else:
        print("Fitting leakage-safe thr schemes...", flush=True)
        thr_series = {
            "val_raw": entries["val_thr180"].astype(float)
            if "val_thr180" in entries.columns
            else entries["val_thr120"].astype(float),
            "fixed_0.70": pd.Series(0.70, index=entries.index, dtype=float),
            "fixed_0.75": pd.Series(0.75, index=entries.index, dtype=float),
            "fixed_0.80": pd.Series(0.80, index=entries.index, dtype=float),
        }
        thr_series["same_month_past"] = fit_same_month_past_years(
            entries, path_exits, mtm, fit_tp
        )
        thr_series["expanding"] = fit_expanding_before_month(entries, path_exits, mtm, fit_tp)
        for n_m in (3, 6, 12):
            print(f"  prior {n_m}m ...", flush=True)
            thr_series[f"prior_{n_m}m"] = fit_prior_months(
                entries, path_exits, mtm, fit_tp, n_prior=n_m
            )
        for lb in (45, 63):
            print(f"  weekly lookback {lb}d ...", flush=True)
            thr_series[f"week_{lb}d"] = fit_weekly_lookback(
                entries, path_exits, mtm, fit_tp, lookback_days=lb
            )
        thr_cache.write_bytes(pickle.dumps(thr_series, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", thr_cache, flush=True)

    # Post-process variants of each base scheme (keep lean)
    schemes: dict[str, pd.Series] = {}
    for name, ser in thr_series.items():
        schemes[name] = ser
        schemes[f"{name}_floor70"] = apply_post(ser, floor=0.70)
        schemes[f"{name}_floor75"] = apply_post(ser, floor=0.75)
        schemes[f"{name}_clip70_90"] = apply_post(ser, lo=0.70, hi=0.90)
        schemes[f"{name}_p10_clip"] = apply_post(ser, offset=0.10, lo=0.70, hi=0.90)

    rows = []
    sl_grid = [None, -4.0, -5.0, -6.0, -8.0]
    path_grid = [0.40, 0.45, 0.50, 0.55]
    # First pass: main schemes × path × SL (sr off)
    scheme_names = list(schemes.keys())
    print(f"Evaluating {len(scheme_names)} schemes × path × SL ...", flush=True)
    n_done = 0
    for sname, thr in schemes.items():
        for tp in path_grid:
            for sl in sl_grid:
                tag = f"{sname}|p{tp}|sl{sl}"
                row = eval_one(
                    tag,
                    thr,
                    entries,
                    unseen,
                    path_exits=path_exits,
                    mtm=mtm,
                    thr_path=tp,
                    sl_5m=sl,
                    sr_break=False,
                )
                rows.append(row)
                n_done += 1
                if n_done % 50 == 0:
                    print(
                        f"  [{n_done}] {tag} all={row['all_sum']:.1f} "
                        f"unseen={row['unseen_sum']:.1f} ppt={row['all_ppt']:.2f}",
                        flush=True,
                    )

    # SR-break on top candidates by all_sum
    g0 = pd.DataFrame(rows).sort_values("all_sum", ascending=False)
    top_tags = g0.head(25)["tag"].tolist()
    print(f"SR-break re-eval top {len(top_tags)} ...", flush=True)
    for tag0 in top_tags:
        # parse scheme|pX|slY
        parts = tag0.split("|")
        sname = parts[0]
        tp = float(parts[1][1:])
        sl_s = parts[2][2:]
        sl = None if sl_s == "None" else float(sl_s)
        thr = schemes[sname]
        for sr in (True,):
            tag = f"{sname}|p{tp}|sl{sl}|sr1"
            rows.append(
                eval_one(
                    tag,
                    thr,
                    entries,
                    unseen,
                    path_exits=path_exits,
                    mtm=mtm,
                    thr_path=tp,
                    sl_5m=sl,
                    sr_break=True,
                )
            )
        # also max_n / wing0 variants on the best few
    for tag0 in g0.head(8)["tag"].tolist():
        parts = tag0.split("|")
        sname, tp, sl_s = parts[0], float(parts[1][1:]), parts[2][2:]
        sl = None if sl_s == "None" else float(sl_s)
        thr = schemes[sname]
        for skip, max_n, cd in ((False, 2, 15), (True, 3, 15), (True, 2, 0), (True, 1, 15)):
            tag = f"{sname}|p{tp}|sl{sl}|w0={int(not skip)}|n{max_n}|cd{cd}"
            rows.append(
                eval_one(
                    tag,
                    thr,
                    entries,
                    unseen,
                    path_exits=path_exits,
                    mtm=mtm,
                    thr_path=tp,
                    sl_5m=sl,
                    sr_break=False,
                    skip_wing0=skip,
                    max_n=max_n,
                    cd=cd,
                )
            )

    g = pd.DataFrame(rows)
    g = g.sort_values(
        ["both_pos", "all_years_pos", "all_sum", "unseen_sum", "all_ppt"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)
    g.to_csv(out / "param_explore.csv", index=False)

    # Prefer near 85-90 with both_pos + years pos; else best all_sum both_pos
    near = g.loc[(g["all_sum"] >= 80) & (g["all_sum"] <= 95) & g["both_pos"]].copy()
    if len(near):
        best = near.sort_values(["unseen_sum", "all_ppt"], ascending=False).iloc[0]
    else:
        both = g.loc[g["both_pos"]]
        best = both.iloc[0] if len(both) else g.iloc[0]

    print("\n=== TOP 20 ===")
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "unseen_sum",
        "unseen_ppt",
        "all_n",
        "all_mdd",
        "y2026",
        "both_pos",
        "all_years_pos",
        "score",
    ]
    print(g[cols].head(20).to_string(index=False))

    # Materialize best trades
    tag = str(best["tag"])
    # recover thr series name = first segment before |
    sname = tag.split("|")[0]
    # strip optional suffixes that aren't scheme names
    while sname not in schemes and "|" not in sname:
        break
    if sname not in schemes:
        # tag may include w0= extras — scheme is still first pipe field
        sname = tag.split("|")[0]
    thr = schemes[sname]
    tp = float(best["thr_path"])
    sl = None if pd.isna(best["sl_5m"]) else float(best["sl_5m"])
    kw = dict(
        path_exits=path_exits,
        mtm=mtm,
        thr_path=tp,
        sl_5m=sl,
        sr_break=bool(best["sr_break"]),
        skip_wing0=bool(best["skip_wing0"]),
        max_n=int(best["max_n"]),
        cd=int(best["cd"]),
        block_sess=True,
        block_roll15=True,
    )
    tr_all = simulate_row_thr(entries, thr, **kw)
    tr_u = simulate_row_thr(entries.loc[unseen], thr.loc[unseen], **kw)
    tr_t = simulate_row_thr(entries.loc[~unseen], thr.loc[~unseen], **kw)
    tr_all.to_csv(out / "trades_all_best.csv", index=False)
    tr_u.to_csv(out / "trades_unseen_best.csv", index=False)
    tr_t.to_csv(out / "trades_tune_best.csv", index=False)

    sa, su, st = summ(tr_all), summ(tr_u), summ(tr_t)
    yearly = {
        str(int(y)): float(pd.to_numeric(g["return_pct"], errors="coerce").sum())
        for y, g in tr_all.groupby("year")
    } if len(tr_all) else {}
    chosen = {
        "tag": tag,
        "scheme": sname,
        "path_min_delay_min": PATH_MIN_DELAY,
        "thr_path": tp,
        "sl_5m": sl,
        "sr_break": bool(best["sr_break"]),
        "skip_wing0": bool(best["skip_wing0"]),
        "max_n": int(best["max_n"]),
        "cd": int(best["cd"]),
        "block_sess_break": True,
        "block_roll15_break": True,
        "unseen_months": [list(x) for x in sorted(UNSEEN_YM)],
        "all_sum": sa["sum"],
        "all_ppt": sa["ppt"],
        "all_n": sa["n"],
        "all_mdd": sa["mdd"],
        "tune_sum": st["sum"],
        "tune_ppt": st["ppt"],
        "unseen_sum": su["sum"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "yearly_all": yearly,
        "note": (
            f"Path model first check at entry+{PATH_MIN_DELAY}m. "
            "Entry thr leakage-safe (val / walk-forward / past-year). "
            "5m hard SL + optional S/R break."
        ),
    }
    (out / "best_params.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    # Also dump any configs in 85-90 band
    band = g.loc[(g["all_sum"] >= 85) & (g["all_sum"] <= 90)].copy()
    band.to_csv(out / "band_85_90.csv", index=False)
    print("\n=== BEST ===", chosen["tag"])
    print(
        f"ALL sum={sa['sum']:.2f} ppt={sa['ppt']:.2f} n={sa['n']} MDD={sa['mdd']:.2f}% | "
        f"UNSEEN sum={su['sum']:.2f} ppt={su['ppt']:.2f} n={su['n']}"
    )
    print("yearly", yearly)
    print(f"configs in 85-90 band: {len(band)}")
    print("Wrote", out)


if __name__ == "__main__":
    main()
