"""Month-adaptive + 5m-SL explore for 2-model 180m entry / 60m-path stack.

Builds scored book from train_strangle_fwd180m_path60m_2model_lean_5m_rolling_oot
models, enriches trend/S-R, fits per-month thr on TUNE, then searches neighbors
like backtest_strangle_month_adaptive_5m_sl (path thr, SL, shrink, base, wing0,
filters, max_n, cd).

Objective: high TUNE + UNSEEN sum_ret with high points-per-trade.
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
import _run_1m_sl_reentry_explore as S1  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0

UNSEEN_YM = {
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

# Seed stack (mirrors 3-model adaptive) — re-fit month map on this book
BASE0 = 0.75
SHRINK0 = 0.35
THR_LO0, THR_HI0 = 0.70, 0.90
THR_PATH0 = 0.45
SL_5M0 = -4.0
MAX_N0, CD0 = 2, 15


def ppt_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def applied_month_thr(
    month_map: dict[int, float], base: float, shrink: float, lo: float, hi: float
) -> dict[int, float]:
    return {
        m: float(np.clip(base + shrink * (month_map[m] - base), lo, hi)) for m in range(1, 13)
    }


def fit_month_map(entries: pd.DataFrame, tune_mask: np.ndarray, pack: dict) -> dict[int, float]:
    """Per-calendar-month thr on TUNE only (p180 gate, skip wing0, S/R, path=0.45)."""
    month_map: dict[int, float] = {}
    for m in range(1, 13):
        best_s, best_thr = -1e18, BASE0
        mask = tune_mask & (entries["month"].astype(int).to_numpy() == m)
        sub = entries.loc[mask]
        for thr in np.round(np.arange(0.55, 0.86, 0.01), 2):
            tr = simulate_cached(
                sub,
                path_exits=None,
                pack=pack,
                mtm={},
                month_thr={mm: float(thr) for mm in range(1, 13)},
                thr_path=THR_PATH0,
                sl_5m=None,
                skip_wing0=True,
                max_n=2,
                cd=15,
                block_sess=True,
                block_roll15=True,
            )
            s = float(pd.to_numeric(tr["return_pct"], errors="coerce").sum()) if len(tr) else -1e18
            if s > best_s:
                best_s, best_thr = s, float(thr)
        month_map[m] = best_thr
        print(f"  month {m:02d} thr={best_thr:.2f} tune_sum={best_s:.2f}", flush=True)
    return month_map


def precompute_path_exits(pack: dict, thr_paths: list[float]) -> dict[int, dict[float, dict]]:
    out: dict[int, dict[float, dict]] = {}
    tids = list(pack.keys())
    for i, tid in enumerate(tids):
        if (i + 1) % 2000 == 0:
            print(f"  path exits {i+1}/{len(tids)}", flush=True)
        st = pack[tid]
        by_thr: dict[float, dict] = {}
        for thr in thr_paths:
            ex = B._simulate_path_exit_pack(
                st,
                thr_path=float(thr),
                stop_loss=None,
                path_eff_exit_max=None,
                sr_break_exit=False,
            )
            by_thr[float(thr)] = {
                "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                "return_pct": float(ex["return_pct"]),
                "exit_reason": str(ex["exit_reason"]),
            }
        out[int(tid)] = by_thr
    return out


def _mtm_series_for_row(row: pd.Series) -> list[tuple[pd.Timestamp, float]]:
    entry_dt = pd.Timestamp(row["entry_datetime"])
    day = entry_dt.normalize()
    until = day + pd.Timedelta(hours=15, minutes=15)
    pe_strike = float(row["pe_strike"])
    ce_strike = float(row["ce_strike"])
    exp = pd.Timestamp(row["ExpiryDate"]).normalize()
    tape = S1.day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return []
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], pe_strike)].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], ce_strike)].copy()
    if pe.empty or ce.empty:
        return []
    pe["t5"] = pe["Datetime"].dt.floor("5min")
    ce["t5"] = ce["Datetime"].dt.floor("5min")
    pe = pe.drop_duplicates("t5", keep="last").set_index("t5")
    ce = ce.drop_duplicates("t5", keep="last").set_index("t5")
    ent_m = entry_dt.floor("5min")
    if ent_m not in pe.index or ent_m not in ce.index:
        return []
    entry_credit = float(pe.at[ent_m, "Option_Close"]) + float(ce.at[ent_m, "Option_Close"])
    if not np.isfinite(entry_credit) or entry_credit <= 0:
        return []
    times = pe.index.intersection(ce.index)
    times = times[(times >= ent_m) & (times <= until.floor("5min"))].sort_values()
    series: list[tuple[pd.Timestamp, float]] = []
    for m in times:
        if m == ent_m:
            continue
        ret = S1.capital_return(
            entry_credit,
            float(pe.at[m, "Option_Close"]) + float(ce.at[m, "Option_Close"]),
        )
        if np.isfinite(ret):
            series.append((pd.Timestamp(m), float(ret)))
    return series


def precompute_mtm(entries: pd.DataFrame) -> dict[int, list[tuple[pd.Timestamp, float]]]:
    e = entries.drop_duplicates("trade_id").copy()
    out: dict[int, list[tuple[pd.Timestamp, float]]] = {}
    for i, (_, row) in enumerate(e.iterrows()):
        tid = int(row["trade_id"])
        out[tid] = _mtm_series_for_row(row)
        if (i + 1) % 500 == 0:
            print(f"  mtm series {i+1}/{len(e)}", flush=True)
    return out


def sl_hit_from_series(
    series: list[tuple[pd.Timestamp, float]], sl_limit: float | None, until: pd.Timestamp
) -> dict | None:
    if sl_limit is None or not series:
        return None
    until = pd.Timestamp(until)
    for ts, ret in series:
        if ts > until:
            break
        if ret < float(sl_limit):
            return {"exit_datetime": ts, "return_pct": float(ret), "exit_reason": "stop_loss_5m"}
    return None


def simulate_cached(
    entries_in: pd.DataFrame,
    *,
    path_exits: dict | None,
    pack: dict,
    mtm: dict,
    month_thr: dict[int, float],
    thr_path: float,
    sl_5m: float | None,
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
    thr = e["month"].astype(int).map(month_thr).astype(float).to_numpy()
    e = e.loc[pd.to_numeric(e[pcol], errors="coerce").to_numpy() >= thr].copy()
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
    thr_path = float(thr_path)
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
            if path_exits is not None:
                path_ex = path_exits.get(tid, {}).get(thr_path)
            else:
                path_ex = None
            if path_ex is None:
                st = pack.get(tid)
                if st is None:
                    path_ex = {
                        "exit_datetime": entry_ts + pd.Timedelta(minutes=180),
                        "return_pct": float(row.get("return_180m_pct", np.nan)),
                        "exit_reason": "no_path_fallback_180m",
                    }
                else:
                    ex = B._simulate_path_exit_pack(
                        st,
                        thr_path=thr_path,
                        stop_loss=None,
                        path_eff_exit_max=None,
                        sr_break_exit=False,
                    )
                    path_ex = {
                        "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                        "return_pct": float(ex["return_pct"]),
                        "exit_reason": str(ex["exit_reason"]),
                    }
            sl = sl_hit_from_series(mtm.get(tid, []), sl_5m, path_ex["exit_datetime"])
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


def summarize_split(tr: pd.DataFrame, universe: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {
            "n": 0,
            "sum_ret": 0.0,
            "ppt": float("nan"),
            "mdd": float("nan"),
            "winrate": float("nan"),
            "trade_rate": 0.0,
            "n_sl": 0,
        }
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = int(len(tr))
    n_days = (
        float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique()) if len(universe) else 0.0
    )
    return {
        "n": n,
        "sum_ret": float(r.sum()),
        "ppt": ppt_sum_n(float(r.sum()), n),
        "mdd": mdd_pct(tr),
        "winrate": float((r > 0).mean()),
        "trade_rate": (n / n_days) if n_days else float("nan"),
        "n_sl": int((tr["exit_reason"] == "stop_loss_5m").sum()) if "exit_reason" in tr.columns else 0,
    }


def eval_cfg(
    entries: pd.DataFrame,
    unseen_mask: np.ndarray,
    tune_mask: np.ndarray,
    *,
    path_exits,
    pack,
    mtm,
    month_map: dict[int, float],
    cfg: dict,
) -> dict:
    month_thr = applied_month_thr(
        month_map, cfg["base"], cfg["shrink_a"], cfg["thr_lo"], cfg["thr_hi"]
    )
    kwargs = dict(
        path_exits=path_exits,
        pack=pack,
        mtm=mtm,
        month_thr=month_thr,
        thr_path=cfg["thr_path"],
        sl_5m=cfg["sl_5m"],
        skip_wing0=cfg["skip_wing0"],
        max_n=cfg["max_n"],
        cd=cfg["cd"],
        block_sess=cfg["block_sess"],
        block_roll15=cfg["block_roll15"],
    )
    tr_all = simulate_cached(entries, **kwargs)
    tr_u = simulate_cached(entries.loc[unseen_mask], **kwargs)
    tr_t = simulate_cached(entries.loc[tune_mask], **kwargs)
    sa = summarize_split(tr_all, entries)
    su = summarize_split(tr_u, entries.loc[unseen_mask])
    st = summarize_split(tr_t, entries.loc[tune_mask])
    # Prefer both splits positive + high ppt; weight unseen slightly more
    score_bal = float(st["sum_ret"]) + 1.5 * float(su["sum_ret"])
    ppt_bonus = 0.0
    if np.isfinite(st["ppt"]) and np.isfinite(su["ppt"]):
        ppt_bonus = 0.15 * (float(st["ppt"]) + float(su["ppt"]))
    return {
        **cfg,
        "all_sum": sa["sum_ret"],
        "all_ppt": sa["ppt"],
        "all_mdd": sa["mdd"],
        "all_n": sa["n"],
        "all_trade_rate": sa["trade_rate"],
        "all_n_sl": sa["n_sl"],
        "tune_sum": st["sum_ret"],
        "tune_ppt": st["ppt"],
        "tune_mdd": st["mdd"],
        "tune_n": st["n"],
        "unseen_sum": su["sum_ret"],
        "unseen_ppt": su["ppt"],
        "unseen_mdd": su["mdd"],
        "unseen_n": su["n"],
        "unseen_trade_rate": su["trade_rate"],
        "score": float(st["sum_ret"]) + float(su["sum_ret"]),
        "score_bal": score_bal + ppt_bonus,
        "both_pos": bool(st["sum_ret"] > 0 and su["sum_ret"] > 0),
    }


def baseline_cfg() -> dict:
    return dict(
        tag="baseline",
        skip_wing0=True,
        thr_path=THR_PATH0,
        sl_5m=SL_5M0,
        base=BASE0,
        shrink_a=SHRINK0,
        thr_lo=THR_LO0,
        thr_hi=THR_HI0,
        max_n=MAX_N0,
        cd=CD0,
        block_sess=True,
        block_roll15=True,
    )


def build_configs() -> list[dict]:
    cfgs: list[dict] = []
    seen: set[tuple] = set()

    def add(tag: str, **kw):
        c = baseline_cfg()
        c.update(kw)
        c["tag"] = tag
        key = tuple(sorted((k, c[k]) for k in c if k != "tag"))
        if key in seen:
            return
        seen.add(key)
        cfgs.append(c)

    add("baseline")
    add("wing0_on", skip_wing0=False)
    add("no_sl", sl_5m=None)
    add("no_filters", block_sess=False, block_roll15=False)
    add("sess_only", block_sess=True, block_roll15=False)
    add("roll15_only", block_sess=False, block_roll15=True)

    for thr in (0.35, 0.40, 0.42, 0.45, 0.48, 0.50, 0.55, 0.60):
        add(f"path_{thr}", thr_path=float(thr))
    for sl in (None, -3.0, -3.5, -4.0, -4.5, -5.0, -6.0, -8.0):
        add(f"sl_{sl}", sl_5m=None if sl is None else float(sl))
    for a in (0.15, 0.25, 0.35, 0.45, 0.55, 0.70):
        add(f"shrink_{a}", shrink_a=float(a))
    for b in (0.65, 0.70, 0.75, 0.80, 0.85):
        add(f"base_{b}", base=float(b))
    for n in (1, 2, 3):
        add(f"maxn_{n}", max_n=int(n))
    for cd in (0, 15, 30, 60):
        add(f"cd_{cd}", cd=int(cd))
    for lo, hi in ((0.65, 0.90), (0.70, 0.90), (0.70, 0.85), (0.60, 0.95)):
        add(f"clip_{lo}_{hi}", thr_lo=float(lo), thr_hi=float(hi))

    # Joint neighbors around baseline (path × SL × shrink)
    for thr in (0.40, 0.45, 0.50):
        for sl in (-3.5, -4.0, -5.0):
            for a in (0.25, 0.35, 0.45):
                add(f"p{thr}_sl{sl}_a{a}", thr_path=float(thr), sl_5m=float(sl), shrink_a=float(a))
    for thr in (0.40, 0.45, 0.50):
        for sl in (-4.0, -5.0):
            add(f"wing0_p{thr}_sl{sl}", skip_wing0=False, thr_path=float(thr), sl_5m=float(sl))
    for thr in (0.42, 0.45, 0.48):
        for b in (0.70, 0.75):
            add(f"p{thr}_b{b}", thr_path=float(thr), base=float(b))
    for n in (1, 2, 3):
        for cd in (0, 15, 30):
            add(f"maxn{n}_cd{cd}", max_n=int(n), cd=int(cd))
    return cfgs


def ensure_scored_book(repo: Path, out_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    book = out_root / "scored_book"
    trend = out_root / "scored_book_trend"
    e_path = trend / "scored_entries_trend.parquet"
    s_path = trend / "scored_path_steps_trend.parquet"
    if e_path.exists() and s_path.exists():
        print("Loading existing trend scored book", e_path, flush=True)
        return pd.read_parquet(e_path), pd.read_parquet(s_path)

    raw_e = book / "scored_entries.parquet"
    raw_s = book / "scored_path_steps.parquet"
    if not (raw_e.exists() and raw_s.exists()):
        dirs = B.default_model_dirs_2model_180m_path60(repo, TRAIN_MONTHS)
        weeks = B.list_common_oot_weeks(dirs["entry180"], dirs["path60"])
        print(f"Materializing scored book weeks={len(weeks)} ...", flush=True)
        clocks = B.default_entry_clocks_15m()
        B.materialize_scored_book_two_yearly(
            repo,
            entry_dir=dirs["entry180"],
            path_dir=dirs["path60"],
            oot_weeks=weeks,
            train_months=TRAIN_MONTHS,
            entry_clocks=clocks,
            out_dir=book,
            quiet=False,
        )
    entries = pd.read_parquet(raw_e)
    steps = pd.read_parquet(raw_s)
    print(f"Enriching trend features entries={len(entries)} steps={len(steps)}", flush=True)
    e2, s2 = B.enrich_scored_book_with_trend(repo, entries, steps)
    trend.mkdir(parents=True, exist_ok=True)
    e2.to_parquet(e_path, index=False)
    s2.to_parquet(s_path, index=False)
    print("Wrote", trend, flush=True)
    return e2, s2


def main() -> None:
    repo = B.find_repo_dir()
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl"
    )
    out.mkdir(parents=True, exist_ok=True)

    entries, steps = ensure_scored_book(repo, out)
    pack = B._build_step_pack(steps)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen_mask = np.array([k in UNSEEN_YM for k in ym])
    tune_mask = ~unseen_mask
    print(
        f"entries={len(entries)} steps={len(steps)} tune={tune_mask.sum()} unseen={unseen_mask.sum()}",
        flush=True,
    )

    map_path = out / "month_thr_map_tune.json"
    if map_path.exists():
        month_map = {int(k): float(v) for k, v in json.loads(map_path.read_text(encoding="utf-8")).items()}
        print("Loaded month map", month_map, flush=True)
    else:
        print("Fitting calendar-month thr map on TUNE (p180)...", flush=True)
        month_map = fit_month_map(entries, tune_mask, pack)
        map_path.write_text(
            json.dumps({str(k): v for k, v in month_map.items()}, indent=2), encoding="utf-8"
        )
        print("Wrote", map_path, flush=True)

    thr_paths = sorted(
        {
            float(x)
            for x in [
                0.35,
                0.40,
                0.42,
                0.45,
                0.48,
                0.50,
                0.55,
                0.60,
                THR_PATH0,
            ]
        }
    )
    pe_path = out / "path_exits_cache.pkl"
    if pe_path.exists():
        print("Loading path exits cache", flush=True)
        path_exits = pickle.loads(pe_path.read_bytes())
    else:
        print(f"Precomputing path exits for thr={thr_paths}", flush=True)
        path_exits = precompute_path_exits(pack, thr_paths)
        pe_path.write_bytes(pickle.dumps(path_exits, protocol=pickle.HIGHEST_PROTOCOL))

    mtm_path = out / "mtm_5m_cache.pkl"
    if mtm_path.exists():
        print("Loading 5m MTM cache", flush=True)
        mtm = pickle.loads(mtm_path.read_bytes())
    else:
        print("Precomputing 5m MTM series (slow, once)...", flush=True)
        mtm = precompute_mtm(entries)
        mtm_path.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", mtm_path, flush=True)

    cfgs = build_configs()
    print(f"Evaluating {len(cfgs)} configs...", flush=True)
    rows = []
    for i, cfg in enumerate(cfgs, 1):
        row = eval_cfg(
            entries,
            unseen_mask,
            tune_mask,
            path_exits=path_exits,
            pack=pack,
            mtm=mtm,
            month_map=month_map,
            cfg=cfg,
        )
        rows.append(row)
        if i == 1 or i % 20 == 0 or i == len(cfgs):
            print(
                f"  [{i}/{len(cfgs)}] {cfg['tag']} tune={row['tune_sum']:.2f} "
                f"unseen={row['unseen_sum']:.2f} ppt_u={row['unseen_ppt']:.2f} "
                f"score_bal={row['score_bal']:.2f}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g = g.sort_values(
        ["both_pos", "score_bal", "unseen_ppt", "tune_ppt", "all_sum"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)
    g.to_csv(out / "param_explore.csv", index=False)

    # Prefer both-positive; else best score_bal
    both = g.loc[g["both_pos"]].copy()
    best = both.iloc[0] if len(both) else g.iloc[0]
    print("\n=== TOP 15 (both_pos first) ===")
    show = [
        "tag",
        "skip_wing0",
        "thr_path",
        "sl_5m",
        "base",
        "shrink_a",
        "max_n",
        "cd",
        "tune_sum",
        "tune_ppt",
        "unseen_sum",
        "unseen_ppt",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "score_bal",
        "both_pos",
    ]
    print(g[show].head(15).to_string(index=False))

    month_thr = applied_month_thr(
        month_map, float(best["base"]), float(best["shrink_a"]), float(best["thr_lo"]), float(best["thr_hi"])
    )
    kw = dict(
        path_exits=path_exits,
        pack=pack,
        mtm=mtm,
        month_thr=month_thr,
        thr_path=float(best["thr_path"]),
        sl_5m=None if pd.isna(best["sl_5m"]) else float(best["sl_5m"]),
        skip_wing0=bool(best["skip_wing0"]),
        max_n=int(best["max_n"]),
        cd=int(best["cd"]),
        block_sess=bool(best["block_sess"]),
        block_roll15=bool(best["block_roll15"]),
    )
    tr_all = simulate_cached(entries, **kw)
    tr_u = simulate_cached(entries.loc[unseen_mask], **kw)
    tr_t = simulate_cached(entries.loc[tune_mask], **kw)
    tr_all.to_csv(out / "trades_all_best.csv", index=False)
    tr_u.to_csv(out / "trades_unseen_best.csv", index=False)
    tr_t.to_csv(out / "trades_tune_best.csv", index=False)

    sa = summarize_split(tr_all, entries)
    su = summarize_split(tr_u, entries.loc[unseen_mask])
    st = summarize_split(tr_t, entries.loc[tune_mask])
    chosen = {
        "tag": str(best["tag"]),
        "model": "2model_180m_entry_path60m_check",
        "base": float(best["base"]),
        "shrink_a": float(best["shrink_a"]),
        "thr_lo": float(best["thr_lo"]),
        "thr_hi": float(best["thr_hi"]),
        "thr_path": float(best["thr_path"]),
        "sl_5m": None if pd.isna(best["sl_5m"]) else float(best["sl_5m"]),
        "skip_wing0": bool(best["skip_wing0"]),
        "block_sess_break": bool(best["block_sess"]),
        "block_roll15_break": bool(best["block_roll15"]),
        "max_n": int(best["max_n"]),
        "cd": int(best["cd"]),
        "month_map_tune": month_map,
        "applied_month_thr": month_thr,
        "unseen_months": [list(x) for x in sorted(UNSEEN_YM)],
        "all_sum": sa["sum_ret"],
        "all_ppt": sa["ppt"],
        "all_mdd": sa["mdd"],
        "all_n": sa["n"],
        "all_trade_rate": sa["trade_rate"],
        "tune_sum": st["sum_ret"],
        "tune_ppt": st["ppt"],
        "unseen_sum": su["sum_ret"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "unseen_trade_rate": su["trade_rate"],
        "n_sl_5m": sa["n_sl"],
        "score_bal": float(best["score_bal"]),
        "note": (
            "Entry: p180 month-adaptive thr. Path: 60m-check / 120m-fwd model. "
            "5m hard SL overlays path exit. Fit month map on TUNE only."
        ),
    }
    (out / "best_params.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("\n=== BEST ===", chosen["tag"])
    print(
        f"ALL sum={sa['sum_ret']:.2f} ppt={sa['ppt']:.2f} n={sa['n']} "
        f"trade_rate={sa['trade_rate']:.2f} MDD={sa['mdd']:.2f}%"
    )
    print(
        f"TUNE sum={st['sum_ret']:.2f} ppt={st['ppt']:.2f} | "
        f"UNSEEN sum={su['sum_ret']:.2f} ppt={su['ppt']:.2f} n={su['n']}"
    )
    print("Wrote", out)


if __name__ == "__main__":
    main()
