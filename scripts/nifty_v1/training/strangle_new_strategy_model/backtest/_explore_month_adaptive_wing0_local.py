"""Local neighborhood explore around month-adaptive + 5m SL stack.

Does NOT modify backtest_strangle_month_adaptive_5m_sl.ipynb.

Baseline (locked):
  skip_wing0=True, thr_path=0.45, sl_5m=-4.0, base=0.75, shrink_a=0.35,
  thr clip [0.70,0.90], max_n=2, cd=15, sess+roll15 filters on.

Search: allow wing0 + small neighbors on path thr / SL / shrink / base / max_n / cd / filters.
Reports TUNE (seen) + UNSEEN sum_ret / ppt / MDD vs baseline.
"""
from __future__ import annotations

import itertools
import json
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

BASE0 = 0.75
SHRINK0 = 0.35
THR_LO0, THR_HI0 = 0.70, 0.90
MONTH_MAP_TUNE = {
    1: 0.55,
    2: 0.66,
    3: 0.74,
    4: 0.80,
    5: 0.67,
    6: 0.77,
    7: 0.63,
    8: 0.75,
    9: 0.81,
    10: 0.55,
    11: 0.83,
    12: 0.71,
}
THR_PATH0 = 0.45
SL_5M0 = -4.0
MAX_N0, CD0 = 2, 15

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


def ppt_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def applied_month_thr(base: float, shrink: float, lo: float, hi: float) -> dict[int, float]:
    return {
        m: float(np.clip(base + shrink * (MONTH_MAP_TUNE[m] - base), lo, hi))
        for m in range(1, 13)
    }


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
    """5m MTM capital return % from entry → session marks (for SL lookup)."""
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
    """One MTM series per trade_id (unique entry contract/clock)."""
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
    path_exits: dict[int, dict[float, dict]],
    mtm: dict[int, list[tuple[pd.Timestamp, float]]],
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
    thr = e["month"].astype(int).map(month_thr).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(
        e, block_sess_break=bool(block_sess), block_roll15_break=bool(block_roll15)
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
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
            path_ex = path_exits.get(tid, {}).get(thr_path)
            if path_ex is None:
                path_ex = {
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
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
                    "p120": float(row["p120"]),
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
    n_days = float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique()) if len(universe) else 0.0
    return {
        "n": n,
        "sum_ret": float(r.sum()),
        "ppt": ppt_sum_n(float(r.sum()), n),
        "mdd": mdd_pct(tr),
        "winrate": float((r > 0).mean()),
        "trade_rate": (n / n_days) if n_days else float("nan"),
        "n_sl": int((tr["exit_reason"] == "stop_loss_5m").sum()),
    }


def eval_cfg(
    entries: pd.DataFrame,
    unseen_mask: np.ndarray,
    tune_mask: np.ndarray,
    *,
    path_exits,
    mtm,
    cfg: dict,
) -> dict:
    month_thr = applied_month_thr(cfg["base"], cfg["shrink_a"], cfg["thr_lo"], cfg["thr_hi"])
    kwargs = dict(
        path_exits=path_exits,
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
    row = {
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
        "score": float(st["sum_ret"]) + float(su["sum_ret"]),  # prefer both
        "score_bal": float(st["sum_ret"]) + 1.5 * float(su["sum_ret"]),
    }
    return row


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
    # wing0
    add("wing0_on", skip_wing0=False)

    # OFAT around baseline (still skip wing0)
    for thr in (0.40, 0.42, 0.45, 0.48, 0.50, 0.55):
        add(f"path_{thr}", thr_path=float(thr))
    for sl in (-3.0, -3.5, -4.0, -4.5, -5.0, -6.0):
        add(f"sl_{sl}", sl_5m=float(sl))
    for a in (0.20, 0.25, 0.35, 0.45, 0.55):
        add(f"shrink_{a}", shrink_a=float(a))
    for b in (0.70, 0.75, 0.80):
        add(f"base_{b}", base=float(b))
    for n in (1, 2, 3):
        add(f"maxn_{n}", max_n=int(n))
    for cd in (10, 15, 20, 30):
        add(f"cd_{cd}", cd=int(cd))
    add("no_roll15", block_roll15=False)
    add("no_sess", block_sess=False)
    add("no_filters", block_sess=False, block_roll15=False)

    # same OFAT with wing0 allowed
    for thr in (0.40, 0.42, 0.45, 0.48, 0.50):
        add(f"wing0_path_{thr}", skip_wing0=False, thr_path=float(thr))
    for sl in (-3.5, -4.0, -4.5, -5.0):
        add(f"wing0_sl_{sl}", skip_wing0=False, sl_5m=float(sl))
    for a in (0.25, 0.35, 0.45):
        add(f"wing0_shrink_{a}", skip_wing0=False, shrink_a=float(a))
    for n in (1, 2, 3):
        add(f"wing0_maxn_{n}", skip_wing0=False, max_n=int(n))
    for cd in (10, 15, 20):
        add(f"wing0_cd_{cd}", skip_wing0=False, cd=int(cd))

    # small 2D cross: wing0 × path × sl near baseline
    for thr, sl in itertools.product((0.42, 0.45, 0.48), (-3.5, -4.0, -4.5)):
        add(f"wing0_p{thr}_sl{sl}", skip_wing0=False, thr_path=float(thr), sl_5m=float(sl))
        add(f"p{thr}_sl{sl}", skip_wing0=True, thr_path=float(thr), sl_5m=float(sl))

    return cfgs


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl_explore_wing0"
    )
    out.mkdir(parents=True, exist_ok=True)

    print("Loading scored book…", flush=True)
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen_mask = np.array([k in UNSEEN_YM for k in ym])
    tune_mask = ~unseen_mask
    print(
        f"entries={len(entries):,} wing0={(entries.wing_k.astype(int)==0).sum():,} "
        f"tune={int(tune_mask.sum()):,} unseen={int(unseen_mask.sum()):,}",
        flush=True,
    )

    cfgs = build_configs()
    thr_paths = sorted({float(c["thr_path"]) for c in cfgs})
    print(f"Configs={len(cfgs)} | precompute path exits for thr={thr_paths}", flush=True)
    path_exits = precompute_path_exits(pack, thr_paths)
    print("Precompute MTM 5m series for all trade_ids…", flush=True)
    mtm = precompute_mtm(entries)
    print(f"MTM ready for {len(mtm):,} trade_ids", flush=True)

    rows = []
    for i, cfg in enumerate(cfgs):
        row = eval_cfg(entries, unseen_mask, tune_mask, path_exits=path_exits, mtm=mtm, cfg=cfg)
        rows.append(row)
        print(
            f"[{i+1}/{len(cfgs)}] {cfg['tag']}: "
            f"tune={row['tune_sum']:.2f} unseen={row['unseen_sum']:.2f} "
            f"all={row['all_sum']:.2f} mdd={row['all_mdd']:.2f}% "
            f"wing0_skip={cfg['skip_wing0']} path={cfg['thr_path']} sl={cfg['sl_5m']}",
            flush=True,
        )

    g = pd.DataFrame(rows)
    base = g.loc[g["tag"] == "baseline"].iloc[0]
    g["d_tune"] = g["tune_sum"] - float(base["tune_sum"])
    g["d_unseen"] = g["unseen_sum"] - float(base["unseen_sum"])
    g["d_all"] = g["all_sum"] - float(base["all_sum"])
    g["d_mdd"] = g["all_mdd"] - float(base["all_mdd"])  # higher (less neg) is better
    g = g.sort_values(["score_bal", "unseen_sum", "tune_sum"], ascending=False)
    g.to_csv(out / "explore_grid.csv", index=False)

    cols = [
        "tag",
        "skip_wing0",
        "thr_path",
        "sl_5m",
        "shrink_a",
        "base",
        "max_n",
        "cd",
        "block_sess",
        "block_roll15",
        "tune_sum",
        "unseen_sum",
        "all_sum",
        "all_mdd",
        "all_ppt",
        "all_n",
        "d_tune",
        "d_unseen",
        "d_all",
        "d_mdd",
        "score_bal",
    ]
    print("\n===== BASELINE =====", flush=True)
    print(
        g.loc[g["tag"] == "baseline", cols].to_string(index=False),
        flush=True,
    )
    print("\n===== TOP 15 by score_bal (= tune + 1.5*unseen) =====", flush=True)
    print(g[cols].head(15).to_string(index=False), flush=True)

    # Keep only configs that don't hurt either split much, prefer both up
    keep = g[(g["d_tune"] >= -1.0) & (g["d_unseen"] >= -0.5)].copy()
    keep = keep.sort_values(["d_unseen", "d_tune", "d_mdd"], ascending=False)
    print("\n===== Pareto-ish (tune>=-1 & unseen>=-0.5 vs baseline) =====", flush=True)
    print(keep[cols].head(20).to_string(index=False), flush=True)

    better_both = g[(g["d_tune"] > 0) & (g["d_unseen"] > 0)].sort_values(
        ["d_unseen", "d_tune"], ascending=False
    )
    print("\n===== Better on BOTH tune & unseen =====", flush=True)
    if len(better_both):
        print(better_both[cols].head(20).to_string(index=False), flush=True)
    else:
        print("(none)", flush=True)

    wing0 = g.loc[~g["skip_wing0"]].sort_values(["score_bal"], ascending=False)
    print("\n===== Best with wing0 allowed =====", flush=True)
    print(wing0[cols].head(12).to_string(index=False), flush=True)

    summary = {
        "baseline": base[cols].to_dict(),
        "n_configs": int(len(g)),
        "n_better_both": int(len(better_both)),
        "top_score_bal": g.iloc[0][cols].to_dict() if len(g) else {},
        "best_wing0": wing0.iloc[0][cols].to_dict() if len(wing0) else {},
        "best_better_both": better_both.iloc[0][cols].to_dict() if len(better_both) else None,
        "note": "Local explore around month-adaptive 5m SL; notebook unchanged",
    }
    # numpy types
    def _clean(o):
        if isinstance(o, dict):
            return {k: _clean(v) for k, v in o.items()}
        if isinstance(o, (np.floating, float)):
            return float(o)
        if isinstance(o, (np.integer, int)):
            return int(o)
        if isinstance(o, (np.bool_, bool)):
            return bool(o)
        if pd.isna(o):
            return None
        return o

    (out / "explore_summary.json").write_text(
        json.dumps(_clean(summary), indent=2), encoding="utf-8"
    )
    print("\nWrote", out, flush=True)


if __name__ == "__main__":
    main()
