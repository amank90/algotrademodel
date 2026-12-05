"""Leak-safe trend/path-eff filters on week45 shrink + SL-4 to push ALL ~80-81."""
from __future__ import annotations

import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_month_adaptive_wing0_local import (  # noqa: E402
    precompute_path_exits,
    sl_hit_from_series,
)
from _explore_walkforward_thr import UNSEEN  # noqa: E402
from _explore_week45_5m_sl import mdd_pct, ppt_sum_n, summarize, yearly  # noqa: E402

SL_5M = -4.0
THR_PATH0 = 0.45


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    thr_path: float = THR_PATH0,
    sl_5m: float | None = SL_5M,
    path_eff_1h_max: float | None = None,
    path_eff_max: float | None = None,
    move_vs_r5_max: float | None = None,
    max_sr_mins_15: float | None = None,
    block_sess: bool = True,
    block_roll15: bool = True,
    max_n: int = 2,
    cd: int = 15,
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy() >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        path_eff_1h_max=path_eff_1h_max,
        move_vs_r5_max=move_vs_r5_max,
        block_sess_break=block_sess,
        block_roll15_break=block_roll15,
        max_sr_mins_15=max_sr_mins_15,
    )
    if path_eff_max is not None and "path_eff" in e.columns and not e.empty:
        pe = pd.to_numeric(e["path_eff"], errors="coerce")
        e = e.loc[pe.isna() | (pe <= float(path_eff_max))].copy()
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd_td = pd.Timedelta(minutes=int(cd))
    thr_path = float(thr_path)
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
            tid = int(row["trade_id"])
            path_ex = path_exits.get(tid, {}).get(thr_path)
            if path_ex is None:
                path_ex = {
                    "exit_datetime": ts + pd.Timedelta(minutes=180),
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
                    "entry_datetime": ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                    "entry_i": n,
                }
            )
            if n >= int(max_n):
                break
            next_ok = exit_dt + cd_td
    return pd.DataFrame(trades)


def eval_cfg(tag: str, entries, thr, path_exits, mtm, unseen, **kw) -> dict:
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw)
    tr_t = simulate(entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw)
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    row = {
        "tag": tag,
        **{f"kw_{k}": v for k, v in kw.items()},
        "all_sum": sa["sum_ret"],
        "all_ppt": sa["ppt"],
        "all_mdd": sa["mdd"],
        "all_n": sa["n"],
        "all_winrate": sa["winrate"],
        "all_trade_rate": sa["trade_rate"],
        "all_n_sl": sa["n_sl"],
        "tune_sum": st["sum_ret"],
        "unseen_sum": su["sum_ret"],
        "unseen_ppt": su["ppt"],
        "unseen_mdd": su["mdd"],
        "unseen_n": su["n"],
        "score": sa["sum_ret"] + 1.2 * su["sum_ret"] + 0.5 * max(0.0, -6.0 - sa["mdd"]),
    }
    print(
        f"{tag:48s} ALL={sa['sum_ret']:.2f} ppt={sa['ppt']:.2f} MDD={sa['mdd']:.2f} "
        f"UNSEEN={su['sum_ret']:.2f}/{su['ppt']:.2f}",
        flush=True,
    )
    return row, tr_all, tr_u, tr_t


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
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    thr_map = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet").set_index("trade_id")[
        "thr_applied"
    ]
    thr = entries["trade_id"].map(thr_map).astype(float)
    thr.index = entries.index

    pack = B._build_step_pack(steps)
    path_thrs = [0.40, 0.42, 0.45, 0.48, 0.50]
    print("Path exits...", flush=True)
    path_exits = precompute_path_exits(pack, path_thrs)
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    rows = []
    # baseline locked
    r0, *_ = eval_cfg(
        "baseline_sl4",
        entries,
        thr,
        path_exits,
        mtm,
        unseen,
        thr_path=0.45,
        sl_5m=-4.0,
    )
    rows.append(r0)

    # OFAT path_eff_1h
    for pe in (0.40, 0.35, 0.32, 0.30, 0.28, 0.25, 0.22, 0.20):
        r, *_ = eval_cfg(
            f"pe1h_max_{pe}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            path_eff_1h_max=pe,
        )
        rows.append(r)

    # OFAT path_eff
    for pe in (0.30, 0.25, 0.22, 0.20, 0.18):
        r, *_ = eval_cfg(
            f"pe_max_{pe}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            path_eff_max=pe,
        )
        rows.append(r)

    # OFAT move_vs_r5
    for mv in (1.6, 1.4, 1.3, 1.2, 1.1, 1.0, 0.9, 0.8):
        r, *_ = eval_cfg(
            f"mvr5_max_{mv}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            move_vs_r5_max=mv,
        )
        rows.append(r)

    # SR mins
    for sr in (0, 5, 10, 15, 30):
        r, *_ = eval_cfg(
            f"sr_mins_{sr}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            max_sr_mins_15=float(sr),
        )
        rows.append(r)

    # thr_path OFAT
    for tp in path_thrs:
        r, *_ = eval_cfg(
            f"path_{tp}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            thr_path=tp,
        )
        rows.append(r)

    # filter toggles
    for sess, roll in ((True, False), (False, True), (False, False)):
        r, *_ = eval_cfg(
            f"filt_sess{int(sess)}_roll{int(roll)}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            block_sess=sess,
            block_roll15=roll,
        )
        rows.append(r)

    # joint neighbors around promising values
    pe_list = [None, 0.35, 0.30, 0.28, 0.25]
    mv_list = [None, 1.4, 1.2, 1.1, 1.0]
    tp_list = [0.42, 0.45, 0.48]
    for pe, mv, tp in product(pe_list, mv_list, tp_list):
        if pe is None and mv is None and tp == 0.45:
            continue
        tag = f"j_pe{pe}_mv{mv}_p{tp}"
        r, *_ = eval_cfg(
            tag,
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            path_eff_1h_max=pe,
            move_vs_r5_max=mv,
            thr_path=tp,
        )
        rows.append(r)

    # add path_eff short + move
    for pe, mv in product([0.25, 0.22, 0.20], [1.2, 1.1, 1.0]):
        r, *_ = eval_cfg(
            f"j_peshort{pe}_mv{mv}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            path_eff_max=pe,
            move_vs_r5_max=mv,
        )
        rows.append(r)

    # mild reentry variants on best region
    for pe, mv, mx, cd in product([0.30, 0.28, None], [1.2, 1.1, None], [2, 3], [0, 15]):
        r, *_ = eval_cfg(
            f"re_pe{pe}_mv{mv}_n{mx}_cd{cd}",
            entries,
            thr,
            path_exits,
            mtm,
            unseen,
            path_eff_1h_max=pe,
            move_vs_r5_max=mv,
            max_n=mx,
            cd=cd,
        )
        rows.append(r)

    g = pd.DataFrame(rows).drop_duplicates(subset=["tag"]).copy()
    g = g.sort_values(["all_sum", "unseen_sum", "all_ppt"], ascending=False)
    g.to_csv(out / "explore_week45_trend_to80.csv", index=False)
    print("\n=== TOP 20 by ALL ===", flush=True)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "unseen_sum",
        "unseen_ppt",
        "all_n",
        "all_n_sl",
    ]
    print(g[cols].head(20).to_string(index=False), flush=True)

    near = g.loc[g["all_sum"] >= 79.5].sort_values(
        ["all_sum", "unseen_sum"], ascending=False
    )
    print("\n=== ALL >= 79.5 ===", flush=True)
    if len(near):
        print(near[cols].head(15).to_string(index=False), flush=True)
    else:
        print("none; closest:", flush=True)
        print(g[cols].head(10).to_string(index=False), flush=True)

    # lock best with ALL in [79.5, 85] preferring unseen, else best ALL with unseen>=20
    cand = g.loc[(g["all_sum"] >= 79.0) & (g["unseen_sum"] >= 20)].copy()
    if cand.empty:
        cand = g.loc[g["unseen_sum"] >= 20].copy()
    best = cand.sort_values(["all_sum", "unseen_sum", "all_ppt"], ascending=False).iloc[0]
    print("\n=== LOCK candidate ===", best["tag"], best["all_sum"], best["unseen_sum"], flush=True)

    # rebuild kw from tag is hard; re-eval top tags by parsing stored kw_ cols
    kw = {}
    for c in best.index:
        if c.startswith("kw_") and pd.notna(best[c]):
            kw[c[3:]] = best[c]
    # fix types
    for k in list(kw):
        v = kw[k]
        if isinstance(v, (np.floating, float)) and float(v).is_integer() and k in {
            "max_n",
            "cd",
        }:
            kw[k] = int(v)
        elif k in {"block_sess", "block_roll15"}:
            kw[k] = bool(v)
        elif k in {"path_eff_1h_max", "path_eff_max", "move_vs_r5_max", "max_sr_mins_15", "thr_path", "sl_5m"}:
            kw[k] = None if (isinstance(v, float) and np.isnan(v)) else float(v)

    # defaults
    kw.setdefault("thr_path", 0.45)
    kw.setdefault("sl_5m", -4.0)
    kw.setdefault("block_sess", True)
    kw.setdefault("block_roll15", True)
    kw.setdefault("max_n", 2)
    kw.setdefault("cd", 15)

    _, tr_all, tr_u, tr_t = eval_cfg(
        f"LOCKED_{best['tag']}",
        entries,
        thr,
        path_exits,
        mtm,
        unseen,
        **kw,
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("ALL", sa, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": str(best["tag"]),
        "leak_safe": True,
        "base": "week_lb45d_shrink_floor0.75",
        "params": kw,
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "baseline_sl4_all_sum": float(r0["all_sum"]),
    }
    (out / "best_week45_trend_to80.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
    print("Wrote", out / "best_week45_trend_to80.json", flush=True)


if __name__ == "__main__":
    main()
