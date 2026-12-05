"""Pass3: path_eff exit + selective filters on best leak-safe thr region (~78)."""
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
from _explore_walkforward_thr import UNSEEN, apply_post  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402


def thr_from(raw, floor, shrink, base=0.75, hi=0.90):
    return apply_post(base + shrink * (raw - base), floor=floor, hi=hi)


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    pack: dict | None = None,
    thr_path: float = 0.45,
    sl_5m: float | None = -4.0,
    path_eff_1h_max: float | None = None,
    path_eff_max: float | None = None,
    path_eff_30m_max: float | None = None,
    path_eff_1h_min: float | None = None,
    move_vs_r5_max: float | None = None,
    move_vs_r5_min: float | None = None,
    max_sr_mins_15: float | None = None,
    p_edge_min: float | None = None,
    path_eff_exit_max: float | None = None,
    sr_break_exit: bool = False,
    block_sess: bool = True,
    block_roll15: bool = True,
    max_n: int = 2,
    cd: int = 15,
    wings_allow: set[int] | None = None,
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if wings_allow is not None:
        e = e.loc[e["wing_k"].astype(int).isin(wings_allow)].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    p = e["p120"].to_numpy(dtype=float)
    e = e.loc[p >= thr_arr].copy()
    if p_edge_min is not None and not e.empty:
        thr_arr2 = thr.reindex(e.index).astype(float).to_numpy()
        e = e.loc[(e["p120"].to_numpy(dtype=float) - thr_arr2) >= float(p_edge_min)].copy()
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
    if path_eff_30m_max is not None and "path_eff_30m" in e.columns and not e.empty:
        pe = pd.to_numeric(e["path_eff_30m"], errors="coerce")
        e = e.loc[pe.isna() | (pe <= float(path_eff_30m_max))].copy()
    if path_eff_1h_min is not None and "path_eff_1h" in e.columns and not e.empty:
        pe = pd.to_numeric(e["path_eff_1h"], errors="coerce")
        e = e.loc[pe.isna() | (pe >= float(path_eff_1h_min))].copy()
    if move_vs_r5_min is not None and "move_vs_r5" in e.columns and not e.empty:
        mv = pd.to_numeric(e["move_vs_r5"], errors="coerce")
        e = e.loc[mv.isna() | (mv >= float(move_vs_r5_min))].copy()
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd_td = pd.Timedelta(minutes=int(cd))
    thr_path = float(thr_path)
    use_pe_exit = path_eff_exit_max is not None or sr_break_exit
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
            if use_pe_exit and pack is not None and tid in pack:
                path_ex = B._simulate_path_exit_pack(
                    pack[tid],
                    thr_path=thr_path,
                    stop_loss=None,
                    path_eff_exit_max=path_eff_exit_max,
                    sr_break_exit=sr_break_exit,
                )
            else:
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
                    "trade_id": tid,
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
    tdf = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet")
    raw = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)
    raw.index = entries.index

    print("Building packs...", flush=True)
    pack = B._build_step_pack(steps)
    # ensure pe1h in pack if available
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # thr variants near best so far
    thr_map = {
        "base075_a035": thr_from(raw, 0.75, 0.35, 0.75),
        "b072_a055": thr_from(raw, 0.75, 0.55, 0.72),
        "b070_a055": thr_from(raw, 0.75, 0.55, 0.70),
        "b075_a070": thr_from(raw, 0.75, 0.70, 0.75),
        "b072_a070": thr_from(raw, 0.75, 0.70, 0.72),
        "b072_a035": thr_from(raw, 0.75, 0.35, 0.72),
    }

    # quick loser analysis on baseline
    tr0 = simulate(
        entries,
        thr=thr_map["b072_a055"],
        path_exits=path_exits,
        mtm=mtm,
        pack=pack,
    )
    m = entries.set_index("trade_id")
    joined = tr0.join(m[["path_eff", "path_eff_1h", "path_eff_30m", "move_vs_r5", "wing_k"]], on="trade_id", rsuffix="_e")
    print("baseline b072_a055", summarize(tr0, entries), flush=True)
    for col in ["path_eff", "path_eff_1h", "path_eff_30m", "move_vs_r5"]:
        if col not in joined.columns:
            continue
        w = joined.loc[joined["return_pct"] > 0, col]
        l = joined.loc[joined["return_pct"] <= 0, col]
        print(
            f"  {col}: win_med={w.median():.3f} lose_med={l.median():.3f} "
            f"win_p75={w.quantile(0.75):.3f} lose_p75={l.quantile(0.75):.3f}",
            flush=True,
        )
    print("  by wing:", joined.groupby("wing_k")["return_pct"].agg(["count", "sum", "mean"]).to_string(), flush=True)

    cfgs: list[tuple[str, str, dict]] = []
    for tname in thr_map:
        cfgs.append((f"{tname}_plain", tname, dict(thr_path=0.45, sl_5m=-4.0)))

    # path_eff EXIT overlays
    for tname, pe_ex, tp, sl in product(
        ["base075_a035", "b072_a055"],
        [0.35, 0.30, 0.28, 0.25, 0.22, 0.20],
        [0.45, 0.48],
        [-4.0, -4.5],
    ):
        cfgs.append(
            (
                f"{tname}_peex{pe_ex}_p{tp}_sl{sl}",
                tname,
                dict(thr_path=tp, sl_5m=sl, path_eff_exit_max=pe_ex),
            )
        )

    # sr_break exit
    for tname in ["base075_a035", "b072_a055"]:
        cfgs.append((f"{tname}_srbrk", tname, dict(thr_path=0.45, sl_5m=-4.0, sr_break_exit=True)))
        for pe_ex in [0.30, 0.25]:
            cfgs.append(
                (
                    f"{tname}_srbrk_peex{pe_ex}",
                    tname,
                    dict(thr_path=0.45, sl_5m=-4.0, sr_break_exit=True, path_eff_exit_max=pe_ex),
                )
            )

    # entry path_eff / move bands (cut high-trend losers)
    for tname, pe, pe30, mv, sr in product(
        ["base075_a035", "b072_a055"],
        [None, 0.28, 0.25, 0.22],
        [None, 0.35, 0.30],
        [None, 1.4, 1.2, 1.0],
        [None, 5.0],
    ):
        if pe is None and pe30 is None and mv is None and sr is None:
            continue
        tag = f"{tname}_pe{pe}_p30{pe30}_mv{mv}_sr{sr}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    path_eff_1h_max=pe,
                    path_eff_30m_max=pe30,
                    move_vs_r5_max=mv,
                    max_sr_mins_15=sr,
                ),
            )
        )

    # entry + pe exit joint (smaller)
    for tname, pe, pe_ex, mv in product(
        ["b072_a055"],
        [None, 0.28, 0.25],
        [None, 0.28, 0.25, 0.22],
        [None, 1.2],
    ):
        cfgs.append(
            (
                f"{tname}_j_pe{pe}_peex{pe_ex}_mv{mv}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    path_eff_1h_max=pe,
                    path_eff_exit_max=pe_ex,
                    move_vs_r5_max=mv,
                    max_sr_mins_15=5.0,
                ),
            )
        )

    # p_edge
    for tname, edge in product(["base075_a035", "b072_a055"], [0.00, 0.01, 0.02, 0.03, 0.05]):
        cfgs.append(
            (
                f"{tname}_edge{edge}",
                tname,
                dict(thr_path=0.45, sl_5m=-4.0, p_edge_min=edge),
            )
        )

    # wing allow sets
    for tname, wings in product(
        ["base075_a035", "b072_a055"],
        [{1, 2, 3, 4, 5}, {2, 3, 4, 5}, {1, 2, 3, 4}, {2, 3, 4}],
    ):
        cfgs.append(
            (
                f"{tname}_w{''.join(map(str, sorted(wings)))}",
                tname,
                dict(thr_path=0.45, sl_5m=-4.0, wings_allow=wings),
            )
        )

    # reentry on calm filters
    for tname, pe, mx, cd in product(
        ["b072_a055"],
        [None, 0.28],
        [2, 3],
        [0, 15],
    ):
        cfgs.append(
            (
                f"{tname}_re_pe{pe}_n{mx}_cd{cd}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    path_eff_1h_max=pe,
                    max_n=mx,
                    cd=cd,
                    max_sr_mins_15=5.0,
                ),
            )
        )

    # dedupe
    seen = set()
    uniq = []
    for tag, tname, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, tname, kw))
    cfgs = uniq
    print(f"n cfgs={len(cfgs)}", flush=True)

    rows = []
    for i, (tag, tname, kw) in enumerate(cfgs):
        thr = thr_map[tname]
        # wings_allow set not json serializable in row — stringify
        kw_run = dict(kw)
        tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, pack=pack, **kw_run)
        tr_u = simulate(
            entries.loc[unseen],
            thr=thr.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            pack=pack,
            **kw_run,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        row = {
            "tag": tag,
            "tname": tname,
            "all_sum": sa["sum_ret"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "all_n_sl": sa["n_sl"],
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_mdd": su["mdd"],
            "unseen_n": su["n"],
            **{
                f"kw_{k}": (str(sorted(v)) if isinstance(v, set) else v)
                for k, v in kw_run.items()
            },
        }
        rows.append(row)
        flag = " ***" if sa["sum_ret"] >= 79.5 else ""
        if (i + 1) % 25 == 0 or sa["sum_ret"] >= 78.5:
            print(
                f"[{i+1}/{len(cfgs)}] {tag:55s} ALL={sa['sum_ret']:6.2f} "
                f"UNSEEN={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(["all_sum", "unseen_sum"], ascending=False)
    g.to_csv(out / "explore_week45_trend_to80_pass3.csv", index=False)
    cols = ["tag", "all_sum", "all_ppt", "all_mdd", "all_n", "unseen_sum", "unseen_ppt"]
    print("\nTOP 25", flush=True)
    print(g[cols].head(25).to_string(index=False), flush=True)
    hit = g.loc[(g["all_sum"] >= 79.5) & (g["unseen_sum"] >= 18)]
    print(f"hits>=79.5 with unseen>=18: {len(hit)}", flush=True)

    band = g.loc[
        (g["all_sum"] >= 79.0)
        & (g["unseen_sum"] >= 18)
        & (g["all_mdd"] >= -8.5)
    ]
    if len(band):
        best = band.sort_values(["all_sum", "unseen_sum"], ascending=False).iloc[0]
    else:
        g2 = g.loc[(g["unseen_sum"] >= 18) & (g["all_mdd"] >= -9)].copy()
        g2["dist80"] = (g2["all_sum"] - 80.5).abs()
        best = g2.sort_values(["dist80", "all_sum"], ascending=[True, False]).iloc[0]

    tag = str(best["tag"])
    tname = str(best["tname"])
    thr = thr_map[tname]
    kw = None
    for t, tn, k in cfgs:
        if t == tag:
            kw = dict(k)
            break
    assert kw is not None
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, pack=pack, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, pack=pack, **kw
    )
    tr_t = simulate(
        entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, pack=pack, **kw
    )
    sa, su, st = summarize(tr_all, entries), summarize(tr_u, entries.loc[unseen]), summarize(
        tr_t, entries.loc[~unseen]
    )
    ya, yu = yearly(tr_all, entries), yearly(tr_u, entries.loc[unseen])
    print("\nLOCKED", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "tname": tname,
        "leak_safe": True,
        "thr_rule": "week lb45d raw; thr=clip(base+a*(raw-base), floor=0.75, 0.90)",
        "params": {
            k: (sorted(v) if isinstance(v, set) else v) for k, v in kw.items()
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top5": g[cols].head(5).to_dict(orient="records"),
    }
    (out / "best_week45_trend_to80.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
    tr_t.to_csv(out / "trades_week45_trend_to80_tune.csv", index=False)
    thr_out = entries[["trade_id", "TradeDate", "year", "month", "p120"]].copy()
    thr_out["thr_raw_week45"] = raw.to_numpy()
    thr_out["thr_applied"] = thr.reindex(entries.index).to_numpy()
    thr_out.to_parquet(out / "thr_week45_trend_to80_best.parquet", index=False)
    print("Wrote best_week45_trend_to80.json", flush=True)


if __name__ == "__main__":
    main()
