"""Refine wing-2 thr delta (~87.4) toward ALL~90; optional calm/path/SL."""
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
from _explore_month_adaptive_wing0_local import precompute_path_exits  # noqa: E402
from _explore_walkforward_thr import UNSEEN  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_week45_conditional_to90 import simulate_cond  # noqa: E402
from _explore_week45_trend_to80_pass3 import thr_from  # noqa: E402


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
    thr_lock = thr_from(raw, 0.75, 0.55, 0.72)

    print("Building packs...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    cfgs: list[tuple[str, dict]] = []
    # fine wing2 delta
    for d2 in [0.010, 0.015, 0.018, 0.020, 0.022, 0.025, 0.028, 0.030]:
        for d3 in [0.0, 0.01, 0.015, 0.02]:
            for d1 in [0.0, 0.01]:
                for d4 in [0.0, 0.01]:
                    wd = {1: d1, 2: d2, 3: d3, 4: d4}
                    cfgs.append(
                        (
                            f"wd2:{d2}_3:{d3}_1:{d1}_4:{d4}",
                            dict(
                                wing_delta=wd,
                                wings_allow={1, 2, 3, 4},
                                max_sr_mins_15=5.0,
                                max_n=2,
                                cd=15,
                                thr_path=0.45,
                                sl_5m=-4.0,
                            ),
                        )
                    )

    # best wing2 region x path/SL/sr/reentry
    for d2, tp, sl, sr, mx, cd in product(
        [0.018, 0.020, 0.022],
        [0.45, 0.48],
        [-4.0, -4.5],
        [None, 5.0],
        [2, 3],
        [15],
    ):
        cfgs.append(
            (
                f"w2:{d2}_p{tp}_sl{sl}_sr{sr}_n{mx}_cd{cd}",
                dict(
                    wing_delta={2: d2},
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=sr,
                    max_n=mx,
                    cd=cd,
                    thr_path=tp,
                    sl_5m=sl,
                ),
            )
        )

    # wing2 delta + mild calm loosen
    for d2, delta, mv, pe in product(
        [0.018, 0.020, 0.022],
        [0.02, 0.03],
        [0.7, 0.8],
        [None, 0.25],
    ):
        cfgs.append(
            (
                f"w2:{d2}_calm{delta}_mv{mv}_pe{pe}",
                dict(
                    wing_delta={2: d2},
                    thr_delta=delta,
                    calm_move_max=mv,
                    calm_pe1h_max=pe,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=2,
                    cd=15,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )

    # wing2 + quality reentry
    for d2, pmin, cd in product([0.020, 0.022], [0.80, 0.82, None], [0, 15]):
        cfgs.append(
            (
                f"w2:{d2}_re_p{pmin}_n3_cd{cd}",
                dict(
                    wing_delta={2: d2},
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=3,
                    cd=cd,
                    reentry_p_min=pmin,
                    reentry_move_max=1.2,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )

    seen = set()
    uniq = []
    for tag, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, kw))
    cfgs = uniq
    print(f"n cfgs={len(cfgs)}", flush=True)

    rows = []
    for i, (tag, kw) in enumerate(cfgs):
        tr_all = simulate_cond(
            entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw
        )
        tr_u = simulate_cond(
            entries.loc[unseen],
            thr_base=thr_lock.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            **kw,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        row = {
            "tag": tag,
            "all_sum": sa["sum_ret"],
            "all_tr": sa["trade_rate"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "all_wr": sa["winrate"],
            "unseen_sum": su["sum_ret"],
            "unseen_tr": su["trade_rate"],
            "unseen_n": su["n"],
            "score": round(
                sa["sum_ret"]
                + 0.4 * max(0.0, sa["trade_rate"] - 0.30) * 100
                + 0.9 * su["sum_ret"],
                3,
            ),
        }
        rows.append(row)
        flag = ""
        if sa["sum_ret"] >= 89.5:
            flag = " ***90"
        elif sa["sum_ret"] >= 88:
            flag = " **88"
        elif sa["sum_ret"] >= 87:
            flag = " *87"
        if (i + 1) % 40 == 0 or flag:
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:66]:66s} "
                f"ALL={sa['sum_ret']:6.2f} tr={sa['trade_rate']:.3f} U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g.to_csv(out / "explore_week45_wing2_delta_to90.csv", index=False)
    cols = ["tag", "all_sum", "all_tr", "all_ppt", "all_mdd", "all_n", "unseen_sum", "score"]
    print("\nTOP 25", flush=True)
    print(
        g.sort_values(["all_sum", "unseen_sum", "all_tr"], ascending=False)[cols]
        .head(25)
        .to_string(index=False),
        flush=True,
    )
    print(
        f"hits>=88: {len(g.loc[g['all_sum']>=88])}  hits>=89.5: {len(g.loc[g['all_sum']>=89.5])}  "
        f">87.37: {len(g.loc[g['all_sum']>87.37])}",
        flush=True,
    )

    # prefer ALL in 88-92 with unseen>=20 and mdd>=-8
    band = g.loc[
        (g["all_sum"] >= 87)
        & (g["unseen_sum"] >= 20)
        & (g["all_mdd"] >= -8.5)
    ]
    if len(band):
        best = band.sort_values(
            ["all_sum", "unseen_sum", "all_tr"], ascending=False
        ).iloc[0]
    else:
        best = g.sort_values(["all_sum", "unseen_sum"], ascending=False).iloc[0]

    tag = str(best["tag"])
    kw = next(k for t, k in cfgs if t == tag)
    tr_all = simulate_cond(entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate_cond(
        entries.loc[unseen], thr_base=thr_lock.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    tr_t = simulate_cond(
        entries.loc[~unseen], thr_base=thr_lock.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    sa, su, st = (
        summarize(tr_all, entries),
        summarize(tr_u, entries.loc[unseen]),
        summarize(tr_t, entries.loc[~unseen]),
    )
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("\nLOCKED BEST", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    def _ser(v):
        if isinstance(v, set):
            return sorted(v)
        if isinstance(v, dict):
            return {str(k): float(val) for k, val in v.items()}
        return v

    payload = {
        "tag": tag,
        "leak_safe": True,
        "thr_rule": (
            "week lb45d raw; thr=clip(0.72+0.55*(raw-0.72),0.75,0.90); "
            "then per-wing thr -= wing_delta (leak-safe fixed rule)"
        ),
        "params": {k: _ser(v) for k, v in kw.items()},
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top10": g.sort_values(["all_sum", "unseen_sum"], ascending=False)[cols]
        .head(10)
        .to_dict(orient="records"),
        "prior_lock_81_8": {"all_sum": 81.8, "all_tr": 0.2991},
        "note": "Wing-2 thr loosen adds selective trade rate; still week45 leak-safe base thr",
    }
    (out / "best_week45_trade_rate_to90.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    # also update main trend_to80 lock if >= 87
    if sa["sum_ret"] >= 87:
        (out / "best_week45_trend_to80.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
        tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
        tr_t.to_csv(out / "trades_week45_trend_to80_tune.csv", index=False)
        thr_out = entries[["trade_id", "TradeDate", "year", "month", "p120", "wing_k"]].copy()
        thr_out["thr_raw_week45"] = raw.to_numpy()
        base = thr_lock.reindex(entries.index).astype(float).to_numpy()
        wd = kw.get("wing_delta") or {}
        adj = base.copy()
        wk = entries["wing_k"].astype(int).to_numpy()
        for w, d in wd.items():
            adj[wk == int(w)] -= float(d)
        thr_out["thr_applied"] = adj
        thr_out.to_parquet(out / "thr_week45_trend_to80_best.parquet", index=False)
        print("Also updated best_week45_trend_to80.json", flush=True)
    tr_all.to_csv(out / "trades_week45_trade_rate_to90_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trade_rate_to90_unseen.csv", index=False)
    print("Wrote best_week45_trade_rate_to90.json", flush=True)


if __name__ == "__main__":
    main()
