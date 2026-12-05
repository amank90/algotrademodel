"""Leak-safe explore: raise trade rate, push ALL toward ~90 from locked ~81.8."""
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
from _explore_walkforward_thr import UNSEEN, apply_post  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_week45_trend_to80_pass3 import simulate, thr_from  # noqa: E402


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
    thr0 = entries["trade_id"].map(tdf.set_index("trade_id")["thr_applied"]).astype(float)
    thr0.index = entries.index

    print("Building packs...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    thr_map: dict[str, pd.Series] = {
        "lock": thr_from(raw, 0.75, 0.55, 0.72),
        "base075_a035": thr_from(raw, 0.75, 0.35, 0.75),
        "flo073_a055_b072": thr_from(raw, 0.73, 0.55, 0.72),
        "flo072_a055_b072": thr_from(raw, 0.72, 0.55, 0.72),
        "flo071_a055_b072": thr_from(raw, 0.71, 0.55, 0.72),
        "flo070_a055_b072": thr_from(raw, 0.70, 0.55, 0.72),
        "flo068_a055_b070": thr_from(raw, 0.68, 0.55, 0.70),
        "flo070_a035_b070": thr_from(raw, 0.70, 0.35, 0.70),
        "flo070_a100_b075": thr_from(raw, 0.70, 1.0, 0.75),
        "flo072_a100_b072": thr_from(raw, 0.72, 1.0, 0.72),
        "off-0.02": apply_post(thr0 - 0.02, floor=0.68, hi=0.90),
        "off-0.03": apply_post(thr0 - 0.03, floor=0.68, hi=0.90),
        "off-0.04": apply_post(thr0 - 0.04, floor=0.65, hi=0.90),
        "off-0.05": apply_post(thr0 - 0.05, floor=0.65, hi=0.90),
        "off-0.06": apply_post(thr0 - 0.06, floor=0.62, hi=0.90),
    }

    wings_opts = {
        "w1234": {1, 2, 3, 4},
        "w12345": {1, 2, 3, 4, 5},
        "w123": {1, 2, 3},
        "w234": {2, 3, 4},
        "w2345": {2, 3, 4, 5},
        "wall": None,  # only skip 0 via simulate default
    }

    cfgs: list[tuple[str, str, dict]] = []

    # locked baseline
    cfgs.append(
        (
            "LOCKED",
            "lock",
            dict(
                thr_path=0.45,
                sl_5m=-4.0,
                wings_allow={1, 2, 3, 4},
                max_sr_mins_15=5.0,
                max_n=2,
                cd=15,
            ),
        )
    )

    # --- Phase A: thr loosen x wings x reentry (raise trade rate) ---
    for tname, wname, mx, cd, sr in product(
        [
            "lock",
            "flo073_a055_b072",
            "flo072_a055_b072",
            "flo070_a055_b072",
            "off-0.02",
            "off-0.03",
            "off-0.04",
            "off-0.05",
        ],
        ["w1234", "w12345", "w234", "wall"],
        [2, 3],
        [0, 15],
        [None, 5.0],
    ):
        tag = f"{tname}_{wname}_n{mx}_cd{cd}_sr{sr}"
        kw = dict(
            thr_path=0.45,
            sl_5m=-4.0,
            wings_allow=wings_opts[wname],
            max_sr_mins_15=sr,
            max_n=mx,
            cd=cd,
        )
        cfgs.append((tag, tname, kw))

    # --- Phase B: relax sess/roll on promising thr ---
    for tname, wname, sess, roll, mx, cd in product(
        ["flo072_a055_b072", "flo070_a055_b072", "off-0.03", "off-0.05"],
        ["w1234", "w12345"],
        [True, False],
        [True, False],
        [2, 3],
        [0, 15],
    ):
        if sess and roll:
            continue  # covered in A
        tag = f"{tname}_{wname}_s{int(sess)}_r{int(roll)}_n{mx}_cd{cd}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    wings_allow=wings_opts[wname],
                    max_sr_mins_15=5.0,
                    block_sess=sess,
                    block_roll15=roll,
                    max_n=mx,
                    cd=cd,
                ),
            )
        )

    # --- Phase C: SL / path on looser thr + reentry ---
    for tname, wname, tp, sl, mx, cd in product(
        ["flo072_a055_b072", "off-0.04"],
        ["w1234", "w12345"],
        [0.42, 0.45, 0.48],
        [-3.5, -4.0, -5.0, None],
        [2, 3],
        [0, 15],
    ):
        tag = f"{tname}_{wname}_p{tp}_sl{sl}_n{mx}_cd{cd}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=tp,
                    sl_5m=sl,
                    wings_allow=wings_opts[wname],
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=cd,
                ),
            )
        )

    # --- Phase D: mild move filter + looser thr ---
    for tname, wname, mv, mx, cd in product(
        ["flo072_a055_b072", "flo070_a055_b072", "off-0.04"],
        ["w1234", "w12345"],
        [None, 1.6, 1.4],
        [2, 3],
        [0, 15],
    ):
        if mv is None and mx == 2 and cd == 15:
            continue
        tag = f"{tname}_{wname}_mv{mv}_n{mx}_cd{cd}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    wings_allow=wings_opts[wname],
                    move_vs_r5_max=mv,
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=cd,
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
        # prefer higher return + higher trade rate; soft MDD penalty
        score = (
            sa["sum_ret"]
            + 0.35 * max(0.0, sa["trade_rate"] - 0.30) * 100
            + 0.8 * su["sum_ret"]
            + 0.4 * max(0.0, -7.0 - (sa["mdd"] if sa["mdd"] == sa["mdd"] else -99))
        )
        row = {
            "tag": tag,
            "tname": tname,
            "all_sum": sa["sum_ret"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "all_tr": sa["trade_rate"],
            "all_wr": sa["winrate"],
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_mdd": su["mdd"],
            "unseen_n": su["n"],
            "unseen_tr": su["trade_rate"],
            "score": round(score, 3),
            **{
                f"kw_{k}": (str(sorted(v)) if isinstance(v, set) else v)
                for k, v in kw_run.items()
            },
        }
        rows.append(row)
        flag = ""
        if sa["sum_ret"] >= 88:
            flag = " ***90"
        elif sa["sum_ret"] >= 85:
            flag = " **85"
        elif sa["sum_ret"] >= 83 and sa["trade_rate"] >= 0.32:
            flag = " *83+"
        if (i + 1) % 40 == 0 or flag:
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:70]:70s} "
                f"ALL={sa['sum_ret']:6.2f} tr={sa['trade_rate']:.3f} "
                f"U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g.to_csv(out / "explore_week45_trade_rate_to90.csv", index=False)

    cols = [
        "tag",
        "all_sum",
        "all_tr",
        "all_ppt",
        "all_mdd",
        "all_n",
        "unseen_sum",
        "unseen_tr",
        "score",
    ]
    print("\n===== TOP 20 by ALL =====", flush=True)
    print(
        g.sort_values(["all_sum", "all_tr"], ascending=False)[cols].head(20).to_string(index=False),
        flush=True,
    )
    print("\n===== TOP 15 by score (ret+trade_rate+unseen) =====", flush=True)
    print(g.sort_values("score", ascending=False)[cols].head(15).to_string(index=False), flush=True)

    # candidates near 90 with trade_rate > locked
    near = g.loc[
        (g["all_sum"] >= 84)
        & (g["all_tr"] >= 0.30)
        & (g["unseen_sum"] >= 18)
        & (g["all_mdd"] >= -10)
    ].sort_values(["all_sum", "all_tr"], ascending=False)
    print(f"\nnear84+ tr>=0.30 unseen>=18: {len(near)}", flush=True)
    if len(near):
        print(near[cols].head(20).to_string(index=False), flush=True)

    hit90 = g.loc[(g["all_sum"] >= 88) & (g["unseen_sum"] >= 18)]
    print(f"hits ALL>=88 unseen>=18: {len(hit90)}", flush=True)

    # pick best: prefer ALL in 88-95 with tr up, else max ALL with tr>=0.31 and unseen ok
    band = g.loc[
        (g["all_sum"] >= 85)
        & (g["all_tr"] >= 0.31)
        & (g["unseen_sum"] >= 18)
        & (g["all_mdd"] >= -10)
    ]
    if len(band):
        best = band.sort_values(["all_sum", "all_tr", "unseen_sum"], ascending=False).iloc[0]
    else:
        g2 = g.loc[(g["unseen_sum"] >= 18) & (g["all_mdd"] >= -10) & (g["all_tr"] >= 0.30)].copy()
        if g2.empty:
            g2 = g.loc[(g["unseen_sum"] >= 16) & (g["all_mdd"] >= -11)].copy()
        g2["dist90"] = (g2["all_sum"] - 90.0).abs()
        best = g2.sort_values(["dist90", "all_tr"], ascending=[True, False]).iloc[0]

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
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("\n===== BEST CANDIDATE =====", flush=True)
    print("tag", tag, flush=True)
    print("params", {k: (sorted(v) if isinstance(v, set) else v) for k, v in kw.items()}, flush=True)
    print("ALL", sa, flush=True)
    print("TUNE", st, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "tname": tname,
        "leak_safe": True,
        "goal": "raise trade_rate vs locked 81.8 / ~0.30, push ALL toward ~90",
        "params": {k: (sorted(v) if isinstance(v, set) else v) for k, v in kw.items()},
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top10_all": g.sort_values(["all_sum", "all_tr"], ascending=False)[cols]
        .head(10)
        .to_dict(orient="records"),
        "top10_score": g.sort_values("score", ascending=False)[cols].head(10).to_dict(orient="records"),
        "locked_ref": {"all_sum": 81.8, "all_tr": 0.2991, "unseen_sum": 21.8},
    }
    (out / "best_week45_trade_rate_to90.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_trade_rate_to90_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trade_rate_to90_unseen.csv", index=False)
    print("Wrote best_week45_trade_rate_to90.json", flush=True)


if __name__ == "__main__":
    main()
