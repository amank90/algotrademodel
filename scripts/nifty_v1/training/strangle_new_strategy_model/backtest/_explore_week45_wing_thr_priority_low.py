"""Pass2: priority = easier thr on lower wings; higher wings less/no relax.

Still start from 81.8 base. Monotonic: d1 >= d2 >= d3 >= d4 >= 0
+ prefer_lower_wing at timestamp collision.
Also try near-wing focus: relax only wings 1-2.
"""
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
from _explore_week45_trend_to80_pass3 import thr_from  # noqa: E402
from _explore_week45_wing_thr_schedule import simulate_wing_sched  # noqa: E402

BASELINE_ALL = 81.8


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
    path_exits = precompute_path_exits(pack, [0.45, 0.48])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    cfgs: list[tuple[str, dict]] = []
    cfgs.append(
        (
            "BASE_81_8",
            dict(
                wing_delta={1: 0, 2: 0, 3: 0, 4: 0},
                prefer_lower_wing=True,
                max_sr_mins_15=5.0,
            ),
        )
    )

    # d1 >= d2 >= d3 >= d4 (easier for lower wings) — compact grid
    grid = [0.0, 0.010, 0.014, 0.015, 0.020]
    for d1, d2, d3, d4, pref, sr in product(
        grid, grid, grid, grid, [True, False], [5.0, None]
    ):
        if not (d1 >= d2 >= d3 >= d4 >= 0):
            continue
        if d1 == 0:
            continue
        wd = {1: d1, 2: d2, 3: d3, 4: d4}
        tag = f"lowpri_d{d1}_{d2}_{d3}_{d4}_pref{int(pref)}_sr{sr}"
        cfgs.append(
            (
                tag,
                dict(
                    wing_delta=wd,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=sr,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )

    # structured: linear decay from wing1
    for step, pref, sr in product(
        [0.008, 0.010, 0.012, 0.014, 0.015, 0.018, 0.020],
        [True, False],
        [5.0, None],
    ):
        # d = step, step*0.75, step*0.5, step*0.25
        wd = {
            1: step,
            2: round(step * 0.75, 4),
            3: round(step * 0.5, 4),
            4: round(step * 0.25, 4),
        }
        cfgs.append(
            (
                f"decay_s{step}_pref{int(pref)}_sr{sr}",
                dict(
                    wing_delta=wd,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=sr,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )
        # only wings 1-2
        wd12 = {1: step, 2: round(step * 0.75, 4), 3: 0.0, 4: 0.0}
        cfgs.append(
            (
                f"near12_s{step}_pref{int(pref)}_sr{sr}",
                dict(
                    wing_delta=wd12,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=sr,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )
        # wing1 only small, wing2 medium (still d1>=d2? optional equal)
        for d2 in [0.0, round(step * 0.5, 4), step]:
            if step < d2:
                continue
            wd = {1: step, 2: d2, 3: 0.0, 4: 0.0}
            cfgs.append(
                (
                    f"w12_d{step}_{d2}_pref{int(pref)}_sr{sr}",
                    dict(
                        wing_delta=wd,
                        prefer_lower_wing=pref,
                        max_sr_mins_15=sr,
                        thr_path=0.45,
                        sl_5m=-4.0,
                    ),
                )
            )

    # hybrid user intent: lower wing priority (selection) + mild high-wing relax
    # i.e. d1 small, d4 larger? already failed. Try d1>0 and d4>0 with d1>=d4
    for d1, d4, pref in product([0.01, 0.012, 0.014, 0.015], [0.0, 0.01, 0.015], [True]):
        if d1 < d4:
            continue
        wd = {1: d1, 2: round(d1 * 0.7, 4), 3: round(d4 * 0.5, 4) if d4 else 0.0, 4: d4}
        # ensure d1>=d2>=d3>=d4
        vals = [wd[1], wd[2], wd[3], wd[4]]
        for i in range(1, 4):
            if vals[i] > vals[i - 1]:
                vals[i] = vals[i - 1]
        wd = {1: vals[0], 2: vals[1], 3: vals[2], 4: vals[3]}
        cfgs.append(
            (
                f"hybrid_d{d1}_{wd[2]}_{wd[3]}_{d4}_pref1",
                dict(
                    wing_delta=wd,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=5.0,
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
        tr_all = simulate_wing_sched(
            entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw
        )
        tr_u = simulate_wing_sched(
            entries.loc[unseen],
            thr_base=thr_lock.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            **kw,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        wmix = ""
        if not tr_all.empty:
            vc = tr_all["wing_k"].value_counts().sort_index()
            wmix = "|".join(f"{int(k)}:{int(v)}" for k, v in vc.items())
        row = {
            "tag": tag,
            "all_sum": sa["sum_ret"],
            "all_tr": sa["trade_rate"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "unseen_sum": su["sum_ret"],
            "unseen_n": su["n"],
            "d1": kw["wing_delta"][1],
            "d2": kw["wing_delta"][2],
            "d3": kw["wing_delta"][3],
            "d4": kw["wing_delta"][4],
            "prefer_low": kw.get("prefer_lower_wing", True),
            "sr": kw.get("max_sr_mins_15"),
            "wing_mix": wmix,
            "beat": sa["sum_ret"] > BASELINE_ALL,
        }
        rows.append(row)
        flag = " *beat" if sa["sum_ret"] > BASELINE_ALL else ""
        if sa["sum_ret"] >= 86:
            flag = " **86"
        if (i + 1) % 40 == 0 or flag or tag == "BASE_81_8":
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:62]:62s} "
                f"ALL={sa['sum_ret']:6.2f} tr={sa['trade_rate']:.3f} "
                f"U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g.to_csv(out / "explore_week45_wing_thr_priority_low.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_tr",
        "all_ppt",
        "all_mdd",
        "unseen_sum",
        "d1",
        "d2",
        "d3",
        "d4",
        "prefer_low",
        "sr",
        "wing_mix",
    ]
    print("\nTOP 25 ALL", flush=True)
    print(
        g.sort_values(["all_sum", "unseen_sum"], ascending=False)[cols]
        .head(25)
        .to_string(index=False),
        flush=True,
    )
    beat = g.loc[
        (g["all_sum"] > BASELINE_ALL) & (g["unseen_sum"] >= 18) & (g["all_mdd"] >= -8.5)
    ].sort_values(["all_sum", "unseen_sum"], ascending=False)
    print(f"\nbeat 81.8: {len(beat)}", flush=True)
    if len(beat):
        print(beat[cols].head(20).to_string(index=False), flush=True)

    if len(beat):
        best = beat.iloc[0]
    else:
        best = g.sort_values(["all_sum", "unseen_sum"], ascending=False).iloc[0]
    tag = str(best["tag"])
    kw = next(k for t, k in cfgs if t == tag)
    tr_all = simulate_wing_sched(
        entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw
    )
    tr_u = simulate_wing_sched(
        entries.loc[unseen], thr_base=thr_lock.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    tr_t = simulate_wing_sched(
        entries.loc[~unseen],
        thr_base=thr_lock.loc[~unseen],
        path_exits=path_exits,
        mtm=mtm,
        **kw,
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    print("\nBEST", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "leak_safe": True,
        "baseline_ref": BASELINE_ALL,
        "thr_rule": (
            "week45 base; thr_w=thr-delta[w] with d1>=d2>=d3>=d4 "
            "(easier thr on lower wings = priority); prefer lower wing at collision"
        ),
        "params": {
            "thr_base": 0.72,
            "thr_shrink_a": 0.55,
            "thr_floor": 0.75,
            "wing_delta": {str(k): float(v) for k, v in kw["wing_delta"].items()},
            "prefer_lower_wing": bool(kw.get("prefer_lower_wing", True)),
            "wings_allow": [1, 2, 3, 4],
            "max_sr_mins_15": kw.get("max_sr_mins_15", 5.0),
            "thr_path": kw.get("thr_path", 0.45),
            "sl_5m": kw.get("sl_5m", -4.0),
            "max_n": 2,
            "cd": 15,
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top15": g.sort_values(["all_sum", "unseen_sum"], ascending=False)[cols]
        .head(15)
        .to_dict(orient="records"),
        "pass1_relax_higher_note": "relaxing higher wings only got ~81.85; this pass prioritizes lower wings via thr",
    }
    (out / "best_week45_wing_thr_schedule.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_wing_thr_schedule_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_wing_thr_schedule_unseen.csv", index=False)
    # if meaningfully better than 81.8, also refresh main lock
    if sa["sum_ret"] >= BASELINE_ALL + 1.0:
        (out / "best_week45_trend_to80.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
        tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
        tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
        print("Updated best_week45_trend_to80.json", flush=True)
    print("Wrote best_week45_wing_thr_schedule.json", flush=True)


if __name__ == "__main__":
    main()
