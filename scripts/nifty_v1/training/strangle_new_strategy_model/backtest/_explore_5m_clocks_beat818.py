"""5m-clock scored book explore vs locked ALL 81.8 (15m).

Leak-safe week lb thr + path/SL/SR around the lock stack.
Constraint: beat ALL 81.8 with UNSEEN >= ~20.7.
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
from _explore_walkforward_thr import UNSEEN, apply_post, build_path_exit_cache, fit_thr_by_week  # noqa: E402
from _explore_week45_5m_sl import precompute_mtm, summarize, yearly  # noqa: E402
from _explore_weeklb_params_beat818 import simulate, thr_applied  # noqa: E402

BASELINE_ALL = 81.8
BASELINE_UNSEEN = 21.8
UNSEEN_FLOOR = 20.7


def main() -> None:
    repo = B.find_repo_dir()
    base = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
    )
    enr = base / "scored_book_trend_5m"
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
        / "explore_5m_clocks"
    )
    out.mkdir(parents=True, exist_ok=True)

    ep = enr / "scored_entries_trend.parquet"
    sp = enr / "scored_path_steps_trend.parquet"
    if not ep.exists() or not sp.exists():
        raise SystemExit(f"Missing 5m trend book under {enr}")

    entries = pd.read_parquet(ep)
    steps = pd.read_parquet(sp)
    print("5m entries", len(entries), "steps", len(steps), flush=True)
    print(
        "clocks",
        sorted(pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M").unique())[:8],
        "...",
        flush=True,
    )

    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.42, 0.45, 0.48])
    path_fit = build_path_exit_cache(pack, thr_path=0.45)

    mtm_path = out / "mtm_5m_cache_5m_clocks.pkl"
    if mtm_path.exists():
        print("Loading MTM", mtm_path, flush=True)
        mtm = pickle.loads(mtm_path.read_bytes())
    else:
        print("Building 5m MTM cache...", flush=True)
        mtm = precompute_mtm(entries)
        mtm_path.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", mtm_path, flush=True)

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    thr_raw: dict[int, pd.Series] = {}
    for lb in (30, 45, 60):
        cache = out / f"thr_raw_week_lb{lb}d_5m.parquet"
        if cache.exists():
            tdf = pd.read_parquet(cache)
            s = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw"]).astype(float)
            s.index = entries.index
            thr_raw[lb] = s
            print(f"Loaded week{lb} raw", flush=True)
            continue
        print(f"Fitting week lb{lb}d thr (5m, leak-safe)...", flush=True)
        raw = fit_thr_by_week(entries, path_fit, lookback_days=lb)
        thr_raw[lb] = raw
        pd.DataFrame(
            {
                "trade_id": entries["trade_id"].to_numpy(),
                "oot_monday": entries["oot_monday"].to_numpy(),
                "thr_raw": raw.to_numpy(),
            }
        ).to_parquet(cache, index=False)
        print(f"Wrote {cache.name}", flush=True)

    thr_map: dict[str, pd.Series] = {
        "LOCK818": thr_applied(thr_raw[45], 0.72, 0.55, 0.75),
        "lb30_lock": thr_applied(thr_raw[30], 0.72, 0.55, 0.75),
        "lb60_lock": thr_applied(thr_raw[60], 0.72, 0.55, 0.75),
        "lb45_soft": thr_applied(thr_raw[45], 0.72, 0.35, 0.72),
        "lb30_soft": thr_applied(thr_raw[30], 0.72, 0.35, 0.72),
        "lb45_tight": thr_applied(thr_raw[45], 0.75, 0.55, 0.75),
    }

    cfgs: list[tuple[str, str, dict]] = []
    # locked stack on 5m clocks
    for tname in thr_map:
        cfgs.append(
            (
                f"{tname}_plain",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=5.0,
                    block_sess=True,
                    block_roll15=True,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    focus = ["LOCK818", "lb30_lock", "lb60_lock", "lb45_soft"]
    for tname, tp, sl, sr in product(
        focus,
        [0.42, 0.45, 0.48],
        [-3.5, -4.0, -4.5, -5.0],
        [None, 5.0, 10.0],
    ):
        if tname == "LOCK818" and tp == 0.45 and sl == -4.0 and sr == 5.0:
            continue
        tag = f"{tname}_p{tp}_sl{sl}_sr{sr}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=tp,
                    sl_5m=sl,
                    max_sr_mins_15=sr,
                    block_sess=True,
                    block_roll15=True,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    # filter toggles on lock thr
    for sess, roll in product([True, False], [True, False]):
        if sess and roll:
            continue
        cfgs.append(
            (
                f"LOCK818_s{int(sess)}_r{int(roll)}",
                "LOCK818",
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=5.0,
                    block_sess=sess,
                    block_roll15=roll,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    for mx, cd in product([2, 3], [0, 15]):
        if mx == 2 and cd == 15:
            continue
        cfgs.append(
            (
                f"LOCK818_n{mx}_cd{cd}",
                "LOCK818",
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=5.0,
                    block_sess=True,
                    block_roll15=True,
                    max_n=mx,
                    cd=cd,
                ),
            )
        )

    seen = set()
    uniq = []
    for tag, tn, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, tn, kw))
    cfgs = uniq
    print(f"n cfgs={len(cfgs)}", flush=True)

    rows = []
    for i, (tag, tname, kw) in enumerate(cfgs):
        thr = thr_map[tname]
        tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
        tr_u = simulate(
            entries.loc[unseen],
            thr=thr.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            **kw,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        beat = sa["sum_ret"] > BASELINE_ALL and su["sum_ret"] >= UNSEEN_FLOOR
        row = {
            "tag": tag,
            "tname": tname,
            "all_sum": sa["sum_ret"],
            "all_tr": sa["trade_rate"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_mdd": su["mdd"],
            "unseen_n": su["n"],
            "beat": beat,
            **{f"kw_{k}": v for k, v in kw.items()},
        }
        rows.append(row)
        flag = ""
        if beat:
            flag = " ***BEAT"
        elif sa["sum_ret"] > BASELINE_ALL:
            flag = " *ALL+"
        if (i + 1) % 25 == 0 or flag or tag.endswith("_plain"):
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:70]:70s} "
                f"ALL={sa['sum_ret']:6.2f} U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["beat", "all_sum", "unseen_sum"], ascending=[False, False, False]
    )
    g.to_csv(out / "explore_5m_clocks_beat818.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "all_tr",
        "unseen_sum",
        "unseen_ppt",
        "beat",
    ]
    print("\nTOP 25", flush=True)
    print(g[cols].head(25).to_string(index=False), flush=True)
    beat_df = g.loc[g["beat"]]
    print(f"\nbeats ALL>81.8 & UNSEEN>={UNSEEN_FLOOR}: {len(beat_df)}", flush=True)

    if len(beat_df):
        best = beat_df.iloc[0]
    else:
        g2 = g.loc[g["unseen_sum"] >= UNSEEN_FLOOR].copy()
        if g2.empty:
            g2 = g.copy()
        best = g2.sort_values(["all_sum", "unseen_sum"], ascending=False).iloc[0]

    tag = str(best["tag"])
    tname = str(best["tname"])
    thr = thr_map[tname]
    kw = next(k for t, tn, k in cfgs if t == tag)
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    tr_t = simulate(
        entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    print("\nBEST", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "tname": tname,
        "leak_safe": True,
        "grain": "5m_clocks",
        "baseline_all": BASELINE_ALL,
        "baseline_unseen": BASELINE_UNSEEN,
        "unseen_floor": UNSEEN_FLOOR,
        "params": kw,
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "n_beats": int(len(beat_df)),
        "top15": g[cols].head(15).to_dict(orient="records"),
        "note": "5m entry clocks; week30/45/60 thr + path/SL/SR vs 81.8 lock",
    }
    (out / "best_5m_clocks_beat818.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_5m_clocks_beat818_all.csv", index=False)
    tr_u.to_csv(out / "trades_5m_clocks_beat818_unseen.csv", index=False)
    print("Wrote best_5m_clocks_beat818.json", flush=True)


if __name__ == "__main__":
    main()
