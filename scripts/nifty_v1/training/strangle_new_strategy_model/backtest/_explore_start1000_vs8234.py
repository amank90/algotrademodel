"""Experiment: entry clocks from 10:00 (drop 09:45) + fine-tune vs locked ALL≈82.34.

Does NOT modify the notebook. Writes explore artifacts under month_adaptive_5m_sl/explore_start1000/.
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
from _explore_month_adaptive_wing0_local import (  # noqa: E402
    precompute_path_exits,
    sl_hit_from_series,
)
from _explore_walkforward_thr import UNSEEN, apply_post  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_weeklb_params_beat818 import simulate  # noqa: E402

BASELINE_ALL = 82.34
BASELINE_UNSEEN = 21.97
UNSEEN_FLOOR = 20.0  # soft floor vs locked UNSEEN

CLOCKS_FROM_1000 = tuple(
    c for c in B.default_entry_clocks_15m() if c >= "10:00"
)


def thr_applied(raw: pd.Series, base: float, a: float, floor: float, hi: float = 0.90) -> pd.Series:
    return apply_post(base + a * (raw - base), floor=floor, hi=hi)


def filter_clocks(entries: pd.DataFrame, clocks: tuple[str, ...]) -> pd.DataFrame:
    hm = entries["entry_hm"].astype(str).str.strip()
    if "entry_hm" not in entries.columns:
        hm = pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M")
    allow = set(clocks)
    return entries.loc[hm.isin(allow)].copy()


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
    out_root = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    out = out_root / "explore_start1000"
    out.mkdir(parents=True, exist_ok=True)

    entries_full = pd.read_parquet(enr / "scored_entries_trend.parquet")
    if "entry_hm" not in entries_full.columns:
        entries_full = entries_full.copy()
        entries_full["entry_hm"] = pd.to_datetime(
            entries_full["entry_datetime"]
        ).dt.strftime("%H:%M")

    entries = filter_clocks(entries_full, CLOCKS_FROM_1000)
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    print(
        f"clocks={CLOCKS_FROM_1000}  entries {len(entries_full)} -> {len(entries)} "
        f"(dropped 09:45)",
        flush=True,
    )
    print("entry_hm mix:\n", entries["entry_hm"].value_counts().sort_index().to_string(), flush=True)

    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_thrs = [0.40, 0.42, 0.45, 0.48, 0.50, 0.52]
    path_exits = precompute_path_exits(pack, path_thrs)
    mtm = pickle.loads((out_root / "mtm_5m_cache_3model.pkl").read_bytes())

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # load week raw thr caches (already fit leak-safe)
    thr_raw: dict[int, pd.Series] = {}
    for lb in (30, 45, 60):
        cache = out_root / f"thr_raw_week_lb{lb}d.parquet"
        if not cache.exists() and lb == 45:
            cache = out_root / "thr_week_lb45d_shrink_floor075.parquet"
            tdf = pd.read_parquet(cache)
            col = "thr_raw_week45" if "thr_raw_week45" in tdf.columns else "thr_raw"
        else:
            tdf = pd.read_parquet(cache)
            col = "thr_raw" if "thr_raw" in tdf.columns else (
                "thr_raw_week60" if "thr_raw_week60" in tdf.columns else tdf.columns[-1]
            )
        s = entries["trade_id"].map(tdf.set_index("trade_id")[col]).astype(float)
        s.index = entries.index
        thr_raw[lb] = s
        print(f"Loaded week{lb} raw ({col})", flush=True)

    def thr_tag(lb: int, base: float, a: float, flo: float) -> str:
        return f"lb{lb}_b{base:.2f}_a{a:.2f}_f{flo:.2f}"

    thr_map: dict[str, pd.Series] = {}
    # locked 82.34 thr on filtered book
    thr_map["LOCK8234"] = thr_applied(thr_raw[60], 0.72, 0.70, 0.75)
    for lb, base, a, flo in product(
        [30, 45, 60],
        [0.70, 0.72, 0.75],
        [0.35, 0.55, 0.70, 0.85],
        [0.70, 0.72, 0.75],
    ):
        thr_map[thr_tag(lb, base, a, flo)] = thr_applied(thr_raw[lb], base, a, flo)
    print(f"n thr schemes={len(thr_map)}", flush=True)

    cfgs: list[tuple[str, str, dict]] = []

    # 1) locked stack on 10:00+ clocks (baseline for this experiment)
    cfgs.append(
        (
            "LOCK8234_from1000",
            "LOCK8234",
            dict(
                thr_path=0.45,
                sl_5m=-4.0,
                wings_allow={1, 2, 3, 4},
                max_sr_mins_15=5.0,
                block_sess=True,
                block_roll15=True,
                max_n=2,
                cd=15,
            ),
        )
    )

    # 2) plain thr variants with locked path/SL/SR
    for tname in thr_map:
        if tname == "LOCK8234":
            continue
        cfgs.append(
            (
                f"{tname}_plain",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    block_sess=True,
                    block_roll15=True,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    # 3) focused joint sweep around promising thr + path/SL/SR/wings
    focus = [
        "LOCK8234",
        thr_tag(60, 0.72, 0.70, 0.75),
        thr_tag(60, 0.72, 0.55, 0.75),
        thr_tag(60, 0.72, 0.85, 0.75),
        thr_tag(60, 0.70, 0.70, 0.72),
        thr_tag(60, 0.70, 0.55, 0.70),
        thr_tag(45, 0.72, 0.55, 0.75),
        thr_tag(45, 0.72, 0.70, 0.75),
        thr_tag(30, 0.72, 0.55, 0.75),
        thr_tag(30, 0.72, 0.70, 0.75),
        thr_tag(60, 0.75, 0.35, 0.75),
        thr_tag(45, 0.75, 0.35, 0.75),
        thr_tag(60, 0.72, 0.70, 0.72),
        thr_tag(60, 0.72, 0.55, 0.70),
        thr_tag(60, 0.72, 0.85, 0.72),
        thr_tag(45, 0.72, 0.85, 0.75),
        thr_tag(30, 0.72, 0.85, 0.75),
    ]
    focus = [t for t in focus if t in thr_map]

    # smaller joint grid: path x SL x SR on focus thr; wings only on core tags
    core_wings = {
        "LOCK8234",
        thr_tag(60, 0.72, 0.70, 0.75),
        thr_tag(45, 0.72, 0.55, 0.75),
        thr_tag(60, 0.72, 0.55, 0.75),
    }
    for tname, tp, sl, sr in product(
        focus,
        [0.42, 0.45, 0.48, 0.50],
        [-3.5, -4.0, -4.5, -5.0, None],
        [None, 5.0, 8.0, 10.0],
    ):
        if sl is None and tp not in (0.45, 0.48):
            continue
        wings_opts = [{1, 2, 3, 4}]
        if tname in core_wings:
            wings_opts.extend([{1, 2, 3}, {2, 3, 4}])
        for wings in wings_opts:
            wtag = "w" + "".join(str(x) for x in sorted(wings))
            tag = f"{tname}_p{tp}_sl{sl}_sr{sr}_{wtag}"
            cfgs.append(
                (
                    tag,
                    tname,
                    dict(
                        thr_path=tp,
                        sl_5m=sl,
                        wings_allow=wings,
                        max_sr_mins_15=sr,
                        block_sess=True,
                        block_roll15=True,
                        max_n=2,
                        cd=15,
                    ),
                )
            )

    # 4) reentry / cd / sess-roll OFAT on lock + top thr
    for tname, mx, cd, sess, roll in product(
        [
            "LOCK8234",
            thr_tag(60, 0.72, 0.70, 0.75),
            thr_tag(45, 0.72, 0.55, 0.75),
            thr_tag(30, 0.72, 0.55, 0.75),
        ],
        [2, 3],
        [0, 10, 15],
        [True, False],
        [True, False],
    ):
        if tname not in thr_map:
            continue
        if mx == 2 and cd == 15 and sess and roll:
            continue  # covered by plain
        cfgs.append(
            (
                f"{tname}_n{mx}_cd{cd}_s{int(sess)}_r{int(roll)}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    block_sess=sess,
                    block_roll15=roll,
                    max_n=mx,
                    cd=cd,
                ),
            )
        )

    seen: set[str] = set()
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
            "kw_thr_path": kw["thr_path"],
            "kw_sl_5m": kw["sl_5m"],
            "kw_sr": kw["max_sr_mins_15"],
            "kw_max_n": kw["max_n"],
            "kw_cd": kw["cd"],
            "kw_sess": kw["block_sess"],
            "kw_roll15": kw["block_roll15"],
            "kw_wings": ",".join(str(x) for x in sorted(kw["wings_allow"])),
        }
        rows.append(row)
        flag = ""
        if beat:
            flag = " ***BEAT"
        elif sa["sum_ret"] > BASELINE_ALL:
            flag = " *ALL+"
        if (i + 1) % 50 == 0 or flag or tag == "LOCK8234_from1000":
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:72]:72s} "
                f"ALL={sa['sum_ret']:6.2f} U={su['sum_ret']:6.2f} n={sa['n']:3d}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["beat", "all_sum", "unseen_sum"], ascending=[False, False, False]
    )
    g.to_csv(out / "explore_start1000_vs8234.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "all_tr",
        "all_n",
        "unseen_sum",
        "unseen_ppt",
        "unseen_n",
        "beat",
    ]
    print("\n=== LOCK8234 on clocks>=10:00 ===", flush=True)
    print(g.loc[g["tag"] == "LOCK8234_from1000", cols].to_string(index=False), flush=True)
    print("\nTOP 30", flush=True)
    print(g[cols].head(30).to_string(index=False), flush=True)
    beat_df = g.loc[g["beat"]]
    print(f"\nbeats ALL>{BASELINE_ALL} & UNSEEN>={UNSEEN_FLOOR}: {len(beat_df)}", flush=True)
    if len(beat_df):
        print(beat_df[cols].head(15).to_string(index=False), flush=True)

    # best under unseen floor, else best ALL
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
    print("\nBEST", tag, flush=True)
    print("ALL", sa, flush=True)
    print("UNSEEN", su, flush=True)
    print("TUNE", st, flush=True)
    print(ya.to_string(index=False), flush=True)
    if "entry_datetime" in tr_all.columns:
        hm = pd.to_datetime(tr_all["entry_datetime"]).dt.strftime("%H:%M")
        print("\ntrade entry_hm mix:\n", hm.value_counts().sort_index().to_string(), flush=True)

    payload = {
        "experiment": "start_at_1000_vs_8234",
        "clocks": list(CLOCKS_FROM_1000),
        "baseline_all": BASELINE_ALL,
        "baseline_unseen": BASELINE_UNSEEN,
        "unseen_floor": UNSEEN_FLOOR,
        "n_cfgs": len(cfgs),
        "n_beats": int(len(beat_df)),
        "lock_from1000": g.loc[g["tag"] == "LOCK8234_from1000", cols]
        .head(1)
        .to_dict(orient="records"),
        "best_tag": tag,
        "best_tname": tname,
        "best_params": {
            **{k: (sorted(v) if isinstance(v, set) else v) for k, v in kw.items()}
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "top20": g[cols].head(20).to_dict(orient="records"),
        "note": (
            "15m clocks from 10:00 (no 09:45); week thr + path/SL/SR/wings fine-tune "
            "vs locked 82.34. Notebook untouched."
        ),
    }
    (out / "best_start1000_vs8234.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_start1000_best_all.csv", index=False)
    tr_u.to_csv(out / "trades_start1000_best_unseen.csv", index=False)
    print("Wrote", out / "best_start1000_vs8234.json", flush=True)


if __name__ == "__main__":
    main()
