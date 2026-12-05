"""Read-only explore: raise trade rate via lower thr floors / lighter filters.

Goal vs locked month_adaptive_5m_sl (ALL≈82.34, UNSEEN≈21.97, TR≈0.29, ppt≈8.80):
  - higher overall sum_ret
  - do not hamper unseen (UNSEEN >= ~20.5 soft floor; prefer >= baseline)
  - PPT may drop a bit
  - more trades / higher trade_rate preferred

Does NOT modify the notebook. Writes under explore_traderate_more/.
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
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_weeklb_params_beat818 import simulate, thr_applied  # noqa: E402

BASELINE_ALL = 82.34
BASELINE_UNSEEN = 21.97
BASELINE_TR = 0.2945
BASELINE_PPT = 8.80
UNSEEN_FLOOR = 20.50  # soft: allow tiny unseen dip; hard reject below this


UNSEEN = {
    (2022, 2), (2022, 8),
    (2023, 3), (2023, 9),
    (2024, 4), (2024, 10),
    (2025, 5), (2025, 11),
    (2026, 9), (2026, 10), (2026, 11),
}


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo / "data" / "backtests" / "v1" / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out_root = (
        repo / "data" / "backtests" / "v1" / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    out = out_root / "explore_traderate_more"
    out.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out_root / "mtm_5m_cache_3model.pkl").read_bytes())

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # load week raw thr (60/45/30)
    thr_raw: dict[int, pd.Series] = {}
    for lb in (30, 45, 60):
        cache = out_root / f"thr_raw_week_lb{lb}d.parquet"
        if lb == 45 and (out_root / "thr_week_lb45d_shrink_floor075.parquet").exists():
            tdf = pd.read_parquet(out_root / "thr_week_lb45d_shrink_floor075.parquet")
            col = "thr_raw_week45" if "thr_raw_week45" in tdf.columns else "thr_raw"
            s = entries["trade_id"].map(tdf.set_index("trade_id")[col]).astype(float)
            s.index = entries.index
            thr_raw[lb] = s
            print(f"Loaded week{lb} raw", flush=True)
            continue
        if cache.exists():
            tdf = pd.read_parquet(cache)
            col = (
                f"thr_raw_week{lb}"
                if f"thr_raw_week{lb}" in tdf.columns
                else ("thr_raw" if "thr_raw" in tdf.columns else tdf.columns[2])
            )
            s = entries["trade_id"].map(tdf.set_index("trade_id")[col]).astype(float)
            s.index = entries.index
            thr_raw[lb] = s
            print(f"Loaded week{lb} raw from {cache.name} col={col}", flush=True)
            continue
        print(f"SKIP lb{lb}: no raw cache", flush=True)

    # also load locked applied thr for baseline check
    tdf_lock = pd.read_parquet(out_root / "thr_week_lb60d_a070_floor075.parquet")
    thr_lock = entries["trade_id"].map(tdf_lock.set_index("trade_id")["thr_applied"]).astype(float)
    thr_lock.index = entries.index

    # --- thr grids aimed at MORE trades (lower floors) ---
    thr_cfgs = []
    # locked reference
    thr_cfgs.append((60, 0.72, 0.70, 0.75, "LOCK"))
    for lb in sorted(thr_raw):
        for base in (0.72, 0.70, 0.68):
            for a in (0.70, 0.55, 0.40, 1.00):
                for floor in (0.75, 0.72, 0.70, 0.68, 0.65, 0.62, 0.60):
                    if floor > base + 0.05 and floor >= 0.75:
                        continue
                    thr_cfgs.append((lb, base, a, floor, f"lb{lb}_b{base:.2f}_a{a:.2f}_f{floor:.2f}"))

    # dedupe
    seen_t = set()
    thr_cfgs2 = []
    for c in thr_cfgs:
        key = c[:4]
        if key in seen_t:
            continue
        seen_t.add(key)
        thr_cfgs2.append(c)
    thr_cfgs = thr_cfgs2

    # Stage A: thr-only with locked path/SL/filters — find floors that raise TR
    print(f"\n=== Stage A: thr-only ({len(thr_cfgs)} cfgs) ===", flush=True)
    rows_a = []
    for lb, base, a, floor, tname in thr_cfgs:
        if lb not in thr_raw and tname != "LOCK":
            continue
        if tname == "LOCK":
            thr = thr_lock
        else:
            thr = thr_applied(thr_raw[lb], base, a, floor)
        tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm)
        tr_u = simulate(entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm)
        sa, su = summarize(tr_all, entries), summarize(tr_u, entries.loc[unseen])
        ok = (
            sa["sum_ret"] >= BASELINE_ALL - 0.5
            and su["sum_ret"] >= UNSEEN_FLOOR
            and sa["trade_rate"] >= BASELINE_TR - 0.01
        )
        beat = sa["sum_ret"] >= BASELINE_ALL and su["sum_ret"] >= BASELINE_UNSEEN - 0.3
        rows_a.append(
            {
                "tag": tname,
                "lb": lb,
                "base": base,
                "a": a,
                "floor": floor,
                "all_sum": round(sa["sum_ret"], 2),
                "all_ppt": round(sa["ppt"], 2),
                "all_mdd": round(sa["mdd"], 2),
                "all_tr": round(sa["trade_rate"], 4),
                "all_n": int(sa["n"]),
                "unseen_sum": round(su["sum_ret"], 2),
                "unseen_ppt": round(su["ppt"], 2),
                "unseen_n": int(su["n"]),
                "ok": ok,
                "beat": beat,
                "d_all": round(sa["sum_ret"] - BASELINE_ALL, 2),
                "d_u": round(su["sum_ret"] - BASELINE_UNSEEN, 2),
                "d_tr": round(sa["trade_rate"] - BASELINE_TR, 4),
            }
        )
        if len(rows_a) % 20 == 0:
            print(f"  ...A {len(rows_a)}/{len(thr_cfgs)}", flush=True)

    ga = pd.DataFrame(rows_a).sort_values(
        ["beat", "ok", "all_sum", "unseen_sum", "all_tr"],
        ascending=[False, False, False, False, False],
    )
    ga.to_csv(out / "stageA_thr_only.csv", index=False)
    print("Stage A top10:", flush=True)
    print(ga.head(10).to_string(index=False), flush=True)
    print(f"Stage A beat={int(ga['beat'].sum())} ok={int(ga['ok'].sum())}", flush=True)

    # pick top thr candidates for Stage B (higher TR or beat/ok) — keep small
    cand = ga.loc[(ga["ok"]) | (ga["beat"]) | (ga["all_tr"] > BASELINE_TR + 0.02)].head(10)
    if cand.empty:
        cand = ga.head(8)
    # always include LOCK + best by all_sum + best by all_tr among unseen-ok
    extras = [ga.loc[ga["tag"] == "LOCK"]]
    extras.append(ga.head(1))
    soft_u = ga.loc[ga["unseen_sum"] >= UNSEEN_FLOOR].sort_values("all_tr", ascending=False).head(3)
    extras.append(soft_u)
    soft_all = ga.loc[ga["unseen_sum"] >= UNSEEN_FLOOR].sort_values("all_sum", ascending=False).head(3)
    extras.append(soft_all)
    cand = pd.concat([cand] + extras, ignore_index=True).drop_duplicates("tag").head(12)

    # tighter Stage B grid (still raises TR via max_n/cd/sr/blocks)
    path_thrs = [0.45, 0.42]
    sls = [-4.0, -5.0]
    srs = [5.0, 7.0, None]
    max_ns = [2, 3]
    cds = [15, 10]
    block_opts = [(True, True), (False, False)]

    print(f"\n=== Stage B: thr x exec ({len(cand)} thr x grid) ===", flush=True)
    rows_b = []
    for _, crow in cand.iterrows():
        lb, base, a, floor, tname = (
            int(crow["lb"]), float(crow["base"]), float(crow["a"]),
            float(crow["floor"]), str(crow["tag"]),
        )
        if tname == "LOCK":
            thr = thr_lock
        else:
            thr = thr_applied(thr_raw[lb], base, a, floor)
        for thr_path, sl, sr, max_n, cd, (bs, br) in product(
            path_thrs, sls, srs, max_ns, cds, block_opts
        ):
            tag = (
                f"{tname}_p{thr_path:.2f}_sl{sl}_sr{sr}_n{max_n}_cd{cd}"
                f"_s{int(bs)}_r{int(br)}"
            )
            tr_all = simulate(
                entries, thr=thr, path_exits=path_exits, mtm=mtm,
                thr_path=thr_path, sl_5m=sl, max_sr_mins_15=sr,
                block_sess=bs, block_roll15=br, max_n=max_n, cd=cd,
            )
            tr_u = simulate(
                entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm,
                thr_path=thr_path, sl_5m=sl, max_sr_mins_15=sr,
                block_sess=bs, block_roll15=br, max_n=max_n, cd=cd,
            )
            sa, su = summarize(tr_all, entries), summarize(tr_u, entries.loc[unseen])
            ok = (
                sa["sum_ret"] >= BASELINE_ALL
                and su["sum_ret"] >= UNSEEN_FLOOR
                and sa["trade_rate"] >= BASELINE_TR
            )
            beat = (
                sa["sum_ret"] >= BASELINE_ALL + 0.5
                and su["sum_ret"] >= BASELINE_UNSEEN - 0.3
                and sa["trade_rate"] >= BASELINE_TR
            )
            rows_b.append(
                {
                    "tag": tag,
                    "tname": tname,
                    "lb": lb,
                    "base": base,
                    "a": a,
                    "floor": floor,
                    "thr_path": thr_path,
                    "sl_5m": sl,
                    "sr": sr,
                    "max_n": max_n,
                    "cd": cd,
                    "block_sess": bs,
                    "block_roll15": br,
                    "all_sum": round(sa["sum_ret"], 2),
                    "all_ppt": round(sa["ppt"], 2),
                    "all_mdd": round(sa["mdd"], 2),
                    "all_tr": round(sa["trade_rate"], 4),
                    "all_n": int(sa["n"]),
                    "unseen_sum": round(su["sum_ret"], 2),
                    "unseen_ppt": round(su["ppt"], 2),
                    "unseen_n": int(su["n"]),
                    "ok": ok,
                    "beat": beat,
                    "d_all": round(sa["sum_ret"] - BASELINE_ALL, 2),
                    "d_u": round(su["sum_ret"] - BASELINE_UNSEEN, 2),
                    "d_tr": round(sa["trade_rate"] - BASELINE_TR, 4),
                    "d_ppt": round(sa["ppt"] - BASELINE_PPT, 2),
                }
            )
        print(f"  done thr {tname}  rows_b={len(rows_b)}", flush=True)

    gb = pd.DataFrame(rows_b).sort_values(
        ["beat", "ok", "all_sum", "unseen_sum", "all_tr"],
        ascending=[False, False, False, False, False],
    )
    gb.to_csv(out / "explore_traderate_more_vs8234.csv", index=False)
    print("\nStage B top20:", flush=True)
    print(
        gb.head(20)[
            ["tag", "all_sum", "all_ppt", "all_mdd", "all_tr", "all_n",
             "unseen_sum", "unseen_ppt", "unseen_n", "beat", "ok", "d_all", "d_u", "d_tr"]
        ].to_string(index=False),
        flush=True,
    )
    print(
        f"\nStage B n={len(gb)} beat={int(gb['beat'].sum())} ok={int(gb['ok'].sum())}",
        flush=True,
    )

    # Best among: (1) beat, (2) ok with max TR, (3) highest ALL with unseen floor + higher TR
    best = None
    if gb["beat"].any():
        best = gb.loc[gb["beat"]].iloc[0]
        pick = "beat"
    elif gb["ok"].any():
        # prefer higher TR among ok, then all_sum
        sub = gb.loc[gb["ok"]].sort_values(
            ["all_tr", "all_sum", "unseen_sum"], ascending=[False, False, False]
        )
        best = sub.iloc[0]
        pick = "ok_max_tr"
    else:
        # soft: unseen >= floor, maximize all_sum among higher-TR
        soft = gb.loc[
            (gb["unseen_sum"] >= UNSEEN_FLOOR) & (gb["all_tr"] >= BASELINE_TR)
        ].sort_values(["all_sum", "unseen_sum", "all_tr"], ascending=[False, False, False])
        if not soft.empty:
            best = soft.iloc[0]
            pick = "soft_higher_tr"
        else:
            best = gb.iloc[0]
            pick = "top_row_no_constraint"

    # re-sim best for yearly + trades
    if str(best["tname"]) == "LOCK":
        thr = thr_lock
    else:
        thr = thr_applied(
            thr_raw[int(best["lb"])],
            float(best["base"]),
            float(best["a"]),
            float(best["floor"]),
        )
    kw = dict(
        thr_path=float(best["thr_path"]),
        sl_5m=float(best["sl_5m"]),
        max_sr_mins_15=None if pd.isna(best["sr"]) else float(best["sr"]),
        block_sess=bool(best["block_sess"]),
        block_roll15=bool(best["block_roll15"]),
        max_n=int(best["max_n"]),
        cd=int(best["cd"]),
    )
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw)
    tr_t = simulate(entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw)
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries).to_dict(orient="records")
    yu = yearly(tr_u, entries.loc[unseen]).to_dict(orient="records")

    payload = {
        "experiment": "traderate_more_vs_8234",
        "pick": pick,
        "baseline_all": BASELINE_ALL,
        "baseline_unseen": BASELINE_UNSEEN,
        "baseline_tr": BASELINE_TR,
        "baseline_ppt": BASELINE_PPT,
        "unseen_floor": UNSEEN_FLOOR,
        "n_stageA": len(ga),
        "n_stageB": len(gb),
        "n_beat": int(gb["beat"].sum()),
        "n_ok": int(gb["ok"].sum()),
        "best_tag": str(best["tag"]),
        "best_tname": str(best["tname"]),
        "best_params": {
            "lb": int(best["lb"]),
            "thr_base": float(best["base"]),
            "thr_shrink_a": float(best["a"]),
            "thr_floor": float(best["floor"]),
            **{k: (None if (k == "max_sr_mins_15" and v is None) else v) for k, v in kw.items()},
            "wings_allow": [1, 2, 3, 4],
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya,
        "yearly_unseen": yu,
        "top20": gb.head(20)[
            ["tag", "all_sum", "all_ppt", "all_mdd", "all_tr", "all_n",
             "unseen_sum", "unseen_ppt", "unseen_n", "beat", "ok", "d_all", "d_u", "d_tr", "d_ppt"]
        ].to_dict(orient="records"),
        "stageA_top10": ga.head(10).to_dict(orient="records"),
        "note": (
            "Lower thr floors / lighter filters for higher trade rate vs locked 82.34. "
            "Notebook untouched."
        ),
    }
    (out / "best_traderate_more_vs8234.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_traderate_more_best_all.csv", index=False)
    tr_u.to_csv(out / "trades_traderate_more_best_unseen.csv", index=False)
    print("\n=== BEST ===", pick, best["tag"], flush=True)
    print(
        f"ALL sum={sa['sum_ret']:.2f} ppt={sa['ppt']:.2f} n={sa['n']} "
        f"TR={sa['trade_rate']:.3f} MDD={sa['mdd']:.2f}",
        flush=True,
    )
    print(
        f"UNSEEN sum={su['sum_ret']:.2f} ppt={su['ppt']:.2f} n={su['n']}",
        flush=True,
    )
    print("Wrote", out / "best_traderate_more_vs8234.json", flush=True)


if __name__ == "__main__":
    main()
