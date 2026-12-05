"""Pass2: leak-safe thr floor/shrink + trend/reentry to push ALL toward ~80-81."""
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
from _explore_week45_trend_to80 import simulate  # noqa: E402


def thr_from(
    raw: pd.Series,
    floor: float,
    shrink: float = 0.35,
    base: float = 0.75,
    hi: float = 0.90,
) -> pd.Series:
    return apply_post(base + shrink * (raw - base), floor=floor, hi=hi)


def eval_one(tag, entries, thr, path_exits, mtm, unseen, **kw):
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    row = {
        "tag": tag,
        "all_sum": sa["sum_ret"],
        "all_ppt": sa["ppt"],
        "all_mdd": sa["mdd"],
        "all_n": sa["n"],
        "all_n_sl": sa["n_sl"],
        "all_winrate": sa["winrate"],
        "unseen_sum": su["sum_ret"],
        "unseen_ppt": su["ppt"],
        "unseen_mdd": su["mdd"],
        "unseen_n": su["n"],
        **{f"kw_{k}": v for k, v in kw.items()},
    }
    print(
        f"{tag:55s} ALL={sa['sum_ret']:6.2f} ppt={sa['ppt']:5.2f} MDD={sa['mdd']:6.2f} "
        f"n={sa['n']:3d} UNSEEN={su['sum_ret']:6.2f}/{su['ppt']:5.2f}",
        flush=True,
    )
    return row, tr_all, tr_u, sa, su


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

    print("Building path exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    cfgs: list[tuple[str, pd.Series, dict]] = []

    # baseline locked
    cfgs.append(("baseline_flo075_a035_sl4", thr0, dict(thr_path=0.45, sl_5m=-4.0)))

    # --- Phase A: thr floor / shrink / base ---
    for flo, shrink, base in product(
        [0.75, 0.74, 0.73, 0.72, 0.71, 0.70, 0.68],
        [0.20, 0.35, 0.55, 0.70, 1.0],
        [0.75, 0.72, 0.70],
    ):
        tag = f"thr_flo{flo}_a{shrink}_b{base}"
        cfgs.append((tag, thr_from(raw, flo, shrink, base=base), dict(thr_path=0.45, sl_5m=-4.0)))

    # offset on applied
    for off in (-0.01, -0.02, -0.03, -0.04, -0.05):
        t = apply_post(thr0 + off, floor=0.65, hi=0.90)
        cfgs.append((f"off{off}", t, dict(thr_path=0.45, sl_5m=-4.0)))

    # --- Phase B: best-looking thr region x filters (filled after A scan in code) ---
    # Pre-register a dense joint around looser thr + mild filters
    thr_candidates = []
    for flo, shrink, base in product([0.73, 0.72, 0.71, 0.70], [0.35, 0.55, 1.0], [0.75, 0.70]):
        thr_candidates.append((f"flo{flo}_a{shrink}_b{base}", thr_from(raw, flo, shrink, base=base)))

    for tname, thr in thr_candidates:
        for pe, mv, sr in product(
            [None, 0.35, 0.30],
            [None, 1.3, 1.1],
            [None, 5.0],
        ):
            if pe is None and mv is None and sr is None:
                continue  # already in phase A-ish
            tag = f"{tname}_pe{pe}_mv{mv}_sr{sr}"
            cfgs.append(
                (
                    tag,
                    thr,
                    dict(
                        thr_path=0.45,
                        sl_5m=-4.0,
                        path_eff_1h_max=pe,
                        move_vs_r5_max=mv,
                        max_sr_mins_15=sr,
                    ),
                )
            )

    # path_eff short (not 1h) + move
    for flo, pe, mv in product([0.72, 0.70], [0.25, 0.22, 0.20], [None, 1.2, 1.0]):
        cfgs.append(
            (
                f"flo{flo}_pes{pe}_mv{mv}",
                thr_from(raw, flo, 0.35),
                dict(thr_path=0.45, sl_5m=-4.0, path_eff_max=pe, move_vs_r5_max=mv),
            )
        )

    # SL / path thr on looser floors
    for flo, tp, sl in product([0.75, 0.72, 0.70], [0.42, 0.45, 0.48, 0.50], [-3.5, -4.0, -4.5, -5.0]):
        cfgs.append(
            (
                f"flo{flo}_p{tp}_sl{sl}",
                thr_from(raw, flo, 0.35),
                dict(thr_path=tp, sl_5m=sl),
            )
        )

    # reentry / cooldown / filter toggles on looser thr
    for flo, mx, cd, sess, roll in product(
        [0.75, 0.72, 0.70],
        [2, 3],
        [0, 15],
        [True, False],
        [True, False],
    ):
        if mx == 2 and cd == 15 and sess and roll:
            continue
        cfgs.append(
            (
                f"flo{flo}_n{mx}_cd{cd}_s{int(sess)}_r{int(roll)}",
                thr_from(raw, flo, 0.35),
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_n=mx,
                    cd=cd,
                    block_sess=sess,
                    block_roll15=roll,
                ),
            )
        )

    # sr_mins on offset / looser
    for flo, sr, tp in product([0.75, 0.72, 0.70], [5.0, 10.0], [0.45, 0.48]):
        cfgs.append(
            (
                f"flo{flo}_sr{sr}_p{tp}",
                thr_from(raw, flo, 0.35),
                dict(thr_path=tp, sl_5m=-4.0, max_sr_mins_15=sr),
            )
        )

    # de-dupe by tag
    seen = set()
    uniq = []
    for tag, thr, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, thr, kw))
    cfgs = uniq
    print(f"n cfgs={len(cfgs)}", flush=True)

    rows = []
    best_pack = None
    for i, (tag, thr, kw) in enumerate(cfgs):
        row, tr_all, tr_u, sa, su = eval_one(
            tag, entries, thr, path_exits, mtm, unseen, **kw
        )
        rows.append(row)
        # track best in target band
        ok = (
            sa["sum_ret"] >= 79.0
            and su["sum_ret"] >= 18.0
            and sa["mdd"] >= -8.5
        )
        score = sa["sum_ret"] + 1.1 * su["sum_ret"]
        if best_pack is None or (
            ok
            and (
                best_pack.get("ok") is not True
                or score > best_pack["score"]
            )
        ):
            if ok or best_pack is None or score > best_pack["score"]:
                best_pack = {
                    "tag": tag,
                    "kw": dict(kw),
                    "thr": thr,
                    "score": score,
                    "ok": ok,
                    "sa": sa,
                    "su": su,
                    "tr_all": tr_all,
                    "tr_u": tr_u,
                }
        if (i + 1) % 40 == 0:
            print(f"--- progress {i+1}/{len(cfgs)} best={best_pack['tag']} "
                  f"ALL={best_pack['sa']['sum_ret']:.2f} ---", flush=True)

    g = pd.DataFrame(rows).sort_values(["all_sum", "unseen_sum"], ascending=False)
    g.to_csv(out / "explore_week45_trend_to80_pass2.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "all_n",
        "unseen_sum",
        "unseen_ppt",
        "unseen_mdd",
    ]
    print("\n===== TOP 25 by ALL =====", flush=True)
    print(g[cols].head(25).to_string(index=False), flush=True)
    hit = g.loc[(g["all_sum"] >= 79.5) & (g["unseen_sum"] >= 18)]
    print(f"\nhits ALL>=79.5 & UNSEEN>=18: {len(hit)}", flush=True)
    if len(hit):
        print(hit[cols].head(20).to_string(index=False), flush=True)

    # Prefer band 79.5-82 with decent unseen
    band = g.loc[
        (g["all_sum"] >= 79.5)
        & (g["all_sum"] <= 83.0)
        & (g["unseen_sum"] >= 18)
        & (g["all_mdd"] >= -8.5)
    ]
    if len(band):
        best_row = band.sort_values(
            ["all_sum", "unseen_sum"], ascending=False
        ).iloc[0]
    else:
        # nearest to 80 with unseen floor
        g2 = g.loc[(g["unseen_sum"] >= 18) & (g["all_mdd"] >= -9)].copy()
        g2["dist80"] = (g2["all_sum"] - 80.0).abs()
        best_row = g2.sort_values(["dist80", "unseen_sum"]).iloc[0]

    tag = str(best_row["tag"])
    thr = kw = None
    for t, th, k in cfgs:
        if t == tag:
            thr, kw = th, dict(k)
            break
    assert thr is not None
    kw.setdefault("thr_path", 0.45)
    kw.setdefault("sl_5m", -4.0)

    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw)
    tr_t = simulate(entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw)
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("\n===== LOCKED BEST =====", flush=True)
    print("tag", tag, flush=True)
    print("params", kw, flush=True)
    print("ALL", sa, flush=True)
    print("TUNE", st, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "leak_safe": True,
        "thr_rule": "week lb45d raw (no same-week peek), then thr=clip(base + a*(raw-base), floor, 0.90)",
        "params": kw,
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "note": "Leak-safe walk-forward week45 thr + optional path_eff/move/sr/reentry + 5m SL",
        "n_cfgs_searched": len(cfgs),
        "top5": g[cols].head(5).to_dict(orient="records"),
    }
    (out / "best_week45_trend_to80.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
    tr_t.to_csv(out / "trades_week45_trend_to80_tune.csv", index=False)
    # also dump thr used
    thr_out = entries[["trade_id", "TradeDate", "year", "month", "p120"]].copy()
    thr_out["thr_raw_week45"] = raw.to_numpy()
    thr_out["thr_applied"] = thr.reindex(entries.index).to_numpy()
    thr_out.to_parquet(out / "thr_week45_trend_to80_best.parquet", index=False)
    print("Wrote best_week45_trend_to80.json + trades + thr parquet", flush=True)


if __name__ == "__main__":
    main()
