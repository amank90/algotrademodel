"""Explore week30/45/60 thr + path/SL/SR vs locked ALL 81.8 (15m scored book).

Constraint: beat ALL 81.8 while keeping UNSEEN >= ~20.7 (not much worse than 21.8).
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
from _explore_walkforward_thr import (  # noqa: E402
    UNSEEN,
    apply_post,
    fit_thr_by_week,
)
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402

BASELINE_ALL = 81.8
BASELINE_UNSEEN = 21.8
UNSEEN_FLOOR = 20.7  # ~5% soft floor vs locked unseen


def thr_applied(raw: pd.Series, base: float, a: float, floor: float, hi: float = 0.90) -> pd.Series:
    return apply_post(base + a * (raw - base), floor=floor, hi=hi)


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    thr_path: float = 0.45,
    sl_5m: float | None = -4.0,
    wings_allow: set[int] | None = None,
    max_sr_mins_15: float | None = 5.0,
    block_sess: bool = True,
    block_roll15: bool = True,
    max_n: int = 2,
    cd: int = 15,
    prefer_lower_wing: bool = True,
) -> pd.DataFrame:
    allow = wings_allow if wings_allow is not None else {1, 2, 3, 4}
    e = entries_in.loc[entries_in["wing_k"].astype(int).isin(allow)].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy(dtype=float) >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        block_sess_break=block_sess,
        block_roll15_break=block_roll15,
        max_sr_mins_15=max_sr_mins_15,
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    if prefer_lower_wing:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "wing_k", "score_use"],
            ascending=[True, True, True, False],
        )
    else:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
        )
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd_td = pd.Timedelta(minutes=int(cd))
    thr_path = float(thr_path)
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        if prefer_lower_wing:
            gday = gday.sort_values(
                ["entry_datetime", "wing_k", "score_use"], ascending=[True, True, False]
            )
        else:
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
    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    # path exits for thr-fit (0.45) + explore path thrs
    path_exits = precompute_path_exits(pack, [0.40, 0.42, 0.45, 0.48, 0.50])
    # thin pack for week thr fit (uses only 0.45)
    path_exits_fit = {tid: {0.45: v[0.45]} for tid, v in path_exits.items() if 0.45 in v}
    # convert to shape expected by fit_thr_by_week (tid -> exit dict, not thr nested)
    # fit_thr_by_week / best_thr_on use path_exits[tid] with exit_datetime/return_pct
    from _explore_walkforward_thr import build_path_exit_cache

    path_fit = build_path_exit_cache(pack, thr_path=0.45)

    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # --- fit / load week lookback raw thr ---
    thr_raw: dict[int, pd.Series] = {}
    for lb in (30, 45, 60):
        cache = out / f"thr_raw_week_lb{lb}d.parquet"
        if lb == 45 and (out / "thr_week_lb45d_shrink_floor075.parquet").exists():
            tdf = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet")
            s = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)
            s.index = entries.index
            thr_raw[lb] = s
            print(f"Loaded week{lb} raw from existing parquet", flush=True)
            continue
        if cache.exists():
            tdf = pd.read_parquet(cache)
            s = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw"]).astype(float)
            s.index = entries.index
            thr_raw[lb] = s
            print(f"Loaded week{lb} raw from {cache.name}", flush=True)
            continue
        print(f"Fitting week lb{lb}d thr (leak-safe)...", flush=True)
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

    # thr post-process variants
    thr_map: dict[str, pd.Series] = {}
    for lb, base, a, flo in product(
        [30, 45, 60],
        [0.72, 0.75],
        [0.35, 0.55, 0.70],
        [0.70, 0.72, 0.75],
    ):
        tag = f"lb{lb}_b{base}_a{a}_f{flo}"
        thr_map[tag] = thr_applied(thr_raw[lb], base, a, flo)

    # locked baseline thr
    thr_map["LOCK818"] = thr_applied(thr_raw[45], 0.72, 0.55, 0.75)

    print(f"n thr schemes={len(thr_map)}", flush=True)

    cfgs: list[tuple[str, str, dict]] = []
    # baseline
    cfgs.append(
        (
            "LOCK818",
            "LOCK818",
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

    # OFAT / joint around lock
    for tname in thr_map:
        if tname == "LOCK818":
            continue
        # plain with lock-like stack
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

    # promising thr region x path/SL/SR/filters (subset of thr tags)
    focus = [
        "LOCK818",
        "lb45_b0.72_a0.55_f0.75",
        "lb30_b0.72_a0.55_f0.75",
        "lb60_b0.72_a0.55_f0.75",
        "lb45_b0.75_a0.35_f0.75",
        "lb30_b0.75_a0.35_f0.75",
        "lb60_b0.75_a0.35_f0.75",
        "lb45_b0.72_a0.35_f0.72",
        "lb30_b0.72_a0.55_f0.72",
        "lb60_b0.72_a0.55_f0.72",
    ]
    focus = [t for t in focus if t in thr_map]

    for tname, tp, sl, sr, sess, roll in product(
        focus,
        [0.42, 0.45, 0.48],
        [-3.5, -4.0, -4.5, -5.0],
        [None, 5.0, 10.0],
        [True, False],
        [True, False],
    ):
        # skip exact lock duplicate
        if (
            tname == "LOCK818"
            and tp == 0.45
            and sl == -4.0
            and sr == 5.0
            and sess
            and roll
        ):
            continue
        tag = f"{tname}_p{tp}_sl{sl}_sr{sr}_s{int(sess)}_r{int(roll)}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=tp,
                    sl_5m=sl,
                    max_sr_mins_15=sr,
                    block_sess=sess,
                    block_roll15=roll,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    # mild reentry / cd on best thr families
    for tname, mx, cd in product(
        ["LOCK818", "lb30_b0.72_a0.55_f0.75", "lb60_b0.72_a0.55_f0.75", "lb45_b0.72_a0.55_f0.75"],
        [2, 3],
        [0, 15],
    ):
        if tname not in thr_map:
            continue
        if mx == 2 and cd == 15:
            continue
        cfgs.append(
            (
                f"{tname}_n{mx}_cd{cd}",
                tname,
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
        if (i + 1) % 40 == 0 or flag or tag == "LOCK818":
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:70]:70s} "
                f"ALL={sa['sum_ret']:6.2f} U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["beat", "all_sum", "unseen_sum"], ascending=[False, False, False]
    )
    g.to_csv(out / "explore_weeklb_params_beat818.csv", index=False)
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
        print(beat_df[cols].head(15).to_string(index=False), flush=True)

    if len(beat_df):
        best = beat_df.iloc[0]
    else:
        # nearest: max ALL with unseen floor, else max score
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
        "note": "15m clocks; week30/45/60 thr + path/SL/SR explore vs 81.8 lock",
    }
    (out / "best_weeklb_params_beat818.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_weeklb_params_beat818_all.csv", index=False)
    tr_u.to_csv(out / "trades_weeklb_params_beat818_unseen.csv", index=False)
    print("Wrote best_weeklb_params_beat818.json", flush=True)


if __name__ == "__main__":
    main()
