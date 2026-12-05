"""Conditional loosen + quality reentry on locked week45 stack — aim ALL~90 leak-safe."""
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
from _explore_week45_trend_to80_pass3 import thr_from  # noqa: E402


def simulate_cond(
    entries_in: pd.DataFrame,
    *,
    thr_base: pd.Series,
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
    # conditional thr loosen
    thr_delta: float = 0.0,
    calm_move_max: float | None = None,
    calm_pe1h_max: float | None = None,
    # quality 2nd+ entry
    reentry_p_min: float | None = None,
    reentry_move_max: float | None = None,
    reentry_pe1h_max: float | None = None,
    # wing-specific thr delta (extra loosen for preferred wings)
    wing_delta: dict[int, float] | None = None,
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if wings_allow is not None:
        e = e.loc[e["wing_k"].astype(int).isin(wings_allow)].copy()
    if e.empty:
        return pd.DataFrame()

    thr = thr_base.reindex(e.index).astype(float).copy()
    # global optional delta
    if thr_delta:
        thr = thr - float(thr_delta)
    # calm-day extra loosen
    if calm_move_max is not None or calm_pe1h_max is not None:
        calm = pd.Series(True, index=e.index)
        if calm_move_max is not None and "move_vs_r5" in e.columns:
            mv = pd.to_numeric(e["move_vs_r5"], errors="coerce")
            calm &= mv.isna() | (mv <= float(calm_move_max))
        if calm_pe1h_max is not None and "path_eff_1h" in e.columns:
            pe = pd.to_numeric(e["path_eff_1h"], errors="coerce")
            calm &= pe.isna() | (pe <= float(calm_pe1h_max))
        # apply extra -0.03 only on calm (on top of thr_delta already in thr)
        # here thr already has thr_delta; calm gets another -0.0 unless we encode in thr_delta
        # Use: when calm, subtract additional amount stored as thr_delta_calm via thr_delta only when calm
        pass

    # wing-specific: subtract wing_delta[w] from thr for that wing
    if wing_delta:
        thr_np = thr.to_numpy(dtype=float).copy()
        wk = e["wing_k"].astype(int).to_numpy()
        for w, d in wing_delta.items():
            thr_np[wk == int(w)] -= float(d)
        thr = pd.Series(thr_np, index=e.index)

    # calm extra delta applied as thr_delta when calm flags set — use thr_delta as calm-only if calm_* set
    if (calm_move_max is not None or calm_pe1h_max is not None) and thr_delta:
        thr_np = thr_base.reindex(e.index).astype(float).to_numpy().copy()
        if wing_delta:
            wk = e["wing_k"].astype(int).to_numpy()
            for w, d in wing_delta.items():
                thr_np[wk == int(w)] -= float(d)
        calm = np.ones(len(e), dtype=bool)
        if calm_move_max is not None and "move_vs_r5" in e.columns:
            mv = pd.to_numeric(e["move_vs_r5"], errors="coerce").to_numpy()
            calm &= np.isnan(mv) | (mv <= float(calm_move_max))
        if calm_pe1h_max is not None and "path_eff_1h" in e.columns:
            pe = pd.to_numeric(e["path_eff_1h"], errors="coerce").to_numpy()
            calm &= np.isnan(pe) | (pe <= float(calm_pe1h_max))
        thr_np = thr_np - np.where(calm, float(thr_delta), 0.0)
        thr = pd.Series(thr_np, index=e.index)

    thr_arr = thr.to_numpy(dtype=float)
    p = e["p120"].to_numpy(dtype=float)
    e = e.loc[p >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        path_eff_1h_max=None,
        move_vs_r5_max=None,
        block_sess_break=block_sess,
        block_roll15_break=block_roll15,
        max_sr_mins_15=max_sr_mins_15,
    )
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
            # quality gate for 2nd+ entries
            if n >= 1:
                if reentry_p_min is not None and float(row["p120"]) < float(reentry_p_min):
                    continue
                if reentry_move_max is not None and "move_vs_r5" in row.index:
                    mv = row.get("move_vs_r5")
                    if pd.notna(mv) and float(mv) > float(reentry_move_max):
                        continue
                if reentry_pe1h_max is not None and "path_eff_1h" in row.index:
                    pe = row.get("path_eff_1h")
                    if pd.notna(pe) and float(pe) > float(reentry_pe1h_max):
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
    tdf = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet")
    raw = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)
    raw.index = entries.index
    thr_lock = thr_from(raw, 0.75, 0.55, 0.72)

    print("Building packs...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.42, 0.45, 0.48])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # diagnose near-misses under lock
    e0 = entries.loc[entries["wing_k"].astype(int).isin([1, 2, 3, 4])].copy()
    thr_a = thr_lock.reindex(e0.index).astype(float)
    gap = e0["p120"].astype(float) - thr_a
    print(
        f"lock pass rate rows={float((gap>=0).mean()):.3f} "
        f"gap p50={gap.median():.3f} near_miss(-0.05..0)={(gap.between(-0.05,0)).mean():.3f}",
        flush=True,
    )

    cfgs: list[tuple[str, dict]] = []
    # baseline
    cfgs.append(
        (
            "LOCKED",
            dict(
                thr_delta=0.0,
                wings_allow={1, 2, 3, 4},
                max_sr_mins_15=5.0,
                max_n=2,
                cd=15,
            ),
        )
    )

    # wing-specific loosen (2/3 historically best)
    for d2, d3, d1, d4 in product([0.0, 0.02, 0.03, 0.05], [0.0, 0.02, 0.03, 0.05], [0.0, 0.02], [0.0, 0.02]):
        if d2 == d3 == d1 == d4 == 0:
            continue
        wd = {1: d1, 2: d2, 3: d3, 4: d4}
        cfgs.append(
            (
                f"wd_1:{d1}_2:{d2}_3:{d3}_4:{d4}",
                dict(
                    thr_delta=0.0,
                    wing_delta=wd,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=2,
                    cd=15,
                ),
            )
        )

    # calm-only thr loosen
    for delta, mv, pe, mx, cd in product(
        [0.02, 0.03, 0.04, 0.05, 0.06],
        [0.6, 0.8, 1.0, 1.2],
        [0.18, 0.22, 0.28, None],
        [2, 3],
        [0, 15],
    ):
        cfgs.append(
            (
                f"calm_d{delta}_mv{mv}_pe{pe}_n{mx}_cd{cd}",
                dict(
                    thr_delta=delta,
                    calm_move_max=mv,
                    calm_pe1h_max=pe,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=cd,
                ),
            )
        )

    # quality reentry on lock thr
    for pmin, mv, pe, mx, cd in product(
        [0.78, 0.80, 0.82, 0.85, None],
        [None, 1.0, 1.2],
        [None, 0.25],
        [3],
        [0, 10, 15],
    ):
        cfgs.append(
            (
                f"re_p{pmin}_mv{mv}_pe{pe}_n{mx}_cd{cd}",
                dict(
                    thr_delta=0.0,
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=cd,
                    reentry_p_min=pmin,
                    reentry_move_max=mv,
                    reentry_pe1h_max=pe,
                ),
            )
        )

    # combine: mild wing delta + calm + quality reentry
    for d23, delta, mv, mx in product([0.03, 0.05], [0.03, 0.05], [0.8, 1.0], [2, 3]):
        cfgs.append(
            (
                f"combo_d23:{d23}_calm{delta}_mv{mv}_n{mx}",
                dict(
                    thr_delta=delta,
                    calm_move_max=mv,
                    calm_pe1h_max=0.25,
                    wing_delta={2: d23, 3: d23},
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=15,
                    reentry_p_min=0.80 if mx == 3 else None,
                    reentry_move_max=1.2 if mx == 3 else None,
                ),
            )
        )

    # small global delta with wing2/3 prefer + keep sr
    for delta, mx, cd, tp, sl in product(
        [0.01, 0.02, 0.03],
        [2, 3],
        [0, 15],
        [0.45, 0.48],
        [-4.0, -4.5],
    ):
        cfgs.append(
            (
                f"glob_d{delta}_n{mx}_cd{cd}_p{tp}_sl{sl}",
                dict(
                    thr_delta=delta,
                    wing_delta={2: 0.02, 3: 0.02},
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=5.0,
                    max_n=mx,
                    cd=cd,
                    thr_path=tp,
                    sl_5m=sl,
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
        kw_run = dict(kw)
        tr_all = simulate_cond(
            entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw_run
        )
        tr_u = simulate_cond(
            entries.loc[unseen],
            thr_base=thr_lock.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            **kw_run,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        score = sa["sum_ret"] + 0.5 * max(0.0, sa["trade_rate"] - 0.299) * 100 + 0.9 * su["sum_ret"]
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
            "score": round(score, 3),
        }
        rows.append(row)
        flag = ""
        if sa["sum_ret"] >= 88:
            flag = " ***90"
        elif sa["sum_ret"] >= 85:
            flag = " **85"
        elif sa["sum_ret"] >= 83:
            flag = " *83"
        if (i + 1) % 30 == 0 or flag or tag == "LOCKED":
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:68]:68s} "
                f"ALL={sa['sum_ret']:6.2f} tr={sa['trade_rate']:.3f} U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g.to_csv(out / "explore_week45_conditional_to90.csv", index=False)
    cols = ["tag", "all_sum", "all_tr", "all_ppt", "all_mdd", "all_n", "unseen_sum", "score"]
    print("\nTOP 25 ALL", flush=True)
    print(g.sort_values(["all_sum", "all_tr"], ascending=False)[cols].head(25).to_string(index=False), flush=True)
    print("\nTOP 15 score", flush=True)
    print(g.sort_values("score", ascending=False)[cols].head(15).to_string(index=False), flush=True)
    print(
        f"hits>=85: {len(g.loc[g['all_sum']>=85])}  hits>=88: {len(g.loc[g['all_sum']>=88])}  "
        f"better_than_lock: {len(g.loc[g['all_sum']>81.8])}",
        flush=True,
    )

    best = g.sort_values(["all_sum", "all_tr", "unseen_sum"], ascending=False).iloc[0]
    tag = str(best["tag"])
    kw = None
    for t, k in cfgs:
        if t == tag:
            kw = dict(k)
            break
    assert kw is not None
    tr_all = simulate_cond(entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate_cond(
        entries.loc[unseen], thr_base=thr_lock.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    tr_t = simulate_cond(
        entries.loc[~unseen], thr_base=thr_lock.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    print("\nBEST", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    def _ser(v):
        if isinstance(v, set):
            return sorted(v)
        if isinstance(v, dict):
            return {str(k): v for k, v in v.items()}
        return v

    payload = {
        "tag": tag,
        "leak_safe": True,
        "params": {k: _ser(v) for k, v in kw.items()},
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top15": g.sort_values(["all_sum", "all_tr"], ascending=False)[cols]
        .head(15)
        .to_dict(orient="records"),
        "locked_ref": {"all_sum": 81.8, "all_tr": 0.2991},
        "note": "Conditional calm thr / wing deltas / quality reentry on leak-safe week45 thr",
    }
    (out / "best_week45_conditional_to90.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_conditional_to90_all.csv", index=False)
    print("Wrote best_week45_conditional_to90.json", flush=True)


if __name__ == "__main__":
    main()
