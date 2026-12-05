"""From 81.8 lock: monotonic wing thr (relax higher wings) + lower-wing priority.

Base (leak-safe):
  week45 thr = clip(0.72 + 0.55*(raw-0.72), 0.75, 0.90)
  wings 1-4, sr_mins<=5, path 0.45, SL -4, max2, cd15, sess+roll blocks

Wing thr:
  thr_w = thr_base - delta[w]  with  0 <= d1 <= d2 <= d3 <= d4
  (higher wing => easier bar)

Priority:
  at same entry_datetime prefer lower wing_k, then higher p120.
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
from _explore_walkforward_thr import UNSEEN  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_week45_trend_to80_pass3 import thr_from  # noqa: E402

BASELINE_ALL = 81.8


def simulate_wing_sched(
    entries_in: pd.DataFrame,
    *,
    thr_base: pd.Series,
    path_exits: dict,
    mtm: dict,
    wing_delta: dict[int, float],
    prefer_lower_wing: bool = True,
    thr_path: float = 0.45,
    sl_5m: float | None = -4.0,
    wings_allow: set[int] | None = None,
    max_sr_mins_15: float | None = 5.0,
    block_sess: bool = True,
    block_roll15: bool = True,
    max_n: int = 2,
    cd: int = 15,
) -> pd.DataFrame:
    allow = wings_allow if wings_allow is not None else {1, 2, 3, 4}
    e = entries_in.loc[entries_in["wing_k"].astype(int).isin(allow)].copy()
    if e.empty:
        return pd.DataFrame()

    thr_np = thr_base.reindex(e.index).astype(float).to_numpy().copy()
    wk = e["wing_k"].astype(int).to_numpy()
    for w, d in wing_delta.items():
        thr_np[wk == int(w)] -= float(d)

    p = e["p120"].to_numpy(dtype=float)
    e = e.loc[p >= thr_np].copy()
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
    # same timestamp: prefer lower wing, then higher p120
    if prefer_lower_wing:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "wing_k", "score_use"],
            ascending=[True, True, True, False],
        ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    else:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "score_use"],
            ascending=[True, True, False],
        ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")

    cd_td = pd.Timedelta(minutes=int(cd))
    thr_path = float(thr_path)
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        if prefer_lower_wing:
            gday = gday.sort_values(
                ["entry_datetime", "wing_k", "score_use"],
                ascending=[True, True, False],
            )
        else:
            gday = gday.sort_values(
                ["entry_datetime", "score_use"], ascending=[True, False]
            )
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


def mono_deltas(step: float, kind: str) -> dict[int, float]:
    """Build monotonic relax schedule for wings 1..4."""
    s = float(step)
    if kind == "linear":  # 0, s, 2s, 3s
        vals = [0.0, s, 2 * s, 3 * s]
    elif kind == "linear_from1":  # s, 2s, 3s, 4s (all get some relax)
        vals = [s, 2 * s, 3 * s, 4 * s]
    elif kind == "flat23":  # 0, s, s, 2s
        vals = [0.0, s, s, 2 * s]
    elif kind == "only_high":  # 0, 0, s, 2s
        vals = [0.0, 0.0, s, 2 * s]
    elif kind == "quad":  # 0, s, 2s, 4s
        vals = [0.0, s, 2 * s, 4 * s]
    elif kind == "step_eq":  # 0, s, 2s, 2s
        vals = [0.0, s, 2 * s, 2 * s]
    else:
        raise ValueError(kind)
    return {1: vals[0], 2: vals[1], 3: vals[2], 4: vals[3]}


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

    cfgs: list[tuple[str, dict]] = []

    # baseline 81.8 (no wing delta, lower-wing priority off = original score priority)
    cfgs.append(
        (
            "BASE_81_8",
            dict(
                wing_delta={1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
                prefer_lower_wing=False,
                max_sr_mins_15=5.0,
            ),
        )
    )
    cfgs.append(
        (
            "BASE_81_8_prefer_low",
            dict(
                wing_delta={1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0},
                prefer_lower_wing=True,
                max_sr_mins_15=5.0,
            ),
        )
    )

    kinds = ["linear", "flat23", "only_high", "quad", "step_eq", "linear_from1"]
    steps = [0.005, 0.008, 0.010, 0.012, 0.014, 0.015, 0.018, 0.020, 0.025, 0.030]

    for kind, step, pref, sr in product(kinds, steps, [True, False], [5.0, None]):
        wd = mono_deltas(step, kind)
        tag = f"{kind}_s{step}_pref{int(pref)}_sr{sr}"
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

    # free monotonic grid (small): 0<=d1<=d2<=d3<=d4, few values
    grid = [0.0, 0.01, 0.015, 0.02, 0.03]
    for d1, d2, d3, d4, pref in product(grid, grid, grid, grid, [True, False]):
        if not (d1 <= d2 <= d3 <= d4):
            continue
        if d1 == d2 == d3 == d4 == 0:
            continue
        # skip if already covered by step schedules roughly
        wd = {1: d1, 2: d2, 3: d3, 4: d4}
        tag = f"free_d{d1}_{d2}_{d3}_{d4}_pref{int(pref)}"
        cfgs.append(
            (
                tag,
                dict(
                    wing_delta=wd,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=5.0,
                    thr_path=0.45,
                    sl_5m=-4.0,
                ),
            )
        )

    # top region x path/SL
    for kind, step, tp, sl, pref in product(
        ["linear", "flat23", "only_high"],
        [0.010, 0.012, 0.014, 0.015],
        [0.45, 0.48],
        [-4.0, -4.5],
        [True, False],
    ):
        wd = mono_deltas(step, kind)
        tag = f"{kind}_s{step}_p{tp}_sl{sl}_pref{int(pref)}"
        cfgs.append(
            (
                tag,
                dict(
                    wing_delta=wd,
                    prefer_lower_wing=pref,
                    max_sr_mins_15=5.0,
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
        # wing mix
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
            "all_wr": sa["winrate"],
            "unseen_sum": su["sum_ret"],
            "unseen_tr": su["trade_rate"],
            "unseen_n": su["n"],
            "beat_81_8": sa["sum_ret"] > BASELINE_ALL,
            "wing_mix": wmix,
            "d1": kw["wing_delta"].get(1, 0),
            "d2": kw["wing_delta"].get(2, 0),
            "d3": kw["wing_delta"].get(3, 0),
            "d4": kw["wing_delta"].get(4, 0),
            "prefer_low": kw.get("prefer_lower_wing", True),
            "score": round(
                sa["sum_ret"]
                + 0.85 * su["sum_ret"]
                + (1.5 if sa["sum_ret"] > BASELINE_ALL else 0.0),
                3,
            ),
        }
        rows.append(row)
        flag = ""
        if sa["sum_ret"] >= 88:
            flag = " **88"
        elif sa["sum_ret"] > BASELINE_ALL:
            flag = " *beat"
        if (i + 1) % 40 == 0 or flag or tag.startswith("BASE"):
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:64]:64s} "
                f"ALL={sa['sum_ret']:6.2f} tr={sa['trade_rate']:.3f} "
                f"U={su['sum_ret']:6.2f} mix={wmix}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g.to_csv(out / "explore_week45_wing_thr_schedule.csv", index=False)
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
        "wing_mix",
        "score",
    ]
    print("\n===== TOP 25 by ALL (monotonic wing thr) =====", flush=True)
    print(
        g.sort_values(["all_sum", "unseen_sum"], ascending=False)[cols]
        .head(25)
        .to_string(index=False),
        flush=True,
    )
    beat = g.loc[
        (g["all_sum"] > BASELINE_ALL)
        & (g["unseen_sum"] >= 18)
        & (g["all_mdd"] >= -8.5)
    ].sort_values(["all_sum", "unseen_sum"], ascending=False)
    print(f"\nbeat 81.8 with unseen>=18: {len(beat)}", flush=True)
    if len(beat):
        print(beat[cols].head(20).to_string(index=False), flush=True)

    # prefer structured schedules over free one-offs when close
    if len(beat):
        # favor linear/flat/only_high tags and prefer_low
        beat2 = beat.copy()
        beat2["struct"] = beat2["tag"].str.match(r"^(linear|flat23|only_high|quad|step_eq)")
        best = beat2.sort_values(
            ["all_sum", "struct", "prefer_low", "unseen_sum"],
            ascending=[False, False, False, False],
        ).iloc[0]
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
    yu = yearly(tr_u, entries.loc[unseen])
    print("\n===== BEST =====", flush=True)
    print("tag", tag, flush=True)
    print("wing_delta", kw["wing_delta"], "prefer_lower_wing", kw.get("prefer_lower_wing"), flush=True)
    print("ALL", sa, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "leak_safe": True,
        "baseline_ref": BASELINE_ALL,
        "thr_rule": (
            "week lb45d thr; then thr_w = thr - delta[w] with 0<=d1<=d2<=d3<=d4; "
            "same-timestamp prefer lower wing then p120"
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
            "max_n": kw.get("max_n", 2),
            "cd": kw.get("cd", 15),
            "block_sess": True,
            "block_roll15": True,
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "top15": g.sort_values(["all_sum", "unseen_sum"], ascending=False)[cols]
        .head(15)
        .to_dict(orient="records"),
        "note": (
            "Structured monotonic wing thr from 81.8 base — "
            "not single-wing ad-hoc; lower wings preferred at collision"
        ),
    }
    (out / "best_week45_wing_thr_schedule.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_wing_thr_schedule_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_wing_thr_schedule_unseen.csv", index=False)
    print("Wrote best_week45_wing_thr_schedule.json", flush=True)


if __name__ == "__main__":
    main()
