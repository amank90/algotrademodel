"""Explore last-15m spot slope entry filter on tuned AND-gate baseline.

Uses d_spot_pct_15m (spot % change vs t-15m) as slope proxy:
  CE if slope >= thr, PE if slope <= -thr.

Baseline knobs locked: thr 0.60/0.60/0.60/0.70, dsp0.05, TP6, rev0.05, max2, cd15.
Sweep force_slope_15m (+ optional dsp on/off / light thr).

Reports: seen / unseen / fwd2026 / Aug-Nov2026 sum_ret + max DD.
"""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backtest"))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402

REPO = F.REPO_DIR
TUNED_OUT = (
    REPO
    / "data/backtests/v1/nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
)
OUT = TUNED_OUT / "explore_slope15m_entry"
OUT.mkdir(parents=True, exist_ok=True)

JOINED = TUNED_OUT / "_cache_joined_buy_next_bt_f32.parquet"
SCORED = (
    REPO
    / "data/backtests/v1/nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30"
    / "scored_preds_10_15_20_30m_2022_2026.parquet"
)

BASE = {
    "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
    "force_dsp": 0.05,
    "max_entries": 2,
    "cooldown": 15,
    "tp": 6.0,
    "rev": 0.05,
}

SLOPE_GRID = [None, 0.0, 0.02, 0.03, 0.05, 0.08, 0.10, 0.15, 0.20]
DSP_GRID = [0.05, None]  # tuned dsp on/off
# Coarse screen clocks (still lag-1 via signal_time_for_clock)
CLOCK_TIMES_15M = [
    t.time()
    for t in pd.date_range(
        f"1990-01-01 {F.ENTRY_CLOCK_START.strftime('%H:%M:%S')}",
        f"1990-01-01 {F.ENTRY_CLOCK_END.strftime('%H:%M:%S')}",
        freq="15min",
    )
]


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    return float((eq - eq.cummax()).min())


def summarize(taken: pd.DataFrame, n_session: int) -> dict:
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce") if len(taken) else pd.Series(dtype=float)
    return {
        "n": int(len(taken)),
        "tr": float(len(taken) / max(n_session, 1)),
        "sum": float(ret.sum()) if len(taken) else 0.0,
        "dd": max_dd(ret) if len(taken) else float("nan"),
        "wr": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean()) if len(taken) else float("nan"),
    }


def load_scored_with_slope() -> pd.DataFrame:
    print("Loading scored preds...", SCORED, flush=True)
    scored = pd.read_parquet(SCORED)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= F.BT_END].copy()
    scored["side"] = scored["side"].astype(str).str.upper()

    print("Merging d_spot_pct_15m from joined cache...", flush=True)
    j = pd.read_parquet(
        JOINED,
        columns=["Datetime", "side", "wing_k", "strike", "d_spot_pct_15m", "d_spot_pct_0916"],
    )
    j["Datetime"] = pd.to_datetime(j["Datetime"])
    j["side"] = j["side"].astype(str).str.upper()
    j["wing_k"] = j["wing_k"].astype(int)
    j["strike"] = pd.to_numeric(j["strike"], errors="coerce")
    j = j.drop_duplicates(["Datetime", "side", "wing_k", "strike"], keep="last")

    # Prefer joined 0916 if scored missing/null
    keys = ["Datetime", "side", "wing_k", "strike"]
    scored["wing_k"] = scored["wing_k"].astype(int)
    scored["strike"] = pd.to_numeric(scored["strike"], errors="coerce")
    scored = scored.merge(j, on=keys, how="left", suffixes=("", "_j"))
    if "d_spot_pct_15m" not in scored.columns and "d_spot_pct_15m_j" in scored.columns:
        scored["d_spot_pct_15m"] = scored["d_spot_pct_15m_j"]
    elif "d_spot_pct_15m_j" in scored.columns:
        scored["d_spot_pct_15m"] = scored["d_spot_pct_15m"].fillna(scored["d_spot_pct_15m_j"])
    if "d_spot_pct_0916_j" in scored.columns:
        if "d_spot_pct_0916" not in scored.columns:
            scored["d_spot_pct_0916"] = scored["d_spot_pct_0916_j"]
        else:
            scored["d_spot_pct_0916"] = scored["d_spot_pct_0916"].fillna(scored["d_spot_pct_0916_j"])
    drop_j = [c for c in scored.columns if c.endswith("_j")]
    if drop_j:
        scored = scored.drop(columns=drop_j)
    cov = float(pd.to_numeric(scored["d_spot_pct_15m"], errors="coerce").notna().mean())
    print(f"rows={len(scored):,} d_spot_pct_15m coverage={cov:.3f}", flush=True)
    return scored


def eval_one(
    day_packs,
    *,
    thr,
    force_dsp,
    force_slope,
    max_entries,
    cooldown,
    tp,
    rev,
    use_tape,
    clocks,
    day_sets: dict[str, set],
) -> dict:
    log = F.run_andgate(
        day_packs,
        thr_by_h=thr,
        force_dsp=force_dsp,
        max_entries=max_entries,
        cooldown=cooldown,
        use_tape=use_tape,
        take_profit_pct=tp,
        rev_spot_pct=rev,
        clock_times=clocks,
        force_slope_15m=force_slope,
    )
    taken = log.loc[log["entry_i"].fillna(0).astype(int) > 0].copy()
    if len(taken):
        taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
        taken["year"] = taken["TradeDate"].dt.year
        taken["month"] = taken["TradeDate"].dt.month

    parts = {}
    for name, days in day_sets.items():
        sub = taken.loc[taken["TradeDate"].isin(days)] if len(taken) else taken
        parts[name] = summarize(sub, n_session=len(days))

    # Aug-Nov 2026 (data may stop mid-window)
    if len(taken):
        aug = taken.loc[
            (taken["year"] == 2026) & (taken["month"].isin([8, 9, 10, 11]))
        ]
    else:
        aug = taken
    aug_days = {d for d in day_sets["fwd2026"] if pd.Timestamp(d).month in (8, 9, 10, 11)}
    parts["aug_nov_2026"] = summarize(aug, n_session=len(aug_days) if aug_days else 1)

    # all years positive on taken trades
    year_sums = {}
    year_ok = True
    if len(taken):
        for y, g in taken.groupby("year"):
            s = float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum())
            year_sums[int(y)] = s
            if s <= 0:
                year_ok = False

    seen, unseen, fwd, tot = parts["seen"], parts["unseen"], parts["fwd2026"], parts["all"]
    augp = parts["aug_nov_2026"]
    # Prefer positive seen+unseen+fwd, high joint return, milder DD
    joint = seen["sum"] + unseen["sum"] + 0.5 * fwd["sum"] + 0.25 * augp["sum"]
    dd_pen = 0.0
    for d in (seen["dd"], unseen["dd"], tot["dd"]):
        if np.isfinite(d) and d < -35:
            dd_pen += abs(d + 35) * 0.5
        elif np.isfinite(d) and d < -25:
            dd_pen += abs(d + 25) * 0.2
    score = joint - dd_pen
    both_pos = bool(seen["sum"] > 0 and unseen["sum"] > 0)
    gates_ok = bool(both_pos and fwd["sum"] > 0 and year_ok)

    return {
        "force_slope_15m": None if force_slope is None else float(force_slope),
        "force_dsp": None if force_dsp is None else float(force_dsp),
        "thr_30m": float(thr["30m"]),
        "max_entries": int(max_entries),
        "cooldown": int(cooldown),
        "tp": None if tp is None else float(tp),
        "rev": None if rev is None else float(rev),
        "seen_sum": seen["sum"],
        "seen_dd": seen["dd"],
        "seen_n": seen["n"],
        "unseen_sum": unseen["sum"],
        "unseen_dd": unseen["dd"],
        "unseen_n": unseen["n"],
        "fwd_sum": fwd["sum"],
        "fwd_dd": fwd["dd"],
        "fwd_n": fwd["n"],
        "aug_nov_2026_sum": augp["sum"],
        "aug_nov_2026_dd": augp["dd"],
        "aug_nov_2026_n": augp["n"],
        "all_sum": tot["sum"],
        "all_dd": tot["dd"],
        "all_n": tot["n"],
        "all_wr": tot["wr"],
        "year_ok": year_ok,
        "both_pos": both_pos,
        "gates_ok": gates_ok,
        "score": float(score),
        "yearly": year_sums,
    }


def main() -> None:
    scored = load_scored_with_slope()
    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    day_sets = {
        "all": set(days),
        "seen": set(days.loc[is_seen]),
        "unseen": set(days.loc[is_unseen]),
        "fwd2026": set(days.loc[is_fwd]),
    }
    print(
        f"days all={len(day_sets['all'])} seen={len(day_sets['seen'])} "
        f"unseen={len(day_sets['unseen'])} fwd={len(day_sets['fwd2026'])}",
        flush=True,
    )

    t0 = perf_counter()
    day_packs = F.build_day_packs(scored)
    print(f"packs={len(day_packs)} in {perf_counter()-t0:.1f}s", flush=True)
    del scored
    gc.collect()

    # Stage A: 15m clocks, feature exit — fast screen of slope × dsp
    cfgs = [{**BASE, "force_dsp": dsp, "force_slope": slope} for slope in SLOPE_GRID for dsp in DSP_GRID]
    print(f"Stage A (15m, feat exit): {len(cfgs)} configs", flush=True)

    rows_a = []
    for i, c in enumerate(cfgs, 1):
        t_i = perf_counter()
        rec = eval_one(
            day_packs,
            thr=c["thr"],
            force_dsp=c["force_dsp"],
            force_slope=c["force_slope"],
            max_entries=c["max_entries"],
            cooldown=c["cooldown"],
            tp=c["tp"],
            rev=c["rev"],
            use_tape=False,
            clocks=CLOCK_TIMES_15M,
            day_sets=day_sets,
        )
        rows_a.append(rec)
        print(
            f"  [{i}/{len(cfgs)}] slope={c['force_slope']} dsp={c['force_dsp']} "
            f"seen={rec['seen_sum']:.1f} un={rec['unseen_sum']:.1f} "
            f"fwd={rec['fwd_sum']:.1f} aug={rec['aug_nov_2026_sum']:.1f} "
            f"all_dd={rec['all_dd']:.1f} score={rec['score']:.1f} "
            f"({perf_counter()-t_i:.1f}s)",
            flush=True,
        )

    ga = pd.DataFrame(rows_a)
    ga = ga.sort_values(
        ["gates_ok", "both_pos", "score", "all_dd", "seen_sum"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)
    ga.to_csv(OUT / "stageA_slope15m_5m_feat.csv", index=False)

    # Stage B: baseline + best slopes on full 1m tape (real TP/rev)
    base_mask = ga["force_slope_15m"].isna() & (ga["force_dsp"] == 0.05)
    top = ga.head(8).copy()
    if base_mask.any():
        top = pd.concat([ga.loc[base_mask].head(1), top], ignore_index=True)
    # also keep best milder-DD among both_pos
    mild = ga.loc[ga["both_pos"]].sort_values(["all_dd", "score"], ascending=[False, False]).head(3)
    if len(mild):
        top = pd.concat([top, mild], ignore_index=True)
    top = top.drop_duplicates(subset=["force_slope_15m", "force_dsp"], keep="first").head(10)

    print(f"\nStage B (1m tape) refine n={len(top)}", flush=True)
    rows_b = []
    for _, r in top.iterrows():
        thr = dict(BASE["thr"])
        slope = None if pd.isna(r["force_slope_15m"]) else float(r["force_slope_15m"])
        dsp = None if pd.isna(r["force_dsp"]) else float(r["force_dsp"])
        t_i = perf_counter()
        rec = eval_one(
            day_packs,
            thr=thr,
            force_dsp=dsp,
            force_slope=slope,
            max_entries=2,
            cooldown=15,
            tp=6.0,
            rev=0.05,
            use_tape=True,
            clocks=F.CLOCK_TIMES_1M,
            day_sets=day_sets,
        )
        rows_b.append(rec)
        print(
            f"  slope={slope} dsp={dsp} | "
            f"seen={rec['seen_sum']:.1f} un={rec['unseen_sum']:.1f} "
            f"fwd={rec['fwd_sum']:.1f} aug={rec['aug_nov_2026_sum']:.1f} "
            f"all={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} n={rec['all_n']} "
            f"gates={rec['gates_ok']} ({perf_counter()-t_i:.1f}s)",
            flush=True,
        )

    gb = pd.DataFrame(rows_b)
    gb = gb.sort_values(
        ["gates_ok", "both_pos", "score", "all_dd", "unseen_sum"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)
    gb.to_csv(OUT / "stageB_slope15m_1m_tape.csv", index=False)

    cols = [
        "force_slope_15m",
        "force_dsp",
        "thr_30m",
        "seen_sum",
        "seen_dd",
        "unseen_sum",
        "unseen_dd",
        "fwd_sum",
        "fwd_dd",
        "aug_nov_2026_sum",
        "all_sum",
        "all_dd",
        "all_n",
        "gates_ok",
        "score",
    ]
    print("\n=== BASELINE (slope=None) among Stage B ===")
    base_b = gb.loc[gb["force_slope_15m"].isna()]
    print(base_b[cols].to_string(index=False) if len(base_b) else "missing — re-run baseline")

    print("\n=== TOP 15 Stage B ===")
    print(gb[cols].head(15).to_string(index=False))

    best = gb.iloc[0]
    # materialize best trades
    thr = dict(BASE["thr"])
    slope = None if pd.isna(best["force_slope_15m"]) else float(best["force_slope_15m"])
    dsp = None if pd.isna(best["force_dsp"]) else float(best["force_dsp"])
    log = F.run_andgate(
        day_packs,
        thr_by_h=thr,
        force_dsp=dsp,
        max_entries=2,
        cooldown=15,
        use_tape=True,
        take_profit_pct=6.0,
        rev_spot_pct=0.05,
        clock_times=F.CLOCK_TIMES_1M,
        force_slope_15m=slope,
    )
    taken = log.loc[log["entry_i"].fillna(0).astype(int) > 0].copy()
    taken.to_csv(OUT / "trades_best_slope15m.csv", index=False)

    chosen = best.to_dict()
    chosen["note"] = (
        "Entry filter on d_spot_pct_15m (last-15m spot % change / slope proxy): "
        "CE if >= thr, PE if <= -thr. Decisions use lag-1 signal bar."
    )
    (OUT / "best_params_slope15m.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )
    print("\nBEST", {k: chosen[k] for k in cols if k in chosen})
    print("Wrote", OUT)


if __name__ == "__main__":
    main()
