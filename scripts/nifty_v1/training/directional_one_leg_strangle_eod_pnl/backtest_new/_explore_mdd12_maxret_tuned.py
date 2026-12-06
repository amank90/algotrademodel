"""MDD≈12% band, then max ALL / unseen / fwd return. No notebook edits.

Uses tuned AND-gate stack (same scored book / run_andgate as notebook).
Stage A: 5m-clock screen over thr / dsp / reentry / TP / rev (trade-rate free).
Stage B: 1m refine on candidates near |all_dd|≈12% with positive years/unseen/fwd.

Select: among |all_dd| in [10, 14], maximize
  score = 0.40*all_sum + 0.30*unseen_sum + 0.30*fwd_sum
  (prefer closer to 12% DD as soft tie-break).
"""
from __future__ import annotations

import gc
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backtest"))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402
from _explore_min_mdd_seen_only_tuned import eval_rich  # noqa: E402

REPO = F.REPO_DIR
OUT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "explore_mdd12_maxret"
)
OUT.mkdir(parents=True, exist_ok=True)

BASE_TUNED = {
    "thr_10m": 0.60,
    "thr_15m": 0.60,
    "thr_20m": 0.60,
    "thr_30m": 0.70,
    "force_dsp": 0.05,
    "max_entries": 2,
    "cooldown": 15,
    "tp": 6.0,
    "rev": 0.05,
    "all_sum": 531.55,
    "all_dd": -33.99,
    "unseen_sum": 45.31,
    "fwd_sum": 66.25,
    "all_tr": 0.345,
}

DD_LO, DD_HI = 10.0, 14.0  # |all_dd| target band around 12%
DD_SOFT_LO, DD_SOFT_HI = 8.0, 16.0  # soft for screen promotion
DD_TARGET = 12.0


def joint_score(all_sum: float, unseen_sum: float, fwd_sum: float) -> float:
    return 0.40 * float(all_sum) + 0.30 * float(unseen_sum) + 0.30 * float(fwd_sum)


def dd_proximity(all_dd: float) -> float:
    """Higher is better (closer to 12%)."""
    return -abs(abs(float(all_dd)) - DD_TARGET)


def in_band(all_dd: float, lo: float, hi: float) -> bool:
    a = abs(float(all_dd))
    return lo <= a <= hi


def cfg_key(c: dict) -> tuple:
    return (
        round(float(c["thr"]["10m"]), 4),
        round(float(c["thr"]["15m"]), 4),
        round(float(c["thr"]["20m"]), 4),
        round(float(c["thr"]["30m"]), 4),
        None if c["force_dsp"] is None else round(float(c["force_dsp"]), 4),
        int(c["max_entries"]),
        int(c["cooldown"]),
        None if c["tp"] is None else round(float(c["tp"]), 4),
        None if c["rev"] is None else round(float(c["rev"]), 4),
    )


def build_configs() -> list[dict]:
    """Selective + mid-TR grid aimed at ~12% ALL DD (not the high-TR lock)."""
    # (thr_short, thr_30, dsp, max_n, cd) — selective / mid-TR around ~12% DD
    entry_seeds = [
        (0.60, 0.70, 0.05, 2, 15),  # lock ref
        (0.60, 0.70, 0.10, 1, 30),
        (0.65, 0.70, 0.20, 2, 15),
        (0.65, 0.70, 0.25, 2, 60),
        (0.65, 0.75, 0.15, 2, 15),
        (0.65, 0.75, 0.20, 2, 15),
        (0.65, 0.75, 0.20, 1, 15),
        (0.65, 0.75, 0.20, 2, 30),
        (0.65, 0.75, 0.25, 2, 15),
        (0.65, 0.75, 0.25, 2, 60),
        (0.68, 0.75, 0.15, 2, 15),
        (0.68, 0.75, 0.20, 2, 15),
        (0.68, 0.75, 0.20, 1, 15),
        (0.70, 0.75, 0.10, 2, 15),
        (0.70, 0.75, 0.15, 2, 15),
        (0.70, 0.75, 0.15, 1, 30),
        (0.70, 0.75, 0.20, 1, 15),
        (0.70, 0.80, 0.15, 1, 15),
        (0.75, 0.80, 0.15, 1, 15),
    ]
    # lean path grid (TP/rev) — enough to hit ~12% DD without 300+ screens
    path_seeds = [
        (4.0, 0.03),
        (5.0, 0.03),
        (5.0, 0.05),
        (6.0, 0.03),
        (6.0, 0.05),
        (6.0, 0.10),
        (8.0, 0.10),
    ]

    cfgs: list[dict] = []
    seen: set[tuple] = set()
    for ts, t30, fd, mx, cd in entry_seeds:
        for tp, rev in path_seeds:
            c = {
                "thr": {"10m": ts, "15m": ts, "20m": ts, "30m": t30},
                "force_dsp": fd,
                "max_entries": mx,
                "cooldown": cd,
                "tp": tp,
                "rev": rev,
            }
            k = cfg_key(c)
            if k in seen:
                continue
            seen.add(k)
            cfgs.append(c)
    return cfgs


def main() -> None:
    t0 = perf_counter()
    print("Loading scored preds:", F.SCORED_PATH, flush=True)
    scored = pd.read_parquet(F.SCORED_PATH)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= F.BT_END].copy()
    print(
        f"rows={len(scored):,}  {scored['TradeDate'].min().date()} -> {scored['TradeDate'].max().date()}",
        flush=True,
    )

    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    seen_days = set(days.loc[is_seen])
    unseen_days = set(days.loc[is_unseen])
    fwd_days = set(days.loc[is_fwd])
    all_days = set(days)
    print(f"days seen={len(seen_days)} unseen={len(unseen_days)} fwd={len(fwd_days)}", flush=True)

    print("Building day packs...", flush=True)
    day_packs = F.build_day_packs(scored)
    del scored
    gc.collect()
    print(f"packs={len(day_packs)}", flush=True)

    common = dict(
        day_packs=day_packs,
        all_days=all_days,
        seen_days=seen_days,
        unseen_days=unseen_days,
        fwd_days=fwd_days,
    )

    print("\n=== BASELINE TUNED (reference, MDD~-34%) ===", flush=True)
    print(
        f"ALL={BASE_TUNED['all_sum']:.1f} dd={BASE_TUNED['all_dd']:.1f} tr={BASE_TUNED['all_tr']:.3f} | "
        f"un={BASE_TUNED['unseen_sum']:.1f} fwd={BASE_TUNED['fwd_sum']:.1f}",
        flush=True,
    )

    cfgs = build_configs()
    print(f"\nStage A 5m screen: {len(cfgs)} configs", flush=True)

    rows_a: list[dict] = []
    for i, c in enumerate(cfgs):
        t1 = perf_counter()
        if i % 10 == 0:
            F._LEG_CACHE.clear()
            gc.collect()
        rec = eval_rich(
            **common,
            thr=c["thr"],
            force_dsp=c["force_dsp"],
            max_entries=c["max_entries"],
            cooldown=c["cooldown"],
            use_tape=True,
            tp=c["tp"],
            rev=c["rev"],
            clock_times=F.CLOCK_TIMES_5M,
        )
        rec["score"] = joint_score(rec["all_sum"], rec["unseen_sum"], rec["fwd_sum"])
        rec["abs_all_dd"] = abs(float(rec["all_dd"])) if np.isfinite(rec["all_dd"]) else np.nan
        rec["dd_prox"] = dd_proximity(rec["all_dd"]) if np.isfinite(rec["all_dd"]) else -999.0
        rec["band_hard"] = bool(
            in_band(rec["all_dd"], DD_LO, DD_HI)
            and rec["year_ok"]
            and rec["unseen_sum"] > 0
            and rec["fwd_sum"] > 0
        )
        rec["band_soft"] = bool(
            in_band(rec["all_dd"], DD_SOFT_LO, DD_SOFT_HI)
            and rec["year_ok"]
            and rec["unseen_sum"] > 0
            and rec["fwd_sum"] > 0
        )
        rows_a.append(rec)
        print(
            f"  A[{i+1}/{len(cfgs)}] thr15={c['thr']['15m']} thr30={c['thr']['30m']} "
            f"dsp={c['force_dsp']} n={c['max_entries']} cd={c['cooldown']} "
            f"tp={c['tp']} rev={c['rev']} | ALL={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} "
            f"un={rec['unseen_sum']:.1f} fwd={rec['fwd_sum']:.1f} tr={rec['all_tr']:.3f} "
            f"score={rec['score']:.1f} hard={int(rec['band_hard'])} soft={int(rec['band_soft'])} "
            f"({perf_counter()-t1:.1f}s)",
            flush=True,
        )
        if (i + 1) % 15 == 0:
            pd.DataFrame(rows_a).to_csv(OUT / "stageA_5m_screen.csv", index=False)

    df_a = pd.DataFrame(rows_a)
    df_a.to_csv(OUT / "stageA_5m_screen.csv", index=False)
    print(
        f"\nStage A hard_band={int(df_a['band_hard'].sum())} soft_band={int(df_a['band_soft'].sum())} "
        f"year_ok={int(df_a['year_ok'].sum())}",
        flush=True,
    )

    # promote for 1m refine
    hard = df_a.loc[df_a["band_hard"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )
    soft = df_a.loc[df_a["band_soft"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )
    # also top by score among year_ok+pos splits regardless of DD (might land near 12 at 1m)
    alt = df_a.loc[
        (df_a["year_ok"]) & (df_a["unseen_sum"] > 0) & (df_a["fwd_sum"] > 0)
    ].sort_values(["score", "abs_all_dd"], ascending=[False, True])

    refine = pd.concat(
        [hard.head(10), soft.head(8), alt.head(6), df_a.head(1)],
        ignore_index=True,
    )
    # always include lock + prior min-mdd style
    extras = pd.DataFrame(
        [
            BASE_TUNED,
            {
                "thr_10m": 0.70,
                "thr_15m": 0.70,
                "thr_20m": 0.70,
                "thr_30m": 0.75,
                "force_dsp": 0.10,
                "max_entries": 2,
                "cooldown": 15,
                "tp": 8.0,
                "rev": 0.10,
            },
            {
                "thr_10m": 0.65,
                "thr_15m": 0.65,
                "thr_20m": 0.65,
                "thr_30m": 0.75,
                "force_dsp": 0.20,
                "max_entries": 2,
                "cooldown": 15,
                "tp": 6.0,
                "rev": 0.03,
            },
            {
                "thr_10m": 0.65,
                "thr_15m": 0.65,
                "thr_20m": 0.65,
                "thr_30m": 0.70,
                "force_dsp": 0.25,
                "max_entries": 2,
                "cooldown": 60,
                "tp": 5.0,
                "rev": 0.03,
            },
        ]
    )
    subset_cols = [
        "thr_10m",
        "thr_15m",
        "thr_20m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
    ]
    refine = (
        pd.concat([refine[subset_cols], extras[subset_cols]], ignore_index=True)
        .drop_duplicates(subset=subset_cols)
        .reset_index(drop=True)
    )
    print(f"\nStage B 1m refine: {len(refine)} configs", flush=True)
    print("Stage A hard-band top:", flush=True)
    show = [
        "abs_all_dd",
        "all_dd",
        "all_sum",
        "unseen_sum",
        "fwd_sum",
        "score",
        "all_tr",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
    ]
    if len(hard):
        print(hard[show].head(10).to_string(index=False), flush=True)
    else:
        print("(none in hard band @5m)", flush=True)
        print("soft-band top:", flush=True)
        print(soft[show].head(10).to_string(index=False) if len(soft) else "(none)", flush=True)

    rows_b: list[dict] = []
    for i, erow in refine.iterrows():
        thr = {
            "10m": float(erow["thr_10m"]),
            "15m": float(erow["thr_15m"]),
            "20m": float(erow["thr_20m"]),
            "30m": float(erow["thr_30m"]),
        }
        fd = None if pd.isna(erow["force_dsp"]) else float(erow["force_dsp"])
        F._LEG_CACHE.clear()
        gc.collect()
        t1 = perf_counter()
        rec = eval_rich(
            **common,
            thr=thr,
            force_dsp=fd,
            max_entries=int(erow["max_entries"]),
            cooldown=int(erow["cooldown"]),
            use_tape=True,
            tp=float(erow["tp"]),
            rev=float(erow["rev"]),
            clock_times=F.CLOCK_TIMES_1M,
        )
        rec["score"] = joint_score(rec["all_sum"], rec["unseen_sum"], rec["fwd_sum"])
        rec["abs_all_dd"] = abs(float(rec["all_dd"])) if np.isfinite(rec["all_dd"]) else np.nan
        rec["dd_prox"] = dd_proximity(rec["all_dd"]) if np.isfinite(rec["all_dd"]) else -999.0
        rec["band_hard"] = bool(
            in_band(rec["all_dd"], DD_LO, DD_HI)
            and rec["year_ok"]
            and rec["unseen_sum"] > 0
            and rec["fwd_sum"] > 0
        )
        rec["band_soft"] = bool(
            in_band(rec["all_dd"], DD_SOFT_LO, DD_SOFT_HI)
            and rec["year_ok"]
            and rec["unseen_sum"] > 0
            and rec["fwd_sum"] > 0
        )
        rows_b.append(rec)
        print(
            f"  B[{len(rows_b)}/{len(refine)}] thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
            f"n={int(erow['max_entries'])} cd={int(erow['cooldown'])} "
            f"tp={float(erow['tp'])} rev={float(erow['rev'])} | "
            f"ALL={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} "
            f"un={rec['unseen_sum']:.1f} fwd={rec['fwd_sum']:.1f} tr={rec['all_tr']:.3f} "
            f"score={rec['score']:.1f} hard={int(rec['band_hard'])} "
            f"years=[{rec['y2022']:.0f},{rec['y2023']:.0f},{rec['y2024']:.0f},{rec['y2025']:.0f},{rec['y2026']:.0f}] "
            f"({perf_counter()-t1:.1f}s)",
            flush=True,
        )
        pd.DataFrame(rows_b).to_csv(OUT / "stageB_1m_refine.csv", index=False)

    df_b = pd.DataFrame(rows_b)
    df_b.to_csv(OUT / "stageB_1m_refine.csv", index=False)

    hard_b = df_b.loc[df_b["band_hard"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )
    soft_b = df_b.loc[df_b["band_soft"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )

    if len(hard_b):
        best = hard_b.iloc[0].to_dict()
        pick = "hard_band_max_score"
    elif len(soft_b):
        best = soft_b.iloc[0].to_dict()
        pick = "soft_band_max_score"
    else:
        # fallback: year_ok + pos unseen/fwd, minimize | |dd|-12 | then max score
        fb = df_b.loc[
            (df_b["year_ok"]) & (df_b["unseen_sum"] > 0) & (df_b["fwd_sum"] > 0)
        ].copy()
        if fb.empty:
            fb = df_b.copy()
        fb = fb.sort_values(["dd_prox", "score"], ascending=[False, False])
        best = fb.iloc[0].to_dict()
        pick = "nearest_12_fallback"

    cols = [
        "abs_all_dd",
        "all_dd",
        "all_sum",
        "unseen_sum",
        "fwd_sum",
        "score",
        "all_tr",
        "all_n",
        "seen_dd",
        "unseen_dd",
        "fwd_dd",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
        "y2022",
        "y2023",
        "y2024",
        "y2025",
        "y2026",
        "band_hard",
        "band_soft",
    ]
    print("\n=== Stage B hard-band ===", flush=True)
    print(hard_b[cols].head(12).to_string(index=False) if len(hard_b) else "(none)", flush=True)
    print("\n=== Stage B soft-band top ===", flush=True)
    print(soft_b[cols].head(12).to_string(index=False) if len(soft_b) else "(none)", flush=True)

    print(f"\n=== BEST ({pick}) ===", flush=True)
    for k in cols:
        print(f"  {k}: {best.get(k)}", flush=True)

    payload = {
        "experiment": "mdd12_maxret",
        "pick": pick,
        "dd_hard_band": [DD_LO, DD_HI],
        "dd_soft_band": [DD_SOFT_LO, DD_SOFT_HI],
        "dd_target": DD_TARGET,
        "score_rule": "0.40*all + 0.30*unseen + 0.30*fwd",
        "baseline_tuned": BASE_TUNED,
        "best": best,
        "n_stageA": len(df_a),
        "n_stageB": len(df_b),
        "n_hard_A": int(df_a["band_hard"].sum()),
        "n_soft_A": int(df_a["band_soft"].sum()),
        "n_hard_B": int(df_b["band_hard"].sum()),
        "n_soft_B": int(df_b["band_soft"].sum()),
        "top_hard_B": hard_b[cols].head(10).to_dict(orient="records") if len(hard_b) else [],
        "top_soft_B": soft_b[cols].head(10).to_dict(orient="records") if len(soft_b) else [],
        "notes": [
            "Constraint: ALL max_dd around 12% (hard 10-14, soft 8-16).",
            "Maximize joint ALL/unseen/fwd; all calendar years >0.",
            "Trade rate free via thr/dsp/max_n/cd.",
            "Notebook untouched.",
        ],
        "elapsed_sec": float(perf_counter() - t0),
    }
    (OUT / "best_mdd12_maxret.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("Wrote", OUT / "best_mdd12_maxret.json", flush=True)
    print(f"Done in {perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
