"""Focused 1m refine: MDD≈12% then max ALL/unseen/fwd. No notebook edits.

Shortlists candidates from prior 15m/5m MDD screens near |all_dd|≈12%,
plus a few hand variants (trade-rate / thr / dsp / path). Evaluates at 1m.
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
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backtest"))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402
from _explore_min_mdd_seen_only_tuned import eval_rich  # noqa: E402

REPO = F.REPO_DIR
ROOT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
)
PRIOR = ROOT / "explore_min_mdd_seen_only" / "stageB_path_screen_5m.csv"
OUT = ROOT / "explore_mdd12_maxret"
OUT.mkdir(parents=True, exist_ok=True)

DD_LO, DD_HI = 10.0, 14.0
DD_SOFT_LO, DD_SOFT_HI = 8.0, 16.0
DD_TARGET = 12.0

BASE_TUNED = {
    "all_sum": 531.55,
    "all_dd": -33.99,
    "unseen_sum": 45.31,
    "fwd_sum": 66.25,
    "all_tr": 0.345,
    "note": "notebook lock",
}


def joint_score(a: float, u: float, f: float) -> float:
    return 0.40 * float(a) + 0.30 * float(u) + 0.30 * float(f)


def dd_prox(all_dd: float) -> float:
    return -abs(abs(float(all_dd)) - DD_TARGET)


def in_band(all_dd: float, lo: float, hi: float) -> bool:
    return lo <= abs(float(all_dd)) <= hi


SUBSET = [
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


def main() -> None:
    t0 = perf_counter()
    print("Loading scored preds:", F.SCORED_PATH, flush=True)
    scored = pd.read_parquet(F.SCORED_PATH)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= F.BT_END].copy()
    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    common = dict(
        day_packs=F.build_day_packs(scored),
        all_days=set(days),
        seen_days=set(days.loc[is_seen]),
        unseen_days=set(days.loc[is_unseen]),
        fwd_days=set(days.loc[is_fwd]),
    )
    del scored
    gc.collect()
    print(f"packs={len(common['day_packs'])}", flush=True)

    prior = pd.read_csv(PRIOR)
    prior["abs_all_dd"] = prior["all_dd"].abs()
    prior["score"] = [
        joint_score(a, u, f)
        for a, u, f in zip(prior["all_sum"], prior["unseen_sum"], prior["fwd_sum"])
    ]
    near = prior.loc[
        (prior["abs_all_dd"] >= DD_SOFT_LO)
        & (prior["abs_all_dd"] <= DD_SOFT_HI)
        & (prior["year_ok"])
        & (prior["unseen_sum"] > 0)
        & (prior["fwd_sum"] > 0)
    ].sort_values(["score", "abs_all_dd"], ascending=[False, True])

    # also top joint score with all_dd not worse than -18 (might tighten at 1m)
    mid = prior.loc[
        (prior["abs_all_dd"] <= 18)
        & (prior["year_ok"])
        & (prior["unseen_sum"] > 0)
        & (prior["fwd_sum"] > 0)
        & (prior["all_sum"] > 80)
    ].sort_values("score", ascending=False)

    extras = pd.DataFrame(
        [
            # lock
            {"thr_10m": 0.60, "thr_15m": 0.60, "thr_20m": 0.60, "thr_30m": 0.70,
             "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
            # prior min-mdd 1m
            {"thr_10m": 0.70, "thr_15m": 0.70, "thr_20m": 0.70, "thr_30m": 0.75,
             "force_dsp": 0.10, "max_entries": 2, "cooldown": 15, "tp": 8.0, "rev": 0.10},
            # near-12 from prior screen (top ALL)
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.70,
             "force_dsp": 0.25, "max_entries": 2, "cooldown": 60, "tp": 5.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.70,
             "force_dsp": 0.25, "max_entries": 2, "cooldown": 60, "tp": 4.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.75,
             "force_dsp": 0.20, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.75,
             "force_dsp": 0.25, "max_entries": 2, "cooldown": 60, "tp": 4.0, "rev": 0.10},
            # TR variants around those
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.75,
             "force_dsp": 0.20, "max_entries": 1, "cooldown": 15, "tp": 6.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.75,
             "force_dsp": 0.20, "max_entries": 2, "cooldown": 30, "tp": 5.0, "rev": 0.05},
            {"thr_10m": 0.68, "thr_15m": 0.68, "thr_20m": 0.68, "thr_30m": 0.75,
             "force_dsp": 0.20, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
            {"thr_10m": 0.68, "thr_15m": 0.68, "thr_20m": 0.68, "thr_30m": 0.75,
             "force_dsp": 0.15, "max_entries": 2, "cooldown": 15, "tp": 5.0, "rev": 0.03},
            {"thr_10m": 0.70, "thr_15m": 0.70, "thr_20m": 0.70, "thr_30m": 0.75,
             "force_dsp": 0.15, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
            {"thr_10m": 0.70, "thr_15m": 0.70, "thr_20m": 0.70, "thr_30m": 0.75,
             "force_dsp": 0.15, "max_entries": 1, "cooldown": 15, "tp": 8.0, "rev": 0.10},
            {"thr_10m": 0.62, "thr_15m": 0.62, "thr_20m": 0.62, "thr_30m": 0.72,
             "force_dsp": 0.20, "max_entries": 2, "cooldown": 15, "tp": 5.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.70,
             "force_dsp": 0.20, "max_entries": 2, "cooldown": 30, "tp": 5.0, "rev": 0.03},
            {"thr_10m": 0.65, "thr_15m": 0.65, "thr_20m": 0.65, "thr_30m": 0.75,
             "force_dsp": 0.18, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
            {"thr_10m": 0.72, "thr_15m": 0.72, "thr_20m": 0.72, "thr_30m": 0.78,
             "force_dsp": 0.12, "max_entries": 2, "cooldown": 15, "tp": 8.0, "rev": 0.08},
        ]
    )

    refine = (
        pd.concat(
            [near[SUBSET].head(8), mid[SUBSET].head(6), extras[SUBSET]],
            ignore_index=True,
        )
        .drop_duplicates(subset=SUBSET)
        .reset_index(drop=True)
    )
    print(f"1m refine n={len(refine)} (prior near={len(near)} mid={len(mid)})", flush=True)
    print(refine.to_string(index=False), flush=True)

    rows: list[dict] = []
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
        rec["dd_prox"] = dd_prox(rec["all_dd"]) if np.isfinite(rec["all_dd"]) else -999.0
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
        rows.append(rec)
        print(
            f"  [{len(rows)}/{len(refine)}] thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
            f"n={int(erow['max_entries'])} cd={int(erow['cooldown'])} "
            f"tp={float(erow['tp'])} rev={float(erow['rev'])} | "
            f"ALL={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} "
            f"un={rec['unseen_sum']:.1f} fwd={rec['fwd_sum']:.1f} tr={rec['all_tr']:.3f} "
            f"score={rec['score']:.1f} hard={int(rec['band_hard'])} soft={int(rec['band_soft'])} "
            f"years=[{rec['y2022']:.0f},{rec['y2023']:.0f},{rec['y2024']:.0f},{rec['y2025']:.0f},{rec['y2026']:.0f}] "
            f"({perf_counter()-t1:.0f}s)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(OUT / "stageB_1m_refine.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stageB_1m_refine.csv", index=False)

    hard = df.loc[df["band_hard"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )
    soft = df.loc[df["band_soft"]].sort_values(
        ["score", "dd_prox", "all_sum"], ascending=[False, False, False]
    )
    if len(hard):
        best, pick = hard.iloc[0].to_dict(), "hard_band_max_score"
    elif len(soft):
        best, pick = soft.iloc[0].to_dict(), "soft_band_max_score"
    else:
        fb = df.loc[(df["year_ok"]) & (df["unseen_sum"] > 0) & (df["fwd_sum"] > 0)].copy()
        if fb.empty:
            fb = df.copy()
        fb = fb.sort_values(["dd_prox", "score"], ascending=[False, False])
        best, pick = fb.iloc[0].to_dict(), "nearest_12_fallback"

    cols = [
        "abs_all_dd", "all_dd", "all_sum", "unseen_sum", "fwd_sum", "score",
        "all_tr", "all_n", "seen_dd", "unseen_dd", "fwd_dd",
        "thr_15m", "thr_30m", "force_dsp", "max_entries", "cooldown", "tp", "rev",
        "y2022", "y2023", "y2024", "y2025", "y2026", "band_hard", "band_soft",
    ]
    print("\n=== HARD band (10-14% |DD|) ===", flush=True)
    print(hard[cols].head(12).to_string(index=False) if len(hard) else "(none)", flush=True)
    print("\n=== SOFT band (8-16%) ===", flush=True)
    print(soft[cols].head(12).to_string(index=False) if len(soft) else "(none)", flush=True)
    print(f"\n=== BEST ({pick}) ===", flush=True)
    for k in cols:
        print(f"  {k}: {best.get(k)}", flush=True)

    payload = {
        "experiment": "mdd12_maxret_1m_focus",
        "pick": pick,
        "dd_hard_band": [DD_LO, DD_HI],
        "dd_soft_band": [DD_SOFT_LO, DD_SOFT_HI],
        "dd_target": DD_TARGET,
        "score_rule": "0.40*all + 0.30*unseen + 0.30*fwd",
        "baseline_tuned": BASE_TUNED,
        "best": best,
        "n_refine": len(df),
        "n_hard": int(df["band_hard"].sum()),
        "n_soft": int(df["band_soft"].sum()),
        "top_hard": hard[cols].head(10).to_dict(orient="records") if len(hard) else [],
        "top_soft": soft[cols].head(10).to_dict(orient="records") if len(soft) else [],
        "notes": [
            "1m refine on ~12% DD shortlist from prior screens + TR/path variants.",
            "Maximize ALL/unseen/fwd given MDD≈12%; years>0.",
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
