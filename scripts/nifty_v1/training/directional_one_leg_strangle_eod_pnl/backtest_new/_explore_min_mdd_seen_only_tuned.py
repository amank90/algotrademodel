"""Minimize max drawdown for tuned AND-gate; select on SEEN only. No notebook edits.

Lean grid (path TP/rev @ 5m screen → 1m refine). Selection = max seen_dd among
seen_sum>0 & all seen-years>0. Report gates: all years>0, unseen>0, fwd2026>0,
Aug2026>0 (Sep–Nov 2026 not in data).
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
sys.path.insert(0, str(HERE.parent / "backtest"))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402

REPO = F.REPO_DIR
OUT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "explore_min_mdd_seen_only"
)
OUT.mkdir(parents=True, exist_ok=True)

BASE_TUNED = {
    "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
    "force_dsp": 0.05,
    "max_entries": 2,
    "cooldown": 15,
    "tp": 6.0,
    "rev": 0.05,
}


def split_of(td: pd.Timestamp) -> str:
    y, m = int(td.year), int(td.month)
    if y >= 2026:
        return "fwd2026"
    if (y, m) in F.UNSEEN_MONTHS:
        return "unseen"
    return "seen"


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    return float((eq - eq.cummax()).min())


def summarize_taken(taken: pd.DataFrame, n_session: int) -> dict:
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce") if len(taken) else pd.Series(dtype=float)
    return {
        "n_session": int(n_session),
        "n": int(len(taken)),
        "trade_rate": float(len(taken) / max(n_session, 1)),
        "sum_ret": float(ret.sum()) if len(taken) else 0.0,
        "max_dd": max_dd(ret) if len(taken) else float("nan"),
        "winrate": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean())
        if len(taken)
        else float("nan"),
    }


def eval_rich(
    day_packs: dict,
    *,
    thr: dict[str, float],
    force_dsp: float | None,
    max_entries: int,
    cooldown: int,
    use_tape: bool,
    tp: float | None,
    rev: float | None,
    all_days: set,
    seen_days: set,
    unseen_days: set,
    fwd_days: set,
    clock_times: list,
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
        clock_times=clock_times,
    )
    log = log.copy()
    log["TradeDate"] = pd.to_datetime(log["TradeDate"]).dt.normalize()
    log["year"] = log["TradeDate"].dt.year
    log["month"] = log["TradeDate"].dt.month
    log["split"] = log["TradeDate"].map(split_of)
    taken = log.dropna(subset=["entry_clock"]).copy()

    parts = {}
    for name, dset in (
        ("all", all_days),
        ("seen", seen_days),
        ("unseen", unseen_days),
        ("fwd2026", fwd_days),
    ):
        sub = taken.loc[taken["TradeDate"].isin(dset)]
        parts[name] = summarize_taken(sub, len(dset))

    year_sums: dict[int, float] = {}
    year_ok = True
    for y, g in taken.groupby("year"):
        s = float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum())
        year_sums[int(y)] = s
        if s <= 0:
            year_ok = False

    seen_year_ok = True
    seen_year_sums: dict[int, float] = {}
    for y in (2022, 2023, 2024, 2025):
        g = taken.loc[(taken["year"] == y) & (taken["split"] == "seen")]
        s = float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum()) if len(g) else 0.0
        seen_year_sums[y] = s
        if s <= 0:
            seen_year_ok = False

    aug = taken.loc[(taken["year"] == 2026) & (taken["month"] == 8)]
    aug_sum = float(pd.to_numeric(aug["exit_return_pct"], errors="coerce").sum()) if len(aug) else 0.0

    seen, unseen, fwd, tot = parts["seen"], parts["unseen"], parts["fwd2026"], parts["all"]
    sel_ok = bool(seen["sum_ret"] > 0 and seen_year_ok and seen["n"] >= 25)
    report_ok = bool(year_ok and unseen["sum_ret"] > 0 and fwd["sum_ret"] > 0 and aug_sum > 0)

    return {
        "thr_10m": thr["10m"],
        "thr_15m": thr["15m"],
        "thr_20m": thr["20m"],
        "thr_30m": thr["30m"],
        "force_dsp": force_dsp,
        "max_entries": max_entries,
        "cooldown": cooldown,
        "tp": tp,
        "rev": rev,
        "use_tape": use_tape,
        "sel_ok": sel_ok,
        "report_ok": report_ok,
        "year_ok": year_ok,
        "seen_year_ok": seen_year_ok,
        "seen_sum": seen["sum_ret"],
        "seen_dd": seen["max_dd"],
        "seen_n": seen["n"],
        "seen_tr": seen["trade_rate"],
        "unseen_sum": unseen["sum_ret"],
        "unseen_dd": unseen["max_dd"],
        "unseen_n": unseen["n"],
        "fwd_sum": fwd["sum_ret"],
        "fwd_dd": fwd["max_dd"],
        "fwd_n": fwd["n"],
        "all_sum": tot["sum_ret"],
        "all_dd": tot["max_dd"],
        "all_n": tot["n"],
        "all_tr": tot["trade_rate"],
        "aug2026_sum": aug_sum,
        "aug2026_n": int(len(aug)),
        "y2022": year_sums.get(2022, 0.0),
        "y2023": year_sums.get(2023, 0.0),
        "y2024": year_sums.get(2024, 0.0),
        "y2025": year_sums.get(2025, 0.0),
        "y2026": year_sums.get(2026, 0.0),
        "seen_y2022": seen_year_sums.get(2022, 0.0),
        "seen_y2023": seen_year_sums.get(2023, 0.0),
        "seen_y2024": seen_year_sums.get(2024, 0.0),
        "seen_y2025": seen_year_sums.get(2025, 0.0),
    }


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
    print("NOTE: 2026 ends Aug in book; Sep–Nov not available.", flush=True)

    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    seen_days, unseen_days, fwd_days = set(days.loc[is_seen]), set(days.loc[is_unseen]), set(days.loc[is_fwd])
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

    # Skip slow 1m baseline up-front; use known notebook lock metrics as reference.
    # Full 1m baseline is re-evaluated in Stage C refine list.
    base = {
        "all_sum": 531.5458989386516,
        "all_dd": -33.99165462037689,
        "all_tr": 0.34494773519163763,
        "seen_sum": 419.98697567780846,
        "seen_dd": -42.57942711141794,
        "unseen_sum": 45.30674224222656,
        "fwd_sum": 66.2521810186166,
        "aug2026_sum": -0.5,  # from prior 1m run in this explore
        "report_ok": False,
        "note": "reference from tuned notebook lock / prior eval",
    }
    print("\n=== BASELINE TUNED (reference) ===", flush=True)
    print(
        f"ALL sum={base['all_sum']:.1f} dd={base['all_dd']:.1f} tr={base['all_tr']:.3f} | "
        f"seen_dd={base['seen_dd']:.1f} seen={base['seen_sum']:.1f} | "
        f"un={base['unseen_sum']:.1f} fwd={base['fwd_sum']:.1f}",
        flush=True,
    )

    # Coarse 15m clocks for fast screen (still lag-1 signals)
    from datetime import time as dt_time

    CLOCK_TIMES_15M = [
        t.time()
        for t in pd.date_range("1990-01-01 09:46:00", "1990-01-01 14:00:00", freq="15min")
    ]

    # Focused entry × path (~36 screens @ 15m, then ~8 @ 1m)
    entry_seeds = [
        (0.60, 0.70, 0.05, 2, 15),  # tuned baseline
        (0.60, 0.70, 0.05, 1, 15),
        (0.60, 0.70, 0.10, 2, 15),
        (0.60, 0.70, 0.10, 1, 30),
        (0.60, 0.70, 0.15, 1, 15),
        (0.65, 0.75, 0.10, 2, 15),
        (0.65, 0.75, 0.15, 1, 15),
        (0.65, 0.75, 0.15, 2, 30),
        (0.70, 0.75, 0.10, 2, 15),
        (0.70, 0.75, 0.15, 1, 30),
        (0.70, 0.80, 0.15, 1, 15),
        (0.75, 0.80, 0.15, 1, 15),
    ]
    path_seeds = [(5.0, 0.05), (6.0, 0.05), (6.0, 0.10), (8.0, 0.10)]

    cfgs = []
    for ts, t30, fd, mx, cd in entry_seeds:
        for tp, rev in path_seeds:
            cfgs.append(
                {
                    "thr": {"10m": ts, "15m": ts, "20m": ts, "30m": t30},
                    "force_dsp": fd,
                    "max_entries": mx,
                    "cooldown": cd,
                    "tp": tp,
                    "rev": rev,
                }
            )
    # dedupe
    seen_k = set()
    uniq = []
    for c in cfgs:
        k = (
            tuple(sorted(c["thr"].items())),
            c["force_dsp"],
            c["max_entries"],
            c["cooldown"],
            c["tp"],
            c["rev"],
        )
        if k in seen_k:
            continue
        seen_k.add(k)
        uniq.append(c)
    cfgs = uniq
    print(f"\nStage B15 path screen: {len(cfgs)} configs @ 15m clocks", flush=True)

    rows_b5 = []
    for i, c in enumerate(cfgs):
        t1 = perf_counter()
        if i % 8 == 0:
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
            clock_times=CLOCK_TIMES_15M,
        )
        rows_b5.append(rec)
        print(
            f"  B15[{i+1}/{len(cfgs)}] thr15={c['thr']['15m']} thr30={c['thr']['30m']} "
            f"dsp={c['force_dsp']} max={c['max_entries']} cd={c['cooldown']} "
            f"tp={c['tp']} rev={c['rev']} | seen_dd={rec['seen_dd']:.1f} "
            f"seen={rec['seen_sum']:.1f} un={rec['unseen_sum']:.1f} fwd={rec['fwd_sum']:.1f} "
            f"aug={rec['aug2026_sum']:.1f} tr={rec['all_tr']:.3f} "
            f"sel={int(rec['sel_ok'])} rep={int(rec['report_ok'])} ({perf_counter()-t1:.1f}s)",
            flush=True,
        )
        if (i + 1) % 10 == 0:
            pd.DataFrame(rows_b5).to_csv(OUT / "stageB_path_screen_5m.csv", index=False)

    df_b5 = pd.DataFrame(rows_b5)
    df_b5.to_csv(OUT / "stageB_path_screen_5m.csv", index=False)

    cand5 = df_b5.loc[df_b5["sel_ok"]].copy()
    if cand5.empty:
        cand5 = df_b5.loc[df_b5["seen_sum"] > 0].copy()
    cand5 = cand5.sort_values(["seen_dd", "seen_sum", "seen_tr"], ascending=[False, False, True])
    print(f"\nB5 sel_ok={int(df_b5['sel_ok'].sum())} report_ok={int(df_b5['report_ok'].sum())}", flush=True)
    cols = [
        "seen_dd",
        "all_dd",
        "seen_sum",
        "unseen_sum",
        "fwd_sum",
        "aug2026_sum",
        "all_tr",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
        "report_ok",
    ]
    print(cand5[cols].head(12).to_string(index=False), flush=True)

    # refine: top by seen_dd + any report_ok + baseline
    refine = cand5.head(8)
    rep5 = df_b5.loc[df_b5["report_ok"]].sort_values("seen_dd", ascending=False).head(4)
    base_df = pd.DataFrame(
        [
            {
                "thr_10m": 0.60,
                "thr_15m": 0.60,
                "thr_20m": 0.60,
                "thr_30m": 0.70,
                "force_dsp": 0.05,
                "max_entries": 2,
                "cooldown": 15,
                "tp": 6.0,
                "rev": 0.05,
            }
        ]
    )
    refine = (
        pd.concat([base_df, refine, rep5], ignore_index=True)
        .drop_duplicates(
            subset=[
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
        )
        .reset_index(drop=True)
    )

    print(f"\nStage C 1m refine: {len(refine)}", flush=True)
    rows_c = []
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
        rows_c.append(rec)
        print(
            f"  C[{len(rows_c)}/{len(refine)}] thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
            f"max={int(erow['max_entries'])} cd={int(erow['cooldown'])} tp={float(erow['tp'])} "
            f"rev={float(erow['rev'])} | seen_dd={rec['seen_dd']:.1f} all_dd={rec['all_dd']:.1f} "
            f"seen={rec['seen_sum']:.1f} un={rec['unseen_sum']:.1f} fwd={rec['fwd_sum']:.1f} "
            f"aug={rec['aug2026_sum']:.1f} tr={rec['all_tr']:.3f} "
            f"sel={int(rec['sel_ok'])} rep={int(rec['report_ok'])} "
            f"years=[{rec['y2022']:.0f},{rec['y2023']:.0f},{rec['y2024']:.0f},{rec['y2025']:.0f},{rec['y2026']:.0f}] "
            f"({perf_counter()-t1:.1f}s)",
            flush=True,
        )
        pd.DataFrame(rows_c).to_csv(OUT / "stageC_path_1m.csv", index=False)

    df_c = pd.DataFrame(rows_c)
    df_c.to_csv(OUT / "stageC_path_1m.csv", index=False)

    cand = df_c.loc[df_c["sel_ok"]].copy()
    if cand.empty:
        cand = df_c.loc[df_c["seen_sum"] > 0].copy()
    cand = cand.sort_values(["seen_dd", "seen_sum", "seen_tr"], ascending=[False, False, True])
    best_seen = cand.iloc[0].to_dict() if len(cand) else base

    pass_rep = cand.loc[cand["report_ok"]] if len(cand) else cand
    best_report = (
        pass_rep.sort_values(["seen_dd", "all_dd"], ascending=[False, False]).iloc[0].to_dict()
        if len(pass_rep)
        else None
    )

    print("\n=== TOP 1m by seen_dd ===", flush=True)
    print(cand[cols + ["y2022", "y2023", "y2024", "y2025", "y2026"]].head(10).to_string(index=False), flush=True)

    print("\n=== BEST SEEN-MDD ===", flush=True)
    for k in cols + ["y2022", "y2023", "y2024", "y2025", "y2026", "sel_ok", "report_ok"]:
        print(f"  {k}: {best_seen.get(k)}", flush=True)
    print(
        f"  delta seen_dd {base['seen_dd']:.2f} -> {best_seen.get('seen_dd')} | "
        f"all_dd {base['all_dd']:.2f} -> {best_seen.get('all_dd')}",
        flush=True,
    )

    if best_report is not None:
        print("\n=== BEST report_ok ===", flush=True)
        for k in cols + ["y2022", "y2023", "y2024", "y2025", "y2026"]:
            print(f"  {k}: {best_report.get(k)}", flush=True)
    else:
        print("\nNo 1m config passed full report gates.", flush=True)

    payload = {
        "baseline_tuned": base,
        "best_seen_mdd": best_seen,
        "best_report_ok": best_report,
        "n_b5": len(df_b5),
        "n_c": len(df_c),
        "n_report_ok_b5": int(df_b5["report_ok"].sum()),
        "n_report_ok_1m": int(df_c["report_ok"].sum()) if len(df_c) else 0,
        "notes": [
            "Selection on SEEN only (seen years >0, max seen_dd).",
            "Unseen/fwd/year totals/Aug2026 are report filters.",
            "2026 book ends August; Sep–Nov unavailable.",
            "Notebook untouched.",
        ],
        "elapsed_sec": float(perf_counter() - t0),
    }
    (OUT / "best_min_mdd_seen_only.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("Wrote", OUT / "best_min_mdd_seen_only.json", flush=True)
    print(f"Done in {perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
