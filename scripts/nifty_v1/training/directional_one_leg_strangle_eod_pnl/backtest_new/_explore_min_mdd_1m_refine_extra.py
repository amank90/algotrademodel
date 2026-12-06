"""1m refine of low-MDD candidates from 15m screen. Notebook untouched."""
from __future__ import annotations

import gc
import json
import sys
from pathlib import Path
from time import perf_counter

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backtest"))
sys.path.insert(0, str(HERE))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402
from _explore_min_mdd_seen_only_tuned import OUT, eval_rich  # noqa: E402


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    b5 = pd.read_csv(OUT / "stageB_path_screen_5m.csv")
    pos = b5.loc[b5["seen_sum"] > 0].sort_values("seen_dd", ascending=False)
    pick = pos.head(6)
    both = (
        b5.loc[(b5["seen_sum"] > 0) & (b5["unseen_sum"] > 0)]
        .sort_values("seen_dd", ascending=False)
        .head(4)
    )
    base = pd.DataFrame(
        [
            {
                "thr_10m": 0.6,
                "thr_15m": 0.6,
                "thr_20m": 0.6,
                "thr_30m": 0.7,
                "force_dsp": 0.05,
                "max_entries": 2,
                "cooldown": 15,
                "tp": 6.0,
                "rev": 0.05,
            }
        ]
    )
    refine = (
        pd.concat([base, pick, both], ignore_index=True)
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
    print("refine n", len(refine), flush=True)
    show = [
        c
        for c in [
            "thr_15m",
            "thr_30m",
            "force_dsp",
            "max_entries",
            "cooldown",
            "tp",
            "rev",
            "seen_dd",
            "seen_sum",
            "unseen_sum",
            "fwd_sum",
        ]
        if c in refine.columns
    ]
    print(refine[show].to_string(index=False), flush=True)

    print("Loading scored...", flush=True)
    scored = pd.read_parquet(F.SCORED_PATH)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= F.BT_END].copy()
    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    seen_days = set(days.loc[is_seen])
    unseen_days = set(days.loc[is_unseen])
    fwd_days = set(days.loc[is_fwd])
    all_days = set(days)
    day_packs = F.build_day_packs(scored)
    del scored
    gc.collect()
    common = dict(
        day_packs=day_packs,
        all_days=all_days,
        seen_days=seen_days,
        unseen_days=unseen_days,
        fwd_days=fwd_days,
    )

    rows = []
    for _, erow in refine.iterrows():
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
        rows.append(rec)
        print(
            f"C[{len(rows)}/{len(refine)}] thr15={thr['15m']} thr30={thr['30m']} dsp={fd} "
            f"max={int(erow['max_entries'])} cd={int(erow['cooldown'])} "
            f"tp={float(erow['tp'])} rev={float(erow['rev'])} | "
            f"seen_dd={rec['seen_dd']:.1f} all_dd={rec['all_dd']:.1f} "
            f"seen={rec['seen_sum']:.1f} un={rec['unseen_sum']:.1f} "
            f"fwd={rec['fwd_sum']:.1f} aug={rec['aug2026_sum']:.1f} "
            f"tr={rec['all_tr']:.3f} n={rec['all_n']} "
            f"sel={int(rec['sel_ok'])} rep={int(rec['report_ok'])} "
            f"years=[{rec['y2022']:.0f},{rec['y2023']:.0f},{rec['y2024']:.0f},"
            f"{rec['y2025']:.0f},{rec['y2026']:.0f}] ({perf_counter()-t1:.0f}s)",
            flush=True,
        )
        pd.DataFrame(rows).to_csv(OUT / "stageC_path_1m_extra.csv", index=False)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stageC_path_1m_extra.csv", index=False)
    cand = df.loc[df["sel_ok"]].copy()
    if cand.empty:
        cand = df.loc[df["seen_sum"] > 0].copy()
    cand = cand.sort_values(["seen_dd", "seen_sum", "seen_tr"], ascending=[False, False, True])
    cols = [
        "seen_dd",
        "all_dd",
        "seen_sum",
        "unseen_sum",
        "fwd_sum",
        "aug2026_sum",
        "all_tr",
        "all_n",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "max_entries",
        "cooldown",
        "tp",
        "rev",
        "report_ok",
        "y2022",
        "y2023",
        "y2024",
        "y2025",
        "y2026",
    ]
    print("\nTOP by seen_dd (1m):", flush=True)
    print(cand[cols].head(10).to_string(index=False), flush=True)
    rep = cand.loc[cand["report_ok"]]
    print("report_ok count", len(rep), flush=True)
    best = cand.iloc[0].to_dict() if len(cand) else None
    best_rep = (
        rep.sort_values("seen_dd", ascending=False).iloc[0].to_dict() if len(rep) else None
    )
    payload = {"best_seen_mdd": best, "best_report_ok": best_rep, "n": len(df)}
    (OUT / "best_min_mdd_seen_only_extra.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("Wrote", OUT / "best_min_mdd_seen_only_extra.json", flush=True)


if __name__ == "__main__":
    main()
