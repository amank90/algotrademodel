"""Eval Tuned lock vs Best-explore MDD stack on Aug24→Nov2026 test window.

Uses scored preds from pipeline test backtest folder (models from
pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026).
Does not modify notebooks.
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
BT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30"
)
SCORED = BT_DIR / "scored_preds_10_15_20_30m_aug24_nov2026.parquet"
OUT = BT_DIR / "compare_tuned_vs_best_explore_aug24_nov2026"
OUT.mkdir(parents=True, exist_ok=True)

# Window: last week of Aug through first week of Nov 2026
WIN_START = pd.Timestamp("2026-08-24")  # pipeline first OOT Monday
WIN_END = pd.Timestamp("2026-11-07")
# "Aug last week" alternate cut (Mon 31 Aug)
AFTER_AUG_LAST_WEEK = pd.Timestamp("2026-08-31")

STRATS = {
    "tuned_lock": {
        "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
        "force_dsp": 0.05,
        "max_entries": 2,
        "cooldown": 15,
        "tp": 6.0,
        "rev": 0.05,
    },
    "best_explore": {
        "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
        "force_dsp": 0.05,
        "max_entries": 1,
        "cooldown": 15,
        "tp": 8.0,
        "rev": 0.05,
    },
}


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    return float((eq - eq.cummax()).min())


def summarize(log: pd.DataFrame, days: set, label: str) -> dict:
    taken = log.dropna(subset=["entry_clock"]).copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    taken = taken.loc[taken["TradeDate"].isin(days)]
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    return {
        "window": label,
        "n_sessions": int(len(days)),
        "n_trades": int(len(taken)),
        "n_reentry": int((pd.to_numeric(taken.get("entry_i"), errors="coerce") > 1).sum())
        if len(taken)
        else 0,
        "trade_rate": float(len(taken) / max(len(days), 1)),
        "winrate": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean())
        if len(taken)
        else float("nan"),
        "sum_ret_pct": float(ret.sum()) if len(taken) else 0.0,
        "mean_ret_pct": float(ret.mean()) if len(taken) else float("nan"),
        "max_dd": max_dd(ret) if len(taken) else float("nan"),
        "n_tp": int((taken["exit_reason"] == "take_profit").sum()) if len(taken) else 0,
        "n_rev": int((taken["exit_reason"] == "rev_spot").sum()) if len(taken) else 0,
        "start": str(min(days).date()) if days else None,
        "end": str(max(days).date()) if days else None,
    }


def by_week(taken: pd.DataFrame) -> pd.DataFrame:
    if taken.empty:
        return pd.DataFrame()
    t = taken.copy()
    t["TradeDate"] = pd.to_datetime(t["TradeDate"]).dt.normalize()
    t["week_mon"] = t["TradeDate"] - pd.to_timedelta(t["TradeDate"].dt.weekday, unit="D")
    g = (
        t.groupby("week_mon", sort=True)
        .agg(
            n=("exit_return_pct", "size"),
            sum_ret=("exit_return_pct", "sum"),
            winrate=("y_booked", "mean"),
        )
        .reset_index()
    )
    g["week_mon"] = g["week_mon"].dt.strftime("%Y-%m-%d")
    return g


def main() -> None:
    t0 = perf_counter()
    print("Loading", SCORED, flush=True)
    scored = pd.read_parquet(SCORED)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[
        (scored["TradeDate"] >= WIN_START) & (scored["TradeDate"] <= WIN_END)
    ].copy()
    print(
        f"rows={len(scored):,} days={scored['TradeDate'].nunique()} "
        f"{scored['TradeDate'].min().date()} -> {scored['TradeDate'].max().date()}",
        flush=True,
    )

    all_days = set(scored["TradeDate"].unique())
    after_days = {d for d in all_days if pd.Timestamp(d) >= AFTER_AUG_LAST_WEEK}
    print(f"full_window days={len(all_days)} | after_aug_last_week days={len(after_days)}", flush=True)

    print("Building day packs...", flush=True)
    day_packs = F.build_day_packs(scored)
    del scored
    gc.collect()

    summary_rows = []
    week_frames = []
    for name, cfg in STRATS.items():
        print(f"\n=== {name} ===", flush=True)
        print(cfg, flush=True)
        F._LEG_CACHE.clear()
        gc.collect()
        t1 = perf_counter()
        log = F.run_andgate(
            day_packs,
            thr_by_h=cfg["thr"],
            force_dsp=cfg["force_dsp"],
            max_entries=cfg["max_entries"],
            cooldown=cfg["cooldown"],
            use_tape=True,
            take_profit_pct=cfg["tp"],
            rev_spot_pct=cfg["rev"],
            clock_times=F.CLOCK_TIMES_1M,
        )
        print(f"  sim done in {perf_counter()-t1:.1f}s", flush=True)
        log = log.copy()
        log["TradeDate"] = pd.to_datetime(log["TradeDate"]).dt.normalize()
        log["strategy"] = name
        taken = log.dropna(subset=["entry_clock"]).copy()
        taken.to_csv(OUT / f"trades_{name}.csv", index=False)
        log.to_csv(OUT / f"entry_log_{name}.csv", index=False)

        for label, days in (
            ("full_aug24_to_nov", all_days),
            ("after_aug_last_week_aug31", after_days),
        ):
            s = summarize(log, days, label)
            s["strategy"] = name
            s.update({f"cfg_{k}": v for k, v in cfg.items() if k != "thr"})
            s["cfg_thr_15m"] = cfg["thr"]["15m"]
            s["cfg_thr_30m"] = cfg["thr"]["30m"]
            summary_rows.append(s)
            print(
                f"  {label}: n={s['n_trades']} tr={s['trade_rate']:.3f} "
                f"sum={s['sum_ret_pct']:.2f} dd={s['max_dd']:.2f} wr={s['winrate']:.3f}",
                flush=True,
            )

        wk = by_week(taken)
        if len(wk):
            wk["strategy"] = name
            week_frames.append(wk)
            print(wk.to_string(index=False), flush=True)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUT / "summary_compare.csv", index=False)
    if week_frames:
        pd.concat(week_frames, ignore_index=True).to_csv(OUT / "by_week_compare.csv", index=False)

    payload = {
        "window": {"start": str(WIN_START.date()), "end": str(WIN_END.date())},
        "after_aug_last_week_start": str(AFTER_AUG_LAST_WEEK.date()),
        "scored": str(SCORED),
        "strategies": STRATS,
        "summary": summary.to_dict(orient="records"),
        "notes": [
            "Models/features from pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.",
            "Tuned lock: dsp0.05 TP6 rev0.05 max2 cd15 thr 0.60/0.70.",
            "Best explore: same thr/dsp/cd/rev, max1 TP8.",
            "full_aug24_to_nov = first OOT Mon 2026-08-24 through available data (<=2026-11-07).",
            "after_aug_last_week_aug31 = from Mon 2026-08-31 onward.",
        ],
        "elapsed_sec": float(perf_counter() - t0),
    }
    (OUT / "compare_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("\nWrote", OUT, flush=True)
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
