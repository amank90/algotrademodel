"""Apply balanced MDD≈12% pick on Aug24→Nov2026 test book (VIX-available only).

Strategy: thr 0.65/0.65/0.65/0.75 · dsp0.20 · tp5 · rev0.05 · max2 · cd30
Source: scored preds from pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026
Filter: keep only TradeDates where combine has non-null vix_close on the session.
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
COMBINE = (
    REPO
    / "data"
    / "features"
    / "v1"
    / "nifty"
    / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
)
# Prefer tuned-folder scored (same models as pipeline test); fall back to cprime copy.
SCORED_CANDIDATES = [
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "scored_preds_10_15_20_30m_aug24_nov2026.parquet",
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30"
    / "scored_preds_10_15_20_30m_aug24_nov2026.parquet",
]

OUT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "eval_balanced_mdd12_vix"
)
OUT.mkdir(parents=True, exist_ok=True)

WIN_START = pd.Timestamp("2026-08-24")
WIN_END = pd.Timestamp("2026-11-07")

BALANCED = {
    "thr": {"10m": 0.65, "15m": 0.65, "20m": 0.65, "30m": 0.75},
    "force_dsp": 0.20,
    "max_entries": 2,
    "cooldown": 30,
    "tp": 5.0,
    "rev": 0.05,
}
# reference lock for side-by-side
TUNED_LOCK = {
    "thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70},
    "force_dsp": 0.05,
    "max_entries": 2,
    "cooldown": 15,
    "tp": 6.0,
    "rev": 0.05,
}


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    return float((eq - eq.cummax()).min())


def vix_available_days() -> tuple[set, dict]:
    """TradeDates in Aug24→Nov window with non-null vix_close in combine."""
    files = sorted(
        COMBINE.glob("NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_2026_Q*_1m.parquet")
    )
    if not files:
        raise FileNotFoundError(f"No 2026 combine files under {COMBINE}")
    days: set = set()
    meta = {"files": [], "null_pct_by_file": {}}
    for fp in files:
        cols = pd.read_parquet(fp, engine="pyarrow").columns
        want = [c for c in ("Datetime", "TradeDate", "vix_close") if c in cols]
        df = pd.read_parquet(fp, columns=want, engine="pyarrow")
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        if "TradeDate" not in df.columns:
            df["TradeDate"] = df["Datetime"].dt.normalize()
        else:
            df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
        df = df.loc[(df["TradeDate"] >= WIN_START) & (df["TradeDate"] <= WIN_END)].copy()
        if df.empty:
            continue
        v = pd.to_numeric(df["vix_close"], errors="coerce")
        null_pct = float(v.isna().mean()) * 100.0
        meta["files"].append(fp.name)
        meta["null_pct_by_file"][fp.name] = round(null_pct, 3)
        # day-level: keep days where majority of bars have VIX (or any non-null)
        g = df.assign(_vix=v).groupby("TradeDate")["_vix"].agg(
            n="size", n_ok=lambda s: int(s.notna().sum())
        )
        ok = g.loc[g["n_ok"] > 0].index
        days.update(pd.Timestamp(d).normalize() for d in ok)
        print(
            f"  combine {fp.name}: rows={len(df):,} null_vix={null_pct:.2f}% "
            f"vix_days={len(ok)}",
            flush=True,
        )
    meta["n_vix_days"] = len(days)
    meta["vix_day_min"] = str(min(days).date()) if days else None
    meta["vix_day_max"] = str(max(days).date()) if days else None
    return days, meta


def summarize(log: pd.DataFrame, days: set, label: str) -> dict:
    taken = log.dropna(subset=["entry_clock"]).copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    taken = taken.loc[taken["TradeDate"].isin(days)].copy()
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    out = {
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
    if len(taken):
        by_m = (
            taken.assign(ym=taken["TradeDate"].dt.strftime("%Y-%m"))
            .groupby("ym")["exit_return_pct"]
            .agg(n="size", sum_ret="sum")
            .reset_index()
        )
        out["by_month"] = by_m.to_dict(orient="records")
        by_w = taken.copy()
        by_w["week_mon"] = by_w["TradeDate"] - pd.to_timedelta(
            by_w["TradeDate"].dt.weekday, unit="D"
        )
        wk = (
            by_w.groupby("week_mon")
            .agg(n=("exit_return_pct", "size"), sum_ret=("exit_return_pct", "sum"),
                 winrate=("y_booked", "mean"))
            .reset_index()
        )
        wk["week_mon"] = wk["week_mon"].dt.strftime("%Y-%m-%d")
        out["by_week"] = wk.to_dict(orient="records")
    else:
        out["by_month"] = []
        out["by_week"] = []
    return out, taken


def run_one(name: str, cfg: dict, day_packs: dict, days: set) -> tuple[dict, pd.DataFrame]:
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
    stats, taken = summarize(log, days, "vix_available_aug24_nov")
    stats["strategy"] = name
    stats.update({f"cfg_{k}": v for k, v in cfg.items() if k != "thr"})
    stats["cfg_thr_15m"] = cfg["thr"]["15m"]
    stats["cfg_thr_30m"] = cfg["thr"]["30m"]
    print(
        f"  n={stats['n_trades']} tr={stats['trade_rate']:.3f} "
        f"sum={stats['sum_ret_pct']:.2f} dd={stats['max_dd']:.2f} wr={stats['winrate']:.3f} "
        f"tp={stats['n_tp']} rev={stats['n_rev']}",
        flush=True,
    )
    if stats["by_week"]:
        print(pd.DataFrame(stats["by_week"]).to_string(index=False), flush=True)
    taken.to_csv(OUT / f"trades_{name}.csv", index=False)
    return stats, taken


def main() -> None:
    t0 = perf_counter()
    scored_path = next((p for p in SCORED_CANDIDATES if p.exists()), None)
    if scored_path is None:
        raise FileNotFoundError("No aug24_nov2026 scored_preds parquet found")
    print("Scored:", scored_path, flush=True)

    print("\nResolving VIX-available TradeDates from combine...", flush=True)
    vix_days, vix_meta = vix_available_days()
    print(
        f"VIX days in window: {len(vix_days)} "
        f"{vix_meta['vix_day_min']} -> {vix_meta['vix_day_max']}",
        flush=True,
    )

    scored = pd.read_parquet(scored_path)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[
        (scored["TradeDate"] >= WIN_START) & (scored["TradeDate"] <= WIN_END)
    ].copy()
    before_days = int(scored["TradeDate"].nunique())
    scored = scored.loc[scored["TradeDate"].isin(vix_days)].copy()
    days = set(scored["TradeDate"].unique())
    print(
        f"scored days {before_days} -> {len(days)} after VIX filter | "
        f"rows={len(scored):,} | {min(days).date() if days else None} -> {max(days).date() if days else None}",
        flush=True,
    )
    if not days:
        raise RuntimeError("No scored rows left after VIX-day filter")

    # ensure dir feature present for force_dsp
    if "d_spot_pct_0916" not in scored.columns:
        raise KeyError("d_spot_pct_0916 missing on scored — cannot apply force_dsp")

    print("Building day packs...", flush=True)
    day_packs = F.build_day_packs(scored)
    del scored
    gc.collect()
    print(f"packs={len(day_packs)}", flush=True)

    rows = []
    for name, cfg in (("balanced_mdd12", BALANCED), ("tuned_lock_ref", TUNED_LOCK)):
        stats, _ = run_one(name, cfg, day_packs, days)
        rows.append(stats)

    summary = pd.DataFrame(
        [{k: v for k, v in r.items() if k not in ("by_week", "by_month")} for r in rows]
    )
    summary.to_csv(OUT / "summary.csv", index=False)

    bal = next(r for r in rows if r["strategy"] == "balanced_mdd12")
    payload = {
        "experiment": "balanced_mdd12_on_aug24_nov2026_vix",
        "strategy": BALANCED,
        "scored": str(scored_path),
        "window": {"start": str(WIN_START.date()), "end": str(WIN_END.date())},
        "vix_filter": vix_meta,
        "n_sessions_vix": len(days),
        "balanced": bal,
        "tuned_lock_ref": next(r for r in rows if r["strategy"] == "tuned_lock_ref"),
        "notes": [
            "Balanced pick from 2022-2026 MDD≈12% explore.",
            "Restricted to TradeDates with non-null vix_close in combine (pipeline VIX-available).",
            "Models/features from pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.",
            "Notebooks untouched.",
        ],
        "elapsed_sec": float(perf_counter() - t0),
    }
    (OUT / "best_balanced_mdd12_aug24_nov2026.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("\n=== BALANCED SUMMARY ===", flush=True)
    print(
        f"sum={bal['sum_ret_pct']:.2f} dd={bal['max_dd']:.2f} n={bal['n_trades']} "
        f"tr={bal['trade_rate']:.3f} wr={bal['winrate']:.3f}",
        flush=True,
    )
    print("Wrote", OUT / "best_balanced_mdd12_aug24_nov2026.json", flush=True)
    print(f"Done in {perf_counter()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
