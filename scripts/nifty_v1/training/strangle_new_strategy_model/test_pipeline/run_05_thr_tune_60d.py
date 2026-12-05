"""Tune entry probability thresholds on ~60d OOT weeks before June 2026.

Uses models trained for Mondays 2026-04-06 … 2026-05-25. Sweeps common thr
and reports ALL / winrate / trade_rate on Apr–May; balanced lock is also scored.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402

sys.path.insert(0, str(C.BUY_NEXT_ROOT / "backtest"))
import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402



def load_booster(path: Path):
    with open(path, "rb") as f:
        obj = pickle.load(f)
    return obj["model"] if isinstance(obj, dict) and "model" in obj else obj


def monday_of(d) -> pd.Timestamp:
    d = pd.Timestamp(d).normalize()
    return d - pd.Timedelta(days=int(d.dayofweek))


def score_window(raw: pd.DataFrame, mondays: list[pd.Timestamp]) -> pd.DataFrame:
    """Score OOT bars for each Monday week using that week's 4 horizon models."""
    cat = json.loads((C.COMBINE_DIR / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
    feature_cols = [
        c
        for c in cat["model_feature_cols"]
        if c not in ("is_nearest_expiry", "is_next_nearest_expiry")
        and not str(c).startswith("return_")
    ]
    rows = []
    for mon in mondays:
        week_dir = C.MODEL_DIR / mon.strftime("%Y-%m-%d")
        boosters = {}
        ok = True
        for h in C.HORIZONS:
            pkl = week_dir / h / "lgbm_binary_pos.pkl"
            if not pkl.exists():
                print(f"  skip {mon.date()} missing {h}", flush=True)
                ok = False
                break
            boosters[h] = load_booster(pkl)
        if not ok:
            continue
        oot_end = mon + pd.Timedelta(days=4)
        sub = raw.loc[
            (raw["TradeDate"] >= mon.normalize()) & (raw["TradeDate"] <= oot_end.normalize())
        ].copy()
        if sub.empty:
            continue
        X = sub.reindex(columns=feature_cols)
        for c in X.columns:
            if c == "day_of_week":
                continue
            if not pd.api.types.is_numeric_dtype(X[c]):
                X[c] = pd.to_numeric(X[c], errors="coerce")
            if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
                X[c] = X[c].astype(np.float32)
        if "day_of_week" in X.columns:
            codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
            codes = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1)
            X["day_of_week"] = codes.fillna(-1).astype(int)
        Xm = X.to_numpy(dtype=np.float32)
        for h, booster in boosters.items():
            n = int(getattr(booster, "best_iteration", 0) or 0)
            sub[f"pred_p_{h}"] = booster.predict(Xm, num_iteration=None if n <= 0 else n)
        sub["oot_monday"] = mon
        rows.append(sub)
        print(f"  scored {mon.date()} rows={len(sub):,}", flush=True)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    # start from 0 so first loss counts
    eq = pd.concat([pd.Series([0.0]), eq], ignore_index=True)
    return float((eq - eq.cummax()).min())


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.parse_args(argv)

    C.THR_DIR.mkdir(parents=True, exist_ok=True)
    print("=== run_05_thr_tune_60d ===", flush=True)
    mondays = C.thr_tune_oot_mondays()
    print("Thr-tune Mondays:", [d.date() for d in mondays], flush=True)

    cache = C.MODEL_DIR / C.JOINED_CACHE_NAME
    if not cache.exists():
        raise FileNotFoundError(cache)
    raw = pd.read_parquet(cache)
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["TradeDate"] = (
        pd.to_datetime(raw["TradeDate"]).dt.normalize()
        if "TradeDate" in raw.columns
        else raw["Datetime"].dt.normalize()
    )
    # ensure dir feature
    if "d_spot_pct_0916" not in raw.columns:
        raise KeyError("d_spot_pct_0916 missing on joined cache")

    scored = score_window(raw, mondays)
    if scored.empty:
        raise RuntimeError("No scored rows for thr-tune window — train Apr–May weeks first")
    scored_path = C.THR_DIR / "scored_preds_thr_tune_apr_may2026.parquet"
    scored.to_parquet(scored_path, index=False)
    print("Wrote", scored_path, "rows", len(scored), flush=True)

    day_packs = F.build_day_packs(scored)
    days = set(scored["TradeDate"].unique())

    # sweep common thr (symmetric short) x 30m thr; keep dsp/path like balanced
    short_grid = [0.55, 0.60, 0.65, 0.70]
    t30_grid = [0.65, 0.70, 0.75, 0.80]
    rows = []
    for ts in short_grid:
        for t30 in t30_grid:
            for dsp in (0.10, 0.15, 0.20, 0.25):
                cfg = {
                    "thr": {"10m": ts, "15m": ts, "20m": ts, "30m": t30},
                    "force_dsp": dsp,
                    "max_entries": 2,
                    "cooldown": 30,
                    "tp": 5.0,
                    "rev": 0.05,
                }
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
                taken = log.dropna(subset=["entry_clock"]).copy()
                taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
                taken = taken.loc[taken["TradeDate"].isin(days)]
                ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
                rows.append(
                    {
                        "thr_15m": ts,
                        "thr_30m": t30,
                        "force_dsp": dsp,
                        "n": int(len(taken)),
                        "trade_rate": float(len(taken) / max(len(days), 1)),
                        "sum_ret": float(ret.sum()) if len(taken) else 0.0,
                        "winrate": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean())
                        if len(taken)
                        else float("nan"),
                        "max_dd": max_dd(ret) if len(taken) else float("nan"),
                    }
                )
                print(
                    f"  thr={ts}/{t30} dsp={dsp} n={rows[-1]['n']} "
                    f"sum={rows[-1]['sum_ret']:.2f} dd={rows[-1]['max_dd']:.2f}",
                    flush=True,
                )

    # also evaluate locked balanced
    bal = C.BALANCED
    log = F.run_andgate(
        day_packs,
        thr_by_h=bal["thr"],
        force_dsp=bal["force_dsp"],
        max_entries=bal["max_entries"],
        cooldown=bal["cooldown"],
        use_tape=True,
        take_profit_pct=bal["tp"],
        rev_spot_pct=bal["rev"],
        clock_times=F.CLOCK_TIMES_1M,
    )
    taken = log.dropna(subset=["entry_clock"]).copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    taken = taken.loc[taken["TradeDate"].isin(days)]
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    bal_stats = {
        "tag": "balanced_lock",
        "thr_15m": bal["thr"]["15m"],
        "thr_30m": bal["thr"]["30m"],
        "force_dsp": bal["force_dsp"],
        "n": int(len(taken)),
        "trade_rate": float(len(taken) / max(len(days), 1)),
        "sum_ret": float(ret.sum()) if len(taken) else 0.0,
        "winrate": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean())
        if len(taken)
        else float("nan"),
        "max_dd": max_dd(ret) if len(taken) else float("nan"),
    }
    print("BALANCED on thr-tune window:", bal_stats, flush=True)

    g = pd.DataFrame(rows).sort_values(["sum_ret", "max_dd"], ascending=[False, False])
    g.to_csv(C.THR_DIR / "thr_tune_grid_apr_may.csv", index=False)
    best = g.iloc[0].to_dict() if len(g) else None
    payload = {
        "window": {"start": str(C.THR_TUNE_START.date()), "end": str(C.THR_TUNE_END.date())},
        "n_sessions": len(days),
        "mondays": [str(d.date()) for d in mondays],
        "balanced_on_tune_window": bal_stats,
        "best_grid": best,
        "note": (
            "Grid is for reporting / optional thr retune. Strategy execution still uses "
            "config.BALANCED unless you override."
        ),
    }
    (C.THR_DIR / "thr_tune_summary.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("Wrote", C.THR_DIR / "thr_tune_summary.json", flush=True)
    print("=== run_05_thr_tune_60d done ===", flush=True)


if __name__ == "__main__":
    main()
