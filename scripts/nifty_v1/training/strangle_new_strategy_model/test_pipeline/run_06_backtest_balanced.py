"""Score Jun–Jul 2026 with test_pipeline models and run balanced AND-gate."""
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


def score_strategy_window(raw: pd.DataFrame) -> pd.DataFrame:
    cat = json.loads((C.COMBINE_DIR / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
    feature_cols = [
        c
        for c in cat["model_feature_cols"]
        if c not in ("is_nearest_expiry", "is_next_nearest_expiry")
        and not str(c).startswith("return_")
    ]
    mondays = C.strategy_oot_mondays()
    parts = []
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
        parts.append(sub)
        print(f"  scored {mon.date()} n={len(sub):,}", flush=True)
    if not parts:
        raise RuntimeError("No Jun–Jul weeks scored — train strategy weeks first")
    return pd.concat(parts, ignore_index=True)


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.concat(
        [pd.Series([0.0]), pd.to_numeric(rets, errors="coerce").fillna(0.0)],
        ignore_index=True,
    ).cumsum()
    return float((eq - eq.cummax()).min())


def summarize(taken: pd.DataFrame, days: set) -> dict:
    taken = taken.copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    taken = taken.loc[taken["TradeDate"].isin(days)]
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce")
    by_week = []
    if len(taken):
        t = taken.copy()
        t["week_mon"] = t["TradeDate"] - pd.to_timedelta(t["TradeDate"].dt.weekday, unit="D")
        g = (
            t.groupby("week_mon")
            .agg(n=("exit_return_pct", "size"), sum_ret=("exit_return_pct", "sum"),
                 winrate=("y_booked", "mean"))
            .reset_index()
        )
        g["week_mon"] = g["week_mon"].dt.strftime("%Y-%m-%d")
        by_week = g.to_dict(orient="records")
    return {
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
        "by_week": by_week,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--use-tuned-thr",
        action="store_true",
        help="If thr_tune_summary.json has best_grid, use that thr/dsp instead of BALANCED",
    )
    args = ap.parse_args(argv)

    C.BT_DIR.mkdir(parents=True, exist_ok=True)
    print("=== run_06_backtest_balanced ===", flush=True)
    cfg = dict(C.BALANCED)
    if args.use_tuned_thr:
        summary = C.THR_DIR / "thr_tune_summary.json"
        if summary.exists():
            best = json.loads(summary.read_text(encoding="utf-8")).get("best_grid")
            if best:
                ts, t30 = float(best["thr_15m"]), float(best["thr_30m"])
                cfg = {
                    "thr": {"10m": ts, "15m": ts, "20m": ts, "30m": t30},
                    "force_dsp": float(best["force_dsp"]),
                    "max_entries": 2,
                    "cooldown": 30,
                    "tp": 5.0,
                    "rev": 0.05,
                }
                print("Using thr-tune best_grid:", cfg, flush=True)
        else:
            print("No thr_tune_summary.json — falling back to BALANCED", flush=True)
    print("CFG", cfg, flush=True)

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
    raw = raw.loc[
        (raw["TradeDate"] >= C.STRATEGY_START) & (raw["TradeDate"] <= C.DATA_THROUGH)
    ].copy()
    if "d_spot_pct_0916" not in raw.columns:
        raise KeyError("d_spot_pct_0916 missing")

    scored = score_strategy_window(raw)
    scored_path = C.BT_DIR / "scored_preds_10_15_20_30m_jun_jul2026.parquet"
    scored.to_parquet(scored_path, index=False)
    print("Wrote scored", scored_path, "rows", len(scored), flush=True)

    day_packs = F.build_day_packs(scored)
    days = set(scored["TradeDate"].unique())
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
    taken.to_csv(C.BT_DIR / "trades_balanced.csv", index=False)
    stats = summarize(taken, days)
    stats["cfg"] = cfg
    stats["model_group"] = C.MODEL_GROUP
    (C.BT_DIR / "balanced_summary.json").write_text(
        json.dumps(stats, indent=2, default=str), encoding="utf-8"
    )
    print(
        f"\nBALANCED Jun-Jul: sum={stats['sum_ret_pct']:.2f} dd={stats['max_dd']:.2f} "
        f"n={stats['n_trades']} tr={stats['trade_rate']:.3f} wr={stats['winrate']:.3f}",
        flush=True,
    )
    if stats["by_week"]:
        print(pd.DataFrame(stats["by_week"]).to_string(index=False), flush=True)
    print("Wrote", C.BT_DIR / "balanced_summary.json", flush=True)
    print("=== run_06_backtest_balanced done ===", flush=True)


if __name__ == "__main__":
    main()
