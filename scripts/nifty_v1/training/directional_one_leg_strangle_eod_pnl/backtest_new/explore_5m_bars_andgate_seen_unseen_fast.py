"""Fast explore AND-gate knobs on 5m_bars rolling models.

- Score 5m joined cache with 5m_bars models
- Compact grid around tuned (dsp/tp/rev/cd/thr) @ 5m clocks
- Objective: high seen+unseen return, soft max-DD penalty
- Also score Aug24–Nov test window (carry-forward last 5m model after 2026-08-31)
"""
from __future__ import annotations

import gc
import importlib.util
import itertools
import json
import pickle
import sys
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve()
while not ((REPO / "data" / "features").is_dir() and (REPO / "algotrademodel").is_dir()):
    if REPO.parent == REPO:
        raise FileNotFoundError("repo root")
    REPO = REPO.parent

MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_5m_bars_rolling"
MODEL_DIR = REPO / "data" / "models" / "v1" / "nifty" / MODEL_GROUP
JOIN_CACHE = MODEL_DIR / "_cache_joined_buy_next_0945_1400_5m_from1m_f32.parquet"
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_5m_bars_rolling_2022_2026_explore"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCORE_CACHE = OUT_DIR / "scored_preds_5m_bars_2022_202608.parquet"
SCORE_CACHE_TEST = OUT_DIR / "scored_preds_5m_bars_aug24_nov2026.parquet"

TEST_JOIN = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30"
    / "_cache_joined_buy_next_bt_f32.parquet"
)

HORIZONS = ["10m", "15m", "20m", "30m"]
JOIN_KEYS = ["Datetime", "side", "wing_k", "strike", "ExpiryDate"]
EXIT_RETURN_COL = "return_15m_pct"
SIGNAL_GROUPS_PATH = (
    REPO
    / "data"
    / "features"
    / "v1"
    / "nifty"
    / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
    / "SIGNAL_GROUPS.json"
)
catalog = json.loads(SIGNAL_GROUPS_PATH.read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys(
        [
            c
            for c in catalog["model_feature_cols"]
            if c not in ("is_nearest_expiry", "is_next_nearest_expiry")
            and not c.startswith("return_")
        ]
    )
)
DOW_CATEGORIES = [0, 1, 2, 3, 4, 5, 6]
BT_START = pd.Timestamp("2022-01-01")
BT_END = pd.Timestamp("2026-08-31")

# import finetune engine (AND-gate + packs + objective helpers)
FT_PATH = (
    REPO
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "directional_one_leg_strangle_eod_pnl"
    / "backtest"
    / "finetune_andgate_buy_next_cprime_seen_unseen.py"
)
spec = importlib.util.spec_from_file_location("ft", FT_PATH)
ft = importlib.util.module_from_spec(spec)
sys.modules["ft_explore5m"] = ft
spec.loader.exec_module(ft)


def monday_of(day: pd.Timestamp) -> pd.Timestamp:
    day = pd.Timestamp(day).normalize()
    return day - pd.Timedelta(days=int(day.dayofweek))


def horizon_pkl(monday: pd.Timestamp, horizon: str) -> Path:
    return MODEL_DIR / pd.Timestamp(monday).strftime("%Y-%m-%d") / horizon / "lgbm_binary_pos.pkl"


def load_booster(path: Path) -> lgb.Booster:
    with open(path, "rb") as f:
        obj = pickle.load(f)
    if isinstance(obj, dict) and "model" in obj:
        return obj["model"]
    return obj


def features_X(df: pd.DataFrame) -> pd.DataFrame:
    # Avoid reindex() — FEATURE_COLS / frame may have duplicate names after joins.
    data = {}
    src = df.reset_index(drop=True)
    for c in FEATURE_COLS:
        if c in src.columns:
            col = src[c]
            if isinstance(col, pd.DataFrame):
                col = col.iloc[:, 0]
            data[c] = col.to_numpy()
        else:
            data[c] = np.full(len(src), np.nan)
    X = pd.DataFrame(data)
    for c in X.columns:
        if c == "day_of_week":
            continue
        if not pd.api.types.is_numeric_dtype(X[c]):
            X[c] = pd.to_numeric(X[c], errors="coerce")
        if pd.api.types.is_float_dtype(X[c]) and X[c].dtype != np.float32:
            X[c] = X[c].astype(np.float32)
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        codes = codes.where(codes.isin(DOW_CATEGORIES), other=-1)
        X["day_of_week"] = codes.fillna(-1).astype(int)
    return X


def predict_proba(booster: lgb.Booster, X: pd.DataFrame) -> np.ndarray:
    n_iter = int(booster.best_iteration or 0)
    return booster.predict(
        X.to_numpy(dtype=np.float32),
        num_iteration=None if n_iter <= 0 else n_iter,
    )


def subsample_5m(df: pd.DataFrame) -> pd.DataFrame:
    m = df.copy()
    m["Datetime"] = pd.to_datetime(m["Datetime"])
    mins = m["Datetime"].dt.hour * 60 + m["Datetime"].dt.minute
    anchor = 9 * 60 + 45
    return m.loc[(mins - anchor) % 5 == 0].copy()


def score_frame(df: pd.DataFrame, *, carry_forward: bool = False) -> pd.DataFrame:
    out = df.copy()
    out["TradeDate"] = pd.to_datetime(out.get("TradeDate", out["Datetime"])).dt.normalize()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["oot_monday"] = out["TradeDate"].map(monday_of)
    for h in HORIZONS:
        out[f"pred_p_{h}"] = np.nan

    mondays = sorted(out["oot_monday"].dropna().unique())
    # map each monday -> model monday (itself or last available if carry_forward)
    available = sorted(
        [
            pd.Timestamp(p.name)
            for p in MODEL_DIR.iterdir()
            if p.is_dir() and len(p.name) == 10 and (p / "15m" / "lgbm_binary_pos.pkl").exists()
        ]
    )
    if not available:
        raise FileNotFoundError(f"No model weeks under {MODEL_DIR}")

    def resolve_model_mon(mon: pd.Timestamp) -> pd.Timestamp | None:
        mon = pd.Timestamp(mon)
        if all(horizon_pkl(mon, h).exists() for h in HORIZONS):
            return mon
        if not carry_forward:
            return None
        prior = [a for a in available if a <= mon]
        return prior[-1] if prior else None

    n_ok = n_skip = 0
    t0 = perf_counter()
    for i, mon in enumerate(mondays):
        mon = pd.Timestamp(mon)
        mmon = resolve_model_mon(mon)
        if mmon is None:
            n_skip += 1
            continue
        mask = out["oot_monday"] == mon
        sub = out.loc[mask]
        if sub.empty:
            continue
        X = features_X(sub)
        for h in HORIZONS:
            booster = load_booster(horizon_pkl(mmon, h))
            out.loc[mask, f"pred_p_{h}"] = predict_proba(booster, X)
            del booster
        n_ok += 1
        if (i + 1) % 25 == 0 or i == 0 or i == len(mondays) - 1:
            print(f"  scored {i+1}/{len(mondays)} | ok={n_ok} skip={n_skip} last_model={mmon.date()}")
        gc.collect()
    print(f"Score done {(perf_counter()-t0)/60:.1f}m | ok={n_ok} skip={n_skip}")
    return out


def objective_ret_dd(seen: dict, unseen: dict) -> float:
    """Maximize return on both splits; stronger penalty on deep DD."""
    s = float(seen["sum_ret_pct"])
    u = float(unseen["sum_ret_pct"])
    score = 0.40 * s + 0.40 * u + 0.20 * min(s, u)
    for part, w in ((seen, 0.55), (unseen, 0.55)):
        dd = part.get("max_dd", np.nan)
        if np.isfinite(dd) and dd < -20.0:
            score -= w * abs(dd + 20.0)
    if seen["n_trades"] < 25 or unseen["n_trades"] < 10:
        score -= 40.0
    return score


def eval_one(day_packs, thr, force_dsp, max_entries, cooldown, tp, rev, seen_days, unseen_days, fwd_days):
    log = ft.run_andgate(
        day_packs,
        thr_by_h=thr,
        force_dsp=force_dsp,
        max_entries=max_entries,
        cooldown=cooldown,
        use_tape=True,
        take_profit_pct=tp,
        rev_spot_pct=rev,
        clock_times=ft.CLOCK_TIMES_5M,
    )
    days = log[["TradeDate"]].drop_duplicates()
    # summarize via ft.summarize_split
    seen = ft.summarize_split(log, seen_days)
    unseen = ft.summarize_split(log, unseen_days)
    fwd = ft.summarize_split(log, fwd_days)
    all_days = seen_days | unseen_days | fwd_days
    tot = ft.summarize_split(log, all_days)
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
        "score": objective_ret_dd(seen, unseen),
        "seen_sum": seen["sum_ret_pct"],
        "unseen_sum": unseen["sum_ret_pct"],
        "fwd_sum": fwd["sum_ret_pct"],
        "all_sum": tot["sum_ret_pct"],
        "seen_dd": seen["max_dd"],
        "unseen_dd": unseen["max_dd"],
        "all_dd": tot["max_dd"],
        "seen_n": seen["n_trades"],
        "unseen_n": unseen["n_trades"],
        "fwd_n": fwd["n_trades"],
        "seen_wr": seen["winrate"],
        "unseen_wr": unseen["winrate"],
        "seen_tr": seen["trade_rate"],
        "unseen_tr": unseen["trade_rate"],
        "all_tr": tot["trade_rate"],
    }


def main() -> None:
    t_all = perf_counter()
    print("MODEL_DIR", MODEL_DIR)
    print("OUT_DIR", OUT_DIR)

    # ---- score main window ----
    if SCORE_CACHE.exists():
        print("Loading score cache", SCORE_CACHE.name)
        scored = pd.read_parquet(SCORE_CACHE)
    else:
        print("Loading joined 5m cache…")
        keep = list(
            dict.fromkeys(
                [
                    *JOIN_KEYS,
                    "TradeDate",
                    "d_spot_pct_0916",
                    EXIT_RETURN_COL,
                    *FEATURE_COLS,
                ]
            )
        )
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(str(JOIN_CACHE)).schema_arrow.names)
        cols = [c for c in keep if c in have]
        raw = pd.read_parquet(JOIN_CACHE, columns=cols)
        raw["Datetime"] = pd.to_datetime(raw["Datetime"])
        raw["TradeDate"] = pd.to_datetime(raw.get("TradeDate", raw["Datetime"])).dt.normalize()
        raw = raw.loc[(raw["TradeDate"] >= BT_START) & (raw["TradeDate"] <= BT_END)].copy()
        print(f"rows {len(raw):,} {raw['TradeDate'].min().date()} -> {raw['TradeDate'].max().date()}")
        print("Scoring with 5m_bars models…")
        scored = score_frame(raw, carry_forward=False)
        slim = [
            c
            for c in [
                *JOIN_KEYS,
                "TradeDate",
                "oot_monday",
                "d_spot_pct_0916",
                EXIT_RETURN_COL,
                *[f"pred_p_{h}" for h in HORIZONS],
            ]
            if c in scored.columns
        ]
        scored[slim].to_parquet(SCORE_CACHE, index=False)
        print("Saved", SCORE_CACHE)
        del raw
        gc.collect()

    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    pred_ok = scored[[f"pred_p_{h}" for h in HORIZONS]].notna().all(axis=1)
    scored = scored.loc[pred_ok].copy()
    print(f"scored usable rows={len(scored):,} days={scored['TradeDate'].nunique()}")

    days = scored["TradeDate"].drop_duplicates().sort_values()
    is_seen, is_unseen, is_fwd = ft.split_mask(days)
    seen_days = set(days.loc[is_seen])
    unseen_days = set(days.loc[is_unseen])
    fwd_days = set(days.loc[is_fwd])
    print(f"split seen={len(seen_days)} unseen={len(unseen_days)} fwd2026={len(fwd_days)}")

    print("Building day packs…")
    packs = ft.build_day_packs(scored)
    print("packs", len(packs))

    # ---- short priority grid (resume-friendly, time-boxed) ----
    priority = [
        {"thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 8.0, "rev": 0.05},
        {"thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 30, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.75}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.65, "15m": 0.65, "20m": 0.65, "30m": 0.70}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.55, "15m": 0.55, "20m": 0.55, "30m": 0.70}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.55, "15m": 0.55, "20m": 0.55, "30m": 0.65}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
        {"thr": {"10m": 0.55, "15m": 0.55, "20m": 0.55, "30m": 0.65}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 15, "tp": 8.0, "rev": 0.05},
        {"thr": {"10m": 0.55, "15m": 0.55, "20m": 0.55, "30m": 0.65}, "force_dsp": 0.05, "max_entries": 2, "cooldown": 30, "tp": 8.0, "rev": 0.05},
        {"thr": {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70}, "force_dsp": 0.10, "max_entries": 2, "cooldown": 15, "tp": 6.0, "rev": 0.05},
    ]
    grid_path = OUT_DIR / "explore_grid_5m.csv"
    rows = []
    done_keys = set()
    if grid_path.exists():
        prev = pd.read_csv(grid_path)
        # recompute score with updated objective
        for _, r in prev.iterrows():
            seen = {
                "sum_ret_pct": float(r["seen_sum"]),
                "max_dd": float(r["seen_dd"]),
                "n_trades": int(r["seen_n"]),
            }
            unseen = {
                "sum_ret_pct": float(r["unseen_sum"]),
                "max_dd": float(r["unseen_dd"]),
                "n_trades": int(r["unseen_n"]),
            }
            rec = r.to_dict()
            rec["score"] = objective_ret_dd(seen, unseen)
            rows.append(rec)
            done_keys.add(
                (
                    float(r["thr_15m"]),
                    float(r["thr_30m"]),
                    float(r["force_dsp"]),
                    int(r["cooldown"]),
                    float(r["tp"]),
                    float(r["rev"]),
                )
            )
        print(f"Resumed {len(rows)} prior configs from {grid_path.name}")

    configs = []
    for c in priority:
        k = (
            c["thr"]["15m"],
            c["thr"]["30m"],
            c["force_dsp"],
            c["cooldown"],
            c["tp"],
            c["rev"],
        )
        if k not in done_keys:
            configs.append(c)
    print(f"New configs to run: {len(configs)} @ 5m clocks")

    for i, c in enumerate(configs):
        t1 = perf_counter()
        rec = eval_one(
            packs,
            c["thr"],
            c["force_dsp"],
            c["max_entries"],
            c["cooldown"],
            c["tp"],
            c["rev"],
            seen_days,
            unseen_days,
            fwd_days,
        )
        rows.append(rec)
        print(
            f"  [{i+1}/{len(configs)}] score={rec['score']:.1f} "
            f"seen={rec['seen_sum']:.1f} unseen={rec['unseen_sum']:.1f} "
            f"fwd={rec['fwd_sum']:.1f} all_dd={rec['all_dd']:.1f} "
            f"thr={c['thr']['15m']}/{c['thr']['30m']} dsp={c['force_dsp']} "
            f"cd={c['cooldown']} tp={c['tp']} rev={c['rev']} ({perf_counter()-t1:.1f}s)"
        )
        pd.DataFrame(rows).to_csv(grid_path, index=False)

    df = pd.DataFrame(rows).sort_values("score", ascending=False).reset_index(drop=True)
    df.to_csv(grid_path, index=False)
    print("\nTop 8:")
    print(
        df.head(8)[
            [
                "score",
                "seen_sum",
                "unseen_sum",
                "fwd_sum",
                "all_dd",
                "seen_dd",
                "unseen_dd",
                "thr_15m",
                "thr_30m",
                "force_dsp",
                "cooldown",
                "tp",
                "rev",
            ]
        ].to_string(index=False)
    )

    # Prefer both-positive, then score, then milder unseen DD (minimize |dd|)
    df2 = df.copy()
    df2["both_pos"] = (df2["seen_sum"] > 0) & (df2["unseen_sum"] > 0)
    df2["min_su"] = df2[["seen_sum", "unseen_sum"]].min(axis=1)
    df2["unseen_dd_abs"] = df2["unseen_dd"].abs()
    best = (
        df2.sort_values(
            ["both_pos", "score", "unseen_dd_abs", "min_su"],
            ascending=[False, False, True, False],
        )
        .iloc[0]
        .to_dict()
    )
    # Also keep a "balanced" pick: among configs with unseen_dd > -40, max score
    bal = df2.loc[df2["unseen_dd"] > -40].copy()
    if len(bal):
        balanced = bal.sort_values(["score", "min_su"], ascending=False).iloc[0].to_dict()
    else:
        balanced = best
    print("\nBalanced pick (unseen_dd > -40):")
    for k in ("score", "seen_sum", "unseen_sum", "fwd_sum", "unseen_dd", "thr_15m", "thr_30m", "cooldown", "tp", "rev"):
        print(f"  {k}: {balanced.get(k)}")
    best = balanced  # use balanced as deployment candidate

    # ---- Aug24–Nov test window ----
    test_summary = None
    if TEST_JOIN.exists():
        print("\nScoring Aug24–Nov test join @5m with 5m_bars models (carry-forward)…")
        if SCORE_CACHE_TEST.exists():
            scored_t = pd.read_parquet(SCORE_CACHE_TEST)
        else:
            import pyarrow.parquet as pq

            have = set(pq.ParquetFile(str(TEST_JOIN)).schema_arrow.names)
            cols = [c for c in [*(JOIN_KEYS), "TradeDate", "d_spot_pct_0916", EXIT_RETURN_COL, *FEATURE_COLS] if c in have]
            raw_t = pd.read_parquet(TEST_JOIN, columns=cols)
            raw_t = subsample_5m(raw_t)
            scored_t = score_frame(raw_t, carry_forward=True)
            slim = [
                c
                for c in [
                    *JOIN_KEYS,
                    "TradeDate",
                    "oot_monday",
                    "d_spot_pct_0916",
                    EXIT_RETURN_COL,
                    *[f"pred_p_{h}" for h in HORIZONS],
                ]
                if c in scored_t.columns
            ]
            scored_t[slim].to_parquet(SCORE_CACHE_TEST, index=False)
        scored_t["TradeDate"] = pd.to_datetime(scored_t["TradeDate"]).dt.normalize()
        pred_ok = scored_t[[f"pred_p_{h}" for h in HORIZONS]].notna().all(axis=1)
        scored_t = scored_t.loc[pred_ok].copy()
        packs_t = ft.build_day_packs(scored_t)
        thr = {
            "10m": float(best["thr_10m"]),
            "15m": float(best["thr_15m"]),
            "20m": float(best["thr_20m"]),
            "30m": float(best["thr_30m"]),
        }
        log_t = ft.run_andgate(
            packs_t,
            thr_by_h=thr,
            force_dsp=float(best["force_dsp"]),
            max_entries=int(best["max_entries"]),
            cooldown=int(best["cooldown"]),
            use_tape=True,
            take_profit_pct=float(best["tp"]),
            rev_spot_pct=float(best["rev"]),
            clock_times=ft.CLOCK_TIMES_5M,
        )
        taken = log_t.dropna(subset=["entry_clock"]).copy()
        days_t = set(pd.to_datetime(scored_t["TradeDate"]).dt.normalize().unique())
        # after Aug last week
        after = {d for d in days_t if pd.Timestamp(d) >= pd.Timestamp("2026-08-31")}
        full = days_t

        def summ(name, dset):
            t = taken.loc[taken["TradeDate"].isin(dset)]
            ret = pd.to_numeric(t["exit_return_pct"], errors="coerce")
            if len(t):
                eq = ret.fillna(0.0).cumsum()
                dd = float((eq - eq.cummax()).min())
                wr = float(pd.to_numeric(t["y_booked"], errors="coerce").mean())
            else:
                dd, wr = np.nan, np.nan
            return {
                "window": name,
                "n_sessions": len(dset),
                "n_trades": int(len(t)),
                "trade_rate": len(t) / max(len(dset), 1),
                "winrate": wr,
                "sum_ret_pct": float(ret.sum()) if len(t) else 0.0,
                "max_dd": dd,
            }

        test_rows = [
            summ("aug24_nov_full", full),
            summ("after_aug_last_week", after),
        ]
        pd.DataFrame(test_rows).to_csv(OUT_DIR / "best_aug24_nov_summary.csv", index=False)
        test_summary = test_rows
        print(pd.DataFrame(test_rows).to_string(index=False))
    else:
        print("No test join cache; skip Aug–Nov")

    summary = {
        "model_group": MODEL_GROUP,
        "clocks": "5m",
        "n_configs": len(configs),
        "best": best,
        "aug24_nov": test_summary,
        "notes": [
            "Selection maximizes seen+unseen return with DD penalty; 2026 is report-only.",
            "Unseen months = Feb/May/Aug/Nov 2022-2025.",
            "Aug24-Nov uses test join subsampled to 5m; models carry-forward after last 5m week 2026-08-31.",
        ],
    }
    (OUT_DIR / "explore_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\n=== BEST ===")
    for k in (
        "score",
        "seen_sum",
        "unseen_sum",
        "fwd_sum",
        "all_sum",
        "all_dd",
        "thr_15m",
        "thr_30m",
        "force_dsp",
        "cooldown",
        "tp",
        "rev",
    ):
        print(f"  {k}: {best.get(k)}")
    print(f"\nDone in {(perf_counter()-t_all)/60:.1f} min -> {OUT_DIR}")


if __name__ == "__main__":
    main()
