"""Raise ppt (~5) + tune yearly floor (OOS proxy); allow sum_ret to ease from ~90 but stay useful."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))

import backtest_strangle_fwd_path_lib as B

REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
MODEL_DIRS = B.default_model_dirs(REPO, TRAIN_MONTHS)

ENRICHED_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
    / "scored_book_trend"
)
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_ppt_unseen"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PER_YEAR_UNSEEN = {2022: (2, 8), 2023: (3, 9), 2024: (4, 10), 2025: (5, 11)}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]
MIN_TRADES = 40
TARGET_PPT = 5.0
PPT_LO = 4.5
# don't let tune sum collapse too far vs prior ~90
MIN_TUNE_SUM = 55.0
TARGET_TUNE_SUM = 70.0


def ppt_from_ov(ov: dict) -> float:
    n = float(ov.get("n_trades", 0) or 0)
    s = float(ov.get("sum_ret", np.nan))
    if n <= 0 or not np.isfinite(s):
        return float("nan")
    return abs(s) / 100.0 * float(B.CAPITAL_BASE) / (float(B.LOT_SIZE) * n)


def tune_score(sc: dict) -> float:
    """Tune-only: high ppt, positive years, decent sum (not max-sum)."""
    if float(sc["n_trades"]) < float(MIN_TRADES):
        return -np.inf
    y_min = float(sc.get("yearly_min_sum", np.nan))
    if not np.isfinite(y_min) or y_min < 0:
        return -np.inf
    ppt = float(sc.get("points_per_trade", np.nan))
    if not np.isfinite(ppt) or ppt < PPT_LO:
        return -np.inf
    s = float(sc["sum_ret"])
    if s < MIN_TUNE_SUM:
        return -np.inf
    # emphasize ppt & yearly floor; soft keep sum near ~70
    return (
        12.0 * ppt
        + 8.0 * y_min
        + 4.0 * float(sc["mean_ret"])
        + 0.35 * s
        - 1.5 * abs(ppt - TARGET_PPT)
        - 0.08 * abs(s - TARGET_TUNE_SUM)
        + 1.0 * float(sc.get("winrate", 0.0))
    )


def row_to_params(r) -> dict:
    def nn(x):
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)

    sl = r["stop_loss"]
    return {
        "thr_entry": float(r["thr_entry"]),
        "thr_path": float(r["thr_path"]),
        "stop_loss": None if not np.isfinite(sl) else float(sl),
        "path_eff_1h_max": nn(r["path_eff_1h_max"]),
        "move_vs_r5_max": nn(r["move_vs_r5_max"]),
        "block_sess_break": bool(r["block_sess_break"]),
        "block_roll15_break": bool(r["block_roll15_break"]),
        "max_sr_mins_15": nn(r["max_sr_mins_15"]),
        "path_eff_exit_max": nn(r["path_eff_exit_max"]),
        "sr_break_exit": bool(r["sr_break_exit"]),
        "allow_reentry": bool(r["allow_reentry"]),
        "max_entries_per_day": int(r["max_entries_per_day"]),
        "reentry_cooldown_min": 15 if bool(r["allow_reentry"]) else 0,
        "mode": str(r["mode"]),
    }


def sim_params(entries, pack, mask, params):
    e = entries if mask is None else entries.loc[mask]
    return B.simulate_from_scored_book(
        e,
        None,
        thr90=params["thr_entry"],
        thr120=params["thr_entry"],
        thr_path=params["thr_path"],
        stop_loss=params["stop_loss"],
        allow_reentry=params["allow_reentry"],
        max_entries_per_day=params["max_entries_per_day"],
        reentry_cooldown_min=params.get("reentry_cooldown_min", 0),
        step_pack=pack,
        path_eff_1h_max=params.get("path_eff_1h_max"),
        move_vs_r5_max=params.get("move_vs_r5_max"),
        block_sess_break=params.get("block_sess_break", False),
        block_roll15_break=params.get("block_roll15_break", False),
        max_sr_mins_15=params.get("max_sr_mins_15"),
        path_eff_exit_max=params.get("path_eff_exit_max"),
        sr_break_exit=params.get("sr_break_exit", False),
    )


def eval_split(name, entries, pack, mask, params):
    tr = sim_params(entries, pack, mask, params)
    ov = B.summarize_overall(tr)
    ov["points_per_trade"] = ppt_from_ov(ov)
    y = B.summarize_by_year(tr)
    print(f"\n=== {name} ===")
    print({k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in ov.items()})
    if len(y):
        y2 = y.copy()
        y2["ppt"] = y2.apply(
            lambda r: (abs(r["sum_ret"]) / 100.0 * B.CAPITAL_BASE)
            / (B.LOT_SIZE * max(r["n_trades"], 1)),
            axis=1,
        )
        print(y2.to_string(index=False))
    if len(tr):
        print("exits:\n", tr["exit_reason"].value_counts().head(8).to_string())
    return tr, ov, y


def main() -> None:
    weeks = B.list_common_oot_weeks(
        MODEL_DIRS["entry90"], MODEL_DIRS["entry120"], MODEL_DIRS["path"]
    )
    years = sorted(pd.to_datetime(weeks["monday"]).dt.year.unique())
    unseen_ym = B.build_unseen_month_set(
        years, per_year_months=PER_YEAR_UNSEEN, force_months=FORCE_UNSEEN
    )
    print("UNSEEN", sorted(unseen_ym))
    (OUT_DIR / "unseen_months.json").write_text(
        json.dumps({"unseen_ym": [list(x) for x in sorted(unseen_ym)]}, indent=2), encoding="utf-8"
    )

    entries = pd.read_parquet(ENRICHED_DIR / "scored_entries_trend.parquet")
    steps = pd.read_parquet(ENRICHED_DIR / "scored_path_steps_trend.parquet")
    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask
    print("tune", int(tune_mask.sum()), "unseen", int(unseen_mask.sum()))

    pack_all = B._build_step_pack(steps)
    ent_tune = entries.loc[tune_mask]
    pack_tune = {k: v for k, v in pack_all.items() if k in set(ent_tune["trade_id"].astype(int))}

    # ~384 combos: selective thr + trend cuts for ppt/unseen proxy
    thr_entry_g = [0.65, 0.70, 0.75]
    thr_path_g = [0.40, 0.50]
    sl_g = [None, -0.30]
    pe_max_g = [0.25, 0.35]
    mv_max_g = [None, 1.0]
    block_sess_g = [True]
    block_r15_g = [True]
    sr_mins_g = [0.0, None]
    pe_exit_g = [None, 0.40]
    sr_exit_g = [False]
    modes = [(False, 1, "first_only"), (True, 2, "reentry_2")]

    combos = list(
        product(
            thr_entry_g,
            thr_path_g,
            sl_g,
            pe_max_g,
            mv_max_g,
            block_sess_g,
            block_r15_g,
            sr_mins_g,
            pe_exit_g,
            sr_exit_g,
            modes,
        )
    )
    print("n_combos", len(combos))
    rows = []
    for i, (te, tp, sl, pe_max, mv_max, b_sess, b_r15, sr_mins, pe_ex, sr_ex, mode) in enumerate(
        combos, 1
    ):
        allow_re, max_n, tag = mode
        tr = B.simulate_from_scored_book(
            ent_tune,
            None,
            thr90=te,
            thr120=te,
            thr_path=tp,
            stop_loss=sl,
            allow_reentry=allow_re,
            max_entries_per_day=max_n,
            reentry_cooldown_min=15 if allow_re else 0,
            step_pack=pack_tune,
            path_eff_1h_max=pe_max,
            move_vs_r5_max=mv_max,
            block_sess_break=b_sess,
            block_roll15_break=b_r15,
            max_sr_mins_15=sr_mins,
            path_eff_exit_max=pe_ex,
            sr_break_exit=sr_ex,
        )
        sc = B.objective_score(tr, min_trades=MIN_TRADES, mean_ret_weight=0.0)
        sc["points_per_trade"] = ppt_from_ov(sc)
        sc["score"] = tune_score(sc)
        rows.append(
            {
                "thr_entry": float(te),
                "thr_path": float(tp),
                "stop_loss": np.nan if sl is None else float(sl),
                "path_eff_1h_max": np.nan if pe_max is None else float(pe_max),
                "move_vs_r5_max": np.nan if mv_max is None else float(mv_max),
                "block_sess_break": bool(b_sess),
                "block_roll15_break": bool(b_r15),
                "max_sr_mins_15": np.nan if sr_mins is None else float(sr_mins),
                "path_eff_exit_max": np.nan if pe_ex is None else float(pe_ex),
                "sr_break_exit": bool(sr_ex),
                "allow_reentry": bool(allow_re),
                "max_entries_per_day": int(max_n),
                "mode": tag,
                **sc,
            }
        )
        if i == 1 or i % 100 == 0 or i == len(combos):
            finite = [r["score"] for r in rows if np.isfinite(r["score"])]
            best = max(finite) if finite else float("-inf")
            print(f"  grid {i}/{len(combos)} valid_best={best:.3f}", flush=True)

    grid = pd.DataFrame(rows).sort_values(
        ["score", "points_per_trade", "yearly_min_sum", "sum_ret"], ascending=False
    )
    grid.to_csv(OUT_DIR / "finetune_grid_ppt_unseen.csv", index=False)
    valid = grid.loc[np.isfinite(grid["score"])].copy()
    print("valid", len(valid), "/", len(grid))
    if valid.empty:
        # relax ppt floor to 4.0
        print("Relaxing PPT_LO to 4.0")
        for idx, r in grid.iterrows():
            sc = {
                "n_trades": r["n_trades"],
                "yearly_min_sum": r["yearly_min_sum"],
                "points_per_trade": r["points_per_trade"],
                "sum_ret": r["sum_ret"],
                "mean_ret": r["mean_ret"],
                "winrate": r["winrate"],
            }
            ppt = float(r["points_per_trade"])
            y_min = float(r["yearly_min_sum"])
            s = float(r["sum_ret"])
            if (
                r["n_trades"] >= MIN_TRADES
                and np.isfinite(y_min)
                and y_min >= 0
                and np.isfinite(ppt)
                and ppt >= 4.0
                and s >= MIN_TUNE_SUM
            ):
                grid.at[idx, "score"] = (
                    12.0 * ppt
                    + 8.0 * y_min
                    + 4.0 * float(r["mean_ret"])
                    + 0.35 * s
                    - 1.5 * abs(ppt - TARGET_PPT)
                    - 0.08 * abs(s - TARGET_TUNE_SUM)
                )
        valid = grid.loc[np.isfinite(grid["score"])].sort_values(
            ["score", "points_per_trade", "yearly_min_sum"], ascending=False
        )
    if valid.empty:
        raise RuntimeError("no valid combo")

    print("top8:")
    cols = [
        "thr_entry",
        "thr_path",
        "stop_loss",
        "path_eff_1h_max",
        "block_roll15_break",
        "max_sr_mins_15",
        "path_eff_exit_max",
        "sr_break_exit",
        "mode",
        "n_trades",
        "sum_ret",
        "yearly_min_sum",
        "points_per_trade",
        "score",
    ]
    print(valid.head(8)[cols].to_string(index=False))
    best = valid.iloc[0]
    chosen = row_to_params(best)
    print("\nCHOSEN", chosen)
    (OUT_DIR / "best_params_ppt_unseen.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    tr_t, ov_t, y_t = eval_split("TUNE", entries, pack_all, tune_mask, chosen)
    tr_u, ov_u, y_u = eval_split("UNSEEN", entries, pack_all, unseen_mask, chosen)
    tr_a, ov_a, y_a = eval_split("ALL", entries, pack_all, None, chosen)

    tr_t.to_csv(OUT_DIR / "trades_tune.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen.csv", index=False)
    tr_a.to_csv(OUT_DIR / "trades_all.csv", index=False)
    y_u.to_csv(OUT_DIR / "unseen_by_year.csv", index=False)
    y_a.to_csv(OUT_DIR / "all_by_year.csv", index=False)
    cmp = pd.DataFrame(
        [{"split": "tune", **ov_t}, {"split": "unseen", **ov_u}, {"split": "all", **ov_a}]
    )
    cmp.to_csv(OUT_DIR / "split_comparison.csv", index=False)
    print("\n===== SPLIT COMPARISON =====")
    print(cmp.to_string(index=False))
    print("Wrote", OUT_DIR)


if __name__ == "__main__":
    main()
