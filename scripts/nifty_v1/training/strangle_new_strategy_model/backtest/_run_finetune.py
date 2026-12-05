"""Run scored-book + fine-tune end-to-end; print tune vs unseen results."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))

import backtest_strangle_fwd_path_lib as B

REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
ENTRY_CLOCKS = ("09:45",)
PATH_EXIT_THR_FLOOR = 0.50
MODEL_DIRS = B.default_model_dirs(REPO, TRAIN_MONTHS)
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCORED_DIR = OUT_DIR / "scored_book"

THR_ENTRY_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
THR_PATH_GRID = [0.40, 0.45, 0.50, 0.55, 0.60]
STOP_LOSS_GRID = [None, -0.40, -0.50, -0.60, -0.70, -0.80]
MIN_TRADES_TUNE = 40
MEAN_RET_WEIGHT = 3.0

PER_YEAR_UNSEEN = {
    2022: (2, 8),
    2023: (3, 9),
    2024: (4, 10),
    2025: (5, 11),
    2026: (1, 6),
}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]


def baseline_from_val(entries: pd.DataFrame, steps: pd.DataFrame) -> pd.DataFrame:
    trades = []
    for _, g in entries.groupby("oot_monday", sort=True):
        thr_e = max(float(g["val_thr90"].iloc[0]), float(g["val_thr120"].iloc[0]))
        thr_p = max(float(g["val_thr_path"].iloc[0]), PATH_EXIT_THR_FLOOR)
        tids = set(g["trade_id"].astype(int))
        st = steps.loc[steps["trade_id"].astype(int).isin(tids)] if len(steps) else steps
        tr = B.simulate_from_scored_book(g, st, thr90=thr_e, thr120=thr_e, thr_path=thr_p, stop_loss=None)
        if len(tr):
            trades.append(tr)
    return pd.concat(trades, ignore_index=True) if trades else pd.DataFrame()


def main() -> None:
    weeks = B.list_common_oot_weeks(
        MODEL_DIRS["entry90"], MODEL_DIRS["entry120"], MODEL_DIRS["path"]
    )
    print("weeks", len(weeks), weeks["monday"].min().date(), "->", weeks["monday"].max().date())
    years = sorted(pd.to_datetime(weeks["monday"]).dt.year.unique())
    unseen_ym = B.build_unseen_month_set(
        years, per_year_months=PER_YEAR_UNSEEN, force_months=FORCE_UNSEEN
    )
    (OUT_DIR / "unseen_months.json").write_text(
        json.dumps({"unseen_ym": [list(x) for x in sorted(unseen_ym)]}, indent=2),
        encoding="utf-8",
    )

    ent_path = SCORED_DIR / "scored_entries.parquet"
    stp_path = SCORED_DIR / "scored_path_steps.parquet"
    if ent_path.exists() and stp_path.exists():
        print("Loading existing scored book …")
        entries = pd.read_parquet(ent_path)
        steps = pd.read_parquet(stp_path)
    else:
        print("Building scored book (year-by-year) …")
        entries, steps = B.materialize_scored_book_yearly(
            REPO,
            entry90_dir=MODEL_DIRS["entry90"],
            entry120_dir=MODEL_DIRS["entry120"],
            path_dir=MODEL_DIRS["path"],
            oot_weeks=weeks,
            train_months=TRAIN_MONTHS,
            entry_clocks=ENTRY_CLOCKS,
            out_dir=SCORED_DIR,
            quiet=False,
        )
    print("scored", len(entries), "entries", len(steps), "steps")

    base_all = baseline_from_val(entries, steps)
    base_ov = B.summarize_overall(base_all)
    base_all.to_csv(OUT_DIR / "trades_baseline_val_no_sl.csv", index=False)
    print("baseline", base_ov)

    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask
    print("tune entries", int(tune_mask.sum()), "unseen", int(unseen_mask.sum()))

    grid = B.fine_tune_grid(
        entries,
        steps,
        tune_mask=tune_mask,
        thr_entry_grid=THR_ENTRY_GRID,
        thr_path_grid=THR_PATH_GRID,
        stop_loss_grid=STOP_LOSS_GRID,
        min_trades=MIN_TRADES_TUNE,
        mean_ret_weight=MEAN_RET_WEIGHT,
    )
    grid.to_csv(OUT_DIR / "finetune_grid_tune_split.csv", index=False)
    best = grid.iloc[0].to_dict()
    best_thr_entry = float(best["thr_entry"])
    best_thr_path = float(best["thr_path"])
    best_sl = None if not np.isfinite(best["stop_loss"]) else float(best["stop_loss"])
    print(
        "BEST",
        best_thr_entry,
        best_thr_path,
        best_sl,
        "score",
        best["score"],
        "sum",
        best["sum_ret"],
        "mean",
        best["mean_ret"],
        "n",
        best["n_trades"],
    )
    (OUT_DIR / "best_params.json").write_text(
        json.dumps(
            {
                "thr_entry": best_thr_entry,
                "thr_path": best_thr_path,
                "stop_loss": best_sl,
                "tune_metrics": {
                    k: (None if isinstance(v, float) and not np.isfinite(v) else v)
                    for k, v in best.items()
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    trades_tune = B.simulate_from_scored_book(
        entries.loc[tune_mask],
        steps,
        thr90=best_thr_entry,
        thr120=best_thr_entry,
        thr_path=best_thr_path,
        stop_loss=best_sl,
    )
    trades_unseen = B.simulate_from_scored_book(
        entries.loc[unseen_mask],
        steps,
        thr90=best_thr_entry,
        thr120=best_thr_entry,
        thr_path=best_thr_path,
        stop_loss=best_sl,
    )
    trades_all = B.simulate_from_scored_book(
        entries,
        steps,
        thr90=best_thr_entry,
        thr120=best_thr_entry,
        thr_path=best_thr_path,
        stop_loss=best_sl,
    )

    ov_t = B.summarize_overall(trades_tune)
    ov_u = B.summarize_overall(trades_unseen)
    ov_a = B.summarize_overall(trades_all)
    y_u = B.summarize_by_year(trades_unseen)
    m_u = B.summarize_by_month(trades_unseen)
    y_a = B.summarize_by_year(trades_all)

    trades_tune.to_csv(OUT_DIR / "trades_tune_best.csv", index=False)
    trades_unseen.to_csv(OUT_DIR / "trades_unseen_best.csv", index=False)
    trades_all.to_csv(OUT_DIR / "trades_all_best.csv", index=False)
    y_u.to_csv(OUT_DIR / "unseen_by_year.csv", index=False)
    m_u.to_csv(OUT_DIR / "unseen_by_month.csv", index=False)
    y_a.to_csv(OUT_DIR / "all_by_year.csv", index=False)

    cmp = pd.DataFrame(
        [
            {"split": "tune", **ov_t},
            {"split": "unseen", **ov_u},
            {"split": "all", **ov_a},
            {"split": "baseline_val_no_sl", **base_ov},
        ]
    )
    cmp.to_csv(OUT_DIR / "split_comparison.csv", index=False)

    print("\n===== SPLIT COMPARISON =====")
    print(cmp.to_string(index=False))
    print("\n===== UNSEEN BY YEAR =====")
    print(y_u.to_string(index=False))
    print("\n===== UNSEEN BY MONTH =====")
    print(m_u.to_string(index=False))
    print("\n===== ALL BY YEAR (best knobs) =====")
    print(y_a.to_string(index=False))
    if len(trades_unseen):
        print("\n===== UNSEEN EXIT REASONS =====")
        print(trades_unseen["exit_reason"].value_counts().to_string())
    print("\nWrote", OUT_DIR)


if __name__ == "__main__":
    main()
