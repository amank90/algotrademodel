"""Max-sum-return fine-tune with multi-clock entries + optional reentry."""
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
ENTRY_CLOCKS = B.default_entry_clocks_15m()  # 09:45..13:15
MODEL_DIRS = B.default_model_dirs(REPO, TRAIN_MONTHS)
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_maxret"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
SCORED_DIR = OUT_DIR / "scored_book_multiclock"

THR_ENTRY_GRID = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
THR_PATH_GRID = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
STOP_LOSS_GRID = [None, -0.30, -0.40, -0.50, -0.60, -0.70, -0.80]
MIN_TRADES = 50

PER_YEAR_UNSEEN = {
    2022: (2, 8),
    2023: (3, 9),
    2024: (4, 10),
    2025: (5, 11),
    2026: (1, 6),
}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]


def eval_split(name, entries, steps, mask, params):
    tr = B.simulate_from_scored_book(
        entries.loc[mask] if mask is not None else entries,
        steps,
        thr90=params["thr_entry"],
        thr120=params["thr_entry"],
        thr_path=params["thr_path"],
        stop_loss=params["stop_loss"],
        allow_reentry=params["allow_reentry"],
        max_entries_per_day=params["max_entries_per_day"],
        reentry_cooldown_min=params.get("reentry_cooldown_min", 0),
    )
    ov = B.summarize_overall(tr)
    y = B.summarize_by_year(tr)
    hm = (
        pd.to_datetime(tr["entry_datetime"]).dt.strftime("%H:%M").value_counts()
        if len(tr)
        else pd.Series(dtype=int)
    )
    print(f"\n=== {name} ===")
    print(ov)
    if len(y):
        print(y.to_string(index=False))
    if len(hm):
        print("entry_hm top:\n", hm.head(12).to_string())
    return tr, ov, y, hm


def main() -> None:
    print("ENTRY_CLOCKS", ENTRY_CLOCKS)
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
        print("Loading multiclock scored book ...")
        entries = pd.read_parquet(ent_path)
        steps = pd.read_parquet(stp_path)
    else:
        print("Building multiclock scored book ...")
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
    if "entry_hm" not in entries.columns:
        entries["entry_hm"] = pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M")
    print("candidate entry_hm:\n", entries["entry_hm"].value_counts().head(20).to_string())

    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask
    print("tune cand", int(tune_mask.sum()), "unseen cand", int(unseen_mask.sum()))

    print("Building step packs once ...")
    pack_all = B._build_step_pack(steps)
    print("packs", len(pack_all))

    # Pass A: first entry/day; B/C: reentry 2–3/day
    grids = []
    for allow_re, max_n, tag in (
        (False, 1, "first_only"),
        (True, 2, "reentry_2"),
        (True, 3, "reentry_3"),
    ):
        print(f"\n--- grid {tag} ---")
        g = B.fine_tune_grid(
            entries,
            pack_all,
            tune_mask=tune_mask,
            thr_entry_grid=THR_ENTRY_GRID,
            thr_path_grid=THR_PATH_GRID,
            stop_loss_grid=STOP_LOSS_GRID,
            min_trades=MIN_TRADES,
            maximize_sum_ret=True,
            mean_ret_weight=0.0,
            allow_reentry=allow_re,
            max_entries_per_day=max_n,
            reentry_cooldown_min=15 if allow_re else 0,
            min_yearly_sum=None,  # pure max sum first
        )
        g["mode"] = tag
        grids.append(g)
        print(g.head(5).to_string(index=False))

    grid = pd.concat(grids, ignore_index=True).sort_values(
        ["score", "sum_ret", "yearly_min_sum"], ascending=False
    )
    grid.to_csv(OUT_DIR / "finetune_grid_maxret.csv", index=False)

    # Also pick best with yearly_min_sum >= 0 if any
    grid_pos = grid.loc[grid["yearly_min_sum"] >= 0].copy()
    best_row = grid.iloc[0]
    best_pos = grid_pos.iloc[0] if len(grid_pos) else None
    print("\nBEST pure sum_ret:\n", best_row.to_string())
    if best_pos is not None:
        print("\nBEST sum_ret with yearly_min>=0:\n", best_pos.to_string())

    def params_from_row(r):
        sl = r["stop_loss"]
        return {
            "thr_entry": float(r["thr_entry"]),
            "thr_path": float(r["thr_path"]),
            "stop_loss": None if not np.isfinite(sl) else float(sl),
            "allow_reentry": bool(r["allow_reentry"]),
            "max_entries_per_day": int(r["max_entries_per_day"]),
            "reentry_cooldown_min": 15 if bool(r["allow_reentry"]) else 0,
            "mode": str(r["mode"]),
        }

    chosen = params_from_row(best_row)
    # Prefer non-negative yearly floor if sum_ret still competitive (>= 85% of pure best)
    if best_pos is not None and float(best_pos["sum_ret"]) >= 0.85 * float(best_row["sum_ret"]):
        chosen = params_from_row(best_pos)
        print("Using yearly_min>=0 variant")

    (OUT_DIR / "best_params_maxret.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("CHOSEN", chosen)

    tr_t, ov_t, y_t, hm_t = eval_split("TUNE", entries, steps, tune_mask, chosen)
    tr_u, ov_u, y_u, hm_u = eval_split("UNSEEN", entries, steps, unseen_mask, chosen)
    tr_a, ov_a, y_a, hm_a = eval_split("ALL", entries, steps, None, chosen)

    tr_t.to_csv(OUT_DIR / "trades_tune_maxret.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen_maxret.csv", index=False)
    tr_a.to_csv(OUT_DIR / "trades_all_maxret.csv", index=False)
    y_a.to_csv(OUT_DIR / "all_by_year_maxret.csv", index=False)
    y_u.to_csv(OUT_DIR / "unseen_by_year_maxret.csv", index=False)
    hm_a.rename("n").to_csv(OUT_DIR / "entry_hm_all_maxret.csv")

    cmp = pd.DataFrame(
        [
            {"split": "tune", **ov_t},
            {"split": "unseen", **ov_u},
            {"split": "all", **ov_a},
        ]
    )
    cmp.to_csv(OUT_DIR / "split_comparison_maxret.csv", index=False)
    print("\n===== SPLIT COMPARISON =====")
    print(cmp.to_string(index=False))
    print("Wrote", OUT_DIR)


if __name__ == "__main__":
    main()
