"""Fine-tune on SEEN months only: positive yearly tune + points/trade ~5; report unseen."""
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
ENTRY_CLOCKS = B.default_entry_clocks_15m()
MODEL_DIRS = B.default_model_dirs(REPO, TRAIN_MONTHS)

# reuse multiclock scored book from maxret run
SCORED_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_maxret"
    / "scored_book_multiclock"
)
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_unseen_pos"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

THR_ENTRY_GRID = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
THR_PATH_GRID = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
STOP_LOSS_GRID = [None, -0.25, -0.30, -0.40, -0.50, -0.60, -0.70]
MIN_TRADES = 40
TARGET_PPT = 5.0
PPT_LO, PPT_HI = 3.0, 8.0  # acceptable band around ~5

# 2022–2025: 2 months each; 2026: Sep–Nov only
PER_YEAR_UNSEEN = {
    2022: (2, 8),
    2023: (3, 9),
    2024: (4, 10),
    2025: (5, 11),
}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]


def ppt_from_ov(ov: dict) -> float:
    n = float(ov.get("n_trades", 0) or 0)
    s = float(ov.get("sum_ret", np.nan))
    if n <= 0 or not np.isfinite(s):
        return float("nan")
    total_abs_capital = abs(s) / 100.0 * float(B.CAPITAL_BASE)
    return total_abs_capital / (float(B.LOT_SIZE) * n)


def simulate(entries, pack, mask, params):
    e = entries.loc[mask] if mask is not None else entries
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
    )


def eval_split(name, entries, pack, mask, params):
    tr = simulate(entries, pack, mask, params)
    ov = B.summarize_overall(tr)
    y = B.summarize_by_year(tr)
    ppt = ppt_from_ov(ov)
    ov["points_per_trade"] = ppt
    print(f"\n=== {name} ===")
    print({k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in ov.items()})
    if len(y):
        y2 = y.copy()
        y2["points_per_trade"] = y2.apply(
            lambda r: (abs(r["sum_ret"]) / 100.0 * B.CAPITAL_BASE) / (B.LOT_SIZE * max(r["n_trades"], 1)),
            axis=1,
        )
        print(y2.to_string(index=False))
    if len(tr):
        hm = pd.to_datetime(tr["entry_datetime"]).dt.strftime("%H:%M").value_counts()
        print("entry_hm top:\n", hm.head(10).to_string())
    return tr, ov, y


def tune_score_row(sc: dict, *, mode: str) -> float:
    """Selection score using TUNE metrics only (never unseen)."""
    n = float(sc["n_trades"])
    if n < float(MIN_TRADES):
        return -np.inf
    y_min = float(sc.get("yearly_min_sum", np.nan))
    if not np.isfinite(y_min) or y_min < 0:
        return -np.inf
    ppt = float(sc.get("points_per_trade", np.nan))
    if not np.isfinite(ppt) or ppt < PPT_LO or ppt > PPT_HI:
        return -np.inf
    # Proxies for OOS: (1) raise yearly floor (2) ppt near 5 (3) mean_ret (4) sum
    ppt_pen = -abs(ppt - TARGET_PPT)
    return (
        8.0 * y_min
        + 4.0 * float(sc["mean_ret"])
        + 0.15 * float(sc["sum_ret"])
        + 3.0 * ppt_pen
        + 0.5 * float(sc.get("winrate", 0.0))
        + (0.5 if mode == "reentry_2" else 0.0)  # mild preference if else equal
    )


def main() -> None:
    weeks = B.list_common_oot_weeks(
        MODEL_DIRS["entry90"], MODEL_DIRS["entry120"], MODEL_DIRS["path"]
    )
    years = sorted(pd.to_datetime(weeks["monday"]).dt.year.unique())
    unseen_ym = B.build_unseen_month_set(
        years, per_year_months=PER_YEAR_UNSEEN, force_months=FORCE_UNSEEN
    )
    print("UNSEEN months:", sorted(unseen_ym))
    (OUT_DIR / "unseen_months.json").write_text(
        json.dumps({"unseen_ym": [list(x) for x in sorted(unseen_ym)]}, indent=2),
        encoding="utf-8",
    )

    ent_path = SCORED_DIR / "scored_entries.parquet"
    stp_path = SCORED_DIR / "scored_path_steps.parquet"
    if not ent_path.exists():
        raise FileNotFoundError(ent_path)
    print("Loading scored book from", SCORED_DIR)
    entries = pd.read_parquet(ent_path)
    steps = pd.read_parquet(stp_path)
    if "entry_hm" not in entries.columns:
        entries["entry_hm"] = pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M")

    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask
    print("tune cand", int(tune_mask.sum()), "unseen cand", int(unseen_mask.sum()))

    print("Building step packs ...")
    pack_all = B._build_step_pack(steps)
    print("packs", len(pack_all))

    grids = []
    for allow_re, max_n, tag in (
        (False, 1, "first_only"),
        (True, 2, "reentry_2"),
        (True, 3, "reentry_3"),
    ):
        print(f"\n--- grid {tag} ---", flush=True)
        ent = entries.loc[tune_mask]
        tids = set(ent["trade_id"].astype(int))
        pack = {k: v for k, v in pack_all.items() if k in tids}
        combos = list(product(THR_ENTRY_GRID, THR_PATH_GRID, STOP_LOSS_GRID))
        rows = []
        for i, (te, tp, sl) in enumerate(combos, 1):
            tr = B.simulate_from_scored_book(
                ent,
                None,
                thr90=te,
                thr120=te,
                thr_path=tp,
                stop_loss=sl,
                allow_reentry=allow_re,
                max_entries_per_day=max_n,
                reentry_cooldown_min=15 if allow_re else 0,
                step_pack=pack,
            )
            sc = B.objective_score(tr, min_trades=MIN_TRADES, mean_ret_weight=0.0)
            sc["points_per_trade"] = ppt_from_ov(sc)
            sc["score"] = tune_score_row(sc, mode=tag)
            rows.append(
                {
                    "thr_entry": float(te),
                    "thr_path": float(tp),
                    "stop_loss": np.nan if sl is None else float(sl),
                    "allow_reentry": bool(allow_re),
                    "max_entries_per_day": int(max_n if allow_re else 1),
                    "mode": tag,
                    **sc,
                }
            )
            if i == 1 or i % 50 == 0 or i == len(combos):
                finite = [r["score"] for r in rows if np.isfinite(r["score"])]
                best = max(finite) if finite else float("-inf")
                print(f"  grid {i}/{len(combos)} valid_best={best:.3f}", flush=True)
        g = pd.DataFrame(rows).sort_values(
            ["score", "yearly_min_sum", "points_per_trade", "sum_ret"], ascending=False
        )
        grids.append(g)
        print(g.head(5).to_string(index=False))

    grid = pd.concat(grids, ignore_index=True).sort_values(
        ["score", "yearly_min_sum", "points_per_trade", "sum_ret"], ascending=False
    )
    grid.to_csv(OUT_DIR / "finetune_grid_unseen_pos.csv", index=False)
    valid = grid.loc[np.isfinite(grid["score"])].copy()
    print(f"\nvalid combos (yearly_min>=0 & ppt in [{PPT_LO},{PPT_HI}]): {len(valid)}")
    if valid.empty:
        print("No valid combo — relaxing to yearly_min>=0 & ppt in [2,10]")
        soft = grid.loc[grid["yearly_min_sum"] >= 0].copy()
        soft = soft.loc[(soft["points_per_trade"] >= 2) & (soft["points_per_trade"] <= 10)]
        soft["ppt_gap"] = (soft["points_per_trade"] - TARGET_PPT).abs()
        valid = soft.sort_values(
            ["yearly_min_sum", "ppt_gap", "mean_ret", "sum_ret"],
            ascending=[False, True, False, False],
        )

    if valid.empty:
        raise RuntimeError("Still no valid tune combo")

    best = valid.iloc[0]
    print("\nCHOSEN (tune-only):\n", best.to_string())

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

    chosen = params_from_row(best)
    (OUT_DIR / "best_params_unseen_pos.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("CHOSEN", chosen)

    # Also show top-5 for reference
    valid.head(10).to_csv(OUT_DIR / "top10_tune_valid.csv", index=False)

    tr_t, ov_t, y_t = eval_split("TUNE", entries, pack_all, tune_mask, chosen)
    tr_u, ov_u, y_u = eval_split("UNSEEN", entries, pack_all, unseen_mask, chosen)
    tr_a, ov_a, y_a = eval_split("ALL", entries, pack_all, None, chosen)

    tr_t.to_csv(OUT_DIR / "trades_tune.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen.csv", index=False)
    tr_a.to_csv(OUT_DIR / "trades_all.csv", index=False)
    y_u.to_csv(OUT_DIR / "unseen_by_year.csv", index=False)
    y_a.to_csv(OUT_DIR / "all_by_year.csv", index=False)

    # per-year unseen with ppt
    if len(y_u):
        y_u2 = y_u.copy()
        y_u2["points_per_trade"] = y_u2.apply(
            lambda r: (abs(r["sum_ret"]) / 100.0 * B.CAPITAL_BASE) / (B.LOT_SIZE * max(r["n_trades"], 1)),
            axis=1,
        )
        y_u2.to_csv(OUT_DIR / "unseen_by_year_ppt.csv", index=False)

    cmp = pd.DataFrame(
        [
            {"split": "tune", **ov_t},
            {"split": "unseen", **ov_u},
            {"split": "all", **ov_a},
        ]
    )
    cmp.to_csv(OUT_DIR / "split_comparison.csv", index=False)
    print("\n===== SPLIT COMPARISON =====")
    print(cmp.to_string(index=False))
    print("Wrote", OUT_DIR)


if __name__ == "__main__":
    main()
