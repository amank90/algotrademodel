"""Fine-tune with path_eff / S-R entry filters + optional trend exits → target sum_ret ~80-90."""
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
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
ENRICHED_DIR = OUT_DIR / "scored_book_trend"

PER_YEAR_UNSEEN = {2022: (2, 8), 2023: (3, 9), 2024: (4, 10), 2025: (5, 11)}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]
MIN_TRADES = 50
TARGET_PPT = 5.0
PPT_LO, PPT_HI = 3.0, 9.0
# prefer overall (all) sum near this after tune-only selection
ALL_SUM_LO, ALL_SUM_HI = 75.0, 100.0


def ppt_from_ov(ov: dict) -> float:
    n = float(ov.get("n_trades", 0) or 0)
    s = float(ov.get("sum_ret", np.nan))
    if n <= 0 or not np.isfinite(s):
        return float("nan")
    return abs(s) / 100.0 * float(B.CAPITAL_BASE) / (float(B.LOT_SIZE) * n)


def load_or_enrich():
    ep = ENRICHED_DIR / "scored_entries_trend.parquet"
    sp = ENRICHED_DIR / "scored_path_steps_trend.parquet"
    if ep.exists() and sp.exists():
        print("Loading enriched trend book ...")
        return pd.read_parquet(ep), pd.read_parquet(sp)
    print("Enriching scored book with trend/S-R ...")
    entries = pd.read_parquet(SCORED_DIR / "scored_entries.parquet")
    steps = pd.read_parquet(SCORED_DIR / "scored_path_steps.parquet")
    entries, steps = B.enrich_scored_book_with_trend(REPO, entries, steps)
    ENRICHED_DIR.mkdir(parents=True, exist_ok=True)
    entries.to_parquet(ep, index=False)
    steps.to_parquet(sp, index=False)
    print("Wrote", ENRICHED_DIR)
    return entries, steps


def tune_score(sc: dict) -> float:
    if float(sc["n_trades"]) < float(MIN_TRADES):
        return -np.inf
    y_min = float(sc.get("yearly_min_sum", np.nan))
    if not np.isfinite(y_min) or y_min < 0:
        return -np.inf
    ppt = float(sc.get("points_per_trade", np.nan))
    if not np.isfinite(ppt) or ppt < PPT_LO or ppt > PPT_HI:
        return -np.inf
    # push sum_ret toward 80–90 on tune while keeping yearly floor + ppt~5
    s = float(sc["sum_ret"])
    band = -abs(s - 85.0) * 0.05  # soft pull to ~85
    return (
        1.0 * s
        + 6.0 * y_min
        + 3.0 * float(sc["mean_ret"])
        - 2.0 * abs(ppt - TARGET_PPT)
        + band
    )


def eval_split(name, entries, pack, mask, params):
    tr = B.simulate_from_scored_book(
        entries.loc[mask] if mask is not None else entries,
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
    ov = B.summarize_overall(tr)
    ov["points_per_trade"] = ppt_from_ov(ov)
    y = B.summarize_by_year(tr)
    print(f"\n=== {name} ===")
    print({k: (round(v, 4) if isinstance(v, float) and np.isfinite(v) else v) for k, v in ov.items()})
    if len(y):
        print(y.to_string(index=False))
    if len(tr):
        reasons = tr["exit_reason"].value_counts()
        print("exit_reason:\n", reasons.to_string())
        hm = pd.to_datetime(tr["entry_datetime"]).dt.strftime("%H:%M").value_counts()
        print("entry_hm top:\n", hm.head(8).to_string())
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

    entries, steps = load_or_enrich()
    if "entry_hm" not in entries.columns:
        entries["entry_hm"] = pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M")
    print(
        "path_eff_1h describe:\n",
        pd.to_numeric(entries["path_eff_1h"], errors="coerce").describe().to_string(),
    )

    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask
    print("tune", int(tune_mask.sum()), "unseen", int(unseen_mask.sum()))

    print("Building step packs ...")
    pack_all = B._build_step_pack(steps)
    print("packs", len(pack_all), "has_pe", "pe1h" in next(iter(pack_all.values()), {}))

    # Lean grid (enriched book already cached): entry trend cuts + optional exits
    thr_entry_g = [0.55, 0.60, 0.65]
    thr_path_g = [0.35, 0.45, 0.55]
    sl_g = [None, -0.30]
    pe_max_g = [None, 0.35]
    mv_max_g = [None, 1.20]
    block_sess_g = [True]  # always avoid session S/R break at entry
    block_r15_g = [False, True]
    sr_mins_g = [None, 0.0]
    pe_exit_g = [None, 0.40]
    sr_exit_g = [False, True]
    modes = [(True, 2, "reentry_2")]  # reentry was needed for ~90 sum previously

    ent_tune = entries.loc[tune_mask]
    tids = set(ent_tune["trade_id"].astype(int))
    pack_tune = {k: v for k, v in pack_all.items() if k in tids}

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
        ["score", "sum_ret", "yearly_min_sum", "points_per_trade"], ascending=False
    )
    grid.to_csv(OUT_DIR / "finetune_grid_trend.csv", index=False)
    valid = grid.loc[np.isfinite(grid["score"])].copy()
    print("valid", len(valid), "/", len(grid))
    if valid.empty:
        raise RuntimeError("no valid tune combo")

    # Select on TUNE only: highest score, then tune sum closest to ~85.
    valid["tune_gap85"] = (valid["sum_ret"] - 85.0).abs()
    best = valid.sort_values(["score", "tune_gap85"], ascending=[False, True]).iloc[0]
    print("\nCHOSEN (tune-only):\n", best.to_string())
    print("top5 tune:")
    print(
        valid.head(5)[
            [
                "thr_entry",
                "thr_path",
                "stop_loss",
                "path_eff_1h_max",
                "block_roll15_break",
                "path_eff_exit_max",
                "sr_break_exit",
                "mode",
                "n_trades",
                "sum_ret",
                "yearly_min_sum",
                "points_per_trade",
                "score",
            ]
        ].to_string(index=False)
    )

    chosen = row_to_params(best)
    (OUT_DIR / "best_params_trend.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    print("CHOSEN", chosen)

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


def row_to_params(r) -> dict:
    def _nan_none(x):
        return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)

    sl = r["stop_loss"]
    return {
        "thr_entry": float(r["thr_entry"]),
        "thr_path": float(r["thr_path"]),
        "stop_loss": None if not np.isfinite(sl) else float(sl),
        "path_eff_1h_max": _nan_none(r["path_eff_1h_max"]),
        "move_vs_r5_max": _nan_none(r["move_vs_r5_max"]),
        "block_sess_break": bool(r["block_sess_break"]),
        "block_roll15_break": bool(r["block_roll15_break"]),
        "max_sr_mins_15": _nan_none(r["max_sr_mins_15"]),
        "path_eff_exit_max": _nan_none(r["path_eff_exit_max"]),
        "sr_break_exit": bool(r["sr_break_exit"]),
        "allow_reentry": bool(r["allow_reentry"]),
        "max_entries_per_day": int(r["max_entries_per_day"]),
        "reentry_cooldown_min": 15 if bool(r["allow_reentry"]) else 0,
        "mode": str(r["mode"]),
    }


if __name__ == "__main__":
    main()
