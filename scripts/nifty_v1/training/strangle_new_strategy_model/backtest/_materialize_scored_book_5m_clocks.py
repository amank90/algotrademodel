"""Materialize 5m-clock scored book (p90/p120 + path) + trend enrich."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))

import backtest_strangle_fwd_path_lib as B  # noqa: E402

REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
ENTRY_CLOCKS = B.default_entry_clocks_5m()
MODEL_DIRS = B.default_model_dirs(REPO, TRAIN_MONTHS)

OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
)
SCORED_5M = OUT_DIR / "scored_book_5m_clocks"
TREND_5M = OUT_DIR / "scored_book_trend_5m"


def main() -> None:
    print("ENTRY_CLOCKS n=", len(ENTRY_CLOCKS), ENTRY_CLOCKS[:5], "...", ENTRY_CLOCKS[-3:])
    weeks = B.list_common_oot_weeks(
        MODEL_DIRS["entry90"], MODEL_DIRS["entry120"], MODEL_DIRS["path"]
    )
    print(
        "weeks",
        len(weeks),
        weeks["monday"].min().date(),
        "->",
        weeks["monday"].max().date(),
        flush=True,
    )

    ent_path = SCORED_5M / "scored_entries.parquet"
    stp_path = SCORED_5M / "scored_path_steps.parquet"
    if ent_path.exists() and stp_path.exists():
        print("5m scored book already exists:", SCORED_5M, flush=True)
        import pandas as pd

        entries = pd.read_parquet(ent_path)
        steps = pd.read_parquet(stp_path)
    else:
        print("Materializing 5m scored book (slow)...", flush=True)
        entries, steps = B.materialize_scored_book_yearly(
            REPO,
            entry90_dir=MODEL_DIRS["entry90"],
            entry120_dir=MODEL_DIRS["entry120"],
            path_dir=MODEL_DIRS["path"],
            oot_weeks=weeks,
            train_months=TRAIN_MONTHS,
            entry_clocks=ENTRY_CLOCKS,
            out_dir=SCORED_5M,
            quiet=False,
        )
    print("scored", len(entries), "entries", len(steps), "steps", flush=True)

    ep = TREND_5M / "scored_entries_trend.parquet"
    sp = TREND_5M / "scored_path_steps_trend.parquet"
    if ep.exists() and sp.exists():
        print("Trend-enriched 5m book already exists:", TREND_5M, flush=True)
        return

    print("Enriching with trend/S-R...", flush=True)
    entries, steps = B.enrich_scored_book_with_trend(REPO, entries, steps)
    TREND_5M.mkdir(parents=True, exist_ok=True)
    entries.to_parquet(ep, index=False)
    steps.to_parquet(sp, index=False)
    meta = {
        "n_entries": int(len(entries)),
        "n_steps": int(len(steps)),
        "entry_clocks": list(ENTRY_CLOCKS),
        "grain": "5m",
    }
    (TREND_5M / "scored_book_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Wrote", TREND_5M, flush=True)


if __name__ == "__main__":
    main()
