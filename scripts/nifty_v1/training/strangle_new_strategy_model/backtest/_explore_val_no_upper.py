"""Floor-only (no upper bound) vs clip with upper bound on val thr."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from _explore_val_thr_clips import MONTH, UNSEEN, sim, summ  # noqa: E402
import backtest_strangle_fwd_path_lib as B  # noqa: E402


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
        / "scored_book_trend"
    )
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    pack = B._build_step_pack(pd.read_parquet(enr / "scored_path_steps_trend.parquet"))
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])
    v = entries["val_thr120"].astype(float)
    print(
        "val_thr120 min/mean/max",
        float(v.min()),
        round(float(v.mean()), 3),
        float(v.max()),
        flush=True,
    )

    cfgs = [
        ("month_locked", lambda e: e["month"].astype(int).map(MONTH).astype(float).to_numpy()),
        ("val_raw", lambda e: e["val_thr120"].astype(float).to_numpy()),
        (
            "val_floor_0.75_no_hi",
            lambda e: np.maximum(e["val_thr120"].astype(float).to_numpy(), 0.75),
        ),
        (
            "val_clip_0.75_0.90",
            lambda e: np.clip(e["val_thr120"].astype(float).to_numpy(), 0.75, 0.90),
        ),
        (
            "val+0.10_floor_0.75_no_hi",
            lambda e: np.maximum(e["val_thr120"].astype(float).to_numpy() + 0.10, 0.75),
        ),
        (
            "val+0.10_clip_0.75_0.90",
            lambda e: np.clip(e["val_thr120"].astype(float).to_numpy() + 0.10, 0.75, 0.90),
        ),
        (
            "val+0.15_floor_0.75_no_hi",
            lambda e: np.maximum(e["val_thr120"].astype(float).to_numpy() + 0.15, 0.75),
        ),
        (
            "val+0.15_clip_0.75_0.90",
            lambda e: np.clip(e["val_thr120"].astype(float).to_numpy() + 0.15, 0.75, 0.90),
        ),
        ("val+0.10_no_bounds", lambda e: e["val_thr120"].astype(float).to_numpy() + 0.10),
        ("val+0.15_no_bounds", lambda e: e["val_thr120"].astype(float).to_numpy() + 0.15),
    ]

    for tag, fn in cfgs:
        e0 = entries.loc[entries["wing_k"].astype(int) != 0]
        thr = fn(e0)
        stats = {}
        for name, mask in (("ALL", np.ones(len(entries), dtype=bool)), ("UNSEEN", unseen)):
            sub = entries.loc[mask]
            stats[name] = summ(sim(sub, fn, pack))
        print(
            f"{tag:28s} thr[min,med,max]="
            f"[{thr.min():.3f},{np.median(thr):.3f},{thr.max():.3f}] "
            f"ALL={stats['ALL']} UNSEEN={stats['UNSEEN']}",
            flush=True,
        )


if __name__ == "__main__":
    main()
