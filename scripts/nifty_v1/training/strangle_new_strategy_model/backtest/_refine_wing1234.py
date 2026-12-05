"""Quick refine around locked wing 1-4 config."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_month_adaptive_wing0_local import precompute_path_exits  # noqa: E402
from _explore_walkforward_thr import UNSEEN  # noqa: E402
from _explore_week45_5m_sl import summarize  # noqa: E402
from _explore_week45_trend_to80_pass3 import simulate, thr_from  # noqa: E402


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
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    tdf = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet")
    raw = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)
    raw.index = entries.index
    thr = thr_from(raw, 0.75, 0.55, 0.72)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.45, 0.48])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    grid = [
        (None, None, 0.45, -4.0),
        (1.4, None, 0.45, -4.0),
        (None, 5.0, 0.45, -4.0),
        (1.4, 5.0, 0.45, -4.0),
        (None, None, 0.48, -4.0),
        (None, 5.0, 0.48, -4.0),
        (1.2, 5.0, 0.45, -4.0),
    ]
    for mv, sr, tp, sl in grid:
        kw = dict(
            thr_path=tp,
            sl_5m=sl,
            wings_allow={1, 2, 3, 4},
            move_vs_r5_max=mv,
            max_sr_mins_15=sr,
        )
        tr = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, pack=pack, **kw)
        tru = simulate(
            entries.loc[unseen],
            thr=thr.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            pack=pack,
            **kw,
        )
        sa, su = summarize(tr, entries), summarize(tru, entries.loc[unseen])
        print(
            f"mv={mv} sr={sr} p={tp} ALL={sa['sum_ret']:.2f} "
            f"U={su['sum_ret']:.2f} n={sa['n']} mdd={sa['mdd']:.2f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
