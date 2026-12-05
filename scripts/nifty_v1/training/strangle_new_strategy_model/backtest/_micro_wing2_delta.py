"""Micro refine wing2 delta around 0.015."""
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
from _explore_week45_conditional_to90 import simulate_cond  # noqa: E402
from _explore_week45_trend_to80_pass3 import thr_from  # noqa: E402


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
    thr_lock = thr_from(raw, 0.75, 0.55, 0.72)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.45, 0.48])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    rows = []
    for d2 in [0.012, 0.013, 0.014, 0.015, 0.016, 0.017]:
        for sr in [5.0, None]:
            for tp in [0.45, 0.48]:
                kw = dict(
                    wing_delta={2: d2},
                    wings_allow={1, 2, 3, 4},
                    max_sr_mins_15=sr,
                    max_n=2,
                    cd=15,
                    thr_path=tp,
                    sl_5m=-4.0,
                )
                sa = summarize(
                    simulate_cond(
                        entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw
                    ),
                    entries,
                )
                su = summarize(
                    simulate_cond(
                        entries.loc[unseen],
                        thr_base=thr_lock.loc[unseen],
                        path_exits=path_exits,
                        mtm=mtm,
                        **kw,
                    ),
                    entries.loc[unseen],
                )
                rows.append((sa["sum_ret"], sa["trade_rate"], su["sum_ret"], sa["mdd"], d2, sr, tp))
                print(
                    f"d2={d2} sr={sr} p={tp} ALL={sa['sum_ret']:.2f} "
                    f"tr={sa['trade_rate']:.3f} U={su['sum_ret']:.2f} mdd={sa['mdd']:.2f}",
                    flush=True,
                )

    for delta, mv in [(0.015, 0.6), (0.02, 0.55), (0.02, 0.65), (0.025, 0.6)]:
        kw = dict(
            wing_delta={2: 0.015},
            thr_delta=delta,
            calm_move_max=mv,
            calm_pe1h_max=None,
            wings_allow={1, 2, 3, 4},
            max_sr_mins_15=5.0,
            max_n=2,
            cd=15,
            thr_path=0.45,
            sl_5m=-4.0,
        )
        sa = summarize(
            simulate_cond(entries, thr_base=thr_lock, path_exits=path_exits, mtm=mtm, **kw),
            entries,
        )
        su = summarize(
            simulate_cond(
                entries.loc[unseen],
                thr_base=thr_lock.loc[unseen],
                path_exits=path_exits,
                mtm=mtm,
                **kw,
            ),
            entries.loc[unseen],
        )
        print(
            f"w2+calm d={delta} mv={mv} ALL={sa['sum_ret']:.2f} "
            f"tr={sa['trade_rate']:.3f} U={su['sum_ret']:.2f}",
            flush=True,
        )

    rows.sort(reverse=True)
    print("BEST", rows[0], flush=True)


if __name__ == "__main__":
    main()
