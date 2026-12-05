"""Lock leak-safe week45 + wing1-4 + sr5 + SL-4 at ~81.8 ALL."""
from __future__ import annotations

import json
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
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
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
    thr = thr_from(raw, floor=0.75, shrink=0.55, base=0.72)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.45])
    mtm = pickle.loads((out / "mtm_5m_cache_3model.pkl").read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    kw = dict(
        thr_path=0.45,
        sl_5m=-4.0,
        wings_allow={1, 2, 3, 4},
        max_sr_mins_15=5.0,
        block_sess=True,
        block_roll15=True,
        max_n=2,
        cd=15,
    )
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, pack=pack, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, pack=pack, **kw
    )
    tr_t = simulate(
        entries.loc[~unseen],
        thr=thr.loc[~unseen],
        path_exits=path_exits,
        mtm=mtm,
        pack=pack,
        **kw,
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    st = summarize(tr_t, entries.loc[~unseen])
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("ALL", sa, flush=True)
    print("TUNE", st, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": "b072_a055_w1234_sr5",
        "leak_safe": True,
        "thr_rule": (
            "week lb45d raw (no same-week / future peek); "
            "thr=clip(0.72 + 0.55*(raw-0.72), floor=0.75, hi=0.90)"
        ),
        "params": {
            "thr_path": 0.45,
            "sl_5m": -4.0,
            "wings_allow": [1, 2, 3, 4],
            "skip_wing_k": [0, 5, 6],
            "max_sr_mins_15": 5.0,
            "block_sess": True,
            "block_roll15": True,
            "max_n": 2,
            "cd": 15,
            "thr_floor": 0.75,
            "thr_shrink_a": 0.55,
            "thr_base": 0.72,
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "note": (
            "Leak-safe week45 thr. path_eff/move entry caps and pe-exits cut return. "
            "Wing>=5 skip removes small deep-OTM drag; sr_mins_15<=5 mild. "
            "No month-map / same-month peek."
        ),
        "reentry": "max 2/day, cooldown 15m after exit",
    }
    (out / "best_week45_trend_to80.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week45_trend_to80_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_trend_to80_unseen.csv", index=False)
    tr_t.to_csv(out / "trades_week45_trend_to80_tune.csv", index=False)
    thr_out = entries[["trade_id", "TradeDate", "year", "month", "p120"]].copy()
    thr_out["thr_raw_week45"] = raw.to_numpy()
    thr_out["thr_applied"] = thr.reindex(entries.index).to_numpy()
    thr_out.to_parquet(out / "thr_week45_trend_to80_best.parquet", index=False)
    print("Wrote", out / "best_week45_trend_to80.json", flush=True)


if __name__ == "__main__":
    main()
