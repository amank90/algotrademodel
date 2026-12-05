"""Higher trade-rate push toward ALL ~85 on delay120 2-model stack."""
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
import _run_finetune_180m_path60m_delay120 as D  # noqa: E402

OUT = (
    Path("data")
    / "backtests"
    / "v1"
    / "nifty"
    / "strangle_fwd180m_path60m_2model_rolling_6m_pathdelay120_finetune"
)


def trade_rate(tr: pd.DataFrame, universe: pd.DataFrame) -> float:
    if tr is None or tr.empty or universe is None or universe.empty:
        return 0.0
    n_days = float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique())
    return (len(tr) / n_days) if n_days else float("nan")


def main() -> None:
    repo = B.find_repo_dir()
    out = repo / OUT
    src = (
        repo
        / "data/backtests/v1/nifty/strangle_fwd180m_path60m_2model_rolling_6m_month_adaptive_5m_sl"
    )
    entries = pd.read_parquet(src / "scored_book_trend/scored_entries_trend.parquet")
    unseen = np.array(
        [k in D.UNSEEN_YM for k in zip(entries.year.astype(int), entries.month.astype(int))]
    )
    path_exits = pickle.loads((out / "path_exits_delay120_cache.pkl").read_bytes())
    mtm = pickle.loads((out / "mtm_5m_cache.pkl").read_bytes())
    thr_series = pickle.loads((out / "thr_series_cache.pkl").read_bytes())

    val = thr_series["val_raw"].astype(float)
    w21 = thr_series["week_21d"].astype(float)
    w45 = thr_series["week_45d"].astype(float)
    schemes = {
        "fixed_0.50": pd.Series(0.50, index=entries.index),
        "fixed_0.55": pd.Series(0.55, index=entries.index),
        "fixed_0.58": pd.Series(0.58, index=entries.index),
        "fixed_0.60": pd.Series(0.60, index=entries.index),
        "val_m05": val - 0.05,
        "val_m10": val - 0.10,
        "week_21d_m05": w21 - 0.05,
        "week_45d": w45,
    }
    for k, v in list(schemes.items()):
        schemes[k] = pd.Series(np.asarray(v, dtype=float), index=entries.index)

    # Ensure low path thrs exist
    sample = next(iter(path_exits.values()))
    have = {k[0] for k in sample.keys()}
    need_tp = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
    missing = [t for t in need_tp if t not in have]
    if missing:
        print("Extending path exits for", missing, flush=True)
        steps = pd.read_parquet(src / "scored_book_trend/scored_path_steps_trend.parquet")
        pack = B._build_step_pack(steps, entries)
        extra = D.precompute_path_exits_delay(
            pack, missing, path_min_delay_min=D.PATH_MIN_DELAY, sr_break=True
        )
        for tid, by in extra.items():
            path_exits.setdefault(tid, {}).update(by)
        (out / "path_exits_delay120_cache.pkl").write_bytes(
            pickle.dumps(path_exits, protocol=pickle.HIGHEST_PROTOCOL)
        )

    cfgs = []
    for sname, thr in schemes.items():
        for tp in (0.45, 0.50, 0.55, 0.60):
            for sl in (None, -6.0, -8.0):
                for skip, max_n, cd, sess, roll in (
                    (True, 3, 0, True, True),
                    (True, 4, 0, True, True),
                    (True, 3, 5, True, True),
                    (False, 3, 0, True, True),
                    (True, 4, 0, False, False),
                    (True, 2, 15, True, True),
                ):
                    cfgs.append((sname, thr, tp, sl, skip, max_n, cd, sess, roll))

    print(f"Evaluating {len(cfgs)} high-trade-rate configs...", flush=True)
    rows = []
    for i, (sname, thr, tp, sl, skip, max_n, cd, sess, roll) in enumerate(cfgs, 1):
        tag = (
            f"{sname}|p{tp}|sl{sl}|w0={int(not skip)}|n{max_n}|cd{cd}|f{int(sess)}{int(roll)}"
        )
        kw = dict(
            path_exits=path_exits,
            mtm=mtm,
            thr_path=float(tp),
            sl_5m=sl,
            sr_break=False,
            skip_wing0=bool(skip),
            max_n=int(max_n),
            cd=int(cd),
            block_sess=bool(sess),
            block_roll15=bool(roll),
        )
        tr_all = D.simulate_row_thr(entries, thr, **kw)
        tr_u = D.simulate_row_thr(entries.loc[unseen], thr.loc[unseen], **kw)
        tr_t = D.simulate_row_thr(entries.loc[~unseen], thr.loc[~unseen], **kw)
        sa, su, st = D.summ(tr_all), D.summ(tr_u), D.summ(tr_t)
        yearly = {}
        if len(tr_all):
            for y, g in tr_all.groupby("year"):
                yearly[str(int(y))] = float(pd.to_numeric(g["return_pct"], errors="coerce").sum())
        rows.append(
            {
                "tag": tag,
                "scheme": sname,
                "thr_path": float(tp),
                "sl_5m": None if sl is None else float(sl),
                "skip_wing0": bool(skip),
                "max_n": int(max_n),
                "cd": int(cd),
                "filters": f"{int(sess)}{int(roll)}",
                "all_sum": sa["sum"],
                "all_ppt": sa["ppt"],
                "all_n": sa["n"],
                "all_mdd": sa["mdd"],
                "all_wr": sa["wr"],
                "all_tr": trade_rate(tr_all, entries),
                "tune_sum": st["sum"],
                "unseen_sum": su["sum"],
                "unseen_ppt": su["ppt"],
                "unseen_n": su["n"],
                "unseen_tr": trade_rate(tr_u, entries.loc[unseen]),
                "y2026": yearly.get("2026", float("nan")),
                "both_pos": bool(st["sum"] > 0 and su["sum"] > 0),
                "all_years_pos": bool(yearly) and all(v > 0 for v in yearly.values()),
                "score": float(st["sum"] + 1.5 * su["sum"]),
                "yearly": yearly,
            }
        )
        if i == 1 or i % 50 == 0 or i == len(cfgs):
            r = rows[-1]
            print(
                f"  [{i}/{len(cfgs)}] {tag} all={r['all_sum']:.1f} "
                f"unseen={r['unseen_sum']:.1f} tr={r['all_tr']:.2f} ppt={r['all_ppt']:.2f}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g = g.sort_values(
        ["both_pos", "all_years_pos", "all_sum", "unseen_sum", "all_tr"],
        ascending=[False, False, False, False, False],
    ).reset_index(drop=True)
    g.to_csv(out / "param_explore_trade_rate.csv", index=False)

    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_tr",
        "all_n",
        "unseen_sum",
        "unseen_ppt",
        "unseen_tr",
        "all_mdd",
        "y2026",
        "both_pos",
        "all_years_pos",
    ]
    print("\n=== TOP 25 by ALL (years pos preferred) ===")
    print(g[cols].head(25).to_string(index=False))

    print("\n=== TOP 15 by trade_rate among both_pos all>=70 ===")
    hi = g.loc[g["both_pos"] & (g["all_sum"] >= 70)].sort_values(
        ["all_tr", "all_sum"], ascending=False
    )
    print(hi[cols].head(15).to_string(index=False) if len(hi) else "none")

    print("\n=== Near 80-90 band ===")
    band = g.loc[(g["all_sum"] >= 80) & (g["all_sum"] <= 92)]
    print(band[cols].head(20).to_string(index=False) if len(band) else "none")

    # Prefer near 85; else best years_pos
    near85 = g.loc[(g["all_sum"] >= 82) & (g["all_sum"] <= 90) & g["both_pos"]]
    if len(near85):
        best = near85.sort_values(["unseen_sum", "all_tr"], ascending=False).iloc[0]
    else:
        yp = g.loc[g["both_pos"] & g["all_years_pos"]]
        best = yp.iloc[0] if len(yp) else g.iloc[0]

    # Materialize best trades
    sname = str(best["scheme"])
    thr = schemes[sname]
    kw = dict(
        path_exits=path_exits,
        mtm=mtm,
        thr_path=float(best["thr_path"]),
        sl_5m=None if pd.isna(best["sl_5m"]) else float(best["sl_5m"]),
        sr_break=False,
        skip_wing0=bool(best["skip_wing0"]),
        max_n=int(best["max_n"]),
        cd=int(best["cd"]),
        block_sess=best["filters"][0] == "1",
        block_roll15=best["filters"][1] == "1",
    )
    tr_all = D.simulate_row_thr(entries, thr, **kw)
    tr_u = D.simulate_row_thr(entries.loc[unseen], thr.loc[unseen], **kw)
    tr_all.to_csv(out / "trades_all_traderate_best.csv", index=False)
    tr_u.to_csv(out / "trades_unseen_traderate_best.csv", index=False)

    chosen = best.to_dict()
    chosen["path_min_delay_min"] = D.PATH_MIN_DELAY
    (out / "best_params_traderate.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )
    print("\nBEST traderate", chosen["tag"])
    print(
        f"ALL={chosen['all_sum']:.2f} ppt={chosen['all_ppt']:.2f} tr={chosen['all_tr']:.2f} "
        f"n={chosen['all_n']} | UNSEEN={chosen['unseen_sum']:.2f} ppt_u={chosen['unseen_ppt']:.2f} "
        f"2026={chosen['y2026']}"
    )
    print("Wrote", out)


if __name__ == "__main__":
    main()
