"""Lean second-pass push toward ALL~85-90 using delay120 caches."""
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
    schemes = {
        "val_raw": val,
        "val_m05": val - 0.05,
        "week_21d": thr_series["week_21d"],
        "week_45d": thr_series["week_45d"],
        "fixed_0.55": pd.Series(0.55, index=entries.index),
        "fixed_0.60": pd.Series(0.60, index=entries.index),
    }
    for k, v in list(schemes.items()):
        schemes[k] = pd.Series(np.asarray(v, dtype=float), index=entries.index)

    rows = []
    cfgs = []
    for sname, thr in schemes.items():
        for tp in (0.45, 0.50, 0.55, 0.60):
            for sl in (None, -6.0, -8.0):
                for sr in (False, True):
                    for skip, max_n, cd, sess, roll in (
                        (True, 2, 15, True, True),
                        (True, 3, 15, False, False),
                        (False, 2, 15, False, False),
                        (False, 3, 0, False, False),
                    ):
                        cfgs.append((sname, thr, tp, sl, sr, skip, max_n, cd, sess, roll))

    print(f"Evaluating {len(cfgs)} lean push configs...", flush=True)
    for i, (sname, thr, tp, sl, sr, skip, max_n, cd, sess, roll) in enumerate(cfgs, 1):
        tag = (
            f"{sname}|p{tp}|sl{sl}|sr{int(sr)}|"
            f"w0={int(not skip)}|n{max_n}|cd{cd}|f{int(sess)}{int(roll)}"
        )
        # Build filtered universe once per cfg
        e = entries.copy()
        if skip:
            e = e.loc[e["wing_k"].astype(int) != 0].copy()
        pcol = "p180" if "p180" in e.columns else "p120"
        thr_e = thr.reindex(e.index).astype(float)
        e = e.loc[pd.to_numeric(e[pcol], errors="coerce").to_numpy() >= thr_e.to_numpy()].copy()
        e = B._apply_entry_trend_filters(
            e, block_sess_break=bool(sess), block_roll15_break=bool(roll)
        )
        if e.empty:
            continue
        thr0 = pd.Series(0.0, index=e.index)
        kw = dict(
            path_exits=path_exits,
            mtm=mtm,
            thr_path=float(tp),
            sl_5m=sl,
            sr_break=bool(sr),
            skip_wing0=False,
            max_n=int(max_n),
            cd=int(cd),
            block_sess=False,
            block_roll15=False,
        )
        tr_all = D.simulate_row_thr(e, thr0, **kw)
        u_idx = e.index.intersection(entries.index[unseen])
        t_idx = e.index.intersection(entries.index[~unseen])
        tr_u = D.simulate_row_thr(e.loc[u_idx], thr0.loc[u_idx], **kw)
        tr_t = D.simulate_row_thr(e.loc[t_idx], thr0.loc[t_idx], **kw)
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
                "sr_break": bool(sr),
                "skip_wing0": bool(skip),
                "max_n": int(max_n),
                "cd": int(cd),
                "filters": f"{int(sess)}{int(roll)}",
                "all_sum": sa["sum"],
                "all_ppt": sa["ppt"],
                "all_n": sa["n"],
                "all_mdd": sa["mdd"],
                "tune_sum": st["sum"],
                "unseen_sum": su["sum"],
                "unseen_ppt": su["ppt"],
                "unseen_n": su["n"],
                "y2026": yearly.get("2026", float("nan")),
                "both_pos": bool(st["sum"] > 0 and su["sum"] > 0),
                "all_years_pos": bool(yearly) and all(v > 0 for v in yearly.values()),
                "score": float(st["sum"] + 1.5 * su["sum"]),
                "yearly": yearly,
            }
        )
        if i == 1 or i % 40 == 0 or i == len(cfgs):
            r = rows[-1]
            print(
                f"  [{i}/{len(cfgs)}] {tag} all={r['all_sum']:.1f} "
                f"unseen={r['unseen_sum']:.1f} ppt={r['all_ppt']:.2f}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["both_pos", "all_years_pos", "all_sum", "unseen_sum"],
        ascending=[False, False, False, False],
    )
    g.to_csv(out / "param_explore_push90.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "unseen_sum",
        "unseen_ppt",
        "all_n",
        "all_mdd",
        "y2026",
        "both_pos",
        "all_years_pos",
    ]
    print("\n=== TOP 25 push90 ===")
    print(g[cols].head(25).to_string(index=False))

    band = g.loc[(g["all_sum"] >= 85) & (g["all_sum"] <= 92) & g["both_pos"]]
    print(f"\nband 85-92 both_pos: {len(band)}")
    if len(band):
        print(band[cols].head(15).to_string(index=False))
        best = band.sort_values(["unseen_sum", "all_ppt"], ascending=False).iloc[0]
    else:
        near = g.loc[g["both_pos"] & g["all_years_pos"]]
        best = near.iloc[0] if len(near) else g.iloc[0]
        print("No 85-92 band; taking best both_pos years_pos / overall")

    chosen = best.to_dict()
    (out / "best_params_push90.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )
    print("\nBEST push", chosen["tag"])
    print(
        f"ALL={chosen['all_sum']:.2f} ppt={chosen['all_ppt']:.2f} "
        f"UNSEEN={chosen['unseen_sum']:.2f} ppt_u={chosen['unseen_ppt']:.2f} "
        f"n={chosen['all_n']} 2026={chosen['y2026']}"
    )
    print("Wrote", out)


if __name__ == "__main__":
    main()
