"""Explore 5m entry clocks on 2-model delay120 stack vs 15m locked ~75.8 ALL.

1) Materialize scored book with default_entry_clocks_5m()
2) Path exits @ entry+120m + 5m MTM
3) Sweep fixed/val + path/SL/n/cd (leak-safe; no future thr fit on OOT)
"""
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
import _run_finetune_180m_path60m_adaptive as A  # noqa: E402
import _run_finetune_180m_path60m_delay120 as D  # noqa: E402

TRAIN_MONTHS = 6
PATH_MIN_DELAY = 120
ENTRY_CLOCKS = B.default_entry_clocks_5m()

OUT_NAME = (
    f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m"
    f"_pathdelay{PATH_MIN_DELAY}_5m_clocks"
)
BASELINE_15M = {
    "tag": "fixed_0.60|p0.55|sl-6.0|n2|cd15 (15m clocks)",
    "all_sum": 75.835,
    "unseen_sum": 14.192,
    "all_n": 822,
}


def trade_rate(tr: pd.DataFrame, universe: pd.DataFrame) -> float:
    if tr is None or tr.empty or universe is None or universe.empty:
        return 0.0
    n_days = float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique())
    return (len(tr) / n_days) if n_days else float("nan")


def ensure_scored_book_5m(repo: Path, out: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    book = out / "scored_book_5m"
    trend = out / "scored_book_trend_5m"
    e_path = trend / "scored_entries_trend.parquet"
    s_path = trend / "scored_path_steps_trend.parquet"
    if e_path.exists() and s_path.exists():
        print("Loading existing 5m trend book", e_path, flush=True)
        return pd.read_parquet(e_path), pd.read_parquet(s_path)

    raw_e = book / "scored_entries.parquet"
    raw_s = book / "scored_path_steps.parquet"
    if not (raw_e.exists() and raw_s.exists()):
        dirs = B.default_model_dirs_2model_180m_path60(repo, TRAIN_MONTHS)
        weeks = B.list_common_oot_weeks(dirs["entry180"], dirs["path60"])
        print(
            f"Materializing 5m scored book weeks={len(weeks)} clocks={len(ENTRY_CLOCKS)}",
            flush=True,
        )
        B.materialize_scored_book_two_yearly(
            repo,
            entry_dir=dirs["entry180"],
            path_dir=dirs["path60"],
            oot_weeks=weeks,
            train_months=TRAIN_MONTHS,
            entry_clocks=ENTRY_CLOCKS,
            out_dir=book,
            quiet=False,
        )
        meta = json.loads((book / "scored_book_meta.json").read_text(encoding="utf-8"))
        meta["entry_clocks"] = list(ENTRY_CLOCKS)
        meta["grain"] = "5m"
        (book / "scored_book_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    entries = pd.read_parquet(raw_e)
    steps = pd.read_parquet(raw_s)
    print(f"Enriching trend features entries={len(entries)} steps={len(steps)}", flush=True)
    e2, s2 = B.enrich_scored_book_with_trend(repo, entries, steps)
    trend.mkdir(parents=True, exist_ok=True)
    e2.to_parquet(e_path, index=False)
    s2.to_parquet(s_path, index=False)
    (trend / "scored_book_meta.json").write_text(
        json.dumps(
            {
                "n_entries": int(len(e2)),
                "n_steps": int(len(s2)),
                "entry_clocks": list(ENTRY_CLOCKS),
                "grain": "5m",
                "model": "2model_180m_path60m",
                "path_min_delay_min": PATH_MIN_DELAY,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print("Wrote", trend, flush=True)
    return e2, s2


def main() -> None:
    repo = B.find_repo_dir()
    out = repo / "data" / "backtests" / "v1" / "nifty" / OUT_NAME
    out.mkdir(parents=True, exist_ok=True)

    entries, steps = ensure_scored_book_5m(repo, out)
    hm = pd.to_datetime(entries["entry_datetime"]).dt.strftime("%H:%M")
    print(
        f"entries={len(entries)} steps={len(steps)} unique_clocks={hm.nunique()} "
        f"({hm.min()}..{hm.max()})",
        flush=True,
    )

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in D.UNSEEN_YM for k in ym])
    print(f"unseen_rows={int(unseen.sum())} tune_rows={int((~unseen).sum())}", flush=True)

    pack = B._build_step_pack(steps, entries)
    thr_paths = [0.40, 0.45, 0.50, 0.55, 0.60, 0.65]
    pe_path = out / f"path_exits_delay{PATH_MIN_DELAY}_cache.pkl"
    if pe_path.exists():
        print("Loading path exit cache", flush=True)
        path_exits = pickle.loads(pe_path.read_bytes())
        sample = next(iter(path_exits.values()))
        have = {k[0] for k in sample.keys()}
        missing = [t for t in thr_paths if t not in have]
        if missing:
            print("Extending path exits for", missing, flush=True)
            extra = D.precompute_path_exits_delay(
                pack, missing, path_min_delay_min=PATH_MIN_DELAY, sr_break=True
            )
            for tid, by in extra.items():
                path_exits.setdefault(tid, {}).update(by)
            pe_path.write_bytes(pickle.dumps(path_exits, protocol=pickle.HIGHEST_PROTOCOL))
    else:
        print(
            f"Precomputing path exits delay>={PATH_MIN_DELAY} thr={thr_paths} sr on/off",
            flush=True,
        )
        path_exits = D.precompute_path_exits_delay(
            pack, thr_paths, path_min_delay_min=PATH_MIN_DELAY, sr_break=True
        )
        pe_path.write_bytes(pickle.dumps(path_exits, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", pe_path, flush=True)

    mtm_path = out / "mtm_5m_cache.pkl"
    if mtm_path.exists():
        print("Loading MTM cache", flush=True)
        mtm = pickle.loads(mtm_path.read_bytes())
    else:
        print("Building MTM cache (slow)...", flush=True)
        mtm = A.precompute_mtm(entries)
        mtm_path.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", mtm_path, flush=True)

    # Leak-safe thr schemes (fixed + val from models; week45 fitted on past only)
    schemes: dict[str, pd.Series] = {
        "fixed_0.50": pd.Series(0.50, index=entries.index, dtype=float),
        "fixed_0.55": pd.Series(0.55, index=entries.index, dtype=float),
        "fixed_0.58": pd.Series(0.58, index=entries.index, dtype=float),
        "fixed_0.60": pd.Series(0.60, index=entries.index, dtype=float),
        "fixed_0.65": pd.Series(0.65, index=entries.index, dtype=float),
        "fixed_0.70": pd.Series(0.70, index=entries.index, dtype=float),
    }
    if "val_thr180" in entries.columns:
        schemes["val_raw"] = entries["val_thr180"].astype(float)
        schemes["val_m05"] = schemes["val_raw"] - 0.05
        schemes["val_m10"] = schemes["val_raw"] - 0.10
    elif "val_thr120" in entries.columns:
        schemes["val_raw"] = entries["val_thr120"].astype(float)
        schemes["val_m05"] = schemes["val_raw"] - 0.05

    thr_cache = out / "thr_series_week45.pkl"
    if thr_cache.exists():
        print("Loading week45 thr series", flush=True)
        w45 = pickle.loads(thr_cache.read_bytes())
        schemes["week_45d"] = w45
        schemes["week_45d_m05"] = w45 - 0.05
    else:
        print("Fitting week_45d thr (leak-safe)...", flush=True)
        w45 = D.fit_weekly_lookback(entries, path_exits, mtm, thr_path=0.55, lookback_days=45)
        thr_cache.write_bytes(pickle.dumps(w45, protocol=pickle.HIGHEST_PROTOCOL))
        schemes["week_45d"] = w45
        schemes["week_45d_m05"] = w45 - 0.05

    cfgs = []
    for sname, thr in schemes.items():
        for tp in (0.45, 0.50, 0.55, 0.60):
            for sl in (None, -4.0, -6.0, -8.0):
                for skip, max_n, cd, sess, roll in (
                    (True, 2, 15, True, True),  # locked-style
                    (True, 2, 5, True, True),
                    (True, 3, 5, True, True),
                    (True, 3, 0, True, True),
                    (True, 4, 0, True, True),
                    (True, 2, 0, True, True),
                    (False, 2, 15, True, True),
                    (True, 2, 15, False, False),
                    (True, 3, 5, False, False),
                ):
                    cfgs.append((sname, thr, tp, sl, skip, max_n, cd, sess, roll))

    print(f"Evaluating {len(cfgs)} 5m-clock configs...", flush=True)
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
                yearly[str(int(y))] = float(
                    pd.to_numeric(g["return_pct"], errors="coerce").sum()
                )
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
                "y2026": yearly.get("2026", float("nan")),
                "both_pos": bool(st["sum"] > 0 and su["sum"] > 0),
                "all_years_pos": bool(yearly) and all(v > 0 for v in yearly.values()),
                "beat_15m": bool(sa["sum"] > BASELINE_15M["all_sum"]),
                "score": float(st["sum"] + 1.5 * su["sum"]),
                "yearly": yearly,
            }
        )
        if i == 1 or i % 40 == 0 or i == len(cfgs):
            r = rows[-1]
            print(
                f"  [{i}/{len(cfgs)}] {tag} all={r['all_sum']:.1f} "
                f"unseen={r['unseen_sum']:.1f} n={r['all_n']} beat15={r['beat_15m']}",
                flush=True,
            )

    g = pd.DataFrame(rows)
    g = g.sort_values(
        ["both_pos", "all_years_pos", "all_sum", "unseen_sum"],
        ascending=[False, False, False, False],
    ).reset_index(drop=True)
    g.to_csv(out / "param_explore_5m_clocks.csv", index=False)

    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_n",
        "all_tr",
        "unseen_sum",
        "unseen_ppt",
        "all_mdd",
        "y2026",
        "both_pos",
        "all_years_pos",
        "beat_15m",
    ]
    print("\n=== BASELINE 15m LOCKED ===")
    print(BASELINE_15M)

    print("\n=== TOP 25 by ALL (years/both pos preferred) ===")
    print(g[cols].head(25).to_string(index=False))

    print("\n=== Best that beat 15m locked ===")
    beat = g.loc[g["beat_15m"]].copy()
    print(beat[cols].head(15).to_string(index=False) if len(beat) else "none")

    print("\n=== Locked-style params on 5m clocks ===")
    locked_mask = (
        (g["scheme"] == "fixed_0.60")
        & (g["thr_path"] == 0.55)
        & (g["sl_5m"] == -6.0)
        & (g["skip_wing0"])
        & (g["max_n"] == 2)
        & (g["cd"] == 15)
        & (g["filters"] == "11")
    )
    print(g.loc[locked_mask, cols].to_string(index=False) if locked_mask.any() else "missing")

    # Prefer both_pos + years_pos + max all; else best both_pos
    yp = g.loc[g["both_pos"] & g["all_years_pos"]]
    best = yp.iloc[0] if len(yp) else (g.loc[g["both_pos"]].iloc[0] if g["both_pos"].any() else g.iloc[0])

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
    tr_all.to_csv(out / "trades_all_5m_best.csv", index=False)
    tr_u.to_csv(out / "trades_unseen_5m_best.csv", index=False)

    chosen = best.to_dict()
    chosen["path_min_delay_min"] = PATH_MIN_DELAY
    chosen["entry_clocks"] = "5m"
    chosen["n_clocks"] = len(ENTRY_CLOCKS)
    chosen["baseline_15m"] = BASELINE_15M
    chosen["delta_vs_15m_all"] = float(best["all_sum"]) - BASELINE_15M["all_sum"]
    chosen["delta_vs_15m_unseen"] = float(best["unseen_sum"]) - BASELINE_15M["unseen_sum"]
    (out / "best_params_5m_clocks.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== BEST 5m ===", chosen["tag"])
    print(
        f"ALL={chosen['all_sum']:.2f} (Δ vs 15m {chosen['delta_vs_15m_all']:+.2f}) "
        f"ppt={chosen['all_ppt']:.2f} n={chosen['all_n']} | "
        f"UNSEEN={chosen['unseen_sum']:.2f} (Δ {chosen['delta_vs_15m_unseen']:+.2f}) "
        f"2026={chosen['y2026']}"
    )
    print("Wrote", out)


if __name__ == "__main__":
    main()
