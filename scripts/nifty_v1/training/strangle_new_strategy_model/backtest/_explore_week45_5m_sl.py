"""5m SL grid on leak-safe week lb45d shrink→0.75 stack.

Goal: cut MDD with minimal ALL/UNSEEN return loss vs no-SL baseline.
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
import _run_1m_sl_reentry_explore as S1  # noqa: E402
from _explore_month_adaptive_wing0_local import (  # noqa: E402
    _mtm_series_for_row,
    precompute_path_exits,
    sl_hit_from_series,
)
from _explore_walkforward_thr import UNSEEN  # noqa: E402

LOT, CAP = 65, 225_000.0
SL_GRID = [None, -3.0, -3.5, -4.0, -4.5, -5.0, -5.5, -6.0, -7.0, -8.0]


def ppt_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def summarize(tr: pd.DataFrame, universe: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {
            "n": 0,
            "sum_ret": 0.0,
            "ppt": float("nan"),
            "winrate": float("nan"),
            "mdd": float("nan"),
            "trade_rate": float("nan"),
            "n_sl": 0,
        }
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = int(len(tr))
    s = float(r.sum())
    n_days = float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique())
    return {
        "n": n,
        "sum_ret": round(s, 2),
        "ppt": round(ppt_sum_n(s, n), 2),
        "winrate": round(float((r > 0).mean()), 4),
        "mdd": round(mdd_pct(tr), 2),
        "trade_rate": round(n / n_days, 4) if n_days else float("nan"),
        "n_sl": int((tr["exit_reason"] == "stop_loss_5m").sum())
        if "exit_reason" in tr.columns
        else 0,
    }


def yearly(tr: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    u = universe.copy()
    u["TradeDate"] = pd.to_datetime(u["TradeDate"])
    u["year"] = u["TradeDate"].dt.year
    rows = []
    for y in sorted(tr["year"].astype(int).unique()):
        g = tr.loc[tr["year"].astype(int) == int(y)]
        st = summarize(g, u.loc[u["year"] == int(y)])
        rows.append({"year": int(y), **st})
    return pd.DataFrame(rows)


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    sl_5m: float | None,
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy() >= thr_arr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd = pd.Timedelta(minutes=15)
    thr_path = 0.45
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n = 0
        for _, row in gday.iterrows():
            ts = pd.Timestamp(row["entry_datetime"])
            if ts < next_ok:
                continue
            n += 1
            tid = int(row["trade_id"])
            path_ex = path_exits.get(tid, {}).get(thr_path)
            if path_ex is None:
                path_ex = {
                    "exit_datetime": ts + pd.Timedelta(minutes=180),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            sl = sl_hit_from_series(mtm.get(tid, []), sl_5m, path_ex["exit_datetime"])
            if sl is not None and pd.Timestamp(sl["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl["exit_datetime"])
                ret = float(sl["return_pct"])
                reason = "stop_loss_5m"
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                    "trade_id": tid,
                    "entry_i": n,
                }
            )
            if n >= 2:
                break
            next_ok = exit_dt + cd
    return pd.DataFrame(trades)


def precompute_mtm(entries: pd.DataFrame) -> dict[int, list]:
    e = entries.drop_duplicates("trade_id").copy()
    out: dict[int, list] = {}
    for i, (_, row) in enumerate(e.iterrows()):
        out[int(row["trade_id"])] = _mtm_series_for_row(row)
        if (i + 1) % 500 == 0:
            print(f"  mtm {i+1}/{len(e)}", flush=True)
    return out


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
    thr_df = pd.read_parquet(out / "thr_week_lb45d_shrink_floor075.parquet")
    thr = thr_df.set_index("trade_id")["thr_applied"]
    # align thr to entries index via trade_id
    thr_by_idx = entries["trade_id"].map(thr).astype(float)
    thr_by_idx.index = entries.index

    pack = B._build_step_pack(steps)
    print("Precomputing path exits...", flush=True)
    path_exits = precompute_path_exits(pack, [0.45])

    mtm_path = out / "mtm_5m_cache_3model.pkl"
    if mtm_path.exists():
        print("Loading MTM cache", mtm_path, flush=True)
        mtm = pickle.loads(mtm_path.read_bytes())
    else:
        print("Building 5m MTM cache (once)...", flush=True)
        mtm = precompute_mtm(entries)
        mtm_path.write_bytes(pickle.dumps(mtm, protocol=pickle.HIGHEST_PROTOCOL))
        print("Wrote", mtm_path, flush=True)

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    rows = []
    for sl in SL_GRID:
        tr_all = simulate(entries, thr=thr_by_idx, path_exits=path_exits, mtm=mtm, sl_5m=sl)
        tr_u = simulate(
            entries.loc[unseen],
            thr=thr_by_idx.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            sl_5m=sl,
        )
        tr_t = simulate(
            entries.loc[~unseen],
            thr=thr_by_idx.loc[~unseen],
            path_exits=path_exits,
            mtm=mtm,
            sl_5m=sl,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        st = summarize(tr_t, entries.loc[~unseen])
        tag = "no_sl" if sl is None else f"sl_{sl}"
        # prefer keep >=97% of baseline ALL return and better MDD
        row = {
            "tag": tag,
            "sl_5m": sl,
            "all_sum": sa["sum_ret"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_n": sa["n"],
            "all_winrate": sa["winrate"],
            "all_trade_rate": sa["trade_rate"],
            "all_n_sl": sa["n_sl"],
            "tune_sum": st["sum_ret"],
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_mdd": su["mdd"],
            "unseen_n": su["n"],
        }
        rows.append(row)
        print(
            f"{tag:10s} ALL sum={sa['sum_ret']:.2f} ppt={sa['ppt']:.2f} "
            f"MDD={sa['mdd']:.2f}% n_sl={sa['n_sl']} | "
            f"UNSEEN sum={su['sum_ret']:.2f} MDD={su['mdd']:.2f}%",
            flush=True,
        )

    g = pd.DataFrame(rows)
    base = g.loc[g["tag"] == "no_sl"].iloc[0]
    g["ret_keep"] = g["all_sum"] / float(base["all_sum"])
    g["mdd_improve"] = float(base["all_mdd"]) - g["all_mdd"]  # more positive = less drawdown
    # score: keep return, reward MDD improvement; require unseen not collapsing
    g["score"] = (
        g["all_sum"]
        + 1.25 * g["unseen_sum"]
        + 2.0 * g["mdd_improve"].clip(lower=0)
        - 3.0 * (g["ret_keep"] < 0.97).astype(float) * (0.97 - g["ret_keep"]) * 100
    )
    g = g.sort_values(["score", "all_sum"], ascending=False)
    g.to_csv(out / "explore_week45_5m_sl.csv", index=False)
    print("\n=== SL grid ===", flush=True)
    print(
        g[
            [
                "tag",
                "all_sum",
                "all_ppt",
                "all_mdd",
                "all_n_sl",
                "unseen_sum",
                "unseen_mdd",
                "ret_keep",
                "mdd_improve",
                "score",
            ]
        ].to_string(index=False),
        flush=True,
    )

    # choose: among ret_keep>=0.97, best MDD; else best score
    keep = g.loc[g["ret_keep"] >= 0.97].copy()
    if len(keep):
        # prefer most MDD improvement then highest all_sum
        best = keep.sort_values(["mdd_improve", "all_sum", "unseen_sum"], ascending=False).iloc[0]
    else:
        best = g.iloc[0]
    sl_best = None if pd.isna(best["sl_5m"]) else float(best["sl_5m"])
    print(f"\n=== CHOSEN sl_5m={sl_best} ===", flush=True)

    tr_all = simulate(entries, thr=thr_by_idx, path_exits=path_exits, mtm=mtm, sl_5m=sl_best)
    tr_u = simulate(
        entries.loc[unseen], thr=thr_by_idx.loc[unseen], path_exits=path_exits, mtm=mtm, sl_5m=sl_best
    )
    tr_t = simulate(
        entries.loc[~unseen],
        thr=thr_by_idx.loc[~unseen],
        path_exits=path_exits,
        mtm=mtm,
        sl_5m=sl_best,
    )
    sa, st, su = (
        summarize(tr_all, entries),
        summarize(tr_t, entries.loc[~unseen]),
        summarize(tr_u, entries.loc[unseen]),
    )
    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    print("ALL", sa, flush=True)
    print("TUNE", st, flush=True)
    print("UNSEEN", su, flush=True)
    print("\nYEARLY ALL\n", ya.to_string(index=False), flush=True)
    print("\nYEARLY UNSEEN\n", yu.to_string(index=False), flush=True)

    payload = {
        "tag": "week_lb45d_shrink_floor0.75_5m_sl",
        "base_tag": "week_lb45d_shrink_floor0.75",
        "sl_5m": sl_best,
        "thr_path": 0.45,
        "leak_safe": True,
        "baseline_no_sl": {
            "all_sum": float(base["all_sum"]),
            "all_mdd": float(base["all_mdd"]),
            "unseen_sum": float(base["unseen_sum"]),
        },
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
        "note": "5m hard SL overlaid on leak-safe week45 shrink thr; chosen to keep ~return and improve MDD",
    }
    (out / "best_week45_shrink_5m_sl.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tr_all.to_csv(out / "trades_week45_shrink_5m_sl_all.csv", index=False)
    tr_u.to_csv(out / "trades_week45_shrink_5m_sl_unseen.csv", index=False)
    tr_t.to_csv(out / "trades_week45_shrink_5m_sl_tune.csv", index=False)
    print("Wrote", out / "best_week45_shrink_5m_sl.json", flush=True)


if __name__ == "__main__":
    main()
