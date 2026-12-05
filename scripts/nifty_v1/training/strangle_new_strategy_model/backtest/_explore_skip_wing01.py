"""Compare skip wing0 vs skip wing0+1 (notebook unchanged)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backtest_strangle_fwd_path_lib as B  # noqa: E402
import _run_1m_sl_reentry_explore as S1  # noqa: E402
from _run_5m_sl_on_adaptive import five_min_sl_scan, mdd_pct, ppt, year_sums  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
BASE, A, LO, HI = 0.75, 0.35, 0.70, 0.90
THR_PATH = 0.45
SL_5M = -4.0
MAX_N, CD = 2, 15
MONTH_MAP = {
    1: 0.55,
    2: 0.66,
    3: 0.74,
    4: 0.80,
    5: 0.67,
    6: 0.77,
    7: 0.63,
    8: 0.75,
    9: 0.81,
    10: 0.55,
    11: 0.83,
    12: 0.71,
}
UNSEEN_YM = {
    (2022, 2),
    (2022, 8),
    (2023, 3),
    (2023, 9),
    (2024, 4),
    (2024, 10),
    (2025, 5),
    (2025, 11),
    (2026, 9),
    (2026, 10),
    (2026, 11),
}


def applied_thr(e: pd.DataFrame) -> np.ndarray:
    mt = e["month"].astype(int).map(MONTH_MAP).astype(float).to_numpy()
    return np.clip(BASE + A * (mt - BASE), LO, HI)


def simulate(entries_in: pd.DataFrame, pack: dict, skip_wings: set[int]) -> pd.DataFrame:
    e = entries_in.copy()
    if skip_wings:
        e = e.loc[~e["wing_k"].astype(int).isin(skip_wings)].copy()
    if e.empty:
        return pd.DataFrame()
    thr = applied_thr(e)
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(CD))
    trades: list[dict] = []
    n_tot = 0
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            n_tot += 1
            st = pack.get(int(row["trade_id"]))
            if st is None:
                path_ex = {
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            else:
                ex = B._simulate_path_exit_pack(
                    st,
                    thr_path=float(THR_PATH),
                    stop_loss=None,
                    path_eff_exit_max=None,
                    sr_break_exit=False,
                )
                path_ex = {
                    "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                    "return_pct": float(ex["return_pct"]),
                    "exit_reason": str(ex["exit_reason"]),
                }
            sl_hit = five_min_sl_scan(
                entry_ts,
                row["ExpiryDate"],
                row["pe_strike"],
                row["ce_strike"],
                SL_5M,
                until=path_ex["exit_datetime"],
            )
            if sl_hit is not None and pd.Timestamp(sl_hit["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl_hit["exit_datetime"])
                ret = float(sl_hit["return_pct"])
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
                    "entry_datetime": entry_ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                }
            )
            if n_tot % 50 == 0:
                print(f"  ...trades {n_tot}", flush=True)
            if n_taken >= int(MAX_N):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def summarize(name: str, tr: pd.DataFrame) -> dict:
    ov = B.summarize_overall(tr)
    ov["ppt"] = ppt(ov)
    ov["mdd"] = mdd_pct(tr)
    n_sl = int((tr["exit_reason"] == "stop_loss_5m").sum()) if len(tr) else 0
    wings = tr["wing_k"].value_counts().sort_index().to_dict() if len(tr) else {}
    print(
        f"{name}: sum={ov['sum_ret']:.2f} ppt={ov['ppt']:.2f} n={ov['n_trades']:.0f} "
        f"mdd={ov['mdd']:.2f}% n_sl={n_sl} wings={wings}",
        flush=True,
    )
    return {
        "name": name,
        "sum_ret": float(ov["sum_ret"]),
        "ppt": float(ov["ppt"]),
        "n": float(ov["n_trades"]),
        "winrate": float(ov["winrate"]),
        "mdd": float(ov["mdd"]),
        "n_sl": n_sl,
        "year_sums": year_sums(tr),
        "wing_counts": {str(k): int(v) for k, v in wings.items()},
    }


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl_explore_skip_wing01"
    )
    out.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen_mask = np.array([k in UNSEEN_YM for k in ym])
    tune_mask = ~unseen_mask
    print(
        f"entries={len(entries):,} wing0={(entries.wing_k==0).sum():,} "
        f"wing1={(entries.wing_k==1).sum():,}",
        flush=True,
    )

    variants = [
        ("skip_wing0_only", {0}),
        ("skip_wing0_and_1", {0, 1}),
        ("skip_wing0_1_2", {0, 1, 2}),
    ]
    rows = []
    for name, skip in variants:
        print(f"\n=== {name} skip={sorted(skip)} ALL ===", flush=True)
        tr_a = simulate(entries, pack, skip)
        print(f"=== {name} UNSEEN ===", flush=True)
        tr_u = simulate(entries.loc[unseen_mask], pack, skip)
        print(f"=== {name} TUNE ===", flush=True)
        tr_t = simulate(entries.loc[tune_mask], pack, skip)
        sa = summarize(f"{name}/ALL", tr_a)
        su = summarize(f"{name}/UNSEEN", tr_u)
        st = summarize(f"{name}/TUNE", tr_t)
        rows.append(
            {
                "variant": name,
                "skip_wings": ",".join(map(str, sorted(skip))),
                "all_sum": sa["sum_ret"],
                "all_ppt": sa["ppt"],
                "all_n": sa["n"],
                "all_mdd": sa["mdd"],
                "tune_sum": st["sum_ret"],
                "tune_n": st["n"],
                "unseen_sum": su["sum_ret"],
                "unseen_n": su["n"],
                "unseen_mdd": su["mdd"],
                "y2026_all": sa["year_sums"].get(2026, float("nan")),
            }
        )
        tr_a.to_csv(out / f"trades_all_{name}.csv", index=False)
        tr_u.to_csv(out / f"trades_unseen_{name}.csv", index=False)

    g = pd.DataFrame(rows)
    base = g.loc[g["variant"] == "skip_wing0_only"].iloc[0]
    g["d_tune"] = g["tune_sum"] - float(base["tune_sum"])
    g["d_unseen"] = g["unseen_sum"] - float(base["unseen_sum"])
    g["d_all"] = g["all_sum"] - float(base["all_sum"])
    g.to_csv(out / "compare_skip_wings.csv", index=False)
    print("\n===== COMPARE vs skip wing0 only =====", flush=True)
    print(g.to_string(index=False), flush=True)
    (out / "compare_summary.json").write_text(
        json.dumps(g.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    print("Wrote", out, flush=True)


if __name__ == "__main__":
    main()
