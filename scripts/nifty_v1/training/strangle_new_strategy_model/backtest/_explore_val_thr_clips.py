"""Explore weekly val_thr120 with floors / clips / offsets vs locked month thr."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402

LOT, CAP = 65, 225_000.0
UNSEEN = {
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
MONTH = {
    1: 0.7,
    2: 0.7185,
    3: 0.7465,
    4: 0.7675,
    5: 0.722,
    6: 0.757,
    7: 0.708,
    8: 0.75,
    9: 0.771,
    10: 0.7,
    11: 0.778,
    12: 0.736,
}


def sim(e_in: pd.DataFrame, thr_fn, pack: dict) -> pd.DataFrame:
    e = e_in.loc[e_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr = np.asarray(thr_fn(e), dtype=float)
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
    ).drop_duplicates(["TradeDate", "entry_datetime"])
    cd = pd.Timedelta(minutes=15)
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
            st = pack.get(int(row["trade_id"]))
            if st is None:
                exit_dt = ts + pd.Timedelta(minutes=120)
                ret = np.nan
            else:
                ex = B._simulate_path_exit_pack(st, thr_path=0.45, stop_loss=None)
                exit_dt = pd.Timestamp(ex["exit_datetime"])
                ret = float(ex["return_pct"])
            trades.append({"return_pct": ret, "exit_datetime": exit_dt})
            if n >= 2:
                break
            next_ok = exit_dt + cd
    return pd.DataFrame(trades)


def summ(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"n": 0, "sum": 0.0, "ppt": float("nan"), "win": float("nan")}
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = len(tr)
    s = float(r.sum())
    ppt = abs(s) / 100 * CAP / (LOT * n) if n else float("nan")
    return {
        "n": n,
        "sum": round(s, 2),
        "ppt": round(ppt, 2),
        "win": round(float((r > 0).mean()), 3),
    }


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

    cfgs: list[tuple[str, object]] = [
        ("val_raw", lambda e: e["val_thr120"].astype(float).to_numpy()),
        ("month_locked", lambda e: e["month"].astype(int).map(MONTH).astype(float).to_numpy()),
    ]
    for flo in (0.65, 0.70, 0.72, 0.75):
        cfgs.append(
            (
                f"val_floor_{flo}",
                lambda e, f=flo: np.maximum(e["val_thr120"].astype(float).to_numpy(), f),
            )
        )
    for lo, hi in ((0.65, 0.85), (0.70, 0.85), (0.70, 0.90), (0.72, 0.90), (0.75, 0.90)):
        cfgs.append(
            (
                f"val_clip_{lo}_{hi}",
                lambda e, lo=lo, hi=hi: np.clip(e["val_thr120"].astype(float).to_numpy(), lo, hi),
            )
        )
    for off in (0.05, 0.10, 0.15):
        for lo, hi in ((0.70, 0.90), (0.75, 0.90)):
            cfgs.append(
                (
                    f"val+{off}_clip_{lo}_{hi}",
                    lambda e, off=off, lo=lo, hi=hi: np.clip(
                        e["val_thr120"].astype(float).to_numpy() + off, lo, hi
                    ),
                )
            )

    rows = []
    for tag, fn in cfgs:
        split_stats = {}
        for name, mask in (
            ("all", np.ones(len(entries), dtype=bool)),
            ("tune", ~unseen),
            ("unseen", unseen),
        ):
            sub = entries.loc[mask]
            tr = sim(sub, fn, pack)
            split_stats[name] = summ(tr)
        line = (
            f"{tag:28s} "
            f"ALL={split_stats['all']}  "
            f"TUNE={split_stats['tune']}  "
            f"UNSEEN={split_stats['unseen']}"
        )
        print(line, flush=True)
        row = {"tag": tag}
        for k, st in split_stats.items():
            for m, v in st.items():
                row[f"{k}_{m}"] = v
        rows.append(row)

    g = pd.DataFrame(rows)
    outp = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
        / "explore_val_thr_clips.csv"
    )
    g.to_csv(outp, index=False)
    print("Wrote", outp, flush=True)
    g2 = g.sort_values(["unseen_sum", "tune_sum", "unseen_ppt"], ascending=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "tune_sum",
        "unseen_sum",
        "unseen_ppt",
        "all_n",
        "unseen_n",
    ]
    print("\nTOP by unseen_sum:", flush=True)
    print(g2[cols].head(15).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
