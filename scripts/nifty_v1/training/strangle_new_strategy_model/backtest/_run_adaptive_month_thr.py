"""Fine-tune calendar-month / val-adaptive p120 thresholds.

Fits a per-calendar-month thr on TUNE months only, then applies
  thr = clip(base + a * (month_thr - base), lo, hi)
on the current 2026-balanced stack (skip wing0, S/R, thr_path=0.45, no SL).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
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
BASE = 0.75
THR_PATH = 0.45
SHRINK_A = 0.35
LO, HI = 0.70, 0.90


def ppt(ov: dict) -> float:
    n, s = ov["n_trades"], ov["sum_ret"]
    return abs(s) / 100 * CAP / (LOT * n) if n else float("nan")


def year_sums(tr: pd.DataFrame) -> dict[int, float]:
    if tr is None or tr.empty:
        return {}
    t = tr.copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    return {int(y): float(s) for y, s in t.groupby("year")["ret"].sum().items()}


def fit_month_map(entries: pd.DataFrame, tune_mask: np.ndarray, pack: dict) -> dict[int, float]:
    """Per-calendar-month thr on TUNE only. Search uses wide clip so low thrs are reachable."""
    month_map: dict[int, float] = {}
    for m in range(1, 13):
        best_s, best_thr = -1e18, BASE
        mask = tune_mask & (entries["month"].astype(int).to_numpy() == m)
        for thr in np.round(np.arange(0.55, 0.86, 0.01), 2):
            tr = simulate(
                entries.loc[mask],
                thr_mode="fixed",
                thr_fixed=float(thr),
                pack=pack,
                lo=0.05,
                hi=0.95,
            )
            s = float(pd.to_numeric(tr["return_pct"], errors="coerce").sum()) if len(tr) else -1e18
            if s > best_s:
                best_s, best_thr = s, float(thr)
        month_map[m] = best_thr
    return month_map


def row_thresholds(
    e: pd.DataFrame,
    *,
    thr_mode: str,
    thr_fixed: float = BASE,
    month_map: dict[int, float] | None = None,
    shrink_a: float = SHRINK_A,
    lo: float = LO,
    hi: float = HI,
    offset: float = 0.0,
) -> np.ndarray:
    if thr_mode == "fixed":
        thr = np.full(len(e), float(thr_fixed))
    elif thr_mode == "val":
        thr = e["val_thr120"].astype(float).to_numpy() + float(offset)
    elif thr_mode == "month_delta_shrink":
        assert month_map is not None
        mt = e["month"].astype(int).map(month_map).astype(float).to_numpy()
        thr = float(thr_fixed) + float(shrink_a) * (mt - float(thr_fixed))
    else:
        raise ValueError(thr_mode)
    return np.clip(thr, float(lo), float(hi))


def simulate(
    entries_in: pd.DataFrame,
    *,
    pack: dict,
    thr_mode: str = "month_delta_shrink",
    thr_fixed: float = BASE,
    month_map: dict[int, float] | None = None,
    shrink_a: float = SHRINK_A,
    lo: float = LO,
    hi: float = HI,
    offset: float = 0.0,
    thr_path: float = THR_PATH,
    max_n: int = 2,
    cd: int = 15,
) -> pd.DataFrame:
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr = row_thresholds(
        e,
        thr_mode=thr_mode,
        thr_fixed=thr_fixed,
        month_map=month_map,
        shrink_a=shrink_a,
        lo=lo,
        hi=hi,
        offset=offset,
    )
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(cd))
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            st = pack.get(int(row["trade_id"]))
            if st is None:
                exit_dt = entry_ts + pd.Timedelta(minutes=120)
                ret = np.nan
                reason = "no_path"
            else:
                ex = B._simulate_path_exit_pack(
                    st,
                    thr_path=float(thr_path),
                    stop_loss=None,
                    path_eff_exit_max=None,
                    sr_break_exit=False,
                )
                exit_dt = pd.Timestamp(ex["exit_datetime"])
                ret = float(ex["return_pct"])
                reason = str(ex["exit_reason"])
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": entry_ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "entry_i": n_taken,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                    "val_thr120": float(row["val_thr120"]),
                }
            )
            if n_taken >= int(max_n):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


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
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_adaptive_thr"
    )
    out.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen_mask = np.array([k in UNSEEN_YM for k in ym])
    tune_mask = ~unseen_mask

    print("Fitting calendar-month thr map on TUNE...")
    month_map = fit_month_map(entries, tune_mask, pack)
    print(month_map)
    (out / "month_thr_map_tune.json").write_text(
        json.dumps({str(k): v for k, v in month_map.items()}, indent=2), encoding="utf-8"
    )
    applied = {
        m: float(np.clip(BASE + SHRINK_A * (month_map[m] - BASE), LO, HI)) for m in range(1, 13)
    }
    print("Applied thr (base + a*(map-base), clipped):", applied)

    kw = dict(
        pack=pack,
        thr_mode="month_delta_shrink",
        thr_fixed=BASE,
        month_map=month_map,
        shrink_a=SHRINK_A,
        lo=LO,
        hi=HI,
        thr_path=THR_PATH,
    )
    tr_a = simulate(entries, **kw)
    tr_u = simulate(entries.loc[unseen_mask], **kw)
    tr_t = simulate(entries.loc[tune_mask], **kw)
    oa, ou, ot = map(B.summarize_overall, (tr_a, tr_u, tr_t))
    oa["ppt"], ou["ppt"] = ppt(oa), ppt(ou)

    print("\n=== ALL ===", round(oa["sum_ret"], 2), "ppt", round(oa["ppt"], 2))
    print(B.summarize_by_year(tr_a).to_string(index=False))
    print("\n=== UNSEEN ===", round(ou["sum_ret"], 2))
    print(B.summarize_by_year(tr_u).to_string(index=False))
    print("\n=== TUNE ymin ===", min(year_sums(tr_t).values()))

    chosen = {
        "thr_mode": "month_delta_shrink",
        "base": BASE,
        "shrink_a": SHRINK_A,
        "lo": LO,
        "hi": HI,
        "thr_path": THR_PATH,
        "stop_loss": None,
        "skip_wing0": True,
        "block_sess_break": True,
        "block_roll15_break": True,
        "max_n": 2,
        "cd": 15,
        "month_map_tune": month_map,
        "applied_month_thr": applied,
        "all_sum": float(oa["sum_ret"]),
        "all_ppt": float(oa["ppt"]),
        "unseen_sum": float(ou["sum_ret"]),
        "unseen_ppt": float(ou["ppt"]),
        "yearly_all": {str(int(r.year)): float(r.sum_ret) for r in B.summarize_by_year(tr_a).itertuples()},
        "yearly_unseen": {
            str(int(r.year)): float(r.sum_ret) for r in B.summarize_by_year(tr_u).itertuples()
        },
        "note": (
            "Per-calendar-month thr fit on TUNE, shrunk toward 0.75 with a=0.35. "
            "Raw weekly val_thr120 (~0.61) was too loose; month map works better."
        ),
    }
    (out / "best_params.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
    tr_a.to_csv(out / "trades_all_chosen.csv", index=False)
    tr_u.to_csv(out / "trades_unseen_chosen.csv", index=False)
    print("Wrote", out)


if __name__ == "__main__":
    main()
