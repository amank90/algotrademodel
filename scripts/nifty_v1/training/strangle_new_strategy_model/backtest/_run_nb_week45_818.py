"""Execute locked week45 81.8 stack and write best_params / trades (notebook parity)."""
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

REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
THR_BASE, THR_SHRINK_A, THR_FLOOR, THR_HI = 0.72, 0.55, 0.75, 0.90
THR_PATH, SL_5M = 0.45, -4.0
MAX_N, CD_MIN = 2, 15
WINGS_ALLOW = {1, 2, 3, 4}
MAX_SR_MINS_15 = 5.0
PREFER_LOWER_WING = True
BLOCK_SESS_BREAK = True
BLOCK_ROLL15_BREAK = True
UNSEEN_YM = {
    (2022, 2), (2022, 8),
    (2023, 3), (2023, 9),
    (2024, 4), (2024, 10),
    (2025, 5), (2025, 11),
    (2026, 9), (2026, 10), (2026, 11),
}
ENR_DIR = (
    REPO / "data" / "backtests" / "v1" / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
    / "scored_book_trend"
)
OUT_DIR = (
    REPO / "data" / "backtests" / "v1" / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl"
)
THR_PARQUET = OUT_DIR / "thr_week45_trend_to80_best.parquet"
MTM_CACHE = OUT_DIR / "mtm_5m_cache_3model.pkl"


def ppt_from_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def year_sums(tr: pd.DataFrame) -> dict[int, float]:
    if tr is None or tr.empty:
        return {}
    t = tr.copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    return {int(y): float(s) for y, s in t.groupby("year")["ret"].sum().items()}


def unseen_months_by_year() -> dict[int, list[int]]:
    by_y: dict[int, list[int]] = {}
    for y, m in sorted(UNSEEN_YM):
        by_y.setdefault(int(y), []).append(int(m))
    return by_y


def trade_rate(tr, universe):
    n_days = float(pd.to_datetime(universe["TradeDate"]).dt.normalize().nunique())
    n = float(len(tr)) if tr is not None and len(tr) else 0.0
    return n_days, (n / n_days if n_days else float("nan"))


def yearly_table(tr, universe):
    if tr is None or tr.empty:
        return pd.DataFrame()
    base = B.summarize_by_year(tr)
    c = universe.copy()
    c["_td"] = pd.to_datetime(c["TradeDate"]).dt.normalize()
    days_by_y = c.groupby(c["_td"].dt.year)["_td"].nunique().to_dict()
    unseen_y = unseen_months_by_year()
    rows = []
    for _, r in base.iterrows():
        y = int(r["year"])
        n = int(r["n_trades"])
        s = float(r["sum_ret"])
        n_days = int(days_by_y.get(y, 0))
        g = tr.loc[tr["year"].astype(int) == y]
        months = unseen_y.get(y, [])
        rows.append(
            {
                "year": y,
                "n_trades": n,
                "n_days": n_days,
                "trade_rate": (n / n_days) if n_days else float("nan"),
                "winrate": float(r["winrate"]),
                "mean_ret": float(r["mean_ret"]),
                "sum_ret": s,
                "ppt": ppt_from_sum_n(s, n),
                "mdd_pct": mdd_pct(g),
                "unseen_months": ",".join(f"{m:02d}" for m in months) if months else "",
                "n_unseen_months": len(months),
            }
        )
    return pd.DataFrame(rows)


def sl_hit_from_mtm(series, sl_limit, until):
    if sl_limit is None or not series:
        return None
    until = pd.Timestamp(until)
    for ts, ret in series:
        ts = pd.Timestamp(ts)
        if ts > until:
            break
        if np.isfinite(ret) and float(ret) < float(sl_limit):
            return {"exit_datetime": ts, "return_pct": float(ret), "exit_reason": "stop_loss_5m"}
    return None


def simulate(entries_in, pack, thr, mtm):
    e = entries_in.loc[entries_in["wing_k"].astype(int).isin(WINGS_ALLOW)].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy(dtype=float) >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        block_sess_break=BLOCK_SESS_BREAK,
        block_roll15_break=BLOCK_ROLL15_BREAK,
        max_sr_mins_15=MAX_SR_MINS_15,
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "wing_k", "score_use"],
        ascending=[True, True, True, False],
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd = pd.Timedelta(minutes=CD_MIN)
    trades = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(
            ["entry_datetime", "wing_k", "score_use"], ascending=[True, True, False]
        )
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            ts = pd.Timestamp(row["entry_datetime"])
            if ts < next_ok:
                continue
            n_taken += 1
            tid = int(row["trade_id"])
            st = pack.get(tid)
            if st is None:
                path_ex = {
                    "exit_datetime": ts + pd.Timedelta(minutes=180),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            else:
                ex = B._simulate_path_exit_pack(st, thr_path=THR_PATH, stop_loss=None)
                path_ex = {
                    "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                    "return_pct": float(ex["return_pct"]),
                    "exit_reason": str(ex["exit_reason"]),
                }
            sl = sl_hit_from_mtm(mtm.get(tid, []), SL_5M, path_ex["exit_datetime"])
            if sl is not None and pd.Timestamp(sl["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt, ret, reason = (
                    pd.Timestamp(sl["exit_datetime"]),
                    float(sl["return_pct"]),
                    "stop_loss_5m",
                )
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "trade_id": tid,
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "entry_i": n_taken,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                }
            )
            if n_taken >= MAX_N:
                break
            next_ok = exit_dt + cd
    return pd.DataFrame(trades)


def main() -> None:
    entries = pd.read_parquet(ENR_DIR / "scored_entries_trend.parquet")
    steps = pd.read_parquet(ENR_DIR / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    tdf = pd.read_parquet(THR_PARQUET)
    thr = entries["trade_id"].map(tdf.set_index("trade_id")["thr_applied"]).astype(float)
    thr.index = entries.index
    mtm = pickle.loads(MTM_CACHE.read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN_YM for k in ym])

    tr_all = simulate(entries, pack, thr, mtm)
    tr_u = simulate(entries.loc[unseen], pack, thr.loc[unseen], mtm)
    tr_t = simulate(entries.loc[~unseen], pack, thr.loc[~unseen], mtm)

    def ov(tr, uni):
        o = B.summarize_overall(tr)
        n_days, trate = trade_rate(tr, uni)
        o["ppt"] = ppt_from_sum_n(o["sum_ret"], int(o["n_trades"]))
        o["n_days"] = n_days
        o["trade_rate"] = trate
        o["mdd"] = mdd_pct(tr)
        return o

    oa, ou, ot = ov(tr_all, entries), ov(tr_u, entries.loc[unseen]), ov(tr_t, entries.loc[~unseen])
    print("ALL", oa)
    print("UNSEEN", ou)
    print("TUNE", ot)
    ya = yearly_table(tr_all, entries)
    yu = yearly_table(tr_u, entries.loc[unseen])
    print(ya.to_string(index=False))

    params = {
        "tag": "b072_a055_w1234_sr5",
        "leak_safe": True,
        "thr_mode": "week_lb45d_shrink_floor",
        "thr_base": THR_BASE,
        "thr_shrink_a": THR_SHRINK_A,
        "thr_floor": THR_FLOOR,
        "thr_hi": THR_HI,
        "thr_rule": "week lb45d raw; thr=clip(0.72+0.55*(raw-0.72), floor=0.75, hi=0.90); flat across wings",
        "wings_allow": sorted(WINGS_ALLOW),
        "max_sr_mins_15": MAX_SR_MINS_15,
        "prefer_lower_wing": PREFER_LOWER_WING,
        "thr_path": THR_PATH,
        "sl_5m": SL_5M,
        "path_stop_loss": None,
        "block_sess_break": BLOCK_SESS_BREAK,
        "block_roll15_break": BLOCK_ROLL15_BREAK,
        "max_n": MAX_N,
        "cd": CD_MIN,
        "unseen_months": [list(x) for x in sorted(UNSEEN_YM)],
        "unseen_months_by_year": {str(k): v for k, v in unseen_months_by_year().items()},
        "all_sum": float(oa["sum_ret"]),
        "all_ppt": float(oa["ppt"]),
        "all_n_trades": float(oa["n_trades"]),
        "all_n_days": float(oa["n_days"]),
        "all_trade_rate": float(oa["trade_rate"]),
        "unseen_sum": float(ou["sum_ret"]),
        "unseen_trade_rate": float(ou["trade_rate"]),
        "mdd_all_pct": float(oa["mdd"]),
        "n_sl_5m": int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0,
        "yearly_all": {str(k): v for k, v in year_sums(tr_all).items()},
        "yearly_unseen": {str(k): v for k, v in year_sums(tr_u).items()},
        "yearly_all_detail": ya.to_dict(orient="records"),
        "yearly_unseen_detail": yu.to_dict(orient="records"),
        "note": "Leak-safe week45 thr + wings 1-4 + sr_mins<=5 + path 0.45 + 5m SL -4.0 (ALL≈81.8)",
    }
    (OUT_DIR / "best_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    ya.to_csv(OUT_DIR / "yearly_all.csv", index=False)
    yu.to_csv(OUT_DIR / "yearly_unseen.csv", index=False)
    tr_all.to_csv(OUT_DIR / "trades_all.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen.csv", index=False)
    tr_t.to_csv(OUT_DIR / "trades_tune.csv", index=False)
    print("Wrote best_params.json + trades to", OUT_DIR)


if __name__ == "__main__":
    main()
