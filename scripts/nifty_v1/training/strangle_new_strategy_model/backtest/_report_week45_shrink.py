"""Detailed report for leak-safe: week lb45d thr, shrink to 0.75, floor 0.75."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_walkforward_thr import (  # noqa: E402
    UNSEEN,
    apply_post,
    build_path_exit_cache,
    simulate_with_row_thr,
)
from _explore_wf_thr_target90 import fit_thr_by_week  # noqa: E402

LOT, CAP = 65, 225_000.0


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
            "n_days": 0.0,
            "trade_rate": float("nan"),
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
        "n_days": n_days,
        "trade_rate": round(n / n_days, 4) if n_days else float("nan"),
    }


def yearly(tr: pd.DataFrame, universe: pd.DataFrame) -> pd.DataFrame:
    rows = []
    u = universe.copy()
    u["TradeDate"] = pd.to_datetime(u["TradeDate"])
    u["year"] = u["TradeDate"].dt.year
    for y in sorted(tr["year"].astype(int).unique()):
        g = tr.loc[tr["year"].astype(int) == int(y)]
        uni = u.loc[u["year"] == int(y)]
        st = summarize(g, uni)
        rows.append({"year": int(y), **st})
    return pd.DataFrame(rows)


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
    pack = B._build_step_pack(pd.read_parquet(enr / "scored_path_steps_trend.parquet"))
    path_exits = build_path_exit_cache(pack, 0.45)

    print("Fitting week lb45d thr (past 45d only)...", flush=True)
    thr_raw = fit_thr_by_week(entries, path_exits, lookback_days=45)
    thr = apply_post(0.75 + 0.35 * (thr_raw - 0.75), floor=0.75, hi=0.90)

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    tr_all = simulate_with_row_thr(entries, thr, path_exits)
    tr_t = simulate_with_row_thr(entries.loc[~unseen], thr.loc[~unseen], path_exits)
    tr_u = simulate_with_row_thr(entries.loc[unseen], thr.loc[unseen], path_exits)

    sa = summarize(tr_all, entries)
    st = summarize(tr_t, entries.loc[~unseen])
    su = summarize(tr_u, entries.loc[unseen])

    print("\n=== OVERALL ===", flush=True)
    for name, s in (("ALL", sa), ("TUNE", st), ("UNSEEN", su)):
        print(
            f"{name}: n={s['n']} sum_ret={s['sum_ret']} ppt={s['ppt']} "
            f"winrate={s['winrate']} trade_rate={s['trade_rate']}/day "
            f"days={s['n_days']} MDD={s['mdd']}%",
            flush=True,
        )

    ya = yearly(tr_all, entries)
    yu = yearly(tr_u, entries.loc[unseen])
    yt = yearly(tr_t, entries.loc[~unseen])
    print("\n=== YEARLY ALL ===", flush=True)
    print(ya.to_string(index=False), flush=True)
    print("\n=== YEARLY TUNE ===", flush=True)
    print(yt.to_string(index=False), flush=True)
    print("\n=== YEARLY UNSEEN ===", flush=True)
    print(yu.to_string(index=False), flush=True)

    # thr diagnostics
    print("\n=== THR diagnostics ===", flush=True)
    print(
        f"raw week thr mean/min/max={thr_raw.mean():.3f}/{thr_raw.min():.3f}/{thr_raw.max():.3f}",
        flush=True,
    )
    print(
        f"applied thr mean/min/max={thr.mean():.3f}/{thr.min():.3f}/{thr.max():.3f}",
        flush=True,
    )
    print(f"share at floor 0.75={(thr <= 0.7500001).mean():.3f}", flush=True)

    payload = {
        "tag": "week_lb45d_shrink_floor0.75",
        "rule": "each OOT week: fit thr on TradeDates in [mon-45d, mon); then thr=clip(0.75+0.35*(fit-0.75), 0.75, 0.90)",
        "leak_safe": True,
        "thr_path": 0.45,
        "sl_5m": None,
        "skip_wing0": True,
        "block_sess_roll15": True,
        "max_n": 2,
        "cd": 15,
        "path_first_horizon_min": 180,
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "yearly_tune": yt.to_dict(orient="records"),
        "yearly_unseen": yu.to_dict(orient="records"),
    }
    (out / "report_week_lb45d_shrink_floor075.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_week_lb45d_shrink_floor075_all.csv", index=False)
    tr_u.to_csv(out / "trades_week_lb45d_shrink_floor075_unseen.csv", index=False)
    thr_df = entries[["trade_id", "TradeDate", "year", "month", "oot_monday", "p120"]].copy()
    thr_df["thr_raw_week45"] = thr_raw.to_numpy()
    thr_df["thr_applied"] = thr.to_numpy()
    thr_df.to_parquet(out / "thr_week_lb45d_shrink_floor075.parquet", index=False)
    print("Wrote report + trades + thr parquet ->", out, flush=True)


if __name__ == "__main__":
    main()
