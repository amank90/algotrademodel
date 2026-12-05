"""Reprice locked month-adaptive trades with +1m fill lag on entry/path only.

Decisions are frozen from the no-lag backtest (same trades, same exit_reason,
same decision clocks — including the same 6 SL exits).

Fill / return rules:
  entry decision T_e → sell at T_e+1m
  path/hold exit decision T_x → buyback at T_x+1m
  SL exit decision T_x → buyback at T_x (NO lag)
"""
from __future__ import annotations

import json
import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import backtest_strangle_fwd_path_lib as B  # noqa: E402
import _run_1m_sl_reentry_explore as S1  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
FILL_LAG_MIN = 1
SESSION_EOD = dt_time(15, 15)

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


def ppt_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_fill_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def summ(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"n": 0, "sum": 0.0, "ppt": float("nan"), "wr": float("nan"), "mdd": float("nan")}
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    n = int(len(tr))
    return {
        "n": n,
        "sum": float(r.sum()),
        "ppt": ppt_sum_n(float(r.sum()), n),
        "wr": float((r > 0).mean()),
        "mdd": mdd_pct(tr),
    }


def fill_lag_ts(decision_ts: pd.Timestamp, lag_min: int = FILL_LAG_MIN) -> pd.Timestamp:
    ts = pd.Timestamp(decision_ts).floor("min") + pd.Timedelta(minutes=int(lag_min))
    eod = pd.Timestamp.combine(ts.normalize().date(), SESSION_EOD)
    return min(ts, eod)


def _pe_ce_minute(day, expiry, pe_strike, ce_strike):
    tape = S1.day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None, None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None, None
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute").sort_index()
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute").sort_index()
    return pe, ce


def _close_sum_at(pe: pd.DataFrame, ce: pd.DataFrame, want: pd.Timestamp):
    want = pd.Timestamp(want).floor("min")
    day = want.normalize()
    eod = pd.Timestamp.combine(day.date(), SESSION_EOD)
    common = pe.index.intersection(ce.index)
    if want in common:
        ts = want
    else:
        after = common[(common >= want) & (common <= eod)]
        if len(after):
            ts = pd.Timestamp(after[0])
        else:
            before = common[common <= want]
            if not len(before):
                return None
            ts = pd.Timestamp(before[-1])
    pe_px = float(pe.at[ts, "Option_Close"])
    ce_px = float(ce.at[ts, "Option_Close"])
    if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
        return None
    return pe_px + ce_px, ts


def reprice_row(row: pd.Series, lag_min: int = FILL_LAG_MIN) -> dict | None:
    entry_dec = pd.Timestamp(row["entry_datetime"])
    exit_dec = pd.Timestamp(row["exit_datetime"])
    reason = str(row["exit_reason"])
    is_sl = reason == "stop_loss_5m"

    entry_want = fill_lag_ts(entry_dec, lag_min)
    exit_want = exit_dec.floor("min") if is_sl else fill_lag_ts(exit_dec, lag_min)

    pe, ce = _pe_ce_minute(
        entry_dec.normalize(), row["ExpiryDate"], row["pe_strike"], row["ce_strike"]
    )
    if pe is None or ce is None:
        return None
    ent = _close_sum_at(pe, ce, entry_want)
    ex = _close_sum_at(pe, ce, exit_want)
    if ent is None or ex is None:
        return None
    entry_raw, entry_fill = ent
    exit_raw, exit_fill = ex
    ret = float(S1.capital_return(entry_raw, exit_raw))
    if not np.isfinite(ret):
        return None

    out = row.to_dict()
    out["entry_decision_datetime"] = entry_dec
    out["exit_decision_datetime"] = exit_dec
    out["entry_fill_datetime"] = entry_fill
    out["exit_fill_datetime"] = exit_fill
    out["exit_fill_lag_min"] = 0 if is_sl else int(lag_min)
    out["return_pct_nolag"] = float(row["return_pct"])
    out["return_pct"] = ret
    out["fill_lag_min"] = int(lag_min)
    return out


def reprice_trades(tr: pd.DataFrame, entries: pd.DataFrame, lag_min: int = FILL_LAG_MIN) -> pd.DataFrame:
    need = ["trade_id", "ExpiryDate", "pe_strike", "ce_strike"]
    meta = entries[need].drop_duplicates("trade_id")
    t = tr.merge(meta, on="trade_id", how="left", suffixes=("", "_e"))
    if "pe_strike_e" in t.columns:
        t["pe_strike"] = t["pe_strike"].fillna(t["pe_strike_e"])
        t["ce_strike"] = t["ce_strike"].fillna(t["ce_strike_e"])
    rows = []
    n_fail = 0
    for i, (_, row) in enumerate(t.iterrows(), 1):
        r = reprice_row(row, lag_min=lag_min)
        if r is None:
            n_fail += 1
            continue
        rows.append(r)
        if i % 50 == 0 or i == len(t):
            print(f"  repriced {i}/{len(t)} fail={n_fail}", flush=True)
    print(f"  done n={len(rows)} fail={n_fail}", flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    repo = B.find_repo_dir()
    out = (
        repo
        / "data/backtests/v1/nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl"
    )
    enr = (
        repo
        / "data/backtests/v1/nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
        / "scored_book_trend"
    )
    lag_dir = out / "fill_lag_1m"
    lag_dir.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    tr_all0 = pd.read_csv(out / "trades_all.csv")
    tr_u0 = pd.read_csv(out / "trades_unseen.csv")
    tr_t0 = pd.read_csv(out / "trades_tune.csv")
    for df in (tr_all0, tr_u0, tr_t0):
        df["entry_datetime"] = pd.to_datetime(df["entry_datetime"])
        df["exit_datetime"] = pd.to_datetime(df["exit_datetime"])

    print(
        f"Frozen decisions from no-lag trades: n={len(tr_all0)} "
        f"SL={(tr_all0.exit_reason == 'stop_loss_5m').sum()}",
        flush=True,
    )
    print("Repricing ALL...", flush=True)
    tr_all = reprice_trades(tr_all0, entries)
    print("Repricing UNSEEN...", flush=True)
    tr_u = reprice_trades(tr_u0, entries)
    print("Repricing TUNE...", flush=True)
    tr_t = reprice_trades(tr_t0, entries)

    sa, su, st = summ(tr_all), summ(tr_u), summ(tr_t)
    sa0, su0 = summ(tr_all0.assign(exit_fill_datetime=tr_all0["exit_datetime"])), summ(
        tr_u0.assign(exit_fill_datetime=tr_u0["exit_datetime"])
    )

    yearly = {}
    if len(tr_all):
        for y, g in tr_all.groupby("year"):
            yearly[str(int(y))] = float(pd.to_numeric(g["return_pct"], errors="coerce").sum())

    exits = tr_all["exit_reason"].value_counts().to_dict() if len(tr_all) else {}
    n_sl = int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0

    tr_all.to_csv(lag_dir / "trades_all_fill_lag_1m.csv", index=False)
    tr_u.to_csv(lag_dir / "trades_unseen_fill_lag_1m.csv", index=False)
    tr_t.to_csv(lag_dir / "trades_tune_fill_lag_1m.csv", index=False)

    chosen = {
        "fill_lag_min": FILL_LAG_MIN,
        "sl_fill_lag_min": 0,
        "decisions": "frozen_from_nolag_trades",
        "note": (
            "Same trade list / exit reasons / decision clocks as no-lag lock. "
            "Entry fill T_e+1m; path/hold exit fill T_x+1m; SL exit fill at T_x (no lag). "
            "Only return_pct is recomputed from tape."
        ),
        "all_sum": sa["sum"],
        "all_ppt": sa["ppt"],
        "all_n": sa["n"],
        "all_mdd": sa["mdd"],
        "all_wr": sa["wr"],
        "tune_sum": st["sum"],
        "unseen_sum": su["sum"],
        "unseen_ppt": su["ppt"],
        "unseen_n": su["n"],
        "n_sl_5m": n_sl,
        "exits": exits,
        "yearly_all": yearly,
        "baseline_nolag": {
            "all_sum": sa0["sum"],
            "all_n": sa0["n"],
            "unseen_sum": su0["sum"],
            "n_sl_5m": int((tr_all0.exit_reason == "stop_loss_5m").sum()),
            "exits": tr_all0.exit_reason.value_counts().to_dict(),
        },
        "delta_vs_nolag_all": sa["sum"] - sa0["sum"],
        "delta_vs_nolag_unseen": su["sum"] - su0["sum"],
    }
    (lag_dir / "best_params_fill_lag_1m.json").write_text(
        json.dumps(chosen, indent=2, default=str), encoding="utf-8"
    )

    print("\n=== +1m FILL LAG (decisions frozen; SL fill no lag) ===")
    print(
        f"ALL={sa['sum']:.2f} ppt={sa['ppt']:.2f} n={sa['n']} MDD={sa['mdd']:.2f}% | "
        f"UNSEEN={su['sum']:.2f} n={su['n']} SL={n_sl}"
    )
    print("exits", exits)
    print(
        f"no-lag ALL={sa0['sum']:.2f} n={sa0['n']} SL="
        f"{chosen['baseline_nolag']['n_sl_5m']} | delta ALL={chosen['delta_vs_nolag_all']:+.2f}"
    )
    print("yearly", yearly)
    print("Wrote", lag_dir)


if __name__ == "__main__":
    main()
