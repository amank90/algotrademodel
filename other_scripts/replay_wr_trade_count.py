"""Replay entry/exit rules on trade-detail CSVs — target WR>=65% with enough trades."""
from __future__ import annotations

import itertools
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BT_DIR = REPO / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
ALLOC = 25_000.0
COST = 2.25
BOOK = 100_000.0


def load_detail(tag: str | None = None) -> pd.DataFrame:
    if tag:
        f = BT_DIR / f"short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_{tag}.csv"
    else:
        files = sorted(BT_DIR.glob("short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_*.csv"))
        f = files[-1]
    return pd.read_csv(f, parse_dates=["trade_date"])


def net_from_prem(prem: float, alloc: float, sl: float) -> float:
    prem = max(prem, -sl)
    gross = prem / 100.0 * alloc
    if prem <= -sl:
        gross = max(gross, -alloc * sl / 100.0)
    return gross - alloc * COST / 100.0


def simulate(
    df: pd.DataFrame,
    prob_lo: float,
    prob_hi: float,
    edge_min: float,
    tp: float,
    sl: float,
    green_min: float,
    soft_sl: float,
    max_sl_month: int = 99,
    max_trades_month: int = 99,
) -> dict:
    cap = BOOK
    wins = losses = n = 0
    month_sl: dict[str, int] = {}
    month_tr: dict[str, int] = {}

    for _, r in df.iterrows():
        if not r.traded:
            p2 = float(r.prob_2) if pd.notna(r.prob_2) else np.nan
            if not (prob_lo < p2 < prob_hi):
                continue
            edge = float(r.sell_edge) if pd.notna(r.get("sell_edge", np.nan)) else np.nan
            if pd.notna(edge) and edge <= edge_min:
                continue
            # no trade day — can't replay without full sim
            continue

        p2 = float(r.prob_2)
        if not (prob_lo < p2 < prob_hi):
            continue
        edge = float(r.sell_edge) if pd.notna(r.sell_edge) else float(r.prob_0 - r.prob_2)
        if edge <= edge_min:
            continue

        mk = str(r.calendar_month) if "calendar_month" in r else str(r.trade_date)[:7]
        if month_tr.get(mk, 0) >= max_trades_month:
            continue
        if month_sl.get(mk, 0) >= max_sl_month:
            continue

        prem = float(r.raw_pnl_pct)
        ex = str(r.exit_reason)
        alloc = float(r.effective_trade_allocation or r.trade_allocation or ALLOC)
        if alloc <= 0:
            alloc = ALLOC

        # Replay exits on observed premium path (approximate via exit reason + raw_pnl)
        if prem >= tp:
            prem, ex = tp, "take_profit"
        elif ex == "green_exit" and prem < green_min:
            pass
        elif ex in ("soft_stop", "session_end") and prem <= -soft_sl:
            prem = max(prem, -soft_sl)
            ex = "soft_stop"
        hit_sl = prem <= -sl or ex == "stop_loss"
        if hit_sl:
            prem = -sl
            ex = "stop_loss"

        net = net_from_prem(prem, alloc, sl)
        cap += net
        n += 1
        month_tr[mk] = month_tr.get(mk, 0) + 1
        if net > 0:
            wins += 1
        else:
            losses += 1
        if ex == "stop_loss":
            month_sl[mk] = month_sl.get(mk, 0) + 1

    wr = wins / n if n else 0.0
    return {"n": n, "wr": wr, "ret": cap / BOOK - 1, "wins": wins, "losses": losses}


def main() -> None:
    for tag in ["20260618_005401", "20260618_015907"]:
        df = load_detail(tag)
        traded = df[df.traded]
        print(f"\n=== Source {tag}: {len(traded)} traded days, baseline WR {(traded.pnl_amount>0).mean():.1%} ===")

        best: list[tuple] = []
        for prob_lo, prob_hi in [(0.10, 0.18), (0.11, 0.17), (0.11, 0.20), (0.10, 0.22), (0.09, 0.20)]:
            for edge in [-0.12, -0.10, -0.08]:
                for tp in [6.0, 8.0, 10.0]:
                    for green in [2.5, 3.0, 3.5, 4.0]:
                        for soft in [1.0, 1.5, 2.0]:
                            for max_sl in [2, 3, 99]:
                                r = simulate(
                                    df, prob_lo, prob_hi, edge, tp, 10.0, green, soft, max_sl, 12
                                )
                                if r["n"] >= 50 and r["wr"] >= 0.65:
                                    best.append((r["wr"], r["n"], r["ret"], prob_lo, prob_hi, edge, tp, green, soft, max_sl))

        best.sort(reverse=True)
        print("Top combos WR>=65% n>=50:")
        for row in best[:8]:
            print(
                f"  WR={100*row[0]:.1f}% n={row[1]} ret={100*row[2]:+.1f}% "
                f"band=({row[3]:.2f},{row[4]:.2f}) edge>{row[5]} TP={row[6]} green={row[7]} soft={row[8]} maxSL/mo={row[9]}"
            )
        if not best:
            print("  none at n>=50, trying n>=35")
            for prob_lo, prob_hi in [(0.10, 0.18), (0.11, 0.20)]:
                for edge in [-0.12, -0.10]:
                    for tp in [6.0, 8.0]:
                        for green in [2.5, 3.0, 3.5]:
                            for soft in [1.0, 1.5]:
                                r = simulate(df, prob_lo, prob_hi, edge, tp, 10.0, green, soft, 3, 12)
                                if r["n"] >= 35 and r["wr"] >= 0.65:
                                    print(
                                        f"  WR={100*r['wr']:.1f}% n={r['n']} ret={100*r['ret']:+.1f}% "
                                        f"band=({prob_lo},{prob_hi}) edge>{edge} TP={tp} g={green} s={soft}"
                                    )


if __name__ == "__main__":
    main()
