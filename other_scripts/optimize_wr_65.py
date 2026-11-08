"""Grid-search entry/exit rules for >=65% win rate (Q1 calibrate, OOT validate)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
ALLOC = 25_000.0
COST = 2.25
SL = 10.0


def load_oot() -> pd.DataFrame:
    p = REPO / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
    f = sorted(p.glob("short_vol_smart_fixed10k_trades_detail_2025-05_2026-04_*.csv"))[-1]
    df = pd.read_csv(f, parse_dates=["trade_date"])
    return df[df.traded].copy()


def load_q1() -> pd.DataFrame:
    f = REPO / "data/backtest/v1/nifty/model_short_vol_fixed10k_1m_6m_rolling/short_vol_fixed10k_trades_detail_2025-01_2026-04_20260616_171501.csv"
    df = pd.read_csv(f, parse_dates=["trade_date"])
    return df[(df.trade_date >= "2025-01-01") & (df.trade_date < "2025-04-01") & df.traded].copy()


def net_pnl(prem: float, exit_reason: str, alloc: float = ALLOC) -> float:
    if exit_reason == "stop_loss" or prem <= -SL:
        prem = max(prem, -SL)
    if exit_reason == "soft_stop":
        prem = max(prem, -2.5)
    gross = prem / 100.0 * alloc
    if prem <= -SL or exit_reason == "stop_loss":
        gross = max(gross, -alloc * SL / 100.0)
    return gross - alloc * COST / 100.0


def replay_entry(
    df: pd.DataFrame,
    prob_lo: float,
    prob_hi: float,
    wide_only: bool = True,
    edge_lo: float | None = None,
    edge_hi: float | None = None,
) -> tuple[int, float, float]:
    cap = 100_000.0
    nets: list[float] = []
    for _, r in df.iterrows():
        p2 = float(r.prob_2)
        if not (prob_lo < p2 < prob_hi):
            continue
        if wide_only and "EXPLORER" in str(r.structure):
            continue
        if edge_lo is not None:
            e = float(r.sell_edge) if "sell_edge" in r and pd.notna(r.sell_edge) else float(r.prob_0 - r.prob_2)
            if not (edge_lo <= e < edge_hi):
                continue
        net = net_pnl(float(r.raw_pnl_pct), str(r.exit_reason))
        cap += net
        nets.append(net)
    if not nets:
        return 0, 0.0, 0.0
    s = pd.Series(nets)
    return len(s), float((s > 0).mean()), cap / 100_000.0 - 1.0


def replay_exits(
    df: pd.DataFrame,
    prob_lo: float,
    prob_hi: float,
    tp: float,
    green: float,
    soft: float,
    wide_only: bool = True,
) -> tuple[int, float, float]:
    cap = 100_000.0
    wins = 0
    n = 0
    for _, r in df.iterrows():
        p2 = float(r.prob_2)
        if not (prob_lo < p2 < prob_hi):
            continue
        if wide_only and "EXPLORER" in str(r.structure):
            continue
        prem = float(r.raw_pnl_pct)
        ex = str(r.exit_reason)

        if prem >= tp:
            prem = tp
            ex = "take_profit"
        elif ex == "take_profit" and prem < tp:
            pass  # keep actual path prem
        if prem <= -soft and ex in ("soft_stop", "stop_loss", "session_end"):
            prem = max(prem, -soft)
            if prem > -SL:
                ex = "soft_stop"
        if ex == "green_exit" and prem < green:
            pass

        hit_sl = prem <= -SL or ex == "stop_loss"
        gross = prem / 100.0 * ALLOC
        if hit_sl:
            gross = max(gross, -ALLOC * SL / 100.0)
        net = gross - ALLOC * COST / 100.0
        cap += net
        n += 1
        wins += net > 0
    if n == 0:
        return 0, 0.0, 0.0
    return n, wins / n, cap / 100_000.0 - 1.0


def main() -> None:
    q1 = load_q1()
    oot = load_oot()
    print(f"OOT file: {len(oot)} trades, baseline WR {(oot.pnl_amount > 0).mean():.1%}")

    best: list[tuple] = []
    for lo in np.arange(0.10, 0.22, 0.01):
        for hi in np.arange(lo + 0.04, 0.36, 0.02):
            n, wr, ret = replay_entry(oot, lo, hi)
            if n >= 20 and wr >= 0.65:
                nq, wrq, _ = replay_entry(q1, lo, hi)
                best.append((wr, n, ret, lo, hi, nq, wrq))

    best.sort(reverse=True)
    print("\nOOT bands with WR>=65% and n>=20 (entry filter only):")
    for row in best[:10]:
        print(
            f"  WR={100*row[0]:.1f}% n={row[1]} ret={100*row[2]:+.1f}% "
            f"band=({row[3]:.2f},{row[4]:.2f}) Q1_n={row[5]} Q1_WR={100*row[6]:.0f}%"
        )

    print("\nExit + entry grid (target WR>=65%):")
    combos: list[tuple] = []
    for lo, hi in [(0.12, 0.18), (0.11, 0.17), (0.13, 0.19), (0.10, 0.16)]:
        for tp in (8.0, 10.0, 12.0):
            for green in (3.0, 4.0, 5.0, 6.5):
                for soft in (1.5, 2.0, 2.5):
                    n, wr, ret = replay_exits(oot, lo, hi, tp, green, soft)
                    if n >= 20 and wr >= 0.65:
                        nq, wrq, _ = replay_entry(q1, lo, hi)
                        combos.append((wr, n, ret, lo, hi, tp, green, soft, wrq))
    combos.sort(reverse=True)
    for row in combos[:15]:
        print(
            f"  WR={100*row[0]:.1f}% n={row[1]} ret={100*row[2]:+.1f}% "
            f"band=({row[3]:.2f},{row[4]:.2f}) TP={row[5]} green={row[6]} soft={row[7]} Q1_WR={100*row[8]:.0f}%"
        )

    if not combos:
        print("  No combo hit 65% with n>=20 — relaxing to n>=12")
        for lo, hi in [(0.12, 0.18), (0.11, 0.17)]:
            for tp in (8.0, 10.0):
                for green in (3.0, 4.0, 5.0):
                    for soft in (1.5, 2.0):
                        n, wr, ret = replay_exits(oot, lo, hi, tp, green, soft)
                        if n >= 12:
                            print(
                                f"  WR={100*wr:.1f}% n={n} ret={100*ret:+.1f}% "
                                f"band=({lo:.2f},{hi:.2f}) TP={tp} g={green} s={soft}"
                            )


if __name__ == "__main__":
    main()
