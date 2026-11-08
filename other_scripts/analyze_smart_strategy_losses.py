"""Diagnose smart strategy P&L: SL impact, model signal, force-entry, 8% SL replay."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
BT = REPO / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
COST = 2.25
BOOK = 100_000.0


def load_latest() -> pd.DataFrame:
    f = sorted(BT.glob("short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_*.csv"))[-1]
    print(f"Using: {f.name}")
    df = pd.read_csv(f, parse_dates=["trade_date", "entry_time", "exit_time"])
    return df


def replay_sl(td: pd.DataFrame, sl_pct: float, tp_pct: float = 5.0) -> tuple[float, float, int]:
    cap = BOOK
    wins = 0
    for _, r in td.iterrows():
        alloc = float(r.effective_trade_allocation or r.trade_allocation or 25_000)
        prem = float(r.raw_pnl_pct)
        ex = str(r.exit_reason)
        if prem >= tp_pct:
            prem = tp_pct
        elif ex == "stop_loss" or prem <= -sl_pct:
            prem = -sl_pct
        gross = prem / 100.0 * alloc
        if prem <= -sl_pct:
            gross = max(gross, -alloc * sl_pct / 100.0)
        net = gross - alloc * COST / 100.0
        cap += net
        wins += net > 0
    n = len(td)
    return cap / BOOK - 1.0, wins / n if n else 0.0, n


def main() -> None:
    df = load_latest()
    td = df[df.traded].copy()
    print(f"\nTraded: {len(td)} / {len(df)} ({100*len(td)/len(df):.1f}%)")
    print(f"Win rate: {(td.pnl_amount > 0).mean()*100:.1f}%")
    print(f"Sum P&L: ₹{td.pnl_amount.sum():,.0f}  Final implied: ₹{BOOK + td.pnl_amount.sum():,.0f}")

    print("\n--- Exit reason breakdown ---")
    g = td.groupby("exit_reason").agg(
        n=("pnl_amount", "count"),
        win_rate=("pnl_amount", lambda s: (s > 0).mean()),
        sum_pnl=("pnl_amount", "sum"),
        avg_book_pct=("pnl_pct", "mean"),
        avg_raw=("raw_pnl_pct", "mean"),
    )
    print(g.sort_values("sum_pnl"))

    sl = td[td.exit_reason == "stop_loss"]
    print(f"\nStop-loss days: {len(sl)} → ₹{sl.pnl_amount.sum():,.0f} ({100*sl.pnl_amount.sum()/td.pnl_amount.sum():.0f}% of net drift)")

    wins = td[td.pnl_amount > 0]
    losses = td[td.pnl_amount <= 0]
    print(f"\nAvg win on book: {wins.pnl_pct.mean():+.2f}%  (₹{wins.pnl_amount.mean():,.0f})")
    print(f"Avg loss on book: {losses.pnl_pct.mean():+.2f}%  (₹{losses.pnl_amount.mean():,.0f})")
    print(f"Win/Loss rupee ratio: {abs(wins.pnl_amount.mean()/losses.pnl_amount.mean()) if len(losses) else 0:.2f}x")

    # Entry time — force entry proxy
    td["entry_hm"] = pd.to_datetime(td["entry_time"]).dt.time
    td["late_entry"] = pd.to_datetime(td["entry_time"]).dt.hour * 60 + pd.to_datetime(td["entry_time"]).dt.minute >= 10 * 60 + 30
    print("\n--- Entry timing ---")
    for label, mask in [
        ("before 10:30", ~td.late_entry),
        ("10:30+ (force window)", td.late_entry),
    ]:
        s = td[mask]
        if len(s):
            print(f"  {label}: n={len(s)} WR={(s.pnl_amount>0).mean()*100:.1f}% sum=₹{s.pnl_amount.sum():,.0f}")

    # Wing distance
    if "pe_offset" in td.columns:
        td["wing_span"] = td.ce_offset.astype(float) - td.pe_offset.astype(float)
        td["avg_abs_offset"] = (td.pe_offset.abs() + td.ce_offset.abs()) / 2
        print("\n--- Wing offsets (model-picked) ---")
        print(td[["pe_offset", "ce_offset"]].describe())
        far = td[td.avg_abs_offset >= 10]
        near = td[td.avg_abs_offset < 5]
        print(f"  Near (avg|off|<5): n={len(near)} WR={(near.pnl_amount>0).mean()*100:.1f}% sum=₹{near.pnl_amount.sum():,.0f}")
        print(f"  Far (avg|off|>=10): n={len(far)} WR={(far.pnl_amount>0).mean()*100:.1f}% sum=₹{far.pnl_amount.sum():,.0f}")

    # Model signal at entry
    print("\n--- Model signal vs outcome ---")
    for col, bins in [
        ("prob_2", [0, 0.12, 0.18, 0.25, 0.35, 1.0]),
        ("sell_edge", [-1, -0.15, -0.10, -0.05, 0, 1]),
        ("prob_0", [0, 0.25, 0.35, 0.45, 1.0]),
    ]:
        if col not in td.columns:
            continue
        td["_bin"] = pd.cut(td[col], bins)
        print(f"\n  {col}:")
        print(td.groupby("_bin", observed=True).agg(n=("pnl_amount", "count"), wr=("pnl_amount", lambda s: (s>0).mean()), sum=("pnl_amount", "sum")))

    # Compare tight vs loose prob filter (counterfactual on traded days)
    tight = (td.prob_2 > 0.11) & (td.prob_2 < 0.18) & (td.sell_edge > -0.12)
    loose = (td.prob_2 > 0.06) & (td.prob_2 < 0.42)
    print("\n--- Would model filter have helped? (on traded days) ---")
    print(f"  Tight band (0.11,0.18) edge>-0.12: n={tight.sum()} WR={(td[tight].pnl_amount>0).mean()*100:.1f}% sum=₹{td[tight].pnl_amount.sum():,.0f}")
    print(f"  Loose band (current): n={loose.sum()} WR={(td[loose].pnl_amount>0).mean()*100:.1f}% sum=₹{td[loose].pnl_amount.sum():,.0f}")
    bad = td[~tight]
    print(f"  Trades OUTSIDE tight band: n={len(bad)} WR={(bad.pnl_amount>0).mean()*100:.1f}% sum=₹{bad.pnl_amount.sum():,.0f}")

    print("\n--- SL replay (same raw paths, clamp SL) ---")
    for sl in [8.0, 10.0, 12.0]:
        ret, wr, n = replay_sl(td, sl)
        print(f"  SL={sl}%: return={100*ret:+.1f}% WR={100*wr:.1f}%")

    # Cost drag
    cost_total = td.effective_trade_allocation.fillna(25_000) * COST / 100
    print(f"\nTotal cost drag (approx): ₹{cost_total.sum():,.0f} on {len(td)} trades ({100*cost_total.sum()/BOOK:.1f}% of book)")


if __name__ == "__main__":
    main()
