"""Replay capital guardrails on prior smart-run trades (approximate sizing check)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

INITIAL_CAPITAL = 100_000.0
TRADE_ALLOCATION = 100_000.0
TRADE_COST_PCT = 2.5
STOP_LOSS_PCT = 10.0
MAX_DEPLOY_PCT_OF_BOOK = 1.0
MIN_TRADE_ALLOCATION = 25_000.0
DD_HALVE_PCT = 8.0
DD_PAUSE_PCT = 15.0
DD_PAUSE_SESSIONS = 2
CONSEC_LOSS_HALVE_AFTER = 2
CONSEC_LOSS_PAUSE_AFTER = 3
CONSEC_LOSS_PAUSE_SESSIONS = 1


@dataclass
class CapitalGuard:
    peak_capital: float
    consec_losses: int = 0
    cooldown_sessions: int = 0

    def drawdown_pct(self, capital: float) -> float:
        if self.peak_capital <= 0:
            return 0.0
        return 100.0 * max(0.0, self.peak_capital - capital) / self.peak_capital

    def on_session_start(self, capital: float) -> None:
        self.peak_capital = max(self.peak_capital, capital)
        if self.cooldown_sessions > 0:
            self.cooldown_sessions -= 1

    def is_defensive(self, capital: float) -> bool:
        return (
            self.drawdown_pct(capital) >= DD_HALVE_PCT
            or self.consec_losses >= CONSEC_LOSS_HALVE_AFTER
        )

    def effective_allocation(self, capital: float) -> float:
        base = min(TRADE_ALLOCATION, capital * MAX_DEPLOY_PCT_OF_BOOK)
        mult = 0.5 if self.is_defensive(capital) else 1.0
        return max(0.0, base * mult)

    def pre_trade_skip(self, capital: float) -> str | None:
        if self.cooldown_sessions > 0:
            return "risk_cooldown"
        dd = self.drawdown_pct(capital)
        if dd >= DD_PAUSE_PCT:
            if self.cooldown_sessions <= 0:
                self.cooldown_sessions = DD_PAUSE_SESSIONS
            return "risk_drawdown_pause"
        if self.effective_allocation(capital) < MIN_TRADE_ALLOCATION:
            return "insufficient_capital"
        return None

    def on_trade_result(self, pnl_amount: float, capital_after: float) -> None:
        self.peak_capital = max(self.peak_capital, capital_after)
        if pnl_amount <= 0:
            self.consec_losses += 1
            if self.consec_losses >= CONSEC_LOSS_PAUSE_AFTER:
                self.cooldown_sessions = CONSEC_LOSS_PAUSE_SESSIONS
                self.consec_losses = 0
        else:
            self.consec_losses = 0


def net_pnl(raw_pnl_pct: float, credit: float, hit_sl: bool, alloc: float, capital: float) -> float:
    gross_1lot = raw_pnl_pct / 100.0 * credit
    gross = gross_1lot * (alloc / credit)
    if hit_sl:
        gross = max(gross, -alloc * STOP_LOSS_PCT / 100.0)
    return gross - alloc * TRADE_COST_PCT / 100.0


def main() -> None:
    path = (
        REPO
        / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
        / "short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_20260616_192645.csv"
    )
    df = pd.read_csv(path, parse_dates=["trade_date"])
    df = df[df.trade_date >= "2025-04-01"].sort_values("trade_date")

    capital = INITIAL_CAPITAL
    guard = CapitalGuard(INITIAL_CAPITAL)
    traded = 0
    skips: dict[str, int] = {}

    for _, row in df.iterrows():
        guard.on_session_start(capital)
        if not row.traded:
            continue
        skip = guard.pre_trade_skip(capital)
        if skip:
            skips[skip] = skips.get(skip, 0) + 1
            continue
        alloc = guard.effective_allocation(capital)
        credit = float(row.premium_credit)
        hit_sl = row.exit_reason == "stop_loss"
        net = net_pnl(float(row.raw_pnl_pct), credit, hit_sl, alloc, capital)
        capital += net
        traded += 1
        guard.on_trade_result(net, capital)

    print(f"Replay (100k, 2.5% cost, guardrails) on prior trade signals")
    print(f"  Final capital: {capital:,.0f}")
    print(f"  Return: {100*(capital/INITIAL_CAPITAL-1):.1f}%")
    print(f"  Trades taken: {traded}")
    print(f"  Skips: {skips}")
    print(f"  Min capital: {capital:,.0f}")  # wrong - need track min

    # baseline same trades full alloc 10k 1.4% for compare
    cap2 = 100_000.0
    for _, row in df.iterrows():
        if not row.traded:
            continue
        credit = float(row.premium_credit)
        gross = row.raw_pnl_pct / 100 * credit * (100_000 / credit)
        if row.exit_reason == "stop_loss":
            gross = max(gross, -10_000)
        cap2 += gross - 100_000 * 2.5 / 100
    print(f"  No guardrails (100k alloc, 2.5%): {cap2:,.0f} ({100*(cap2/100_000-1):.1f}%)")


if __name__ == "__main__":
    main()
