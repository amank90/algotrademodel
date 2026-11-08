"""Replay revised smart rules on prior full-year smart backtest signals (approximate)."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

# ── Revised config (matches notebook after Q1 loss analysis) ─────────────
INITIAL_CAPITAL = 100_000.0
TRADE_ALLOCATION = 25_000.0
TRADE_COST_PCT = 2.5
STOP_LOSS_PCT = 10.0
SKIP_BUY_PROB_LOW = 0.10
SKIP_BUY_PROB_HIGH = 0.38
GREEN_EXIT_MIN_PCT = 6.5
SOFT_STOP_LOSS_PCT = 2.5
MAX_DEPLOY_PCT_OF_BOOK = 0.25
MIN_TRADE_ALLOCATION = 5_000.0
DD_HALVE_PCT = 15.0
DD_QUARTER_PCT = 25.0
CONSEC_LOSS_HALVE_AFTER = 3
CONSEC_LOSS_PAUSE_AFTER = 4
CONSEC_LOSS_PAUSE_SESSIONS = 1
WIDE_ONLY = False
EXPLORER_MIN_PROB = 0.32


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

    def _size_multiplier(self, capital: float) -> float:
        factors = [1.0]
        dd = self.drawdown_pct(capital)
        if dd >= DD_QUARTER_PCT:
            factors.append(0.25)
        elif dd >= DD_HALVE_PCT:
            factors.append(0.5)
        if self.consec_losses >= CONSEC_LOSS_HALVE_AFTER:
            factors.append(0.5)
        return min(factors)

    def effective_allocation(self, capital: float) -> float:
        base = min(TRADE_ALLOCATION, capital * MAX_DEPLOY_PCT_OF_BOOK)
        return max(0.0, base * self._size_multiplier(capital))

    def pre_trade_skip(self, capital: float) -> str | None:
        if self.cooldown_sessions > 0:
            return "risk_cooldown"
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


def adjust_prem_for_new_exits(raw_pnl_pct: float, exit_reason: str) -> float:
    """Map prior exit path to revised green / soft-stop thresholds (approximate)."""
    prem = float(raw_pnl_pct)
    if exit_reason == "green_exit" and prem < GREEN_EXIT_MIN_PCT:
        # Old rule banked 5%+; new rule would stay in — unknown path; keep prem (slight optimism).
        return prem
    if exit_reason == "soft_stop":
        return max(prem, -SOFT_STOP_LOSS_PCT)
    return prem


def net_pnl(prem_pct: float, alloc: float, exit_reason: str) -> float:
    prem_pct = adjust_prem_for_new_exits(prem_pct, exit_reason)
    gross = prem_pct / 100.0 * alloc
    if prem_pct <= -STOP_LOSS_PCT or exit_reason == "stop_loss":
        gross = max(gross, -alloc * STOP_LOSS_PCT / 100.0)
    return gross - alloc * TRADE_COST_PCT / 100.0


def would_enter(row: pd.Series) -> bool:
    p2 = float(row.prob_2)
    if not (SKIP_BUY_PROB_LOW < p2 < SKIP_BUY_PROB_HIGH):
        return False
    if WIDE_ONLY and "EXPLORER" in str(row.structure):
        return False
    if not WIDE_ONLY and "EXPLORER" in str(row.structure):
        if float(row.prob_2) < EXPLORER_MIN_PROB:
            return False
    return True


def main() -> None:
    path = (
        REPO
        / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
        / "short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_20260616_192645.csv"
    )
    df = pd.read_csv(path, parse_dates=["trade_date"]).sort_values("trade_date")

    capital = INITIAL_CAPITAL
    guard = CapitalGuard(INITIAL_CAPITAL)
    skipped: dict[str, int] = {}
    nets: list[float] = []

    for _, row in df.iterrows():
        guard.on_session_start(capital)
        if not row.traded:
            continue
        if not would_enter(row):
            skipped["entry_filter"] = skipped.get("entry_filter", 0) + 1
            continue
        skip = guard.pre_trade_skip(capital)
        if skip:
            skipped[skip] = skipped.get(skip, 0) + 1
            continue
        alloc = guard.effective_allocation(capital)
        net = net_pnl(float(row.raw_pnl_pct), alloc, str(row.exit_reason))
        capital += net
        nets.append(net)
        guard.on_trade_result(net, capital)

    print("Replay: revised rules on 20260616_192645 trade signals")
    print(f"  Initial: INR {INITIAL_CAPITAL:,.0f}  |  alloc max INR {TRADE_ALLOCATION:,.0f}  |  cost {TRADE_COST_PCT}%")
    print(f"  prob_2 in ({SKIP_BUY_PROB_LOW}, {SKIP_BUY_PROB_HIGH})  |  wide-only={WIDE_ONLY}")
    print(f"  green>={GREEN_EXIT_MIN_PCT}%  |  soft<=-{SOFT_STOP_LOSS_PCT}%")
    print(f"  Trades taken: {len(nets)}  |  skipped: {skipped}")
    if nets:
        s = pd.Series(nets)
        print(f"  Final capital: INR {capital:,.0f}  ({100*(capital/INITIAL_CAPITAL-1):+.1f}%)")
        print(f"  Win rate: {100*(s>0).mean():.1f}%  |  avg win INR {s[s>0].mean():,.0f}  |  avg loss INR {s[s<=0].mean():,.0f}")
        print(f"  Total costs (est): INR {len(nets) * TRADE_ALLOCATION * TRADE_COST_PCT / 100:,.0f}")


if __name__ == "__main__":
    main()
