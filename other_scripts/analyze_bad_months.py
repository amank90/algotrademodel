"""Analyze negative months in latest smart backtest run."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TRADES = (
    REPO
    / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
    / "short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_20260618_005401.csv"
)
MONTHLY = (
    REPO
    / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling"
    / "short_vol_smart_fixed10k_monthly_returns_2025-04_2026-04_20260618_005401.csv"
)


def main() -> None:
    df = pd.read_csv(TRADES, parse_dates=["trade_date", "entry_time", "exit_time"])
    monthly = pd.read_csv(MONTHLY)
    df["month"] = df.trade_date.dt.to_period("M").astype(str)

    neg = monthly[monthly.month_return_amount < 0].sort_values("month_return_amount")
    print("Negative months (latest run 20260618_005401):")
    for _, r in neg.iterrows():
        print(
            f"  {r.month}: {r.month_return_pct:+.2f}% "
            f"({r.month_return_amount:+,.0f}) | {int(r.days_traded)} trades "
            f"WR={100*r.win_days/r.days_traded:.0f}%"
        )

    focus = ["2025-12", "2026-02", "2026-04"]
    for m in focus:
        sub = df[df.month == m]
        traded = sub[sub.traded].copy()
        print("\n" + "=" * 70)
        print(f"MONTH {m}")
        row = monthly[monthly.month == m].iloc[0]
        print(
            f"  Return: {row.month_return_pct:+.2f}% ({row.month_return_amount:+,.0f}) | "
            f"trades {int(row.days_traded)} | wins {int(row.win_days)} losses {int(row.loss_days)}"
        )
        if traded.empty:
            print("  No trades")
            continue

        print(f"  Exit mix:\n{traded.exit_reason.value_counts().to_string()}")
        print(f"  PnL by exit:")
        for ex in traded.exit_reason.unique():
            s = traded[traded.exit_reason == ex]
            print(f"    {ex:14} n={len(s):2d} net={s.pnl_amount.sum():+10,.0f} avg={s.pnl_amount.mean():+8,.0f}")

        alloc_col = "effective_trade_allocation" if "effective_trade_allocation" in traded else "trade_allocation"
        print(f"  Avg allocation: {traded[alloc_col].mean():,.0f}")

        print("  Trade log:")
        for _, r in traded.sort_values("trade_date").iterrows():
            alloc = r.get(alloc_col, r.trade_allocation)
            print(
                f"    {r.trade_date.date()} | {str(r.exit_reason):12} | "
                f"prem {r.raw_pnl_pct:+6.2f}% | net {r.pnl_amount:+8,.0f} | "
                f"alloc {alloc:,.0f} | p2={r.prob_2:.3f} edge={r.sell_edge:+.3f} | "
                f"in {str(r.entry_time)[11:16]} out {str(r.exit_time)[11:16]}"
            )

        # streaks
        streak = 0
        max_streak = 0
        for pnl in traded.sort_values("trade_date").pnl_amount:
            if pnl <= 0:
                streak += 1
                max_streak = max(max_streak, streak)
            else:
                streak = 0
        print(f"  Max loss streak: {max_streak}")

        # compare to other months avg prob
        print(
            f"  Avg prob_2={traded.prob_2.mean():.3f} edge={traded.sell_edge.mean():.3f} "
            f"(all-year traded avg p2={df[df.traded].prob_2.mean():.3f})"
        )


def spot_context(trades: pd.DataFrame) -> None:
    spot_path = REPO / "data/raw_data/nifty/NIFTY_SPOT.csv"
    if not spot_path.exists():
        return
    spot = pd.read_csv(spot_path, parse_dates=["Date"]).rename(columns={"Date": "Datetime"})

    def day_stats(d):
        day = spot[spot.Datetime.dt.date == d]
        if day.empty:
            return None
        o = float(day.iloc[0].Open)
        h, l = float(day.High.max()), float(day.Low.min())
        c = float(day.iloc[-1].Close)
        m = day[day.Datetime.dt.time <= pd.Timestamp("11:00").time()]
        mrng = (float(m.High.max()) - float(m.Low.min())) / o * 100 if len(m) > 1 else None
        return {
            "range_pct": (h - l) / o * 100,
            "day_ret": (c - o) / o * 100,
            "morn_range": mrng,
        }

    print("\n" + "=" * 70)
    print("SPOT CONTEXT (Nifty intraday)")
    for month in ["2025-12", "2026-02", "2026-04"]:
        sub = trades[(trades.traded) & (trades.trade_date.dt.to_period("M").astype(str) == month)]
        print(f"\n--- {month} ---")
        win_rng, loss_rng = [], []
        for _, r in sub.sort_values("trade_date").iterrows():
            st = day_stats(r.trade_date.date())
            tag = "WIN" if r.pnl_amount > 0 else "LOSS"
            if st:
                if r.pnl_amount > 0:
                    win_rng.append(st["range_pct"])
                else:
                    loss_rng.append(st["range_pct"])
                print(
                    f"  {r.trade_date.date()} {tag:4} {r.exit_reason:12} | "
                    f"spot {st['day_ret']:+.2f}% day | range {st['range_pct']:.2f}% | "
                    f"9:15-11 range {st['morn_range']:.2f}% | prem {r.raw_pnl_pct:+.1f}%"
                )
        if win_rng or loss_rng:
            print(
                f"  Avg full-day range: wins {sum(win_rng)/len(win_rng):.2f}% "
                f"vs losses {sum(loss_rng)/len(loss_rng):.2f}%"
            )


if __name__ == "__main__":
    main()
    df = pd.read_csv(TRADES, parse_dates=["trade_date", "entry_time", "exit_time"])
    spot_context(df)
