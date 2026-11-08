import pandas as pd
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
spot = pd.read_csv(REPO / "data/raw_data/nifty/NIFTY_SPOT.csv", parse_dates=["Date"]).rename(
    columns={"Date": "Datetime"}
)
trades = pd.read_csv(
    REPO
    / "data/backtest/v1/nifty/model_short_vol_fixed10k_smart_1m_6m_rolling/short_vol_smart_fixed10k_trades_detail_2025-04_2026-04_20260618_005401.csv",
    parse_dates=["trade_date", "entry_time", "exit_time"],
)
t = trades[trades.traded]

for month in ["2025-12", "2026-02", "2026-04"]:
    sub = t[t.trade_date.dt.to_period("M").astype(str) == month]
    print(f"\n=== {month} spot move during trade ===")
    for _, r in sub.sort_values("trade_date").iterrows():
        day = spot[spot.Datetime.dt.date == r.trade_date.date()].sort_values("Datetime")
        o = float(day.iloc[0].Open)
        h, l = float(day.High.max()), float(day.Low.min())
        pre = day[day.Datetime <= r.entry_time]
        at = pre.iloc[-1]
        between = day[(day.Datetime >= r.entry_time) & (day.Datetime <= r.exit_time)]
        spot_move = (float(between.iloc[-1].Close) - float(at.Close)) / float(at.Close) * 100 if len(between) else 0
        hold = (r.exit_time - r.entry_time).total_seconds() / 60
        tag = "W" if r.pnl_amount > 0 else "L"
        print(
            f"  {r.trade_date.date()} {tag} {r.exit_reason:12} | "
            f"spot {spot_move:+.2f}% during hold ({hold:.0f}m) | day rng {(h-l)/o*100:.2f}% | prem {r.raw_pnl_pct:+.1f}%"
        )
