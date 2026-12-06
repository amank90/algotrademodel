# Buy-next AND-gate — Config C′ re-entry max2 / cd30 (2022–2026)

Notebook: `backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30.ipynb`

## Locked strategy

| Knob | Value |
|------|-------|
| Thr | `10m:0.60 · 15m:0.60 · 20m:0.60 · 30m:0.70` |
| Dir head | `force_dsp0916_0.10` |
| Rank | `mean_enabled` |
| Hold | 15m |
| Take profit | **+8%** |
| Spot reverse | **0.10%** |
| Stop loss | **off** |
| Re-entry | **max 2/day**, **30m cooldown**, after **any** exit |

## Expected book (explore)

| Metric | Value |
|--------|-------|
| Trades | **345** (110 re-entries) |
| Sum | **+554.4%** |
| Max DD | **−30.9%** |
| Min year | +42.6% |

| Year | Return |
|------|--------|
| 2022 | +130.8% |
| 2023 | +76.1% |
| 2024 | +213.5% |
| 2025 | +91.5% |
| 2026 | +42.6% |

Outputs under `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30/`.

## Tape fixes (re-run baseline after pull)

1. **Day-tape cache** now **merges missing strikes**. Old cache kept only the first strike of the day, so 2nd entries (~89 trades) became `hold_15m_feat` and DD blew out to ~−38.8%.
2. Quotes use **floored-minute** match (explore-compatible).

Re-run the notebook end-to-end; expect ~**+554% / DD −30.9%** again.
