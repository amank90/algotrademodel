# Buy-next AND-gate — h3_070 re-entry max3 / not after TP (2022–2026)

Notebook: `backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_h3070_force_dsp_reentry_max3_nottp.ipynb`

## Locked strategy

| Knob | Value |
|------|-------|
| Thr | `10m:0.70 · 15m:0.70 · 30m:0.75` (**skip 20m**) |
| Dir head | `force_dsp0916_0.10` |
| Hold | 15m |
| Stop loss | **−8%** |
| Take profit | **+5%** |
| Spot reverse | **0.10%** |
| Re-entry | **max 3/day**, **cd 0**, **only if last ≠ TP** |

## Expected book (explore)

| Metric | Value |
|--------|-------|
| Trades | **63** (16 re-entries) |
| Sum | **+163.6%** |
| Max DD | **−12.3%** |
| Min year | +9.1% |
| Years | +9.1 / +10.5 / +83.8 / +44.0 / +16.2 |

Outputs under `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_h3070_force_dsp_reentry_max3_nottp/`.
