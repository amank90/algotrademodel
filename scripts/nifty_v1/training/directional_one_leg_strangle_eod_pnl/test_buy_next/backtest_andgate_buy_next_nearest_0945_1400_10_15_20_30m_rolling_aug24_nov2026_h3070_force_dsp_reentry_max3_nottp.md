# Buy-next AND-gate — h3_070 re-entry max3 / not after TP (test Aug24→Nov2026)

Notebook: `backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp.ipynb`

## Purpose

Backtest the locked **h3_070** strategy on rolling models from
`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`
for OOT weeks **2026-08-24 → 2026-11-02**.

## Locked strategy

| Knob | Value |
|------|-------|
| Models | `…_rolling_test_aug24_nov2026` |
| Window | 2026-08-24 → 2026-11-07 |
| Thr | `10m:0.70 · 15m:0.70 · 30m:0.75` (**skip 20m**) |
| Dir head | `force_dsp0916_0.10` |
| Hold | 15m |
| Stop loss | **−8%** |
| Take profit | **+5%** |
| Spot reverse | **0.10%** |
| Re-entry | **max 3/day**, **cd 0**, **only if last ≠ TP** |

Outputs under `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp/`.
