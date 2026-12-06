# Buy-next AND-gate — Config C′ re-entry max2 / cd30 (test Aug24→Nov2026)

Notebook: `backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_cprime_reentry_max2_cd30.ipynb`

## Purpose

Backtest the locked **C′** strategy on rolling models from
`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`
for OOT weeks **2026-08-24 → 2026-11-02**.

## Locked strategy

| Knob | Value |
|------|-------|
| Models | `…_rolling_test_aug24_nov2026` |
| Window | 2026-08-24 → 2026-11-07 |
| Thr | `10m:0.60 · 15m:0.60 · 20m:0.60 · 30m:0.70` |
| Dir head | `force_dsp0916_0.10` |
| Rank | `mean_enabled` |
| Hold | 15m |
| Take profit | **+8%** |
| Spot reverse | **0.10%** |
| Stop loss | **off** |
| Re-entry | **max 2/day**, **30m cooldown**, after **any** exit |

Outputs under `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30/`.
