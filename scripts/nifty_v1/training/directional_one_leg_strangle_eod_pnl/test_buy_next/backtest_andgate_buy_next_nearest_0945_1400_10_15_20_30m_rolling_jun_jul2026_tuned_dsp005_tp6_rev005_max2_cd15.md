# Tuned AND-gate backtest — Jun→Jul 2026 (pipeline models)

Notebook: `backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb`

## Purpose

Apply the locked **tuned** strategy
(`dsp0.05 · TP+6 · rev0.05 · max2 · cd15`) on models from
`pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026`, then compare
Jun–Jul 2026 to the same weeks of the 2022–2026 tuned book.

## Run

```text
.venv\Scripts\python.exe algotrademodel\scripts\nifty_v1\training\directional_one_leg_strangle_eod_pnl\test_buy_next\_run_jun_jul_tuned_backtest.py
.venv\Scripts\python.exe algotrademodel\scripts\nifty_v1\training\directional_one_leg_strangle_eod_pnl\test_buy_next\_compare_jun_jul_tuned_vs_baseline.py
```

Outputs under
`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15/`.
Compare report:
`…/compare_vs_baseline_2022_2026_tuned/`.
