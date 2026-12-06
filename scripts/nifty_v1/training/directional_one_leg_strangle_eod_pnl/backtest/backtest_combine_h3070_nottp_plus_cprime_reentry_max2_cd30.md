# Combine — h3070 not_tp + C′ max2/cd30

Notebook: `backtest_combine_h3070_nottp_plus_cprime_reentry_max2_cd30.ipynb`

## What it does

Loads the latest `baseline_*/andgate_entry_lag1.csv` from:

- `..._h3070_force_dsp_reentry_max3_nottp`
- `..._cprime_reentry_max2_cd30`

and builds an **additive** combined book (both sleeves kept). Reports overall return, winrate, trade_rate, max DD, yearwise tables, and day overlap.

## Prerequisite

Run both sleeve backtest notebooks so a `baseline_*` folder exists under each OUT_DIR.

## Outputs

`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_combine_h3070_nottp_plus_cprime_max2_cd30/combine_<timestamp>/`
