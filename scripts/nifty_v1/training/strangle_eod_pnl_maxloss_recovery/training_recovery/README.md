# training_recovery

LightGBM binary trainers for the **10:00–14:00 lean recovery** feature set.

- Features: `data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery/` (`*_5m.parquet`)
- Target: `data/features/v1/nifty/target_variable_strangle_pnl_eod_maxloss/` (`*_1m.parquet`)
- Join: `entry_datetime` + `pe_strike` + `ce_strike` + `ExpiryDate` (target `Datetime` = entry time)
- Label: **`eod_return_pct > 0.2`** (`POS_THRESHOLD = 0.2`, same as `training_new` feb2026_w1 style)
- Scope: train / val / OOT signal metrics, threshold sweep, explainability
- **OOT recovery exit sim**: loads paired `training_new` lag-1 entries (signal bar → 5m `entry_datetime`); after 10:00 stops if `pred_p_pos < EXIT_PROB_THR`; return at stop if before 14:00 else `eod_return_pct`

Same 12 OOT weeks as `training_new/` (Feb/Mar 2026 W1–W4, Jul 2024 W1–W4).
