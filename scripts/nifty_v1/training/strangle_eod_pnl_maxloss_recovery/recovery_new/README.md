# recovery_new

Same lean recovery features / OOT weeks as `training_recovery/`, but a **bad-outcome** label:

- **Label:** `y_pos = 1` if `eod_return_pct < 0.1`, else `0`
- **Features:** `combine_data_strangle_eod_explainable_1000_1400_lean_recovery` (`*_5m`)
- **Target file:** `target_variable_strangle_pnl_eod_maxloss` (`*_1m`)
- **Models:** `strangle_eod_binary_lean_1000_1400_recovery_neg01_<week>_oot`
- **Feature:** `minutes_to_eod` (bar time → 15:15) with LightGBM monotone **-1** (more minutes left → lower P(loss))
- **Exit thr schedule:** `pred >= 0.85` if time ≤ 10:30, else `pred >= 0.60`
- **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: when True, Fit/Val/OOT training rows are restricted to bars with MTM return vs entry `< 0`; OOT exit cut uses the same gate
- **Exit sim:** still uses paired `training_new` lag-1 entry CSVs; all-green paths → `hold_all_green` + EOD return

12 notebooks: Feb/Mar 2026 W1–W4, Jul 2024 W1–W4.
