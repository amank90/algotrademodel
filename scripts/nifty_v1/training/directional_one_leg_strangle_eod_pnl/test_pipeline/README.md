# test_pipeline — June / July 2026 (balanced AND-gate)

Single pipeline: **raw options → target → combine (VIX) → rolling models → parity vs MAIN → 60d thr tune → balanced backtest**.

## What it builds

| Item | Value |
|------|--------|
| Strategy window | **2026-06-01 → 2026-07-31** |
| Extra OOT for thr tuning | **2026-04-06 → 2026-05-25** (~60d before first June week) |
| Model group | `…_rolling_test_pipeline_jun_jul2026` |
| Balanced lock | thr **0.65/0.65/0.65/0.75** · dsp **0.20** · tp **5** · rev **0.05** · max2 · cd **30** |
| MAIN overlay | `ALIGN_TO_MAIN_CACHE=True` on `(Datetime, side, wing_k)` — fixes duplicate-OHLC drift |

Shared (not forked): combine + target dirs under `data/features/v1/nifty/…`.  
Isolated: model group + joined cache under `data/models/…/test_pipeline_jun_jul2026/`.

## Run

From repo root (or this folder):

```bash
cd algotrademodel/scripts/nifty_v1/training/directional_one_leg_strangle_eod_pnl/test_pipeline

# Full pipeline
python -u run_all.py

# Typical after combine already exists
python -u run_all.py --from-step 03_train

# Parity failed → fill mismatches from MAIN cache, then retrain + BT
python -u run_04_parity_check.py --fix-mismatches
python -u run_all.py --from-step 03_train --restart-train
python -u run_all.py --only 04_parity 04b_models 05_thr_tune 06_backtest
```

### Steps

| Step | Script | Role |
|------|--------|------|
| 01 | `run_01_target.py` | Target from processed options (shared target dir) |
| 02 | `run_02_combine.py` | Combine + VIX check (`--refresh` to rebuild) |
| 03 | `run_03_rolling_train.py` | Rolling train Apr–Jul; MAIN cache align |
| 04 | `run_04_parity_check.py` | Feature/return parity vs MAIN; `--fill-mismatches` |
| 04b | `run_04b_compare_models.py` | Booster `model_to_string` vs MAIN (default week 2026-06-01/10m) |
| 05 | `run_05_thr_tune_60d.py` | Thr grid on Apr–May OOT |
| 06 | `run_06_backtest_balanced.py` | Score Jun–Jul + balanced BT (`--use-tuned-thr` optional) |

## Parity / duplicates

Scratch rebuild of combine/target can disagree with MAIN on a small set of rows when raw option minutes have **duplicate OHLC** (`keep=last` flips). Flow:

1. `run_04_parity_check.py` — report feature + `return_*` diffs.
2. If not OK → `run_04_parity_check.py --fill-mismatches` (pull MAIN values for mismatched keys into the test joined cache).
3. `run_03_rolling_train.py --restart` so boosters match MAIN train matrices.
4. `run_04b_compare_models.py` — confirm `model_to_string_equal`.

## Outputs

```
data/backtests/v1/nifty/one_leg_buy_next_andgate_…_test_pipeline_jun_jul2026/
  parity/parity_report.json
  thr_tune_60d/thr_tune_summary.json
  balanced_mdd12/balanced_summary.json
  balanced_mdd12/trades_balanced.csv
```

## Knobs

Edit `config.py` for calendar, `BALANCED`, `ALIGN_TO_MAIN_CACHE`, skip/force flags.
