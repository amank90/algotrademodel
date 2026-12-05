# test_pipeline — June / July 2026 (balanced AND-gate)

Saved copy under `strangle_new_strategy_model/`. Reuses the buy-next jun/jul notebook + shared combine/target dirs from `directional_one_leg_strangle_eod_pnl`.

**raw options → target → combine (VIX) → rolling models → parity vs MAIN → 60d thr tune → balanced backtest**

## Variants

| `--variant` | Meaning |
|-------------|---------|
| `aligned` (default) | `ALIGN_TO_MAIN_CACHE=True` — overlay MAIN features+returns on mismatched keys, then **rebuild `y_pos_*` labels** |
| `noalign` | Scratch join only — **keeps ~637 duplicate-OHLC drifts**; separate model group + cache |

## Calendar / strategy

| Item | Value |
|------|--------|
| Strategy window | **2026-06-01 → 2026-07-31** |
| Thr-tune OOT | **2026-04-06 → 2026-05-25** |
| Balanced lock | thr **0.65×3/0.75** · dsp **0.20** · tp **5** · rev **0.05** · max2 · cd **30** |

## Run (notebook)

Open and run top-to-bottom:

`run_test_pipeline_jun_jul2026.ipynb`

Set `VARIANT = "aligned"` or `"noalign"` and edit `STEPS` in the knobs cell.

## Run (CLI)

```bash
cd algotrademodel/scripts/nifty_v1/training/strangle_new_strategy_model/test_pipeline

# Aligned (MAIN-matching) pipeline
python -u run_all.py --variant aligned --from-step 03_train --restart-train

# Scratch / no MAIN overlay — train + BT only
python -u run_all.py --variant noalign --from-step 03_train --only 03_train 04_parity 04b_models 06_backtest
```

## Outputs

- Models: `data/models/v1/nifty/..._strangle_test_pipeline_jun_jul2026[_noalign]/`
- Backtests: `data/backtests/v1/nifty/..._strangle_test_pipeline_jun_jul2026[_noalign]/`
