# Short-strangle adaptive API (week60 + 5m SL)

Live Flask API for the locked stack in  
`backtest/backtest_strangle_month_adaptive_5m_sl.ipynb`  
(tag **`b072_a070_lb60_w1234_sr5`** — leak-safe **week lookback 60d** thr, not calendar-month map).

Port **`8089`** (one-leg API uses 8088).

## What it implements

| Piece | Locked value |
|-------|----------------|
| Entry model | `strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m/{OOT-Monday}/` |
| Path model | `strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m/{OOT-Monday}/` |
| Entry thr | week60 parquet / `clip(0.72+0.70*(raw-0.72), 0.75, 0.90)` |
| Wings | `{1,2,3,4}`, prefer lower wing |
| Filters | sess break, roll15 break, `sr_mins_15 ≤ 5` |
| Path exit | `p_path < 0.45` at checkpoints (180/240/300/360, lead 60m) |
| Hard SL | capital return **&lt; −4%** on 5m marks |
| Entry clocks | **15m** grid **09:45–13:15** (no entries in between) |
| Exit / hard SL / path | **5m** bars only (no in-between) |
| Path (2nd) model | Called at pred clocks = exit − 60m for horizons 180/240/300/360; response includes `path_model`. Historical: `/session/prepare` warms `scored_path_steps` so exit may **omit `p_path`** (`source=scored_book`). Or pass `path_features` / `p_path`. |
| Max entries / cooldown | **2 / day**, **15m** after exit |
| Capital / lot / slip | 225000 / 65 / 0.5%–0.5% |

## Day flow

```bash
cd api_creation
pip install -r requirements.txt
python app.py   # :8089
```

### 1) Load week + prediction mode

```json
POST /models/load
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

| `prediction_data_mode` | Use |
|------------------------|-----|
| `"historical"` | Prepare from raw spot/VIX; `/decide` may use `use_scored_book` |
| `"live_hybrid"` | Priors historical; same-day bars from `/feed/minute` live parquet |

### 2) Prepare day

Warms morning bars **and** that day’s scored path `p_path` rows (`path_scores_warmed` in the response).

```json
POST /session/prepare
{"trade_date": "2026-08-12", "expiry": "2026-08-25"}
```

### 3) Feed (optional archive)

```json
POST /feed/minute
{
  "datetime": "2026-08-12 10:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24300.0,
  "vix_close": 12.0,
  "pe_close": 80.0,
  "ce_close": 75.0,
  "pe_strike": 24100.0,
  "ce_strike": 24500.0
}
```

### 4) Decide

**Historical entry from scored book** (needs premiums on the request):

```json
POST /decide
{
  "mode": "entry",
  "use_scored_book": true,
  "datetime": "2026-08-12 10:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24300.0,
  "pe_close": 80.0,
  "ce_close": 75.0
}
```

**Live / custom candidates** (features or precomputed `p120`):

```json
POST /decide
{
  "mode": "entry",
  "datetime": "2026-08-12 10:00:00",
  "expiry": "2026-08-25",
  "candidates": [
    {
      "wing_k": 1,
      "pe_strike": 24250,
      "ce_strike": 24350,
      "pe_close": 90,
      "ce_close": 88,
      "spot_close": 24300,
      "p120": 0.81,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0,
      "mins_above_resist_15": 0
    }
  ]
}
```

**Exit / SL / path** (open trade or `entry_details`).  
Historical: **omit `p_path`** — prepare already warmed scored path probs (`source=scored_book`).  
Optional overrides: `path_features` (live predict) or `p_path` (force score).

```json
POST /decide
{
  "mode": "exit",
  "datetime": "2026-08-12 12:00:00",
  "expiry": "2026-08-25",
  "pe_close": 95.0,
  "ce_close": 92.0,
  "entry_details": { "...from enter..." }
}
```

## Endpoints

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | week + mode + session |
| GET | `/strategy/config` | locked knobs + thr status |
| POST | `/models/load` | entry+path week + `prediction_data_mode` |
| POST | `/session/prepare` | morning hydrate + day budget + warm path scores |
| POST | `/session/reset` | prepare with entries wipe (+ warm path scores) |
| POST | `/feed/minute` | JSONL + live day parquet |
| GET | `/feed/status` | feed archive status |
| POST | `/decide` | enter / exit / auto |
| POST | `/trade/force_flat` | clear open trade |
| GET | `/data/source` | prediction + thr + scored book |
| GET | `/train/validate` | entry+path layout + nested thr checks |
| GET | `/train/validate_thr` | week60 thr formula vs parquet / API |
| POST | `/train/weekly` | dry-run (default) or execute rolling train nb |
| GET | `/train/weekly/status` | last weekly job |

## Weekly training + thr fine-tune

**Models (rolling 6m):** notebook  
`training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`  
writes one OOT-Monday folder under entry `…_y120_rolling_6m` and path `…_y_exit_rolling_6m`.  
API dry-run: `POST /train/weekly {"execute_notebook": false}` patches `OOT_FIRST_MONDAY` / `DATA_THROUGH` into a copy (no papermill params tag).

**Entry probability thr (not the model’s `chosen_threshold.json`):** leak-safe **week lookback 60d**:

1. For each OOT Monday `mon`, fit `thr_raw` on candidate trades with `TradeDate ∈ [mon−60d, mon)` by grid-searching thr (0.55…0.85) to **max sum_ret** (fixed path/SL stack). No same-week peek.
2. Shrink toward base and clip:  
   `thr_applied = clip(0.72 + 0.70·(thr_raw − 0.72), 0.75, 0.90)`
3. API loads `thr_week_lb60d_a070_floor075.parquet` and uses **one flat thr per week** for all wings (`p120 ≥ thr_applied`).

Most weeks sit at the **0.75 floor**; only when lookback raw is high does thr rise (max ≈ 0.811 historically).

Validate without retraining:

```bash
python validate_train_pipeline.py
python validate_thr_pipeline.py
```

## Notes

- Folder name says *month_adaptive*; **locked thr is week60**. See `backtest/docs/backtest_strangle_month_adaptive_5m_sl.md`.
- Full on-the-fly build of ~114 entry / ~237 path features is **not** inlined yet — live clients should send feature rows (or `p120` / `path_features`) plus PE/CE marks. Historical replay uses the scored book for entry `p120` + path `p_path` (warmed at prepare).
- Promoting live day parquet into canonical raw is a **separate cron** (same pattern as one-leg API).
- Live **re-fit** of `thr_raw` for a brand-new week still needs scored entries + path exits for the prior 60d (backtest thr job); until then missing weeks fall back to `thr_floor`.

## Smoke / scenarios

```bash
python smoke_test.py
python _run_scenario_tests.py   # 30 cases → _scenario_test_results.json
```

See **`API_TESTING.md`**, **`API_TESTING.docx`**, **`API_TESTING.doc`** for full **Input + live Output** JSON (same style as one-leg). Regenerate Word: `python _md_to_doc.py`.  
Re-capture: `python _capture_api_outputs.py` → `python _gen_api_testing_md.py`.
