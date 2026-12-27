# Short-strangle adaptive API (week60 + 5m SL)

Live Flask API for the locked stack in  
`backtest/backtest_strangle_month_adaptive_5m_sl.ipynb`  
(tag **`b072_a070_lb60_w1234_sr5`** — leak-safe **week lookback 60d** thr, not calendar-month map).

## Server addresses

| Env | Base URL |
|-----|----------|
| **Live VM** | `http://34.93.14.93:8102` |
| Local Flask | `http://127.0.0.1:8089` |

Health: `GET http://34.93.14.93:8102/health`  
One-leg live API: `http://34.93.14.93:8101`  
Gunicorn on the VM must run with **1 worker** (`-w 1`) so load / prepare / decide share the same in-memory session.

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
python app.py   # local :8089
# live: http://34.93.14.93:8102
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
{"trade_date": "2026-08-12", "expiry": "2026-08-25", "reset_entries": true}
```

Same-day prepare keeps `entries_today` unless `"reset_entries": true`. A new `trade_date` starts a clean day budget automatically.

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

### 4) Decide — **raw option legs only**

Candidates = raw option tape: strikes + premiums + OI/volume (+ spot/VIX on the body).

**Do not send (API strips / ignores and fills itself):**
- Greeks: `pe_IV` / `ce_IV` / vegas / gammas / `abs_delta_sum`
- Entry signals: `p120`, `broke_sess_high/low`, `broke_roll15_high/low`, `mins_below_support_15`, `mins_above_resist_15`

| Built-in field | API source |
|----------------|------------|
| Entry features (all ~114) | **On the fly** from PROCESSED + spot/VIX (`feature_builder.py`, same math as combine_lean) |
| `p120` | `predict_entry` on those live-built features |
| Fallback | Greek enrich only if tape/build fails |

Canonical raw body: **`_postman_raw_enter.json`** (wings 1..4).

**Input (raw entry)**

```json
POST /decide
{
  "mode": "entry",
  "datetime": "2026-09-04 10:00:00",
  "expiry": "2026-09-08",
  "spot_close": 23952.4,
  "spot_high": 23952.7,
  "spot_low": 23947.15,
  "vix_close": 11.05,
  "candidates": [
    {
      "wing_k": 1,
      "pe_strike": 23900.0,
      "ce_strike": 24000.0,
      "pe_close": 62.25,
      "ce_close": 96.6,
      "pe_oi": 21704605.0,
      "ce_oi": 21816470.0,
      "pe_volume": 1511315.0,
      "ce_volume": 1471925.0
    }
  ]
}
```

**Output (enter excerpt — live)**

```json
{
  "ok": true,
  "feature_source": "request_raw_signals_filled+greeks_predict",
  "greeks_filled": true,
  "signals_filled": true,
  "thr_applied": 0.75,
  "entries_today": 1,
  "result": {
    "action": "enter",
    "n_passed": 1,
    "p120": 0.772256392527344,
    "thr_applied": 0.75,
    "entry_details": {
      "side": "SHORT_STRANGLE",
      "wing_k": 1,
      "pe_strike": 23900.0,
      "ce_strike": 24000.0,
      "entry_pe": 62.25,
      "entry_ce": 96.6,
      "entry_credit": 158.85,
      "entry_spot": 23952.4,
      "entry_ts": "2026-09-04 10:00:00",
      "expiry": "2026-09-08",
      "p120": 0.772256392527344,
      "thr_applied": 0.75
    }
  }
}
```

Response also includes `signals_meta` (which wings got scored `p120` vs spot filters / predict).

**Historical scored book** (still needs raw premiums on the request):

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

**Exit / SL / path** (open trade or `entry_details`).  
Historical: **omit `p_path`** — prepare already warmed scored path probs (`source=scored_book`).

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
| POST | `/session/prepare` | morning hydrate + day budget + warm path scores; send `"reset_entries": true` to wipe entries |
| POST | `/feed/minute` | JSONL + live day parquet |
| GET | `/feed/status` | feed archive status |
| POST | `/decide` | enter / exit / auto |
| POST | `/trade/force_flat` | clear open trade |
| GET | `/data/source` | prediction + thr + scored book + EOD cron flags |
| GET | `/train/validate` | entry+path layout + nested thr checks |
| GET | `/train/validate_thr` | week60 thr formula vs parquet / API |
| POST | `/train/weekly` | dry-run (default) or execute rolling train nb |
| GET | `/train/weekly/status` | last weekly job |

## Cron jobs (APScheduler inside Flask — all default OFF)

Timezone: **Asia/Kolkata**. Requires `apscheduler`. Schedulers start only when their enable flag(s) are True. Status: `GET /data/source` → `weekly_train` / `eod_data`, and `GET /train/weekly/status`.

| Job id | Flag(s) in `config.py` | Default schedule | What it does |
|--------|------------------------|------------------|--------------|
| `eod_data_refresh` | `EOD_TARGET_WINRATE_ENABLED` and/or `EOD_THR_CALIBRATION_ENABLED` | Mon–Fri **18:30** (`EOD_DATA_*`) | After raw (+ PROCESSED) land: (1) append latest day into strangle **target** + rebuild `strangle_wing_winrate_120m.parquet`; (2) week60 **thr** calibrate → `thr_week_lb60d_a070_floor075.parquet` (skip if that `oot_monday` already present) + reload `ThrStore` |
| `weekly_train` | `WEEKLY_TRAIN_ENABLED` | **Sun 18:00** (`WEEKLY_TRAIN_*`) | Run `weekly_train_job.run_weekly_train(execute_notebook=True)` — patch + execute rolling entry120+path notebook for latest OOT Monday |

### EOD job details

No HTTP trigger for the cron itself. After the day’s **raw** options are updated (and PROCESSED is available):

1. **Target + winrate** (`EOD_TARGET_WINRATE_ENABLED`, default **False**)  
   - Label latest PROCESSED day into  
     `target_variable_strangle_pnl_90_120_hourly_1515_0930_1430`  
     (skip if `TradeDate` already present — no duplicates).  
   - Rebuild `strangle_wing_winrate_120m.parquet` from `return_120m_pct > 0`  
     (prior sessions only: `shift(1)` + rolling 3d/7d).

2. **Calibrated probability threshold** (`EOD_THR_CALIBRATION_ENABLED`, default **False**)  
   - Leak-safe week60 fit on scored candidates (`TradeDate ∈ [mon−60d, mon)`):  
     grid thr 0.55…0.85 maximizing sum `return_120m_pct` (wings 1–4 + trend filters).  
   - `thr_applied = clip(0.72 + 0.70·(thr_raw − 0.72), 0.75, 0.90)`  
   - Writes `thr_week_lb60d_a070_floor075.parquet` + `thr_raw_week_lb60d.parquet`  
     only if that `oot_monday` is not already calibrated; reloads `ThrStore`.

### Weekly train + thr fine-tune (manual or cron)

**Models (rolling 6m):** notebook  
`training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`  
writes one OOT-Monday folder under entry `…_y120_rolling_6m` and path `…_y_exit_rolling_6m`.  
Manual: `POST /train/weekly {"execute_notebook": false}` patches `OOT_FIRST_MONDAY` / `DATA_THROUGH` into a copy (dry-run); `true` executes (needs papermill/jupyter).

#### Standalone backlog trainer (not Flask)

`train_models_backlog.py` — CLI only (same idea as one-leg / `run_test_pipeline` catch-up).  
Scans API **entry ∩ path** trees for the last complete OOT week (`lgbm_binary_pos.pkl` +
`features.csv` + `summary.json` in both), then trains every missing week through the
**Monday after the last completed Friday** (prediction week), capped by option data. Before
training (and even when models are already current) it catches up, only where needed:

| Step | What is written |
|------|-----------------|
| PROCESSED | only raw minutes newer than the processed max (skipped if raw is not ahead) |
| Target | processed session days missing from the target; the **latest labelled day** is relabelled and replaced only if its labels changed (day first labelled from partial minutes) |
| Winrate | `strangle_wing_winrate_120m.parquet` rebuilt after any target write |
| Combine | entry + path quarter files get **only the missing (or relabelled) days appended**; existing rows untouched. Only days from `first missing OOT Monday − 7 months` (= notebook `LOAD_START`) are built; override with `--combine-since` |
| Models | missing OOT weeks only (`SKIP_EXISTING=True`) |

Notebook execution (`--executor`):

- `direct` (default) — `notebook_train_runner.py` runs the patched notebook's code cells in-process
  (cwd = repo root). Skips the entry-90m cell (API serves y120 + path; add `--include-90m` to train it)
  and aborts before training if `CFG120` / `CFGPATH` model dirs differ from the API dirs.
- `papermill` — full notebook (also trains 90m), executed `.ipynb` saved next to the log.
- `nbconvert` — full notebook via `jupyter nbconvert` (jupyter not installed by default).

Runs write `data/live_feed/v1/nifty/strangle_backlog_train_runs/`: patched `*.input.ipynb`,
streamed `*.log`, and `manifest_*.json`.

```bash
cd api_creation
python train_models_backlog.py --plan-only             # JSON plan: weeks, target days, combine quarters
python train_models_backlog.py --dry-run               # patch notebook, do not execute
python train_models_backlog.py                         # catch-up + train (direct executor)
python train_models_backlog.py --executor papermill    # same, full notebook via papermill
python train_models_backlog.py --skip-target-catchup   # models only
```

**Entry probability thr** uses the same week60 shrink/floor as the EOD thr pipeline.  
API serves **one flat thr per week** from `thr_week_lb60d_a070_floor075.parquet` (`p120 ≥ thr_applied`).

Validate without retraining:

```bash
python validate_train_pipeline.py
python validate_thr_pipeline.py
```

## Notes

- Folder name says *month_adaptive*; **locked thr is week60**. See `backtest/docs/backtest_strangle_month_adaptive_5m_sl.md`.
- Entry legs are **raw** (price/OI/volume). Pre-built entry features come from **PROCESSED combine** (`feature_cache.combine_feature_row` → `predict_entry`). Path exit still uses scored path / `path_features` (omit client `p_path` for historical).
- Missing thr weeks fall back to `thr_floor` until EOD thr calibration (or backtest thr artifacts) catch up.

## Smoke / scenarios

```bash
python smoke_test.py
python _run_scenario_tests.py   # 30 cases → _scenario_test_results.json
python test_local_api_full.py --base-url http://34.93.14.93:8102 --n 10 --seed 42
```

See **`API_TESTING.md`**, **`API_TESTING.docx`**, **`API_TESTING.doc`** for full **Input + live Output** JSON (same style as one-leg). Regenerate Word: `python _md_to_doc.py`.  
Re-capture: `python _capture_api_outputs.py` → `python _gen_api_testing_md.py`.
