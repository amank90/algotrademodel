# API testing guide — short-strangle week60 + 5m SL (`:8089` / live `:8102`)

Verified against strategy lock  
`backtest_strangle_month_adaptive_5m_sl` tag **`b072_a070_lb60_w1234_sr5`**  
(**week60 thr | wings 1–4 | path exit &lt;0.45 | 5m SL −4% | max 2/day | 15m cooldown**).

**Live VM:** `http://34.93.14.93:8102`  
**Local Flask:** `http://127.0.0.1:8089`  
Base URL for the captured examples below: `http://127.0.0.1:8089` (same paths on the live VM).  
Each step shows **Input** then the captured live **Output** (from `_api_scenario_outputs.json`).  
Re-capture: `python _capture_api_outputs.py` then `python _gen_api_testing_md.py`.  
Word copies: `python _md_to_doc.py` → `API_TESTING.docx` + `API_TESTING.doc`.

### Wing wire format (raw options only)

Entry candidates = **raw option tape** (strikes + premiums + OI/volume).  

**Do not pass** (API strips/ignores and fills itself):
- Greeks: `pe_IV` / `ce_IV` / vegas / gammas / `abs_delta_sum`
- Entry signals: `p120`, `broke_sess_*`, `broke_roll15_*`, `mins_below_support_15`, `mins_above_resist_15`

| Built-in | Source |
|----------|--------|
| Entry features (all ~114) | **On the fly** from PROCESSED + spot/VIX (`feature_builder.py`) |
| `p120` | `predict_entry` on those live-built features |
| Fallback | Greek enrich only if tape/build fails |

Required per candidate: `wing_k`, `pe_strike`, `ce_strike`, `pe_close`, `ce_close` (+ optional OI/volume).  
Canonical raw body: **`_postman_raw_enter.json`** / `api_io_json/decide_raw_enter.json` (wings **1..4**).

### Cron jobs (APScheduler — all default OFF)

Timezone **Asia/Kolkata**. No HTTP trigger for the cron itself (manual train: `POST /train/weekly`). Status: `GET /data/source` → `eod_data` / `weekly_train`.

| Job | Flag(s) | Default schedule | Does |
|-----|---------|------------------|------|
| `eod_data_refresh` | `EOD_TARGET_WINRATE_ENABLED` and/or `EOD_THR_CALIBRATION_ENABLED` | Mon–Fri **18:30** | (1) Target + winrate — label latest PROCESSED day into `target_variable_strangle_pnl_90_120_hourly_1515_0930_1430` (skip if `TradeDate` already present); rebuild `strangle_wing_winrate_120m.parquet`. (2) Thr calibration — week60 `thr_raw` → shrink/floor → append `thr_week_lb60d_a070_floor075.parquet` (skip if that `oot_monday` already calibrated); reload `ThrStore`. |
| `weekly_train` | `WEEKLY_TRAIN_ENABLED` | **Sun 18:00** | Patch + execute rolling entry120+path notebook for latest OOT Monday (`execute_notebook=True`). |

See `README.md` → **Cron jobs** for full paths and formulas.

---

## 0) Start server

```bash
cd algotrademodel/scripts/nifty_v1/training/strangle_new_strategy_model/api_creation
python app.py                 # local http://127.0.0.1:8089
# live VM: http://34.93.14.93:8102
```

Use Postman `POST` + `Content-Type: application/json`.  
Prefer pasting `entry_details` from each **enter** into the next **exit** body.  
Do not re-call `/session/prepare` mid-scenario unless you want a clean day (`"reset_entries": true`).

---

## Prediction data mode (`POST /models/load`)

| `prediction_data_mode` | Use |
|------------------------|-----|
| `"historical"` | Backtest / Postman replay |
| `"live_hybrid"` | Same-day: priors historical; bars from `/feed/minute` live parquet |

---

## Clocks + path (2nd) model — locked in API

| Decide | Interval | Window | Off-grid |
|--------|----------|--------|----------|
| **Entry** | **15m** | 09:45–13:15 | HTTP 400 |
| **Exit / SL / path** | **5m** | through 15:15 | HTTP 400 (e.g. `10:07`) |

### When is the path model called?

After entry at `T`, for horizons **180 / 240 / 300 / 360**:

`pred_datetime = min(T + horizon, 15:15) − 60m`

Example entry `10:00` → first path call at **12:00** (180m exit 13:00 − 60m lead).  
If `p_path < 0.45` → latch soft exit at scheduled exit; until then decide `action=hold` with `path_action=latch_exit`. At soft-exit time → `action=exit`, `path_action=exit`.  
If `p_path ≥ 0.45` → `path_action=hold` (may re-score at later horizons).  
Not called if hard SL already hit, or before first pred clock.

### How is `p_path` determined? (do **not** pass it for historical)

`/session/prepare` warms that day’s rows from  
`scored_path_steps_trend.parquet` (`path_scores_warmed` in the prepare response).

On a path checkpoint, `/decide` exit resolves probability in this order:

1. request `p_path` (override) → `source: "request"`
2. else request `path_features` → LightGBM `predict_path` → `source: "predict_path"`
3. else scored book warmed at prepare (match `entry_ts` + `wing_k` + pred clock) → `source: "scored_book"`

Historical Postman replay should **omit `p_path`**.  
Lookup: entry thr week60 fine-tune is separate; path compare stays fixed at `thr_path=0.45`.

### `path_model` on every exit decide response

Top-level response also hoists `path_model`, `path_action`, `p_path`, `path_schedule`:

```json
{
  "ok": true,
  "result": { "action": "hold", "path_model": { "...": "..." } },
  "path_model": {
    "called": true,
    "p_path": 0.5553847585011076,
    "thr_path": 0.45,
    "below_thr": false,
    "path_action": "hold",
    "horizon_min": 180,
    "pred_datetime": "2026-08-12 12:00:00",
    "scheduled_exit_datetime": "2026-08-12 13:00:00",
    "source": "scored_book",
    "message": "p_path 0.5554 >= thr_path 0.45 -> hold; next horizon may re-score later"
  },
  "path_action": "hold",
  "p_path": 0.5553847585011076
}
```

`path_action`: `hold` | `latch_exit` | `exit` | `skipped_not_due` | `skipped_sl` | …  
`source`: `scored_book` | `predict_path` | `request` | `latched` | `none`

---

## Wings allowed = `{1, 2, 3, 4}`

Yes — lock is **wings 1–4** (`prefer_lower_wing: true`).  
Send **all four** candidates (or `use_scored_book`). Engine keeps wings in `{1,2,3,4}` with `p120 ≥ thr_applied` + trend filters; picks **lowest `wing_k`**, then highest `p120`.

---

## 1) Load models + thr

Loads entry120 + path LightGBM for the OOT Monday and returns `thr_applied` for that week.

```http
POST /models/load
```

### Input

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

### Output (live, HTTP 200)

```json
{
  "available_weeks_tail": [
    "2026-10-19",
    "2026-10-26",
    "2026-11-02"
  ],
  "entry_model_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\models\\v1\\nifty\\strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m\\2026-08-10",
  "latency_ms": 193.66,
  "model_upload": true,
  "n_entry_features": 114,
  "n_path_features": 237,
  "ok": true,
  "oot_start": "2026-08-10",
  "oot_week": "2026-08-10",
  "path_model_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\models\\v1\\nifty\\strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m\\2026-08-10",
  "predict_from": "2026-08-10",
  "predict_to": "2026-08-14",
  "prediction": {
    "config_default": "historical",
    "live_parquet_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\parquet_strangle_adaptive",
    "modes": {
      "historical": "Prepare from canonical raw; decide may use scored-book features.",
      "live_hybrid": "Priors from historical; same-day bars from /feed/minute live parquet."
    },
    "prediction_data_mode": "historical",
    "write_live_parquet_on_feed": true
  },
  "prediction_data_mode": "historical",
  "prediction_end": "2026-08-14",
  "prediction_start": "2026-08-10",
  "resolve": {
    "oot_monday": "2026-08-10",
    "source": "week"
  },
  "thr": {
    "n_weeks": 232,
    "ok": true,
    "path": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\backtests\\v1\\nifty\\strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl\\thr_week_lb60d_a070_floor075.parquet",
    "tail": [
      [
        "2026-10-05",
        0.75
      ],
      [
        "2026-10-12",
        0.75
      ],
      [
        "2026-10-19",
        0.75
      ],
      [
        "2026-10-26",
        0.75
      ],
      [
        "2026-11-02",
        0.75
      ]
    ]
  },
  "thr_applied": 0.75,
  "train_end": "2026-08-07"
}
```

---
## 2) Prepare session (warms path scores)

`POST /session/prepare` with `"reset_entries": true` prepares the day and wipes entries. Also warms that day’s scored path `p_path` rows (`path_scores_warmed` in output). `trade_date` must sit in the loaded week Mon–Fri.

```http
POST /session/prepare
```

### Input

```json
{
  "trade_date": "2026-08-12",
  "expiry": "2026-08-25",
  "reset_entries": true
}
```

### Output (live, HTTP 200)

```json
{
  "cache": {
    "expiry": "2026-08-25",
    "first_ts": "2026-08-12 09:15:00",
    "has_prior_eod_spot": true,
    "last_ts": "2026-08-12 09:44:00",
    "n_bars": 30,
    "spot_0915": 24441.45,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "disk_hydrate": {
    "expiry": "2026-08-25",
    "n_morning_bars": 30,
    "prediction_data_mode": "historical",
    "priors": {
      "prior_day_range": 146.25,
      "prior_eod_spot": 24450.25,
      "prior_eod_vix": 11.88,
      "r5_norm": NaN
    },
    "source": "disk",
    "spot_0915": 24441.45,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "entries_remaining": 2,
  "entries_today": 0,
  "free_at": null,
  "latency_ms": 179.41,
  "live_day": null,
  "max_entries_per_day": 2,
  "ok": true,
  "open_trade": null,
  "path_scores_warmed": {
    "n_entries": 15,
    "n_path_steps": 60,
    "sample_pred_clocks": [
      "2026-08-12 11:45:00",
      "2026-08-12 12:00:00",
      "2026-08-12 12:15:00",
      "2026-08-12 12:30:00",
      "2026-08-12 12:45:00",
      "2026-08-12 13:00:00"
    ],
    "trade_date": "2026-08-12",
    "warmed": true
  },
  "prediction_data_mode": "historical",
  "prediction_window": {
    "oot_week": "2026-08-10",
    "predict_from": "2026-08-10",
    "predict_to": "2026-08-14"
  },
  "prepared": {
    "entries_preserved": false,
    "entries_today": 0,
    "expiry": "2026-08-25",
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "session": {
    "entries_remaining": 2,
    "entries_today": 0,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 30,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 3) Enter (wings 1–4)

Send **all** locked wings `{1,2,3,4}` as **raw** legs only (strikes + premiums + OI/volume).  
**Do not** send `p120` or trend-filter fields — the API fills them. `prefer_lower_wing` picks lowest wing among those that pass thr + filters.  
Canonical raw fixture: **`_postman_raw_enter.json`** (also `api_io_json/decide_raw_enter.json`).

```http
POST /decide
```

### Input

```json
{
  "mode": "entry",
  "datetime": "2026-08-12 10:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "vix_close": 12.0,
  "candidates": [
    {
      "wing_k": 4,
      "pe_strike": 23800.0,
      "ce_strike": 24200.0,
      "pe_close": 55.0,
      "ce_close": 55.0,
      "spot_close": 24000.0,
      "p120": 0.99,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 3,
      "pe_strike": 23850.0,
      "ce_strike": 24150.0,
      "pe_close": 70.0,
      "ce_close": 70.0,
      "spot_close": 24000.0,
      "p120": 0.97,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 2,
      "pe_strike": 23900.0,
      "ce_strike": 24100.0,
      "pe_close": 85.0,
      "ce_close": 85.0,
      "spot_close": 24000.0,
      "p120": 0.96,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 1,
      "pe_strike": 23950.0,
      "ce_strike": 24050.0,
      "pe_close": 100.0,
      "ce_close": 100.0,
      "spot_close": 24000.0,
      "p120": 0.9,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    }
  ]
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:00:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 1.62,
  "max_entries_per_day": 2,
  "mode": "entry",
  "ok": true,
  "oot_week": "2026-08-10",
  "prediction_data_mode": "historical",
  "result": {
    "action": "enter",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "n_passed": 4,
    "p120": 0.9,
    "reason": "enter",
    "thr_applied": 0.75
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 31,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 4) Hold (open trade, path not due yet)

Same premiums ≈ entry → capital return near 0; path checkpoint not due yet → `hold`.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 10:05:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:05:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 2.43,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": null,
  "path_action": "skipped_not_due",
  "path_model": {
    "called": false,
    "horizon_min": 180,
    "message": "path model next due at 12:00",
    "p_path": null,
    "path_action": "skipped_not_due",
    "pred_datetime": "2026-08-12 12:00:00",
    "scheduled_exit_datetime": "2026-08-12 13:00:00",
    "source": "none",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
      "pred_datetime": "2026-08-12 13:00:00",
      "scheduled_exit_datetime": "2026-08-12 14:00:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
      "pred_datetime": "2026-08-12 14:00:00",
      "scheduled_exit_datetime": "2026-08-12 15:00:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "hold",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "next_path_checks": [
      {
        "exit": "2026-08-12 13:00:00",
        "horizon_min": 180,
        "pred": "2026-08-12 12:00:00"
      },
      {
        "exit": "2026-08-12 14:00:00",
        "horizon_min": 240,
        "pred": "2026-08-12 13:00:00"
      },
      {
        "exit": "2026-08-12 15:00:00",
        "horizon_min": 300,
        "pred": "2026-08-12 14:00:00"
      }
    ],
    "path_model": {
      "called": false,
      "horizon_min": 180,
      "message": "path model next due at 12:00",
      "p_path": null,
      "path_action": "skipped_not_due",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00",
      "source": "none",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
        "pred_datetime": "2026-08-12 12:00:00",
        "scheduled_exit_datetime": "2026-08-12 13:00:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
        "pred_datetime": "2026-08-12 13:00:00",
        "scheduled_exit_datetime": "2026-08-12 14:00:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
        "pred_datetime": "2026-08-12 14:00:00",
        "scheduled_exit_datetime": "2026-08-12 15:00:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -0.05777777777777696,
    "reason": "hold",
    "sl_5m": -4.0
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 32,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 5) Stop loss 5m

Exit premiums ~170/170 with entry ~100/100 → return ≈ −4.12% &lt; −4 → `stop_loss_5m`. Sets 15m cooldown. `path_model.path_action=skipped_sl`.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 10:10:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "pe_close": 170.0,
  "ce_close": 170.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:10:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 1.31,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": null,
  "path_action": "skipped_sl",
  "path_model": {
    "called": false,
    "horizon_min": null,
    "message": "hard SL hit before/without path model call",
    "p_path": null,
    "path_action": "skipped_sl",
    "pred_datetime": null,
    "scheduled_exit_datetime": null,
    "source": "none",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
      "pred_datetime": "2026-08-12 13:00:00",
      "scheduled_exit_datetime": "2026-08-12 14:00:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
      "pred_datetime": "2026-08-12 14:00:00",
      "scheduled_exit_datetime": "2026-08-12 15:00:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "exit",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "exit_ce": 170.0,
    "exit_credit": 340.0,
    "exit_pe": 170.0,
    "exit_reason": "stop_loss_5m",
    "free_at": "2026-08-12 10:25:00",
    "held_minutes": 10,
    "path_model": {
      "called": false,
      "horizon_min": null,
      "message": "hard SL hit before/without path model call",
      "p_path": null,
      "path_action": "skipped_sl",
      "pred_datetime": null,
      "scheduled_exit_datetime": null,
      "source": "none",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
        "pred_datetime": "2026-08-12 12:00:00",
        "scheduled_exit_datetime": "2026-08-12 13:00:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
        "pred_datetime": "2026-08-12 13:00:00",
        "scheduled_exit_datetime": "2026-08-12 14:00:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
        "pred_datetime": "2026-08-12 14:00:00",
        "scheduled_exit_datetime": "2026-08-12 15:00:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -4.122444444444445
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": "2026-08-12 10:25:00",
    "max_entries_per_day": 2,
    "n_spot_bars": 33,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 6) Cooldown block

Re-entry before `free_at` → `in_cooldown_period`.

```http
POST /decide
```

### Input

```json
{
  "mode": "entry",
  "datetime": "2026-08-12 10:15:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "candidates": [
    {
      "wing_k": 1,
      "pe_strike": 23950.0,
      "ce_strike": 24050.0,
      "pe_close": 100.0,
      "ce_close": 100.0,
      "spot_close": 24000.0,
      "p120": 0.95,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    }
  ]
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:15:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "feature_source": "request",
  "latency_ms": 0.97,
  "max_entries_per_day": 2,
  "mode": "entry",
  "ok": true,
  "oot_week": "2026-08-10",
  "prediction_data_mode": "historical",
  "result": {
    "action": "no_entry",
    "cooldown_minutes": 15,
    "free_at": "2026-08-12 10:25:00",
    "message": "in cooldown period - next entry allowed at 2026-08-12 10:25:00 (15m after last exit; 10m remaining)",
    "minutes_remaining": 10,
    "reason": "in_cooldown_period"
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": "2026-08-12 10:25:00",
    "max_entries_per_day": 2,
    "n_spot_bars": 34,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 7) Max entries (3rd blocked)

After 2 entries that day → `max_entries_reached`.

```http
POST /decide
```

### Input

```json
{
  "mode": "entry",
  "datetime": "2026-08-12 11:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "candidates": [
    {
      "wing_k": 1,
      "pe_strike": 23950.0,
      "ce_strike": 24050.0,
      "pe_close": 100.0,
      "ce_close": 100.0,
      "spot_close": 24000.0,
      "p120": 0.95,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    }
  ]
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 11:00:00",
  "entries_remaining": 0,
  "entries_today": 2,
  "feature_source": "request",
  "latency_ms": 1.8,
  "max_entries_per_day": 2,
  "mode": "entry",
  "ok": true,
  "oot_week": "2026-08-10",
  "prediction_data_mode": "historical",
  "result": {
    "action": "no_entry",
    "entries_remaining": 0,
    "entries_today": 2,
    "max_entries_per_day": 2,
    "reason": "max_entries_reached"
  },
  "session": {
    "entries_remaining": 0,
    "entries_today": 2,
    "expiry": "2026-08-25",
    "free_at": "2026-08-12 10:50:00",
    "max_entries_per_day": 2,
    "n_spot_bars": 37,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 8) Path before first kick

Exit @ 10:30 after 10:00 entry → path not due. `path_action=skipped_not_due`, `called=false`, next pred `12:00`.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 10:30:00",
  "expiry": "2026-08-25",
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:30:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 1.64,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": null,
  "path_action": "skipped_not_due",
  "path_model": {
    "called": false,
    "horizon_min": 180,
    "message": "path model next due at 12:00",
    "p_path": null,
    "path_action": "skipped_not_due",
    "pred_datetime": "2026-08-12 12:00:00",
    "scheduled_exit_datetime": "2026-08-12 13:00:00",
    "source": "none",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
      "pred_datetime": "2026-08-12 13:00:00",
      "scheduled_exit_datetime": "2026-08-12 14:00:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
      "pred_datetime": "2026-08-12 14:00:00",
      "scheduled_exit_datetime": "2026-08-12 15:00:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "hold",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "next_path_checks": [
      {
        "exit": "2026-08-12 13:00:00",
        "horizon_min": 180,
        "pred": "2026-08-12 12:00:00"
      },
      {
        "exit": "2026-08-12 14:00:00",
        "horizon_min": 240,
        "pred": "2026-08-12 13:00:00"
      },
      {
        "exit": "2026-08-12 15:00:00",
        "horizon_min": 300,
        "pred": "2026-08-12 14:00:00"
      }
    ],
    "path_model": {
      "called": false,
      "horizon_min": 180,
      "message": "path model next due at 12:00",
      "p_path": null,
      "path_action": "skipped_not_due",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00",
      "source": "none",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
        "pred_datetime": "2026-08-12 12:00:00",
        "scheduled_exit_datetime": "2026-08-12 13:00:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
        "pred_datetime": "2026-08-12 13:00:00",
        "scheduled_exit_datetime": "2026-08-12 14:00:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
        "pred_datetime": "2026-08-12 14:00:00",
        "scheduled_exit_datetime": "2026-08-12 15:00:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -0.05777777777777696,
    "reason": "hold",
    "sl_5m": -4.0
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 32,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 9) Path hold (auto `p_path`, no body field)

Entry @ 10:00 → path pred @ 12:00. **Do not send `p_path`.** API uses scored book warmed at prepare (`source=scored_book`, ~0.555 ≥ 0.45) → `path_action=hold`.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 12:00:00",
  "expiry": "2026-08-25",
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 12:00:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": 0.5553847585011076,
    "last_path_action": "hold",
    "last_path_horizon_min": 180,
    "last_path_pred_ts": "2026-08-12 12:00:00",
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 1.86,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": 0.5553847585011076,
  "path_action": "hold",
  "path_model": {
    "below_thr": false,
    "called": true,
    "horizon_min": 180,
    "message": "p_path 0.5554 >= thr_path 0.45 -> hold; next horizon may re-score later",
    "p_path": 0.5553847585011076,
    "path_action": "hold",
    "pred_datetime": "2026-08-12 12:00:00",
    "scheduled_exit_datetime": "2026-08-12 13:00:00",
    "source": "scored_book",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
      "pred_datetime": "2026-08-12 13:00:00",
      "scheduled_exit_datetime": "2026-08-12 14:00:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
      "pred_datetime": "2026-08-12 14:00:00",
      "scheduled_exit_datetime": "2026-08-12 15:00:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "hold",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": 0.5553847585011076,
      "last_path_action": "hold",
      "last_path_horizon_min": 180,
      "last_path_pred_ts": "2026-08-12 12:00:00",
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "next_path_checks": [
      {
        "exit": "2026-08-12 13:00:00",
        "horizon_min": 180,
        "pred": "2026-08-12 12:00:00"
      },
      {
        "exit": "2026-08-12 14:00:00",
        "horizon_min": 240,
        "pred": "2026-08-12 13:00:00"
      },
      {
        "exit": "2026-08-12 15:00:00",
        "horizon_min": 300,
        "pred": "2026-08-12 14:00:00"
      }
    ],
    "path_model": {
      "below_thr": false,
      "called": true,
      "horizon_min": 180,
      "message": "p_path 0.5554 >= thr_path 0.45 -> hold; next horizon may re-score later",
      "p_path": 0.5553847585011076,
      "path_action": "hold",
      "pred_datetime": "2026-08-12 12:00:00",
      "scheduled_exit_datetime": "2026-08-12 13:00:00",
      "source": "scored_book",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 12:00 (= exit 13:00 - 60m lead)",
        "pred_datetime": "2026-08-12 12:00:00",
        "scheduled_exit_datetime": "2026-08-12 13:00:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 13:00 (= exit 14:00 - 60m lead)",
        "pred_datetime": "2026-08-12 13:00:00",
        "scheduled_exit_datetime": "2026-08-12 14:00:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 14:00 (= exit 15:00 - 60m lead)",
        "pred_datetime": "2026-08-12 14:00:00",
        "scheduled_exit_datetime": "2026-08-12 15:00:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -0.05777777777777696,
    "reason": "hold",
    "sl_5m": -4.0
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 33,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 10:00:00",
      "expiry": "2026-08-25",
      "last_p_path": 0.5553847585011076,
      "last_path_action": "hold",
      "last_path_horizon_min": 180,
      "last_path_pred_ts": "2026-08-12 12:00:00",
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 10) Enter 09:45 (setup for path latch)

Prepare with `"reset_entries": true`, then enter @ 09:45 so first path pred is **11:45** (scored latch day).

```http
POST /decide
```

### Input

```json
{
  "mode": "entry",
  "datetime": "2026-08-12 09:45:00",
  "expiry": "2026-08-25",
  "spot_close": 24000.0,
  "vix_close": 12.0,
  "candidates": [
    {
      "wing_k": 4,
      "pe_strike": 23800.0,
      "ce_strike": 24200.0,
      "pe_close": 55.0,
      "ce_close": 55.0,
      "spot_close": 24000.0,
      "p120": 0.99,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 3,
      "pe_strike": 23850.0,
      "ce_strike": 24150.0,
      "pe_close": 70.0,
      "ce_close": 70.0,
      "spot_close": 24000.0,
      "p120": 0.97,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 2,
      "pe_strike": 23900.0,
      "ce_strike": 24100.0,
      "pe_close": 85.0,
      "ce_close": 85.0,
      "spot_close": 24000.0,
      "p120": 0.96,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    },
    {
      "wing_k": 1,
      "pe_strike": 23950.0,
      "ce_strike": 24050.0,
      "pe_close": 100.0,
      "ce_close": 100.0,
      "spot_close": 24000.0,
      "p120": 0.9,
      "broke_sess_high": 0,
      "broke_sess_low": 0,
      "broke_roll15_high": 0,
      "broke_roll15_low": 0,
      "mins_below_support_15": 0.0,
      "mins_above_resist_15": 0.0,
      "expiry": "2026-08-25"
    }
  ]
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 09:45:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 09:45:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 2.08,
  "max_entries_per_day": 2,
  "mode": "entry",
  "ok": true,
  "oot_week": "2026-08-10",
  "prediction_data_mode": "historical",
  "result": {
    "action": "enter",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 09:45:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "n_passed": 4,
    "p120": 0.9,
    "reason": "enter",
    "thr_applied": 0.75
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 31,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 09:45:00",
      "expiry": "2026-08-25",
      "last_p_path": null,
      "last_path_action": null,
      "last_path_horizon_min": null,
      "last_path_pred_ts": null,
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": null,
      "soft_exit_reason": null,
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 11) Path soft-exit latch (auto `p_path`)

Exit @ 11:45 **without** `p_path`. Scored book ~0.239 &lt; 0.45 → `path_action=latch_exit`, `source=scored_book`; decide `action=hold` until soft exit 12:45.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 11:45:00",
  "expiry": "2026-08-25",
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 09:45:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 11:45:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 09:45:00",
    "expiry": "2026-08-25",
    "last_p_path": 0.23891076298457586,
    "last_path_action": "latch_exit",
    "last_path_horizon_min": 180,
    "last_path_pred_ts": "2026-08-12 11:45:00",
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": "2026-08-12 12:45:00",
    "soft_exit_reason": "path_exit",
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 2.53,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": 0.23891076298457586,
  "path_action": "latch_exit",
  "path_model": {
    "below_thr": true,
    "called": true,
    "horizon_min": 180,
    "message": "p_path 0.2389 < thr_path 0.45 -> soft-exit latched at 12:45; action until then = hold",
    "p_path": 0.23891076298457586,
    "path_action": "latch_exit",
    "pred_datetime": "2026-08-12 11:45:00",
    "scheduled_exit_datetime": "2026-08-12 12:45:00",
    "source": "scored_book",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 11:45 (= exit 12:45 - 60m lead)",
      "pred_datetime": "2026-08-12 11:45:00",
      "scheduled_exit_datetime": "2026-08-12 12:45:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 12:45 (= exit 13:45 - 60m lead)",
      "pred_datetime": "2026-08-12 12:45:00",
      "scheduled_exit_datetime": "2026-08-12 13:45:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 13:45 (= exit 14:45 - 60m lead)",
      "pred_datetime": "2026-08-12 13:45:00",
      "scheduled_exit_datetime": "2026-08-12 14:45:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "hold",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 09:45:00",
      "expiry": "2026-08-25",
      "last_p_path": 0.23891076298457586,
      "last_path_action": "latch_exit",
      "last_path_horizon_min": 180,
      "last_path_pred_ts": "2026-08-12 11:45:00",
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": "2026-08-12 12:45:00",
      "soft_exit_reason": "path_exit",
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "next_path_checks": [
      {
        "exit": "2026-08-12 12:45:00",
        "horizon_min": 180,
        "pred": "2026-08-12 11:45:00"
      },
      {
        "exit": "2026-08-12 13:45:00",
        "horizon_min": 240,
        "pred": "2026-08-12 12:45:00"
      },
      {
        "exit": "2026-08-12 14:45:00",
        "horizon_min": 300,
        "pred": "2026-08-12 13:45:00"
      }
    ],
    "path_model": {
      "below_thr": true,
      "called": true,
      "horizon_min": 180,
      "message": "p_path 0.2389 < thr_path 0.45 -> soft-exit latched at 12:45; action until then = hold",
      "p_path": 0.23891076298457586,
      "path_action": "latch_exit",
      "pred_datetime": "2026-08-12 11:45:00",
      "scheduled_exit_datetime": "2026-08-12 12:45:00",
      "source": "scored_book",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 11:45 (= exit 12:45 - 60m lead)",
        "pred_datetime": "2026-08-12 11:45:00",
        "scheduled_exit_datetime": "2026-08-12 12:45:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 12:45 (= exit 13:45 - 60m lead)",
        "pred_datetime": "2026-08-12 12:45:00",
        "scheduled_exit_datetime": "2026-08-12 13:45:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 13:45 (= exit 14:45 - 60m lead)",
        "pred_datetime": "2026-08-12 13:45:00",
        "scheduled_exit_datetime": "2026-08-12 14:45:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -0.05777777777777696,
    "reason": "hold",
    "sl_5m": -4.0
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 32,
    "open_trade": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 09:45:00",
      "expiry": "2026-08-25",
      "last_p_path": 0.23891076298457586,
      "last_path_action": "latch_exit",
      "last_path_horizon_min": 180,
      "last_path_pred_ts": "2026-08-12 11:45:00",
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": "2026-08-12 12:45:00",
      "soft_exit_reason": "path_exit",
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 12) Path exit (soft-exit time)

At/after latched exit time → `action=exit`, `exit_reason=path_exit`, `path_action=exit`. Still no `p_path` required.

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 12:45:00",
  "expiry": "2026-08-25",
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 09:45:00",
    "expiry": "2026-08-25",
    "last_p_path": 0.23891076298457586,
    "last_path_action": "latch_exit",
    "last_path_horizon_min": 180,
    "last_path_pred_ts": "2026-08-12 11:45:00",
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": "2026-08-12 12:45:00",
    "soft_exit_reason": "path_exit",
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 12:45:00",
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 09:45:00",
    "expiry": "2026-08-25",
    "last_p_path": 0.23891076298457586,
    "last_path_action": "latch_exit",
    "last_path_horizon_min": 180,
    "last_path_pred_ts": "2026-08-12 11:45:00",
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": "2026-08-12 12:45:00",
    "soft_exit_reason": "path_exit",
    "thr_applied": 0.75,
    "wing_k": 1
  },
  "feature_source": "request",
  "latency_ms": 1.59,
  "max_entries_per_day": 2,
  "mode": "exit",
  "ok": true,
  "oot_week": "2026-08-10",
  "p_path": 0.23891076298457586,
  "path_action": "exit",
  "path_model": {
    "below_thr": true,
    "called": true,
    "horizon_min": 180,
    "message": "soft-exit time reached -> exit",
    "p_path": 0.23891076298457586,
    "path_action": "exit",
    "pred_datetime": "2026-08-12 11:45:00",
    "scheduled_exit_datetime": "2026-08-12 12:45:00",
    "source": "latched",
    "thr_path": 0.45
  },
  "path_schedule": [
    {
      "horizon_min": 180,
      "note": "call path model at/after 11:45 (= exit 12:45 - 60m lead)",
      "pred_datetime": "2026-08-12 11:45:00",
      "scheduled_exit_datetime": "2026-08-12 12:45:00"
    },
    {
      "horizon_min": 240,
      "note": "call path model at/after 12:45 (= exit 13:45 - 60m lead)",
      "pred_datetime": "2026-08-12 12:45:00",
      "scheduled_exit_datetime": "2026-08-12 13:45:00"
    },
    {
      "horizon_min": 300,
      "note": "call path model at/after 13:45 (= exit 14:45 - 60m lead)",
      "pred_datetime": "2026-08-12 13:45:00",
      "scheduled_exit_datetime": "2026-08-12 14:45:00"
    },
    {
      "horizon_min": 360,
      "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
      "pred_datetime": "2026-08-12 14:15:00",
      "scheduled_exit_datetime": "2026-08-12 15:15:00"
    }
  ],
  "prediction_data_mode": "historical",
  "result": {
    "action": "exit",
    "entry_details": {
      "ce_strike": 24050.0,
      "entry_ce": 100.0,
      "entry_credit": 200.0,
      "entry_i": 1,
      "entry_pe": 100.0,
      "entry_spot": 24000.0,
      "entry_ts": "2026-08-12 09:45:00",
      "expiry": "2026-08-25",
      "last_p_path": 0.23891076298457586,
      "last_path_action": "latch_exit",
      "last_path_horizon_min": 180,
      "last_path_pred_ts": "2026-08-12 11:45:00",
      "p120": 0.9,
      "pe_strike": 23950.0,
      "side": "SHORT_STRANGLE",
      "soft_exit_at": "2026-08-12 12:45:00",
      "soft_exit_reason": "path_exit",
      "thr_applied": 0.75,
      "wing_k": 1
    },
    "exit_ce": 100.0,
    "exit_credit": 200.0,
    "exit_pe": 100.0,
    "exit_reason": "path_exit",
    "free_at": "2026-08-12 13:00:00",
    "held_minutes": 180,
    "horizon_min": 180,
    "p_path": 0.23891076298457586,
    "path_model": {
      "below_thr": true,
      "called": true,
      "horizon_min": 180,
      "message": "soft-exit time reached -> exit",
      "p_path": 0.23891076298457586,
      "path_action": "exit",
      "pred_datetime": "2026-08-12 11:45:00",
      "scheduled_exit_datetime": "2026-08-12 12:45:00",
      "source": "latched",
      "thr_path": 0.45
    },
    "path_schedule": [
      {
        "horizon_min": 180,
        "note": "call path model at/after 11:45 (= exit 12:45 - 60m lead)",
        "pred_datetime": "2026-08-12 11:45:00",
        "scheduled_exit_datetime": "2026-08-12 12:45:00"
      },
      {
        "horizon_min": 240,
        "note": "call path model at/after 12:45 (= exit 13:45 - 60m lead)",
        "pred_datetime": "2026-08-12 12:45:00",
        "scheduled_exit_datetime": "2026-08-12 13:45:00"
      },
      {
        "horizon_min": 300,
        "note": "call path model at/after 13:45 (= exit 14:45 - 60m lead)",
        "pred_datetime": "2026-08-12 13:45:00",
        "scheduled_exit_datetime": "2026-08-12 14:45:00"
      },
      {
        "horizon_min": 360,
        "note": "call path model at/after 14:15 (= exit 15:15 - 60m lead)",
        "pred_datetime": "2026-08-12 14:15:00",
        "scheduled_exit_datetime": "2026-08-12 15:15:00"
      }
    ],
    "premium_return_pct": -0.05777777777777696
  },
  "session": {
    "entries_remaining": 1,
    "entries_today": 1,
    "expiry": "2026-08-25",
    "free_at": "2026-08-12 13:00:00",
    "max_entries_per_day": 2,
    "n_spot_bars": 33,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 13) Exit off 5m grid → 400

`10:07` is between 5m bars → HTTP 400 (exit/SL/path only on 5m).

```http
POST /decide
```

### Input

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 10:07:00",
  "expiry": "2026-08-25",
  "pe_close": 100.0,
  "ce_close": 100.0,
  "entry_details": {
    "ce_strike": 24050.0,
    "entry_ce": 100.0,
    "entry_credit": 200.0,
    "entry_i": 1,
    "entry_pe": 100.0,
    "entry_spot": 24000.0,
    "entry_ts": "2026-08-12 10:00:00",
    "expiry": "2026-08-25",
    "last_p_path": null,
    "last_path_action": null,
    "last_path_horizon_min": null,
    "last_path_pred_ts": null,
    "p120": 0.9,
    "pe_strike": 23950.0,
    "side": "SHORT_STRANGLE",
    "soft_exit_at": null,
    "soft_exit_reason": null,
    "thr_applied": 0.75,
    "wing_k": 1
  }
}
```

### Output (live, HTTP 400)

```json
{
  "error": "exit/SL/path only on 5m marks (got 10:07:00) - in-between times not allowed",
  "latency_ms": 0.97,
  "ok": false
}
```

---
## 14) Feed minute

Archives JSONL + live day parquet; warms session rings if prepared.

```http
POST /feed/minute
```

### Input

```json
{
  "datetime": "2026-08-12 10:30:00",
  "expiry": "2026-08-25",
  "spot_close": 24010.0,
  "vix_close": 12.5,
  "pe_close": 90.0,
  "ce_close": 88.0,
  "pe_strike": 23950.0,
  "ce_strike": 24050.0
}
```

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:30:00",
  "feed": {
    "day_file": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\strangle_adaptive_5m_sl_minute\\2026-08-12.jsonl",
    "n_minutes_in_memory": 1,
    "store_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\strangle_adaptive_5m_sl_minute",
    "trade_date": "2026-08-12"
  },
  "latency_ms": 54.22,
  "n_minutes_in_memory": 1,
  "ok": true,
  "parquet": {
    "datetime": "2026-08-12 10:30:00",
    "ok": true,
    "options_day": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\parquet_strangle_adaptive\\options\\2026\\days\\2026-08-12.parquet",
    "spot_day": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\parquet_strangle_adaptive\\spot\\days\\2026-08-12.parquet",
    "trade_date": "2026-08-12",
    "vix_day": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\parquet_strangle_adaptive\\vix\\days\\2026-08-12.parquet"
  },
  "path": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\strangle_adaptive_5m_sl_minute\\2026-08-12.jsonl",
  "session_note": "session_updated",
  "stored": true,
  "trade_date": "2026-08-12"
}
```

---
## 15) Scored-book entry

`use_scored_book: true` still **requires** `pe_close` + `ce_close` on the request.

```http
POST /decide
```

### Input

```json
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

### Output (live, HTTP 200)

```json
{
  "datetime": "2026-08-12 10:00:00",
  "entries_remaining": 2,
  "entries_today": 0,
  "feature_source": "scored_book",
  "latency_ms": 7.02,
  "max_entries_per_day": 2,
  "mode": "entry",
  "ok": true,
  "oot_week": "2026-08-10",
  "prediction_data_mode": "historical",
  "result": {
    "action": "no_entry",
    "message": "no wing passed thr + trend filters",
    "n_candidates": 1,
    "reason": "andgate_not_met",
    "thr_applied": 0.75
  },
  "session": {
    "entries_remaining": 2,
    "entries_today": 0,
    "expiry": "2026-08-25",
    "free_at": null,
    "max_entries_per_day": 2,
    "n_spot_bars": 32,
    "open_trade": null,
    "prepared": true,
    "spot_0916": 24399.5,
    "trade_date": "2026-08-12"
  },
  "thr_applied": 0.75
}
```

---
## 16) Train validate

Entry+path layout + nested week60 thr checks (no retrain).

```http
GET /train/validate
```

### Input

_none (GET)_

### Output (live, HTTP 200)

```json
{
  "ok": true,
  "n_pass": 10,
  "n_fail": 0,
  "sample_week": "2026-11-02",
  "summary_or_thr": {
    "api_serves": "thr_applied from thr_week_lb60d_a070_floor075.parquet per OOT Monday",
    "formula": "clip(0.72+0.7*(raw-0.72), floor=0.75, hi=0.9)",
    "lookback_days": 60,
    "n_mondays": 232
  },
  "failed": [],
  "note": "full checks omitted in capture; call endpoint for complete payload"
}
```

---
## 17) Weekly train dry-run

Patches rolling-train notebook for OOT Monday; `execute_notebook: true` would retrain.

```http
POST /train/weekly
```

### Input

```json
{
  "oot_monday": "2026-08-10",
  "execute_notebook": false
}
```

### Output (live, HTTP 200)

```json
{
  "entry_model_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\models\\v1\\nifty\\strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m",
  "execute_notebook": false,
  "finished_at": "2026-12-05T10:50:00",
  "latency_ms": 59.01,
  "notebook_prepare": {
    "data_through": "2026-08-16",
    "dest": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\live_feed\\v1\\nifty\\strangle_weekly_train_runs\\train_patched_2026-08-10.ipynb",
    "missing_assigns": [],
    "oot_monday": "2026-08-10",
    "replaced": {
      "DATA_THROUGH": true,
      "MAX_WEEKS": true,
      "OOT_FIRST_MONDAY": true,
      "SKIP_EXISTING": true
    }
  },
  "notebook_result": {
    "executed": false,
    "skipped": true
  },
  "ok": true,
  "oot_monday": "2026-08-10",
  "path_model_dir": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\models\\v1\\nifty\\strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m",
  "started_at": "2026-12-05T10:50:00",
  "status": "dry_run_ok",
  "thr": {
    "formula": "clip(0.72+0.7*(raw-0.72), floor=0.75, hi=0.9)",
    "in_parquet": true,
    "note": "thr_raw is fit on prior 60d candidate trades (grid max sum_ret), then shrink/floor with a=0.7. If week missing from parquet, API uses thr_floor until thr artifacts refresh.",
    "oot_monday": "2026-08-10",
    "parquet": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\backtests\\v1\\nifty\\strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl\\thr_week_lb60d_a070_floor075.parquet",
    "thr_applied": 0.75
  },
  "thr_reload": {
    "n_weeks": 232,
    "ok": true,
    "path": "C:\\Users\\gargk\\Documents\\algotrade_study_new\\data\\backtests\\v1\\nifty\\strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl\\thr_week_lb60d_a070_floor075.parquet",
    "tail": [
      [
        "2026-10-05",
        0.75
      ],
      [
        "2026-10-12",
        0.75
      ],
      [
        "2026-10-19",
        0.75
      ],
      [
        "2026-10-26",
        0.75
      ],
      [
        "2026-11-02",
        0.75
      ]
    ]
  }
}
```

---
## Thr fine-tune (weekly) + EOD thr calibration

For OOT Monday `mon` (same formula as EOD thr pipeline when `EOD_THR_CALIBRATION_ENABLED=True`):
1. `thr_raw` = best thr on prior **60 calendar days** only (grid max sum_ret on scored candidates).
2. `thr_applied = clip(0.72 + 0.70·(raw − 0.72), 0.75, 0.90)`.
3. API serves flat week thr from `thr_week_lb60d_a070_floor075.parquet`.

Path threshold is **not** week-tuned: fixed `thr_path=0.45`. Historical path probabilities come from the weekly-trained path model via `scored_path_steps_trend.parquet`.

Also: `GET /train/validate_thr`, `python validate_thr_pipeline.py`.  
Cron status: `GET /data/source` → `eod_data` / `weekly_train` (all flags default **False**).

---

## Scenario suite

```bash
python _run_scenario_tests.py   # 33 cases → _scenario_test_results.json
```

Quick auto-path fixtures (no `p_path` in exit bodies): `_postman_auto_path_inputs.json`.

See `README.md` for endpoint table.
