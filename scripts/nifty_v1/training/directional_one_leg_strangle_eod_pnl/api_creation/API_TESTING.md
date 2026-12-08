# API testing guide - AND-gate live Flask (`:8088`)

Verified against strategy lock  
`backtest_andgate_..._tuned_dsp005_tp6_rev005_max2_cd15`  
(**max 2 entries/day | 15m re-entry cooldown | TP +6% | hold 15m | rev 0.05%**).

Base URL: `http://127.0.0.1:8088`  
All `/decide` bodies below are **full JSON** (22 wings where required). Matching fixtures also live next to this file as `_postman_*.json`.  
Each step shows **Input** then the captured live **Output** immediately below (from `_api_scenario_outputs.json`).

### Wing wire format (raw options — no client greeks)

Entry / feed wings must look like the raw option tape (price + OI + volume). **Do not pass IV/delta/vega/gamma** — the API strips any client greeks and fills them from:

- **`historical`:** `NIFTY_OPTION_PROCESSED_*` at that minute (fallback: Black–Scholes compute)
- **`live_hybrid`:** Black–Scholes compute on the fly from `spot_close` + `option_close`

Required per wing: `side`, `wing_k`, `strike` (or `StrikePrice`), `option_close` (or `Close`), `oi` / `OpenInterest`, `volume` / `Volume`.  
Canonical full entry body: `_postman_real_enter.json` (CE+PE `wing_k` 0..10 = **22 wings**).

### Cron jobs (APScheduler — all default OFF)

Timezone **Asia/Kolkata**. No HTTP trigger for the cron itself (manual: `POST /train/weekly`, `POST /data/parquet/compact`, …). Status: `GET /data/source` → `eod_data` / `weekly_train`.

| Job | Flag(s) in `config.py` | Default schedule | Does |
|-----|------------------------|------------------|------|
| `eod_data_refresh` | `EOD_PROCESSED_ENABLED` and/or `EOD_TARGET_ENABLED` | Mon–Fri **18:30** | Append new raw option minutes into `NIFTY_OPTION_PROCESSED_{year}`; append latest day into `target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400` (for `wing_winrate_*`). Idempotent / skip if already present. |
| `weekly_train` | `WEEKLY_TRAIN_ENABLED` | **Sun 18:00** | Compact live parquet → materialize hybrid overlay → execute patched `pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb`. |

**External (not this API):** promoting live day parquet into canonical raw spot/options.

See `README.md` → **Cron jobs** for full detail.

---

## 0) Start server

```bash
cd api_creation
python app.py
```

Use **Postman** `POST` + `Content-Type: application/json`.

**Do not** re-call `/session/prepare` mid-scenario unless you want a clean day - same-day prepare keeps `entries_today` unless `reset_entries: true` or `/session/reset`.

Prefer pasting `entry_details` from each **enter** response into the next **exit** body.

---

## Prediction data mode (`POST /models/load`)

Set on **model load** (not a separate endpoint). Default from `config.PREDICTION_DATA_MODE` is `historical`.

| `prediction_data_mode` | When to use | Prepare source | `/decide` features |
|------------------------|-------------|----------------|--------------------|
| `"historical"` | These Postman / backtest scenarios | Canonical raw (`NIFTY_SPOT`, VIX, options) | On-the-fly **or** `use_joined_features: true` |
| `"live_hybrid"` | Production same-day scoring | Priors = historical; same-day morning/intraday = live day parquet from `/feed/minute` | On-the-fly only (joined cache blocked) |

**Historical testing (this guide):**

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

**Live same-day:**

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "live_hybrid",
  "week": "2026-08-10"
}
```

Then: `/session/prepare` → `/feed/minute` every minute → `/decide` (no `use_joined_features`).  
Status: `GET /health`, `GET /data/source`, and the `/models/load` response field `prediction_data_mode`.

---

## Minute store (`POST /feed/minute`)

Call **every minute** to archive live market data (no model / no decide).

### Where it is stored

1. **On disk (persistent):**  
   `data/live_feed/v1/nifty/one_leg_andgate_minute/{trade_date}.jsonl`  
   Example: `.../one_leg_andgate_minute/2026-08-19.jsonl`  
   One JSON object per line (append). Config: `MINUTE_FEED_DIR` in `config.py`.
2. **In RAM:** `MINUTE_STORE.by_ts` for the active trade date (for `GET /feed/minute` / `/feed/status`).
3. **Also mirrored** into `DayCache`. If `/session/prepare` was done for that day, optionally updates `STATE` rings (`update_session`, default true).

### Input example (`POST /feed/minute`)

Full 22-wing body: `_postman_feed_minute.json`.

```json
{
  "datetime": "2026-08-19 10:05:00",
  "expiry": "2026-09-01",
  "spot_close": 24096.3,
  "spot_high": 24096.3,
  "spot_low": 24096.3,
  "vix_close": 11.49,
  "update_session": true,
  "wings": [ "/* CE/PE wing_k 0..10 with oi+volume — see _postman_feed_minute.json */" ]
}
```

### Output example (live)

```json
{
  "ok": true,
  "stored": true,
  "datetime": "2026-08-19 10:05:00",
  "trade_date": "2026-08-19",
  "expiry": "2026-09-01",
  "n_wings": 22,
  "path": ".../data/live_feed/v1/nifty/one_leg_andgate_minute/2026-08-19.jsonl",
  "n_minutes_in_memory": 1,
  "session_note": "session_not_prepared_skip_STATE",
  "feed": {
    "trade_date": "2026-08-19",
    "n_minutes_in_memory": 1,
    "store_dir": ".../data/live_feed/v1/nifty/one_leg_andgate_minute",
    "day_file": ".../2026-08-19.jsonl"
  }
}
```

### Read back

```http
GET /feed/status
GET /feed/minute?datetime=2026-08-19 10:05:00
```

`GET /feed/minute` returns the full stored minute (including `wings[]`) from the **in-memory** index for the active day.

---

## Scenario A - two entries OK, third blocked (`max_entries_reached`)

**Week / day:** model `2026-08-10`, trade `2026-08-12`, expiry `2026-08-25`.

| Step | Call | Expected |
|------|------|----------|
| A0 | load + reset | `ok` |
| A1 | enter 11:05 | `action=enter`, PE6 @ ~74.1, `entries_today=1` |
| A2 | exit 11:21 | `action=exit`, `entries_today=1` |
| A3 | enter 13:43 | `action=enter`, PE8 @ ~53.8, `entries_today=2` |
| A4 | exit 13:59 | `action=exit`, `entries_today=2` |
| A5 | enter 14:00 | `action=no_entry`, `reason=max_entries_reached`, `entries_remaining=0` |

### A0 - setup

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

```http
POST /session/reset
```

```json
{
  "trade_date": "2026-08-12",
  "expiry": "2026-08-25"
}
```

### A1 - entry #1 (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 11:05:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "spot_high": 24300.75,
  "spot_low": 24293.35,
  "vix_close": 11.99,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 255.6,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "oi": 2012595.0,
      "volume": 57200.0
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "enter",
  "d_spot_pct_0916": -0.4211151897907257,
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 74.1,
    "entry_spot": 24296.75,
    "entry_ts": "2026-08-12 11:05:00",
    "expiry": "2026-08-25",
    "side": "PE",
    "strike": 24000.0,
    "wing_k": 6
  },
  "entry_i": 1,
  "entry_premium": 74.1,
  "entry_spot": 24296.75,
  "entry_ts": "2026-08-12 11:05:00",
  "expiry": "2026-08-25",
  "max_entries_per_day": 2,
  "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call.",
  "pred": {
    "10m": 0.63099960457732,
    "15m": 0.6036873224542799,
    "20m": 0.614595792361673,
    "30m": 0.7449943538302136
  },
  "rank_score": 0.6485692683058717,
  "side": "PE",
  "strike": 24000.0,
  "thr": {
    "10m": 0.6,
    "15m": 0.6,
    "20m": 0.6,
    "30m": 0.7
  },
  "week": "2026-08-10",
  "wing_k": 6
}
```

### A2 - exit #1 (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 11:21:00",
  "expiry": "2026-08-25",
  "spot_close": 24307.25,
  "vix_close": 11.9,
  "entry_details": {
    "side": "PE",
    "wing_k": 6,
    "strike": 24000.0,
    "expiry": "2026-08-25",
    "entry_ts": "2026-08-12 11:05:00",
    "entry_premium": 74.1,
    "entry_spot": 24296.75,
    "entry_i": 1
  },
  "wings": [
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 70.85
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "exit",
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 74.1,
    "entry_spot": 24296.75,
    "entry_ts": "2026-08-12 11:05:00",
    "expiry": "2026-08-25",
    "side": "PE",
    "strike": 24000.0,
    "wing_k": 6
  },
  "entry_premium": 74.1,
  "exit_premium": 70.85,
  "exit_reason": "hold_15m",
  "free_at": "2026-08-12 11:36:00",
  "held_minutes": 16,
  "premium_return_pct": -5.3373483459893345,
  "side": "PE",
  "spot_return_pct": 0.04321565641496328,
  "strike": 24000.0,
  "wing_k": 6
}
```

### A3 - entry #2 (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 13:43:00",
  "expiry": "2026-08-25",
  "spot_close": 24289.0,
  "spot_high": 24290.85,
  "spot_low": 24286.05,
  "vix_close": 12.0,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 243.85,
      "oi": 1573715.0,
      "volume": 7410.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 215.2,
      "oi": 337155.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 189.3,
      "oi": 2049320.0,
      "volume": 19565.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 164.8,
      "oi": 309465.0,
      "volume": 1300.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 142.4,
      "oi": 7174700.0,
      "volume": 23270.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 122.05,
      "oi": 489515.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 103.9,
      "oi": 2978105.0,
      "volume": 3770.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 88.3,
      "oi": 786110.0,
      "volume": 65.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 74.05,
      "oi": 2165215.0,
      "volume": 3185.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 61.65,
      "oi": 367835.0,
      "volume": 20995.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 51.55,
      "oi": 3142165.0,
      "volume": 2340.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 164.3,
      "oi": 2409680.0,
      "volume": 8320.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 144.3,
      "oi": 311350.0,
      "volume": 1950.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 126.0,
      "oi": 2814695.0,
      "volume": 7540.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 110.25,
      "oi": 269360.0,
      "volume": 520.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 96.6,
      "oi": 2436200.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 82.65,
      "oi": 261495.0,
      "volume": 1235.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 71.8,
      "oi": 8679320.0,
      "volume": 9620.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 62.7,
      "oi": 248170.0,
      "volume": 2795.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 53.8,
      "oi": 912600.0,
      "volume": 3315.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 46.35,
      "oi": 433680.0,
      "volume": 3445.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 39.85,
      "oi": 2308280.0,
      "volume": 4810.0
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "enter",
  "d_spot_pct_0916": -0.4528781473636627,
  "entries_remaining": 0,
  "entries_today": 2,
  "entry_details": {
    "entry_i": 2,
    "entry_premium": 53.8,
    "entry_spot": 24289.0,
    "entry_ts": "2026-08-12 13:43:00",
    "expiry": "2026-08-25",
    "side": "PE",
    "strike": 23900.0,
    "wing_k": 8
  },
  "entry_i": 2,
  "entry_premium": 53.8,
  "entry_spot": 24289.0,
  "entry_ts": "2026-08-12 13:43:00",
  "expiry": "2026-08-25",
  "max_entries_per_day": 2,
  "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call.",
  "pred": {
    "10m": 0.6487967104844106,
    "15m": 0.6924151903670216,
    "20m": 0.705765818869696,
    "30m": 0.7073201278186099
  },
  "rank_score": 0.6885744618849345,
  "side": "PE",
  "strike": 23900.0,
  "thr": {
    "10m": 0.6,
    "15m": 0.6,
    "20m": 0.6,
    "30m": 0.7
  },
  "week": "2026-08-10",
  "wing_k": 8
}
```

### A4 - exit #2 (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 13:59:00",
  "expiry": "2026-08-25",
  "spot_close": 24286.4,
  "vix_close": 11.9,
  "entry_details": {
    "side": "PE",
    "wing_k": 8,
    "strike": 23900.0,
    "expiry": "2026-08-25",
    "entry_ts": "2026-08-12 13:43:00",
    "entry_premium": 53.8,
    "entry_spot": 24289.0,
    "entry_i": 2
  },
  "wings": [
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 53.9
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "exit",
  "entry_details": {
    "entry_i": 2,
    "entry_premium": 53.8,
    "entry_spot": 24289.0,
    "entry_ts": "2026-08-12 13:43:00",
    "expiry": "2026-08-25",
    "side": "PE",
    "strike": 23900.0,
    "wing_k": 8
  },
  "entry_premium": 53.8,
  "exit_premium": 53.9,
  "exit_reason": "hold_15m",
  "free_at": "2026-08-12 14:14:00",
  "held_minutes": 16,
  "premium_return_pct": -0.8110007582903145,
  "side": "PE",
  "spot_return_pct": -0.010704434105968108,
  "strike": 23900.0,
  "wing_k": 8
}
```

### A5 - entry #3 blocked (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 14:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "spot_high": 24300.75,
  "spot_low": 24293.35,
  "vix_close": 11.99,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 255.6,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "oi": 2012595.0,
      "volume": 57200.0
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "no_entry",
  "entries_remaining": 0,
  "entries_today": 2,
  "max_entries_per_day": 2,
  "reason": "max_entries_reached"
}
```

Fixture files: `_postman_real_enter.json`, `_postman_scenario_a_exit1.json`, `_postman_real_enter2.json`, `_postman_scenario_a_exit2.json`, `_postman_third_entry_fail.json`.

---

## Scenario B - enter + positive return exit (`take_profit`)

**Week / day:** model `2026-08-17`, trade `2026-08-19`, expiry `2026-09-01`.

| Step | Call | Expected |
|------|------|----------|
| B0 | load + reset | `ok` |
| B1 | enter 10:05 | `action=enter`, PE10 @ 31.4, strike 23600 |
| B2 (optional) | mark 10:10 | `action=hold`, ~+0.11% |
| B3 | exit 10:20 | `action=exit`, `exit_reason=take_profit`, `premium_return_pct ~= 6.26` |

### B0 - setup

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-17"
}
```

```http
POST /session/reset
```

```json
{
  "trade_date": "2026-08-19",
  "expiry": "2026-09-01"
}
```

### B1 - entry (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-19 10:05:00",
  "expiry": "2026-09-01",
  "spot_close": 24096.3,
  "spot_high": 24096.3,
  "spot_low": 24096.3,
  "vix_close": 11.49,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 225.0,
      "oi": 255190.0,
      "volume": 5265.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24150.0,
      "option_close": 196.6,
      "oi": 128895.0,
      "volume": 1885.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 170.5,
      "oi": 697775.0,
      "volume": 3250.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24250.0,
      "option_close": 147.0,
      "oi": 169455.0,
      "volume": 845.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24300.0,
      "option_close": 125.5,
      "oi": 812565.0,
      "volume": 1365.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24350.0,
      "option_close": 107.0,
      "oi": 125060.0,
      "volume": 520.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24400.0,
      "option_close": 89.9,
      "oi": 677755.0,
      "volume": 4875.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24450.0,
      "option_close": 75.35,
      "oi": 119925.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24500.0,
      "option_close": 62.7,
      "oi": 988195.0,
      "volume": 7215.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24550.0,
      "option_close": 52.1,
      "oi": 124475.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24600.0,
      "option_close": 42.7,
      "oi": 598000.0,
      "volume": 1560.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 147.1,
      "oi": 417885.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24050.0,
      "option_close": 127.2,
      "oi": 108225.0,
      "volume": 3575.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24000.0,
      "option_close": 109.9,
      "oi": 941720.0,
      "volume": 15795.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 23950.0,
      "option_close": 94.45,
      "oi": 131430.0,
      "volume": 585.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 23900.0,
      "option_close": 80.9,
      "oi": 439270.0,
      "volume": 1365.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 23850.0,
      "option_close": 68.75,
      "oi": 88400.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 23800.0,
      "option_close": 59.2,
      "oi": 499330.0,
      "volume": 4745.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23750.0,
      "option_close": 50.45,
      "oi": 44200.0,
      "volume": 130.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23700.0,
      "option_close": 42.85,
      "oi": 489125.0,
      "volume": 2015.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23650.0,
      "option_close": 35.9,
      "oi": 78780.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.4,
      "oi": 709215.0,
      "volume": 2015.0
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "enter",
  "d_spot_pct_0916": -0.058688245713710785,
  "entries_remaining": 1,
  "entries_today": 1,
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 31.4,
    "entry_spot": 24096.3,
    "entry_ts": "2026-08-19 10:05:00",
    "expiry": "2026-09-01",
    "side": "PE",
    "strike": 23600.0,
    "wing_k": 10
  },
  "entry_i": 1,
  "entry_premium": 31.4,
  "entry_spot": 24096.3,
  "entry_ts": "2026-08-19 10:05:00",
  "expiry": "2026-09-01",
  "max_entries_per_day": 2,
  "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call.",
  "pred": {
    "10m": 0.619759961724758,
    "15m": 0.6394353970454049,
    "20m": 0.6643686293220751,
    "30m": 0.7763053915449253
  },
  "rank_score": 0.6749673449092908,
  "side": "PE",
  "strike": 23600.0,
  "thr": {
    "10m": 0.6,
    "15m": 0.6,
    "20m": 0.6,
    "30m": 0.7
  },
  "week": "2026-08-17",
  "wing_k": 10
}
```

### B2 - hold (optional, full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "exit",
  "datetime": "2026-08-19 10:10:00",
  "expiry": "2026-09-01",
  "spot_close": 24093.65,
  "vix_close": 11.49,
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 31.4,
    "entry_spot": 24096.3,
    "entry_ts": "2026-08-19 10:05:00",
    "expiry": "2026-09-01",
    "side": "PE",
    "strike": 23600.0,
    "wing_k": 10
  },
  "wings": [
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.75
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "hold",
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 31.4,
    "entry_spot": 24096.3,
    "entry_ts": "2026-08-19 10:05:00",
    "expiry": "2026-09-01",
    "side": "PE",
    "strike": 23600.0,
    "wing_k": 10
  },
  "entry_premium": 31.4,
  "held_minutes": 5,
  "mark_premium": 31.75,
  "premium_return_pct": 0.10853376429953432,
  "side": "PE",
  "spot_return_pct": -0.010997539041257554,
  "strike": 23600.0,
  "wing_k": 10
}
```

### B3 - take-profit exit (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "exit",
  "datetime": "2026-08-19 10:20:00",
  "expiry": "2026-09-01",
  "spot_close": 24066.1,
  "vix_close": 11.45,
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 31.4,
    "entry_spot": 24096.3,
    "entry_ts": "2026-08-19 10:05:00",
    "expiry": "2026-09-01",
    "side": "PE",
    "strike": 23600.0,
    "wing_k": 10
  },
  "wings": [
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 33.7
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "exit",
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 31.4,
    "entry_spot": 24096.3,
    "entry_ts": "2026-08-19 10:05:00",
    "expiry": "2026-09-01",
    "side": "PE",
    "strike": 23600.0,
    "wing_k": 10
  },
  "entry_premium": 31.4,
  "exit_premium": 33.7,
  "exit_reason": "take_profit",
  "free_at": "2026-08-19 10:35:00",
  "held_minutes": 15,
  "premium_return_pct": 6.256931901004559,
  "side": "PE",
  "spot_return_pct": -0.12533044492307743,
  "strike": 23600.0,
  "wing_k": 10
}
```

Fixture files: `_postman_positive_tp_entry.json`, `_postman_hold.json`, `_postman_positive_tp_exit.json`.

### B-alt - positive `hold_15m` exit (week of Scenario A)

Setup = **A0**. Then entry + exit below (~**+1.86%**).

#### B-alt entry (full)

```http
POST /decide
```

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 13:43:00",
  "expiry": "2026-08-25",
  "spot_close": 24289.0,
  "spot_high": 24289.0,
  "spot_low": 24289.0,
  "vix_close": 12.0,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 243.85,
      "oi": 1573715.0,
      "volume": 7410.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 215.2,
      "oi": 337155.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 189.3,
      "oi": 2049320.0,
      "volume": 19565.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 164.8,
      "oi": 309465.0,
      "volume": 1300.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 142.4,
      "oi": 7174700.0,
      "volume": 23270.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 122.05,
      "oi": 489515.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 103.9,
      "oi": 2978105.0,
      "volume": 3770.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 88.3,
      "oi": 786110.0,
      "volume": 65.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 74.05,
      "oi": 2165215.0,
      "volume": 3185.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 61.65,
      "oi": 367835.0,
      "volume": 20995.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 51.55,
      "oi": 3142165.0,
      "volume": 2340.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 164.3,
      "oi": 2409680.0,
      "volume": 8320.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 144.3,
      "oi": 311350.0,
      "volume": 1950.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 126.0,
      "oi": 2814695.0,
      "volume": 7540.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 110.25,
      "oi": 269360.0,
      "volume": 520.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 96.6,
      "oi": 2436200.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 82.65,
      "oi": 261495.0,
      "volume": 1235.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 71.8,
      "oi": 8679320.0,
      "volume": 9620.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 62.7,
      "oi": 248170.0,
      "volume": 2795.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 53.8,
      "oi": 912600.0,
      "volume": 3315.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 46.35,
      "oi": 433680.0,
      "volume": 3445.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 39.85,
      "oi": 2308280.0,
      "volume": 4810.0
    }
  ]
}
```

#### B-alt exit (full)

```http
POST /decide
```

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 13:58:00",
  "expiry": "2026-08-25",
  "spot_close": 24282.35,
  "vix_close": 11.98,
  "entry_details": {
    "entry_i": 1,
    "entry_premium": 53.8,
    "entry_spot": 24289.0,
    "entry_ts": "2026-08-12 13:43:00",
    "expiry": "2026-08-25",
    "side": "PE",
    "strike": 23900.0,
    "wing_k": 8
  },
  "wings": [
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.35
    }
  ]
}
```

---

## Scenario C - re-entry cooldown 15m (`in_cooldown_period`)

Matches notebook `REENTRY_COOLDOWN_MIN = 15`.

Flow: run **B0 -> B1 -> B3** (exit at 10:20 sets `free_at = 10:35`).  
Then call entry at **10:25** (still inside cooldown).

### C1 - entry during cooldown (full)

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-19 10:25:00",
  "expiry": "2026-09-01",
  "spot_close": 24066.7,
  "spot_high": 24066.7,
  "spot_low": 24066.7,
  "vix_close": 11.49,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 225.0,
      "oi": 255190.0,
      "volume": 5265.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24150.0,
      "option_close": 196.6,
      "oi": 128895.0,
      "volume": 1885.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 170.5,
      "oi": 697775.0,
      "volume": 3250.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24250.0,
      "option_close": 147.0,
      "oi": 169455.0,
      "volume": 845.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24300.0,
      "option_close": 125.5,
      "oi": 812565.0,
      "volume": 1365.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24350.0,
      "option_close": 107.0,
      "oi": 125060.0,
      "volume": 520.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24400.0,
      "option_close": 89.9,
      "oi": 677755.0,
      "volume": 4875.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24450.0,
      "option_close": 75.35,
      "oi": 119925.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24500.0,
      "option_close": 62.7,
      "oi": 988195.0,
      "volume": 7215.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24550.0,
      "option_close": 52.1,
      "oi": 124475.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24600.0,
      "option_close": 42.7,
      "oi": 598000.0,
      "volume": 1560.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 147.1,
      "oi": 417885.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24050.0,
      "option_close": 127.2,
      "oi": 108225.0,
      "volume": 3575.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24000.0,
      "option_close": 109.9,
      "oi": 941720.0,
      "volume": 15795.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 23950.0,
      "option_close": 94.45,
      "oi": 131430.0,
      "volume": 585.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 23900.0,
      "option_close": 80.9,
      "oi": 439270.0,
      "volume": 1365.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 23850.0,
      "option_close": 68.75,
      "oi": 88400.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 23800.0,
      "option_close": 59.2,
      "oi": 499330.0,
      "volume": 4745.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23750.0,
      "option_close": 50.45,
      "oi": 44200.0,
      "volume": 130.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23700.0,
      "option_close": 42.85,
      "oi": 489125.0,
      "volume": 2015.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23650.0,
      "option_close": 35.9,
      "oi": 78780.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.4,
      "oi": 709215.0,
      "volume": 2015.0
    }
  ]
}
```

**Output** (`result` from live run)

```json
{
  "action": "no_entry",
  "cooldown_minutes": 15,
  "entries_remaining": 1,
  "entries_today": 1,
  "free_at": "2026-08-19 10:35:00",
  "max_entries_per_day": 2,
  "message": "in cooldown period \u2014 next entry allowed at 2026-08-19 10:35:00 (15m after last exit; 10m remaining)",
  "minutes_remaining": 10,
  "reason": "in_cooldown_period"
}
```

Fixture: `_postman_cooldown_entry.json`.

After `free_at` (datetime `>= 2026-08-19 10:35:00`) the cooldown check clears; entry may still be `andgate_not_met` or `enter` depending on scores.

---

## Scenario D - edge cases

Run each after a valid `/models/load`. Unless noted, also `/session/reset` for the trade date used in the body.

### D1 - decide without prepare

Skip prepare/reset. `POST /decide` with Scenario A entry body (A1).

**Expected:** HTTP **400** - `/session/prepare` mandatory.

### D2 - trade_date outside loaded OOT week

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

```http
POST /session/prepare
```

**Input**

```json
{
  "trade_date": "2026-09-01",
  "expiry": "2026-09-08"
}
```

**Output** (live run)

```json
{
  "http_status": 400,
  "error": "trade_date 2026-09-01 is outside loaded model OOT week 2026-08-10 (valid 2026-08-10 .. 2026-08-14). POST /models/load with model_upload=true and week=\"2026-08-31\" (or asof=\"2026-09-01\") then re-run /session/prepare."
}
```

### D3 - outside feed / entry window (full entry shape)

Requires A0 first (same day prepared).

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 14:05:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "spot_high": 24300.75,
  "spot_low": 24293.35,
  "vix_close": 11.99,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 255.6,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "oi": 2012595.0,
      "volume": 57200.0
    }
  ]
}
```

**Expected:** HTTP **400** (datetime after feed end 14:00) **or** `action=no_entry` / `reason=outside_entry_window`.

Fixture: `_postman_edge_outside_window.json`.

### D4 - incomplete wing chain (not full CE/PE 0..10)

Requires A0.

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 11:05:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "vix_close": 11.9,
  "wings": [
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "oi": 1,
      "volume": 1
    }
  ]
}
```

**Output** (live run)

```json
{
  "http_status": 400,
  "error": "\"wings[0] missing 'iv'\""
}
```

Fixture: `_postman_edge_missing_wings.json`.

### D5 - full 22 wings but missing `oi` / `volume`

Requires A0.

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 11:05:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "spot_high": 24296.75,
  "spot_low": 24296.75,
  "vix_close": 11.9,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 100.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 100.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 100.0
    }
  ]
}
```

**Output** (live run)

```json
{
  "http_status": 400,
  "error": "\"wings[0] missing 'oi' (aliases: OI, OpenInterest)\""
}
```

Fixture: `_postman_edge_missing_oi_volume.json`.

### D6 - exit without `entry_details`

Requires B0 (models + session for that day) or any prepared session.

```http
POST /decide
```

**Input**

```json
{
  "mode": "exit",
  "datetime": "2026-08-19 10:10:00",
  "expiry": "2026-09-01",
  "spot_close": 24093.65,
  "vix_close": 11.49,
  "wings": [
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.75
    }
  ]
}
```

**Output** (live run)

```json
{
  "http_status": 400,
  "error": "trade_date 2026-08-19 is outside loaded model OOT week 2026-08-10 (valid 2026-08-10 .. 2026-08-14). POST /models/load with model_upload=true and week=\"2026-08-17\" (or asof=\"2026-08-19\") then re-run /session/prepare."
}
```

Fixture: `_postman_edge_exit_no_entry_details.json`.

### D7 - already in trade

After **B1** (open PE10), send **B1** again (same full entry body).

**Expected:** `action=no_entry`, `reason=already_in_trade` (includes current `entry_details`).

### D8 - AND-gate not met (fresh day, budget still open)

```http
POST /models/load
```

```json
{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}
```

```http
POST /session/reset
```

```json
{
  "trade_date": "2026-08-12",
  "expiry": "2026-08-25"
}
```

```http
POST /decide
```

**Input**

```json
{
  "mode": "entry",
  "use_joined_features": true,
  "datetime": "2026-08-12 14:00:00",
  "expiry": "2026-08-25",
  "spot_close": 24296.75,
  "spot_high": 24300.75,
  "spot_low": 24293.35,
  "vix_close": 11.99,
  "wings": [
    {
      "side": "CE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 255.6,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "oi": 2012595.0,
      "volume": 57200.0
    }
  ]
}
```

**Output** (live run)

```json
{
  "ok": true,
  "http_ok": true,
  "datetime": "2026-08-12 14:00:00",
  "mode": "entry",
  "feature_source": "joined_cache",
  "entries_today": 0,
  "entries_remaining": 2,
  "max_entries_per_day": 2,
  "result": {
    "action": "no_entry",
    "entries_remaining": 2,
    "entries_today": 0,
    "max_entries_per_day": 2,
    "n_candidates": 19,
    "reason": "andgate_not_met",
    "week": "2026-08-10"
  }
}
```

### D9 - hold then continue to TP

After B1 + B2 (`hold`), send B3 - trade stays open through hold marks until TP/rev/15m.

---

## Backtest parity check

Compared against  
`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15/trade_sheet_all_latest.csv`  
(same notebook lock: thr 0.60/0.70, dsp0.05, TP6, rev0.05, max2, **cd15**).

API entry bodies use **raw-style 22 wings** (no client greeks) built from `NIFTY_OPTION_PROCESSED` at the BT `signal_bar`, with `use_joined_features: true`.

### Important lag-1 difference

| | Backtest | Live API `/decide` |
|--|----------|---------------------|
| Signal minute | `signal_bar` | request `datetime` |
| Fill minute | **next minute** (`entry_clock`) | currently same as request `datetime` |
| `entry_premium` | option close at **fill** | option close at **signal** bar |
| Hold / cooldown clock | from **fill** / exit+15m vs **fill** | from API `entry_ts` / exit+15m vs **signal** |

API enter responses already note: `lag-1: treat this bar as SIGNAL; fill next minute`.  
**Wing selection (side / wing_k / strike) and model preds match the backtest signal bar** when the API is allowed to enter.  
Premiums differ by design (fill vs signal).

### Multi-date parity (latest run — raw wings)

Flask test-client parity (`_parity_multi_date_results.json`, regen: `python _parity_multi_date.py`): **10/10** enter side·wing·strike, **10/10** `pred_p_15m`.

| Date | Signal | BT side/wing/strike | API action | p15 BT / API | prem BT (fill) / API (signal) | Match |
|------|--------|---------------------|------------|--------------|-------------------------------|-------|
| 2026-01-07 | 12:02:00 | PE/0/26100 | enter PE:0 | 0.7110 / 0.7110 | 117.6 / 116.65 | OK |
| 2026-01-16 | 09:55:00 | CE/9/26200 | enter CE:9 | 0.6426 / 0.6426 | 41.5 / 41.25 | OK |
| 2026-03-06 | 13:02:00 | PE/3/24450 | enter PE:3 | 0.6081 / 0.6081 | 266.2 / 266.4 | OK |
| 2026-04-02 | 10:31:00 | PE/8/21800 | enter PE:8 | 0.6070 / 0.6070 | 281.6 / 285.0 | OK |
| 2026-05-11 | 10:04:00 | PE/0/23900 | enter PE:0 | 0.6601 / 0.6601 | 255.55 / 256.95 | OK |
| 2026-06-05 | 13:59:00 | PE/8/22950 | enter PE:8 | 0.6004 / 0.6004 | 94.95 / 90.15 | OK |
| 2026-07-15 | 12:56:00 | PE/1/24000 | enter PE:1 | 0.7152 / 0.7152 | 244.4 / 230.4 | OK |
| 2026-08-12 | 11:05:00 | PE/6/24000 | enter PE:6 | 0.6037 / 0.6037 | 72.6 / 74.1 | OK |
| 2026-08-19 | 09:49:00 | PE/10/23600 | enter PE:10 | 0.6260 / 0.6260 | 30.3 / 31.2 | OK |
| 2026-08-20 | 13:59:00 | CE/6/24550 | enter CE:6 | 0.6499 / 0.6499 | 65.85 / 66.0 | OK |

### Extended examples (more days / exits)

Extended live run (`_parity_more_examples.json`): compared=14, wing_match=10, pred_match=10, exit_reason_match=7.

| Date | i | BT signal | BT side/wing/strike | API match wing | preds | exit_reason BT -> API | fill_return~BT |
|------|---|-----------|---------------------|----------------|-------|-----------------------|----------------|
| 2026-05-18 | 1 | 10:37 | CE/5/23700 | YES | YES | rev_spot -> rev_spot | NO |
| 2026-05-21 | 1 | 11:25 | PE/8/23300 | YES | YES | rev_spot -> rev_spot | NO |
| 2026-05-21 | 2 | 11:42 | - | FAIL | - | API did not enter: http=200 result={'action': 'no_entry', 'c | - |
| 2026-06-09 | 1 | 10:42 | PE/5/22900 | YES | YES | take_profit -> take_profit | YES |
| 2026-06-09 | 2 | 11:04 | PE/5/22900 | YES | YES | hold_15m -> hold_15m | YES |
| 2026-06-12 | 1 | 11:08 | PE/6/23050 | YES | YES | hold_15m_feat -> hold_15m | NO |
| 2026-06-12 | 2 | 11:38 | - | FAIL | - | API did not enter: http=200 result={'action': 'no_entry', 'c | - |
| 2026-07-21 | 1 | 12:31 | PE/3/24000 | YES | YES | hold_15m -> hold_15m | YES |
| 2026-07-21 | 2 | 13:04 | PE/7/23800 | YES | YES | hold_15m -> rev_spot | YES |
| 2026-07-22 | 1 | 10:51 | - | FAIL | - | incomplete wings at 2026-07-22 10:51:00: 21 | - |
| 2026-07-24 | 1 | 13:03 | CE/4/24000 | YES | YES | hold_15m -> hold_15m | YES |
| 2026-08-19 | 1 | 09:49 | PE/10/23600 | YES | YES | hold_15m -> hold_15m | YES |
| 2026-08-19 | 2 | 10:19 | - | FAIL | - | API did not enter: http=200 result={'action': 'no_entry', 'c | - |
| 2026-08-20 | 1 | 13:59 | CE/6/24550 | YES | YES | hold_15m -> None | YES |

Raw JSON: `_parity_multi_date_results.json` · `_parity_more_examples.json`  
Regen: `python _parity_multi_date.py` · `python _parity_more_examples.py` (server optional for multi-date; more-examples needs `:8088`).

### 2026-08-12 - matches wing selection

| | Backtest trade 1 | API A1 @ 11:05 | Backtest trade 2 | API A3 @ 13:43 |
|--|------------------|----------------|------------------|----------------|
| signal | 11:05 | 11:05 | 13:43 | 13:43 |
| fill (BT) | 11:06 | (API uses 11:05) | 13:44 | (API uses 13:43) |
| side / wing / strike | PE / 6 / 24000 | PE / 6 / 24000 | PE / 8 / 23900 | PE / 8 / 23900 |
| entry_premium | **72.6** (fill) | **74.1** (signal) | **53.6** (fill) | **53.8** (signal) |
| exit | 11:21 @ 70.85 hold_15m | 11:21 @ 70.85 hold_15m | 13:59 @ 53.90 hold_15m | 13:59 @ 53.90 hold_15m |
| side/wing/strike match | | **YES** | | **YES** |
| pred_p_* match signal | | **YES** | | **YES** |

```json
[
  {
    "trade_date": "2026-08-12",
    "backtest_entry_i": 1,
    "backtest": {
      "signal_bar": "11:05",
      "entry_clock": "11:06",
      "side": "PE",
      "wing_k": 6.0,
      "strike": 24000.0,
      "entry_premium": 72.6,
      "exit_clock": "11:21",
      "exit_premium": 70.85,
      "exit_reason": "hold_15m",
      "exit_return_pct": -3.381508435782492,
      "rank_score": 0.6485692683058717,
      "pred": {
        "10m": 0.63099960457732,
        "15m": 0.6036873224542799,
        "20m": 0.614595792361673,
        "30m": 0.7449943538302136
      }
    },
    "api_call_datetime": "2026-08-12 11:05:00",
    "api": {
      "action": "enter",
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "entry_premium": 74.1,
      "entry_ts": "2026-08-12 11:05:00",
      "rank_score": 0.6485692683058717,
      "pred": {
        "10m": 0.63099960457732,
        "15m": 0.6036873224542799,
        "20m": 0.614595792361673,
        "30m": 0.7449943538302136
      }
    },
    "match_side_wing_strike": true,
    "note": "Backtest fills next minute after signal_bar (lag-1). API /decide datetime is treated as signal+entry_ts with signal-bar option_close as entry_premium, so premiums/returns can differ while side/wing/strike should match signal_bar."
  },
  {
    "trade_date": "2026-08-12",
    "backtest_entry_i": 2,
    "backtest": {
      "signal_bar": "13:43",
      "entry_clock": "13:44",
      "side": "PE",
      "wing_k": 8.0,
      "strike": 23900.0,
      "entry_premium": 53.6,
      "exit_clock": "13:59",
      "exit_premium": 53.9,
      "exit_reason": "hold_15m",
      "exit_return_pct": -0.4408925521645452,
      "rank_score": 0.6885744618849345,
      "pred": {
        "10m": 0.6487967104844106,
        "15m": 0.6924151903670216,
        "20m": 0.705765818869696,
        "30m": 0.7073201278186099
      }
    },
    "api_call_datetime": "2026-08-12 13:43:00",
    "api": {
      "action": "enter",
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "entry_premium": 53.8,
      "entry_ts": "2026-08-12 13:43:00",
      "rank_score": 0.6885744618849345,
      "pred": {
        "10m": 0.6487967104844106,
        "15m": 0.6924151903670216,
        "20m": 0.705765818869696,
        "30m": 0.7073201278186099
      }
    },
    "match_side_wing_strike": true,
    "note": "Backtest fills next minute after signal_bar (lag-1). API /decide datetime is treated as signal+entry_ts with signal-bar option_close as entry_premium, so premiums/returns can differ while side/wing/strike should match signal_bar."
  }
]
```

### 2026-08-19 - aligned signal 09:49

```json
{
  "B_signal_0949": {
    "ok": true,
    "http_ok": true,
    "datetime": "2026-08-19 09:49:00",
    "mode": "entry",
    "feature_source": "joined_cache",
    "entries_today": 1,
    "entries_remaining": 1,
    "max_entries_per_day": 2,
    "result": {
      "action": "enter",
      "d_spot_pct_0916": -0.06760554015636444,
      "entries_remaining": 1,
      "entries_today": 1,
      "entry_details": {
        "entry_i": 1,
        "entry_premium": 31.2,
        "entry_spot": 24094.15,
        "entry_ts": "2026-08-19 09:49:00",
        "expiry": "2026-09-01",
        "side": "PE",
        "strike": 23600.0,
        "wing_k": 10
      },
      "entry_i": 1,
      "entry_premium": 31.2,
      "entry_spot": 24094.15,
      "entry_ts": "2026-08-19 09:49:00",
      "expiry": "2026-09-01",
      "max_entries_per_day": 2,
      "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call.",
      "pred": {
        "10m": 0.6425074629147144,
        "15m": 0.6260038501160963,
        "20m": 0.6608538955054151,
        "30m": 0.7585617400180656
      },
      "rank_score": 0.6719817371385729,
      "side": "PE",
      "strike": 23600.0,
      "thr": {
        "10m": 0.6,
        "15m": 0.6,
        "20m": 0.6,
        "30m": 0.7
      },
      "week": "2026-08-17",
      "wing_k": 10
    },
    "entry_details": {
      "entry_i": 1,
      "entry_premium": 31.2,
      "entry_spot": 24094.15,
      "entry_ts": "2026-08-19 09:49:00",
      "expiry": "2026-09-01",
      "side": "PE",
      "strike": 23600.0,
      "wing_k": 10
    }
  },
  "backtest_trade_1_signal": "09:49",
  "match_side_wing_strike": true,
  "backtest": {
    "side": "PE",
    "wing_k": 10.0,
    "strike": 23600.0,
    "entry_premium_fill": 30.3
  },
  "api": {
    "side": "PE",
    "wing_k": 10,
    "strike": 23600.0,
    "entry_premium_signal_bar": 31.2
  }
}
```

Scenario B (enter @ 10:05 then TP) is a **mechanics demo**, not the BT day path:

```text
Backtest first trade signals 09:49 / fills 09:50 PE10, exits hold_15m at 10:05. API Scenario B starts flat at 10:05 and can enter PE10 then — that is a demo path for take_profit mechanics, not the same session state as the backtest day path. For parity use signal bars 09:49 and 10:19 after respecting open trade + cooldown.
```

---

## Quick checklist

- [ ] Entry wings are **raw** (no `iv`/`delta`/`vega`/`gamma`) — 22 CE+PE
- [ ] A5 -> `max_entries_reached`
- [ ] B3 -> `take_profit` and `premium_return_pct > 0`
- [ ] B-alt -> `hold_15m` and `premium_return_pct > 0`
- [ ] C1 -> `in_cooldown_period` with `free_at` / `minutes_remaining`
- [ ] C2 -> after `free_at`, reason is **not** `in_cooldown_period`
- [ ] B2 -> `hold`
- [ ] D1-D6 -> 400 validation errors
- [ ] D7 -> `already_in_trade`
- [ ] D8 -> `andgate_not_met`
- [ ] Aug-12 side/wing/strike matches backtest signal bars
- [ ] Aug-19 09:49 side/wing/strike matches backtest
- [ ] Multi-date parity: wing/pred matches on successful enters

**Automated:**

```bash
python _parity_multi_date.py          # BT vs API, several dates (test client)
python _run_scenario_tests.py         # needs python app.py on :8088
```

Writes `_parity_multi_date_results.json` / `_scenario_test_results.json`.

---

## Fixture index

| File | Use |
|------|-----|
| `_postman_real_enter.json` | **Canonical full entry** (22 raw wings) — A1 |
| `_run_scenario_tests.py` | automated A/B/C/D live suite |
| `_scenario_test_results.json` | last automated pass/fail report |
| `_parity_multi_date.py` | multi-date BT parity (raw wings) |
| `_parity_multi_date_results.json` | latest multi-date parity table |
| `_postman_scenario_a_exit1.json` | A2 |
| `_postman_real_enter2.json` | A3 |
| `_postman_scenario_a_exit2.json` | A4 |
| `_postman_third_entry_fail.json` | A5 / D8 |
| `_postman_positive_tp_entry.json` | B1 |
| `_postman_hold.json` | B2 |
| `_postman_positive_tp_exit.json` | B3 |
| `_postman_positive_hold_entry.json` | B-alt enter |
| `_postman_positive_hold_exit.json` | B-alt exit (+1.86%) |
| `_postman_cooldown_entry.json` | C1 |
| `_postman_parity_20260819_0949_entry.json` | Aug-19 BT signal parity |
| `_postman_edge_outside_window.json` | D3 |
| `_postman_edge_missing_wings.json` | D4 |
| `_postman_edge_missing_oi_volume.json` | D5 |
| `_postman_edge_exit_no_entry_details.json` | D6 |
| `_api_scenario_outputs.json` | captured live outputs + parity |
| `_parity_more_examples.json` | extended BT vs API comparison |
| `_postman_feed_minute.json` | POST /feed/minute full body |
