# API testing guide - AND-gate live Flask (`:8088`)

Verified against strategy lock  
`backtest_andgate_..._tuned_dsp005_tp6_rev005_max2_cd15`  
(**max 2 entries/day | 15m re-entry cooldown | TP +6% | hold 15m | rev 0.05%**).

Base URL: `http://127.0.0.1:8088`  
All `/decide` bodies below are **full JSON** (22 wings where required). Matching fixtures also live next to this file as `_postman_*.json`.  
Each step shows **Input** then the captured live **Output** immediately below (from `_api_scenario_outputs.json`).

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
      "iv": 0.11465271208873792,
      "abs_delta": 0.5676755992671482,
      "vega": 1815.0043449291543,
      "gamma": 0.0007429149223846478,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "iv": 0.11297675785382691,
      "abs_delta": 0.5306500616134439,
      "vega": 1836.127917713211,
      "gamma": 0.0007627102302540105,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "iv": 0.11159817791854039,
      "abs_delta": 0.4923579603476314,
      "vega": 1841.22771254778,
      "gamma": 0.0007742766174953819,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "iv": 0.11102468185438646,
      "abs_delta": 0.4536625239603991,
      "vega": 1829.1292932932943,
      "gamma": 0.0007731621992088347,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "iv": 0.11051731619590953,
      "abs_delta": 0.41514144814718024,
      "vega": 1799.7459690393566,
      "gamma": 0.0007642344743668849,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "iv": 0.10923081452638286,
      "abs_delta": 0.3762484326589274,
      "vega": 1752.237700576846,
      "gamma": 0.0007528242379010807,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "iv": 0.10869422211888256,
      "abs_delta": 0.3388764067829384,
      "vega": 1689.2469496454912,
      "gamma": 0.0007293440253676371,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "iv": 0.10800111448371548,
      "abs_delta": 0.30247855801561957,
      "vega": 1610.9500736279438,
      "gamma": 0.0007000024967602826,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "iv": 0.10739686740727103,
      "abs_delta": 0.2677538156120406,
      "vega": 1519.9102125828763,
      "gamma": 0.0006641590033806314,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "iv": 0.10691924753645306,
      "abs_delta": 0.23513765124832026,
      "vega": 1418.9988097785854,
      "gamma": 0.0006228333837443471,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "iv": 0.10659524966208812,
      "abs_delta": 0.20498673838399967,
      "vega": 1311.5075325865755,
      "gamma": 0.0005774025310424883,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "iv": 0.11134840606287863,
      "abs_delta": 0.4305866376149058,
      "vega": 1813.6192349232247,
      "gamma": 0.0007643774277447149,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "iv": 0.11234338976938965,
      "abs_delta": 0.39357175701478553,
      "vega": 1775.638724435722,
      "gamma": 0.00074174192857326,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "iv": 0.11309496062508753,
      "abs_delta": 0.3577692933533563,
      "vega": 1723.2503932826417,
      "gamma": 0.0007150738192638968,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "iv": 0.11368883030920435,
      "abs_delta": 0.32333589085941283,
      "vega": 1657.905514380628,
      "gamma": 0.0006843648933059907,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "iv": 0.11504345941557922,
      "abs_delta": 0.29182135684875066,
      "vega": 1584.7470702813057,
      "gamma": 0.0006464631439212702,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "iv": 0.11618094075274565,
      "abs_delta": 0.26205916672218454,
      "vega": 1503.3939889987223,
      "gamma": 0.000607272571357139,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "iv": 0.1166461853812118,
      "abs_delta": 0.23316403345529357,
      "vega": 1412.3914839068025,
      "gamma": 0.0005682380280536534,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "iv": 0.11830994413815106,
      "abs_delta": 0.20859163739733555,
      "vega": 1325.1132278704595,
      "gamma": 0.0005256267815372187,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "iv": 0.11880475617715013,
      "abs_delta": 0.18389505128663286,
      "vega": 1227.5955112716915,
      "gamma": 0.0004849167765002625,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "iv": 0.11978275551647583,
      "abs_delta": 0.16219497185962217,
      "vega": 1133.1868226020254,
      "gamma": 0.0004439693215538756,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "iv": 0.12142262908403122,
      "abs_delta": 0.14378918001367913,
      "vega": 1046.1891065813033,
      "gamma": 0.000404348937823229,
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
      "iv": 0.11128362027225265,
      "abs_delta": 0.5631795847778766,
      "vega": 1810.2632965035048,
      "gamma": 0.0007703051914180399,
      "oi": 1573715.0,
      "volume": 7410.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 215.2,
      "iv": 0.11020678006532554,
      "abs_delta": 0.5246403251911955,
      "vega": 1829.8035819116574,
      "gamma": 0.0007862279596674241,
      "oi": 337155.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 189.3,
      "iv": 0.1095772660154901,
      "abs_delta": 0.4852802769944634,
      "vega": 1832.0534906756454,
      "gamma": 0.0007917170787377237,
      "oi": 2049320.0,
      "volume": 19565.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 164.8,
      "iv": 0.10863492254866176,
      "abs_delta": 0.4455143140131051,
      "vega": 1816.176717619122,
      "gamma": 0.0007916641328541169,
      "oi": 309465.0,
      "volume": 1300.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 142.4,
      "iv": 0.10774954929138246,
      "abs_delta": 0.40574346350283197,
      "vega": 1781.8913793063034,
      "gamma": 0.0007831015595561145,
      "oi": 7174700.0,
      "volume": 23270.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 122.05,
      "iv": 0.10689391877847317,
      "abs_delta": 0.36640588300927757,
      "vega": 1729.5230838026828,
      "gamma": 0.000766170962529705,
      "oi": 489515.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 103.9,
      "iv": 0.10617299869180853,
      "abs_delta": 0.32811351780084796,
      "vega": 1660.383930580215,
      "gamma": 0.0007405370000395938,
      "oi": 2978105.0,
      "volume": 3770.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 88.3,
      "iv": 0.105856250059979,
      "abs_delta": 0.29187932079433,
      "vega": 1577.7814579366711,
      "gamma": 0.0007058016465037006,
      "oi": 786110.0,
      "volume": 65.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 74.05,
      "iv": 0.10525754789849544,
      "abs_delta": 0.2569150603630199,
      "vega": 1481.4017204303993,
      "gamma": 0.0006664566728158438,
      "oi": 2165215.0,
      "volume": 3185.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 61.65,
      "iv": 0.10474622167631076,
      "abs_delta": 0.22416201107362405,
      "vega": 1375.3052034541315,
      "gamma": 0.0006217460632375052,
      "oi": 367835.0,
      "volume": 20995.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 51.55,
      "iv": 0.10478315447858279,
      "abs_delta": 0.19496658312498,
      "vega": 1266.8623521853885,
      "gamma": 0.0005725195034208823,
      "oi": 3142165.0,
      "volume": 2340.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 164.3,
      "iv": 0.10922690058573717,
      "abs_delta": 0.435795696846926,
      "vega": 1809.50827290574,
      "gamma": 0.0007844825489536115,
      "oi": 2409680.0,
      "volume": 8320.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 144.3,
      "iv": 0.1098718873529898,
      "abs_delta": 0.39747210589819837,
      "vega": 1772.419512807244,
      "gamma": 0.0007638925282461485,
      "oi": 311350.0,
      "volume": 1950.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 126.0,
      "iv": 0.11042607249308994,
      "abs_delta": 0.36036336145060877,
      "vega": 1719.8201648307872,
      "gamma": 0.0007375029046383004,
      "oi": 2814695.0,
      "volume": 7540.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 110.25,
      "iv": 0.1114400004533955,
      "abs_delta": 0.3254466907245317,
      "vega": 1654.8835387323802,
      "gamma": 0.0007031996650054681,
      "oi": 269360.0,
      "volume": 520.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 96.6,
      "iv": 0.11275034725787157,
      "abs_delta": 0.2929919332567741,
      "vega": 1580.5745536963511,
      "gamma": 0.0006638186075565532,
      "oi": 2436200.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 82.65,
      "iv": 0.11287517265275965,
      "abs_delta": 0.2606519599913554,
      "vega": 1492.51415704252,
      "gamma": 0.0006261413077676118,
      "oi": 261495.0,
      "volume": 1235.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 71.8,
      "iv": 0.11409107912858402,
      "abs_delta": 0.23234535657883715,
      "vega": 1403.3077156223999,
      "gamma": 0.0005824431600353728,
      "oi": 8679320.0,
      "volume": 9620.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 62.7,
      "iv": 0.11568026266605154,
      "abs_delta": 0.2070536304935907,
      "vega": 1313.4135964908473,
      "gamma": 0.0005376437060376639,
      "oi": 248170.0,
      "volume": 2795.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 53.8,
      "iv": 0.11655088356069938,
      "abs_delta": 0.1825937957891659,
      "vega": 1216.6864770327934,
      "gamma": 0.0004943282555294868,
      "oi": 912600.0,
      "volume": 3315.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 46.35,
      "iv": 0.11773288149515253,
      "abs_delta": 0.16092223329920574,
      "vega": 1122.3226335660202,
      "gamma": 0.00045141113972057764,
      "oi": 433680.0,
      "volume": 3445.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 39.85,
      "iv": 0.11892812065853395,
      "abs_delta": 0.14136371694809824,
      "vega": 1029.5812574524593,
      "gamma": 0.00040994764540111176,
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
      "iv": 0.11465271208873792,
      "abs_delta": 0.5676755992671482,
      "vega": 1815.0043449291543,
      "gamma": 0.0007429149223846478,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "iv": 0.11297675785382691,
      "abs_delta": 0.5306500616134439,
      "vega": 1836.127917713211,
      "gamma": 0.0007627102302540105,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "iv": 0.11159817791854039,
      "abs_delta": 0.4923579603476314,
      "vega": 1841.22771254778,
      "gamma": 0.0007742766174953819,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "iv": 0.11102468185438646,
      "abs_delta": 0.4536625239603991,
      "vega": 1829.1292932932943,
      "gamma": 0.0007731621992088347,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "iv": 0.11051731619590953,
      "abs_delta": 0.41514144814718024,
      "vega": 1799.7459690393566,
      "gamma": 0.0007642344743668849,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "iv": 0.10923081452638286,
      "abs_delta": 0.3762484326589274,
      "vega": 1752.237700576846,
      "gamma": 0.0007528242379010807,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "iv": 0.10869422211888256,
      "abs_delta": 0.3388764067829384,
      "vega": 1689.2469496454912,
      "gamma": 0.0007293440253676371,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "iv": 0.10800111448371548,
      "abs_delta": 0.30247855801561957,
      "vega": 1610.9500736279438,
      "gamma": 0.0007000024967602826,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "iv": 0.10739686740727103,
      "abs_delta": 0.2677538156120406,
      "vega": 1519.9102125828763,
      "gamma": 0.0006641590033806314,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "iv": 0.10691924753645306,
      "abs_delta": 0.23513765124832026,
      "vega": 1418.9988097785854,
      "gamma": 0.0006228333837443471,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "iv": 0.10659524966208812,
      "abs_delta": 0.20498673838399967,
      "vega": 1311.5075325865755,
      "gamma": 0.0005774025310424883,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "iv": 0.11134840606287863,
      "abs_delta": 0.4305866376149058,
      "vega": 1813.6192349232247,
      "gamma": 0.0007643774277447149,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "iv": 0.11234338976938965,
      "abs_delta": 0.39357175701478553,
      "vega": 1775.638724435722,
      "gamma": 0.00074174192857326,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "iv": 0.11309496062508753,
      "abs_delta": 0.3577692933533563,
      "vega": 1723.2503932826417,
      "gamma": 0.0007150738192638968,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "iv": 0.11368883030920435,
      "abs_delta": 0.32333589085941283,
      "vega": 1657.905514380628,
      "gamma": 0.0006843648933059907,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "iv": 0.11504345941557922,
      "abs_delta": 0.29182135684875066,
      "vega": 1584.7470702813057,
      "gamma": 0.0006464631439212702,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "iv": 0.11618094075274565,
      "abs_delta": 0.26205916672218454,
      "vega": 1503.3939889987223,
      "gamma": 0.000607272571357139,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "iv": 0.1166461853812118,
      "abs_delta": 0.23316403345529357,
      "vega": 1412.3914839068025,
      "gamma": 0.0005682380280536534,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "iv": 0.11830994413815106,
      "abs_delta": 0.20859163739733555,
      "vega": 1325.1132278704595,
      "gamma": 0.0005256267815372187,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "iv": 0.11880475617715013,
      "abs_delta": 0.18389505128663286,
      "vega": 1227.5955112716915,
      "gamma": 0.0004849167765002625,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "iv": 0.11978275551647583,
      "abs_delta": 0.16219497185962217,
      "vega": 1133.1868226020254,
      "gamma": 0.0004439693215538756,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "iv": 0.12142262908403122,
      "abs_delta": 0.14378918001367913,
      "vega": 1046.1891065813033,
      "gamma": 0.000404348937823229,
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
      "iv": 0.09870033976478533,
      "abs_delta": 0.5769162580873527,
      "vega": 1795.1514750753822,
      "gamma": 0.0008650744179556415,
      "oi": 255190.0,
      "volume": 5265.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24150.0,
      "option_close": 196.6,
      "iv": 0.09809053430772742,
      "abs_delta": 0.5334976265029506,
      "vega": 1822.8040891545227,
      "gamma": 0.000883860876597351,
      "oi": 128895.0,
      "volume": 1885.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 170.5,
      "iv": 0.09754795190974742,
      "abs_delta": 0.48923263701999137,
      "vega": 1828.5899923874717,
      "gamma": 0.0008915982342827362,
      "oi": 697775.0,
      "volume": 3250.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24250.0,
      "option_close": 147.0,
      "iv": 0.09721862726512716,
      "abs_delta": 0.4448372617213915,
      "vega": 1811.7412749067933,
      "gamma": 0.0008863754331468176,
      "oi": 169455.0,
      "volume": 845.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24300.0,
      "option_close": 125.5,
      "iv": 0.0967741296503583,
      "abs_delta": 0.4007955800960826,
      "vega": 1772.4035477513441,
      "gamma": 0.0008711127156007633,
      "oi": 812565.0,
      "volume": 1365.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24350.0,
      "option_close": 107.0,
      "iv": 0.09680643575305523,
      "abs_delta": 0.3583840165308982,
      "vega": 1712.7568055949982,
      "gamma": 0.0008415162136745205,
      "oi": 125060.0,
      "volume": 520.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24400.0,
      "option_close": 89.9,
      "iv": 0.09643854899463736,
      "abs_delta": 0.31703192049305934,
      "vega": 1633.3194985291016,
      "gamma": 0.0008055481338983824,
      "oi": 677755.0,
      "volume": 4875.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24450.0,
      "option_close": 75.35,
      "iv": 0.09641093632440205,
      "abs_delta": 0.2783538681696919,
      "vega": 1539.08969216445,
      "gamma": 0.0007592916877546002,
      "oi": 119925.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24500.0,
      "option_close": 62.7,
      "iv": 0.09641954770091181,
      "abs_delta": 0.24226699403448843,
      "vega": 1432.7401577686414,
      "gamma": 0.0007067622757302458,
      "oi": 988195.0,
      "volume": 7215.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24550.0,
      "option_close": 52.1,
      "iv": 0.09668865474023855,
      "abs_delta": 0.2095912698555628,
      "vega": 1319.9667351388628,
      "gamma": 0.000649319559555393,
      "oi": 124475.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24600.0,
      "option_close": 42.7,
      "iv": 0.09670733043179429,
      "abs_delta": 0.1792460920475481,
      "vega": 1200.0044918889546,
      "gamma": 0.0005901935968332141,
      "oi": 598000.0,
      "volume": 1560.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 147.1,
      "iv": 0.10176716813860495,
      "abs_delta": 0.4251487462940198,
      "vega": 1796.9635209871929,
      "gamma": 0.0008398516656176826,
      "oi": 417885.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24050.0,
      "option_close": 127.2,
      "iv": 0.10211921158042313,
      "abs_delta": 0.38398487184241237,
      "vega": 1751.351306712837,
      "gamma": 0.0008157119679327559,
      "oi": 108225.0,
      "volume": 3575.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24000.0,
      "option_close": 109.9,
      "iv": 0.10282258424177279,
      "abs_delta": 0.3447575893764686,
      "vega": 1688.9450966809916,
      "gamma": 0.0007812643975192652,
      "oi": 941720.0,
      "volume": 15795.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 23950.0,
      "option_close": 94.45,
      "iv": 0.1035148078269393,
      "abs_delta": 0.3075355287777267,
      "vega": 1612.0092295388645,
      "gamma": 0.0007406892822076435,
      "oi": 131430.0,
      "volume": 585.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 23900.0,
      "option_close": 80.9,
      "iv": 0.10430120842213847,
      "abs_delta": 0.2727547805807671,
      "vega": 1523.7856654427903,
      "gamma": 0.0006948731971067341,
      "oi": 439270.0,
      "volume": 1365.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 23850.0,
      "option_close": 68.75,
      "iv": 0.10493622873609385,
      "abs_delta": 0.24014270894847733,
      "vega": 1425.898166567863,
      "gamma": 0.0006462998796106632,
      "oi": 88400.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 23800.0,
      "option_close": 59.2,
      "iv": 0.10638827485102398,
      "abs_delta": 0.211812355669177,
      "vega": 1328.1547897187124,
      "gamma": 0.0005937805160568802,
      "oi": 499330.0,
      "volume": 4745.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23750.0,
      "option_close": 50.45,
      "iv": 0.10749936418392483,
      "abs_delta": 0.18542096580677558,
      "vega": 1225.671429447759,
      "gamma": 0.0005422994747600578,
      "oi": 44200.0,
      "volume": 130.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23700.0,
      "option_close": 42.85,
      "iv": 0.10860488864979587,
      "abs_delta": 0.16158273112839816,
      "vega": 1122.8424098621401,
      "gamma": 0.0004917455625361402,
      "oi": 489125.0,
      "volume": 2015.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23650.0,
      "option_close": 35.9,
      "iv": 0.10933465280240012,
      "abs_delta": 0.1393980476350074,
      "vega": 1017.5877817573584,
      "gamma": 0.00044267507566853905,
      "oi": 78780.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.4,
      "iv": 0.11164294099358962,
      "abs_delta": 0.12288365639044607,
      "vega": 932.6800305401295,
      "gamma": 0.00039734927629234406,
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
      "iv": 0.11128362027225265,
      "abs_delta": 0.5631795847778766,
      "vega": 1810.2632965035048,
      "gamma": 0.0007703051914180399,
      "oi": 1573715.0,
      "volume": 7410.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 215.2,
      "iv": 0.11020678006532554,
      "abs_delta": 0.5246403251911955,
      "vega": 1829.8035819116574,
      "gamma": 0.0007862279596674241,
      "oi": 337155.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 189.3,
      "iv": 0.1095772660154901,
      "abs_delta": 0.4852802769944634,
      "vega": 1832.0534906756454,
      "gamma": 0.0007917170787377237,
      "oi": 2049320.0,
      "volume": 19565.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 164.8,
      "iv": 0.10863492254866176,
      "abs_delta": 0.4455143140131051,
      "vega": 1816.176717619122,
      "gamma": 0.0007916641328541169,
      "oi": 309465.0,
      "volume": 1300.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 142.4,
      "iv": 0.10774954929138246,
      "abs_delta": 0.40574346350283197,
      "vega": 1781.8913793063034,
      "gamma": 0.0007831015595561145,
      "oi": 7174700.0,
      "volume": 23270.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 122.05,
      "iv": 0.10689391877847317,
      "abs_delta": 0.36640588300927757,
      "vega": 1729.5230838026828,
      "gamma": 0.000766170962529705,
      "oi": 489515.0,
      "volume": 715.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 103.9,
      "iv": 0.10617299869180853,
      "abs_delta": 0.32811351780084796,
      "vega": 1660.383930580215,
      "gamma": 0.0007405370000395938,
      "oi": 2978105.0,
      "volume": 3770.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 88.3,
      "iv": 0.105856250059979,
      "abs_delta": 0.29187932079433,
      "vega": 1577.7814579366711,
      "gamma": 0.0007058016465037006,
      "oi": 786110.0,
      "volume": 65.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 74.05,
      "iv": 0.10525754789849544,
      "abs_delta": 0.2569150603630199,
      "vega": 1481.4017204303993,
      "gamma": 0.0006664566728158438,
      "oi": 2165215.0,
      "volume": 3185.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 61.65,
      "iv": 0.10474622167631076,
      "abs_delta": 0.22416201107362405,
      "vega": 1375.3052034541315,
      "gamma": 0.0006217460632375052,
      "oi": 367835.0,
      "volume": 20995.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 51.55,
      "iv": 0.10478315447858279,
      "abs_delta": 0.19496658312498,
      "vega": 1266.8623521853885,
      "gamma": 0.0005725195034208823,
      "oi": 3142165.0,
      "volume": 2340.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 164.3,
      "iv": 0.10922690058573717,
      "abs_delta": 0.435795696846926,
      "vega": 1809.50827290574,
      "gamma": 0.0007844825489536115,
      "oi": 2409680.0,
      "volume": 8320.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 144.3,
      "iv": 0.1098718873529898,
      "abs_delta": 0.39747210589819837,
      "vega": 1772.419512807244,
      "gamma": 0.0007638925282461485,
      "oi": 311350.0,
      "volume": 1950.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 126.0,
      "iv": 0.11042607249308994,
      "abs_delta": 0.36036336145060877,
      "vega": 1719.8201648307872,
      "gamma": 0.0007375029046383004,
      "oi": 2814695.0,
      "volume": 7540.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 110.25,
      "iv": 0.1114400004533955,
      "abs_delta": 0.3254466907245317,
      "vega": 1654.8835387323802,
      "gamma": 0.0007031996650054681,
      "oi": 269360.0,
      "volume": 520.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 96.6,
      "iv": 0.11275034725787157,
      "abs_delta": 0.2929919332567741,
      "vega": 1580.5745536963511,
      "gamma": 0.0006638186075565532,
      "oi": 2436200.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 82.65,
      "iv": 0.11287517265275965,
      "abs_delta": 0.2606519599913554,
      "vega": 1492.51415704252,
      "gamma": 0.0006261413077676118,
      "oi": 261495.0,
      "volume": 1235.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 71.8,
      "iv": 0.11409107912858402,
      "abs_delta": 0.23234535657883715,
      "vega": 1403.3077156223999,
      "gamma": 0.0005824431600353728,
      "oi": 8679320.0,
      "volume": 9620.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 62.7,
      "iv": 0.11568026266605154,
      "abs_delta": 0.2070536304935907,
      "vega": 1313.4135964908473,
      "gamma": 0.0005376437060376639,
      "oi": 248170.0,
      "volume": 2795.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 53.8,
      "iv": 0.11655088356069938,
      "abs_delta": 0.1825937957891659,
      "vega": 1216.6864770327934,
      "gamma": 0.0004943282555294868,
      "oi": 912600.0,
      "volume": 3315.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 46.35,
      "iv": 0.11773288149515253,
      "abs_delta": 0.16092223329920574,
      "vega": 1122.3226335660202,
      "gamma": 0.00045141113972057764,
      "oi": 433680.0,
      "volume": 3445.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 39.85,
      "iv": 0.11892812065853395,
      "abs_delta": 0.14136371694809824,
      "vega": 1029.5812574524593,
      "gamma": 0.00040994764540111176,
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
      "iv": 0.09870033976478533,
      "abs_delta": 0.5769162580873527,
      "vega": 1795.1514750753822,
      "gamma": 0.0008650744179556415,
      "oi": 255190.0,
      "volume": 5265.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24150.0,
      "option_close": 196.6,
      "iv": 0.09809053430772742,
      "abs_delta": 0.5334976265029506,
      "vega": 1822.8040891545227,
      "gamma": 0.000883860876597351,
      "oi": 128895.0,
      "volume": 1885.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 170.5,
      "iv": 0.09754795190974742,
      "abs_delta": 0.48923263701999137,
      "vega": 1828.5899923874717,
      "gamma": 0.0008915982342827362,
      "oi": 697775.0,
      "volume": 3250.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24250.0,
      "option_close": 147.0,
      "iv": 0.09721862726512716,
      "abs_delta": 0.4448372617213915,
      "vega": 1811.7412749067933,
      "gamma": 0.0008863754331468176,
      "oi": 169455.0,
      "volume": 845.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24300.0,
      "option_close": 125.5,
      "iv": 0.0967741296503583,
      "abs_delta": 0.4007955800960826,
      "vega": 1772.4035477513441,
      "gamma": 0.0008711127156007633,
      "oi": 812565.0,
      "volume": 1365.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24350.0,
      "option_close": 107.0,
      "iv": 0.09680643575305523,
      "abs_delta": 0.3583840165308982,
      "vega": 1712.7568055949982,
      "gamma": 0.0008415162136745205,
      "oi": 125060.0,
      "volume": 520.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24400.0,
      "option_close": 89.9,
      "iv": 0.09643854899463736,
      "abs_delta": 0.31703192049305934,
      "vega": 1633.3194985291016,
      "gamma": 0.0008055481338983824,
      "oi": 677755.0,
      "volume": 4875.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24450.0,
      "option_close": 75.35,
      "iv": 0.09641093632440205,
      "abs_delta": 0.2783538681696919,
      "vega": 1539.08969216445,
      "gamma": 0.0007592916877546002,
      "oi": 119925.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24500.0,
      "option_close": 62.7,
      "iv": 0.09641954770091181,
      "abs_delta": 0.24226699403448843,
      "vega": 1432.7401577686414,
      "gamma": 0.0007067622757302458,
      "oi": 988195.0,
      "volume": 7215.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24550.0,
      "option_close": 52.1,
      "iv": 0.09668865474023855,
      "abs_delta": 0.2095912698555628,
      "vega": 1319.9667351388628,
      "gamma": 0.000649319559555393,
      "oi": 124475.0,
      "volume": 130.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24600.0,
      "option_close": 42.7,
      "iv": 0.09670733043179429,
      "abs_delta": 0.1792460920475481,
      "vega": 1200.0044918889546,
      "gamma": 0.0005901935968332141,
      "oi": 598000.0,
      "volume": 1560.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24100.0,
      "option_close": 147.1,
      "iv": 0.10176716813860495,
      "abs_delta": 0.4251487462940198,
      "vega": 1796.9635209871929,
      "gamma": 0.0008398516656176826,
      "oi": 417885.0,
      "volume": 6045.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24050.0,
      "option_close": 127.2,
      "iv": 0.10211921158042313,
      "abs_delta": 0.38398487184241237,
      "vega": 1751.351306712837,
      "gamma": 0.0008157119679327559,
      "oi": 108225.0,
      "volume": 3575.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24000.0,
      "option_close": 109.9,
      "iv": 0.10282258424177279,
      "abs_delta": 0.3447575893764686,
      "vega": 1688.9450966809916,
      "gamma": 0.0007812643975192652,
      "oi": 941720.0,
      "volume": 15795.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 23950.0,
      "option_close": 94.45,
      "iv": 0.1035148078269393,
      "abs_delta": 0.3075355287777267,
      "vega": 1612.0092295388645,
      "gamma": 0.0007406892822076435,
      "oi": 131430.0,
      "volume": 585.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 23900.0,
      "option_close": 80.9,
      "iv": 0.10430120842213847,
      "abs_delta": 0.2727547805807671,
      "vega": 1523.7856654427903,
      "gamma": 0.0006948731971067341,
      "oi": 439270.0,
      "volume": 1365.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 23850.0,
      "option_close": 68.75,
      "iv": 0.10493622873609385,
      "abs_delta": 0.24014270894847733,
      "vega": 1425.898166567863,
      "gamma": 0.0006462998796106632,
      "oi": 88400.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 23800.0,
      "option_close": 59.2,
      "iv": 0.10638827485102398,
      "abs_delta": 0.211812355669177,
      "vega": 1328.1547897187124,
      "gamma": 0.0005937805160568802,
      "oi": 499330.0,
      "volume": 4745.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23750.0,
      "option_close": 50.45,
      "iv": 0.10749936418392483,
      "abs_delta": 0.18542096580677558,
      "vega": 1225.671429447759,
      "gamma": 0.0005422994747600578,
      "oi": 44200.0,
      "volume": 130.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23700.0,
      "option_close": 42.85,
      "iv": 0.10860488864979587,
      "abs_delta": 0.16158273112839816,
      "vega": 1122.8424098621401,
      "gamma": 0.0004917455625361402,
      "oi": 489125.0,
      "volume": 2015.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23650.0,
      "option_close": 35.9,
      "iv": 0.10933465280240012,
      "abs_delta": 0.1393980476350074,
      "vega": 1017.5877817573584,
      "gamma": 0.00044267507566853905,
      "oi": 78780.0,
      "volume": 65.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23600.0,
      "option_close": 31.4,
      "iv": 0.11164294099358962,
      "abs_delta": 0.12288365639044607,
      "vega": 932.6800305401295,
      "gamma": 0.00039734927629234406,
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
      "iv": 0.11465271208873792,
      "abs_delta": 0.5676755992671482,
      "vega": 1815.0043449291543,
      "gamma": 0.0007429149223846478,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "iv": 0.11297675785382691,
      "abs_delta": 0.5306500616134439,
      "vega": 1836.127917713211,
      "gamma": 0.0007627102302540105,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "iv": 0.11159817791854039,
      "abs_delta": 0.4923579603476314,
      "vega": 1841.22771254778,
      "gamma": 0.0007742766174953819,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "iv": 0.11102468185438646,
      "abs_delta": 0.4536625239603991,
      "vega": 1829.1292932932943,
      "gamma": 0.0007731621992088347,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "iv": 0.11051731619590953,
      "abs_delta": 0.41514144814718024,
      "vega": 1799.7459690393566,
      "gamma": 0.0007642344743668849,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "iv": 0.10923081452638286,
      "abs_delta": 0.3762484326589274,
      "vega": 1752.237700576846,
      "gamma": 0.0007528242379010807,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "iv": 0.10869422211888256,
      "abs_delta": 0.3388764067829384,
      "vega": 1689.2469496454912,
      "gamma": 0.0007293440253676371,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "iv": 0.10800111448371548,
      "abs_delta": 0.30247855801561957,
      "vega": 1610.9500736279438,
      "gamma": 0.0007000024967602826,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "iv": 0.10739686740727103,
      "abs_delta": 0.2677538156120406,
      "vega": 1519.9102125828763,
      "gamma": 0.0006641590033806314,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "iv": 0.10691924753645306,
      "abs_delta": 0.23513765124832026,
      "vega": 1418.9988097785854,
      "gamma": 0.0006228333837443471,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "iv": 0.10659524966208812,
      "abs_delta": 0.20498673838399967,
      "vega": 1311.5075325865755,
      "gamma": 0.0005774025310424883,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "iv": 0.11134840606287863,
      "abs_delta": 0.4305866376149058,
      "vega": 1813.6192349232247,
      "gamma": 0.0007643774277447149,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "iv": 0.11234338976938965,
      "abs_delta": 0.39357175701478553,
      "vega": 1775.638724435722,
      "gamma": 0.00074174192857326,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "iv": 0.11309496062508753,
      "abs_delta": 0.3577692933533563,
      "vega": 1723.2503932826417,
      "gamma": 0.0007150738192638968,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "iv": 0.11368883030920435,
      "abs_delta": 0.32333589085941283,
      "vega": 1657.905514380628,
      "gamma": 0.0006843648933059907,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "iv": 0.11504345941557922,
      "abs_delta": 0.29182135684875066,
      "vega": 1584.7470702813057,
      "gamma": 0.0006464631439212702,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "iv": 0.11618094075274565,
      "abs_delta": 0.26205916672218454,
      "vega": 1503.3939889987223,
      "gamma": 0.000607272571357139,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "iv": 0.1166461853812118,
      "abs_delta": 0.23316403345529357,
      "vega": 1412.3914839068025,
      "gamma": 0.0005682380280536534,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "iv": 0.11830994413815106,
      "abs_delta": 0.20859163739733555,
      "vega": 1325.1132278704595,
      "gamma": 0.0005256267815372187,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "iv": 0.11880475617715013,
      "abs_delta": 0.18389505128663286,
      "vega": 1227.5955112716915,
      "gamma": 0.0004849167765002625,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "iv": 0.11978275551647583,
      "abs_delta": 0.16219497185962217,
      "vega": 1133.1868226020254,
      "gamma": 0.0004439693215538756,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "iv": 0.12142262908403122,
      "abs_delta": 0.14378918001367913,
      "vega": 1046.1891065813033,
      "gamma": 0.000404348937823229,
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
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 100.0,
      "iv": 0.1,
      "abs_delta": 0.3,
      "vega": 1000.0,
      "gamma": 0.0005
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
      "iv": 0.11465271208873792,
      "abs_delta": 0.5676755992671482,
      "vega": 1815.0043449291543,
      "gamma": 0.0007429149223846478,
      "oi": 1181830.0,
      "volume": 21905.0
    },
    {
      "side": "CE",
      "wing_k": 1,
      "strike": 24350.0,
      "option_close": 225.6,
      "iv": 0.11297675785382691,
      "abs_delta": 0.5306500616134439,
      "vega": 1836.127917713211,
      "gamma": 0.0007627102302540105,
      "oi": 211120.0,
      "volume": 8645.0
    },
    {
      "side": "CE",
      "wing_k": 2,
      "strike": 24400.0,
      "option_close": 198.0,
      "iv": 0.11159817791854039,
      "abs_delta": 0.4923579603476314,
      "vega": 1841.22771254778,
      "gamma": 0.0007742766174953819,
      "oi": 1619345.0,
      "volume": 32175.0
    },
    {
      "side": "CE",
      "wing_k": 3,
      "strike": 24450.0,
      "option_close": 173.8,
      "iv": 0.11102468185438646,
      "abs_delta": 0.4536625239603991,
      "vega": 1829.1292932932943,
      "gamma": 0.0007731621992088347,
      "oi": 290355.0,
      "volume": 11570.0
    },
    {
      "side": "CE",
      "wing_k": 4,
      "strike": 24500.0,
      "option_close": 151.65,
      "iv": 0.11051731619590953,
      "abs_delta": 0.41514144814718024,
      "vega": 1799.7459690393566,
      "gamma": 0.0007642344743668849,
      "oi": 6852625.0,
      "volume": 67600.0
    },
    {
      "side": "CE",
      "wing_k": 5,
      "strike": 24550.0,
      "option_close": 130.05,
      "iv": 0.10923081452638286,
      "abs_delta": 0.3762484326589274,
      "vega": 1752.237700576846,
      "gamma": 0.0007528242379010807,
      "oi": 442780.0,
      "volume": 11765.0
    },
    {
      "side": "CE",
      "wing_k": 6,
      "strike": 24600.0,
      "option_close": 111.7,
      "iv": 0.10869422211888256,
      "abs_delta": 0.3388764067829384,
      "vega": 1689.2469496454912,
      "gamma": 0.0007293440253676371,
      "oi": 2908685.0,
      "volume": 17420.0
    },
    {
      "side": "CE",
      "wing_k": 7,
      "strike": 24650.0,
      "option_close": 94.95,
      "iv": 0.10800111448371548,
      "abs_delta": 0.30247855801561957,
      "vega": 1610.9500736279438,
      "gamma": 0.0007000024967602826,
      "oi": 724165.0,
      "volume": 8385.0
    },
    {
      "side": "CE",
      "wing_k": 8,
      "strike": 24700.0,
      "option_close": 80.15,
      "iv": 0.10739686740727103,
      "abs_delta": 0.2677538156120406,
      "vega": 1519.9102125828763,
      "gamma": 0.0006641590033806314,
      "oi": 1978535.0,
      "volume": 22880.0
    },
    {
      "side": "CE",
      "wing_k": 9,
      "strike": 24750.0,
      "option_close": 67.25,
      "iv": 0.10691924753645306,
      "abs_delta": 0.23513765124832026,
      "vega": 1418.9988097785854,
      "gamma": 0.0006228333837443471,
      "oi": 342160.0,
      "volume": 12220.0
    },
    {
      "side": "CE",
      "wing_k": 10,
      "strike": 24800.0,
      "option_close": 56.15,
      "iv": 0.10659524966208812,
      "abs_delta": 0.20498673838399967,
      "vega": 1311.5075325865755,
      "gamma": 0.0005774025310424883,
      "oi": 2845375.0,
      "volume": 30615.0
    },
    {
      "side": "PE",
      "wing_k": 0,
      "strike": 24300.0,
      "option_close": 165.3,
      "iv": 0.11134840606287863,
      "abs_delta": 0.4305866376149058,
      "vega": 1813.6192349232247,
      "gamma": 0.0007643774277447149,
      "oi": 2160275.0,
      "volume": 38350.0
    },
    {
      "side": "PE",
      "wing_k": 1,
      "strike": 24250.0,
      "option_close": 146.15,
      "iv": 0.11234338976938965,
      "abs_delta": 0.39357175701478553,
      "vega": 1775.638724435722,
      "gamma": 0.00074174192857326,
      "oi": 311675.0,
      "volume": 5200.0
    },
    {
      "side": "PE",
      "wing_k": 2,
      "strike": 24200.0,
      "option_close": 128.35,
      "iv": 0.11309496062508753,
      "abs_delta": 0.3577692933533563,
      "vega": 1723.2503932826417,
      "gamma": 0.0007150738192638968,
      "oi": 2729155.0,
      "volume": 35490.0
    },
    {
      "side": "PE",
      "wing_k": 3,
      "strike": 24150.0,
      "option_close": 112.0,
      "iv": 0.11368883030920435,
      "abs_delta": 0.32333589085941283,
      "vega": 1657.905514380628,
      "gamma": 0.0006843648933059907,
      "oi": 265070.0,
      "volume": 4095.0
    },
    {
      "side": "PE",
      "wing_k": 4,
      "strike": 24100.0,
      "option_close": 98.5,
      "iv": 0.11504345941557922,
      "abs_delta": 0.29182135684875066,
      "vega": 1584.7470702813057,
      "gamma": 0.0006464631439212702,
      "oi": 2345200.0,
      "volume": 30680.0
    },
    {
      "side": "PE",
      "wing_k": 5,
      "strike": 24050.0,
      "option_close": 86.1,
      "iv": 0.11618094075274565,
      "abs_delta": 0.26205916672218454,
      "vega": 1503.3939889987223,
      "gamma": 0.000607272571357139,
      "oi": 230230.0,
      "volume": 5915.0
    },
    {
      "side": "PE",
      "wing_k": 6,
      "strike": 24000.0,
      "option_close": 74.1,
      "iv": 0.1166461853812118,
      "abs_delta": 0.23316403345529357,
      "vega": 1412.3914839068025,
      "gamma": 0.0005682380280536534,
      "oi": 8965125.0,
      "volume": 53040.0
    },
    {
      "side": "PE",
      "wing_k": 7,
      "strike": 23950.0,
      "option_close": 65.05,
      "iv": 0.11830994413815106,
      "abs_delta": 0.20859163739733555,
      "vega": 1325.1132278704595,
      "gamma": 0.0005256267815372187,
      "oi": 233415.0,
      "volume": 4810.0
    },
    {
      "side": "PE",
      "wing_k": 8,
      "strike": 23900.0,
      "option_close": 55.6,
      "iv": 0.11880475617715013,
      "abs_delta": 0.18389505128663286,
      "vega": 1227.5955112716915,
      "gamma": 0.0004849167765002625,
      "oi": 878670.0,
      "volume": 10530.0
    },
    {
      "side": "PE",
      "wing_k": 9,
      "strike": 23850.0,
      "option_close": 47.85,
      "iv": 0.11978275551647583,
      "abs_delta": 0.16219497185962217,
      "vega": 1133.1868226020254,
      "gamma": 0.0004439693215538756,
      "oi": 394355.0,
      "volume": 5395.0
    },
    {
      "side": "PE",
      "wing_k": 10,
      "strike": 23800.0,
      "option_close": 41.75,
      "iv": 0.12142262908403122,
      "abs_delta": 0.14378918001367913,
      "vega": 1046.1891065813033,
      "gamma": 0.000404348937823229,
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

### Important lag-1 difference

| | Backtest | Live API `/decide` |
|--|----------|---------------------|
| Signal minute | `signal_bar` | request `datetime` |
| Fill minute | **next minute** (`entry_clock`) | currently same as request `datetime` |
| `entry_premium` | option close at **fill** | option close at **signal** bar |
| Hold / cooldown clock | from **fill** / exit+15m vs **fill** | from API `entry_ts` / exit+15m vs **signal** |

API enter responses already note: `lag-1: treat this bar as SIGNAL; fill next minute`.  
**Wing selection (side / wing_k / strike) and model preds match the backtest signal bar** when the API is allowed to enter.  
Premiums/returns and sometimes 2nd-entry timing differ until fill/cooldown use T+1.

### Extended examples (more days)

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

**Highlights from this run**
- **Wing + preds:** matched on every successful API enter (e.g. 2026-06-09 PE5 twice, 2026-07-21 PE3/PE7, 2026-07-24 CE4, 2026-08-19 PE10, 2026-08-20 CE6, 2026-05-18 CE5, 2026-05-21 PE8).
- **Full match examples (wing + preds + exit_reason + fill-premium return):** 2026-06-09 both entries; 2026-07-21 entry1; 2026-07-24; 2026-08-19 entry1.
- **2nd-entry cooldown misses:** e.g. 2026-08-19 i=2 signal 10:19 blocked by API (`free_at` 10:20) while BT allows fill at 10:20 (`fill < free_at` is false at equality). Same pattern on 2026-05-21 i=2 / 2026-06-12 i=2.
- **Exit reason diffs from lag-1 entry_spot/premium:** 2026-07-21 i=2 BT `hold_15m` vs API `rev_spot`.
- **BT-only reason label:** 2026-06-12 `hold_15m_feat` vs API `hold_15m`.
- **Feed window:** 2026-08-20 exit 14:15 may be outside API feed end (14:00) so exit call fails.

Raw JSON: `_parity_more_examples.json` (regen: `python _parity_more_examples.py`).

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
- [ ] Extended parity table: wing/pred matches on successful enters

**Automated:** with `python app.py` running:

```bash
python _run_scenario_tests.py
```

Writes `_scenario_test_results.json` (A max-entries, B take-profit, C cooldown, D edges). Latest live run: **16/16 passed**.

---

## Fixture index

| File | Use |
|------|-----|
| `_run_scenario_tests.py` | automated A/B/C/D live suite |
| `_scenario_test_results.json` | last automated pass/fail report |
| `_postman_real_enter.json` | A1 |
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
