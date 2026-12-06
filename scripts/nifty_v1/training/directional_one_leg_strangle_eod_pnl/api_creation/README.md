# Live AND-gate buy-next Flask API

One **week of models** stays in RAM. Day-static features are prepared once in the morning. Each new minute from **09:45** only builds on-the-fly features and scores.

Strategy lock = `backtest_andgate_buy_next_nearest_…_tuned_dsp005_tp6_rev005_max2_cd15`.

## Design

| Layer | When | What |
|-------|------|------|
| **Models** | Once / week | `POST /models/load` → one Monday folder × 4 horizons + `prediction_data_mode` |
| **Day cache** | Host / feed | historical raw **or** live day parquet (depends on mode) |
| **Prepare** | Once / day | `POST /session/prepare` → anchors/priors (client does **not** send 09:16) |
| **Feed** | Every minute | `POST /feed/minute` → JSONL + live day parquet |
| **Decide** | Every minute 09:45–14:00 | `POST /decide` → score enter/exit |

### Why 09:16 exists (but not on live input)

Feature **`d_spot_pct_0916`** = % spot change since **09:16**. The locked AND-gate uses it as `force_dsp0916=0.05`:
- CE only if `d_spot_pct_0916 ≥ +0.05`
- PE only if `d_spot_pct_0916 ≤ −0.05`

Also used in the model feature list (`d_vix_0916`, greek `*_0916` deltas).  
**Live clients never pass 09:16** — the host keeps it in `/cache`.

## Strategy lock

| Knob | Value |
|------|-------|
| AND-gate thr | 10/15/20m ≥ 0.60, 30m ≥ 0.70 |
| force_dsp0916 | 0.05% |
| hold / TP / rev | 15m / +6% / 0.05% adverse spot |
| max entries / cooldown | 2 / day, 15m |
| feed start / entry window | **09:45** / 09:46–14:00 |

## Models (no `group`)

Single tree: `data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/<OOT-Monday>/`.  
Only **one OOT week** (4 boosters) is loaded — never multiple rolling sets.

## Day flow

```bash
cd api_creation
pip install -r requirements.txt
python app.py   # :8088
```

**1) Load one OOT-week model** — always include `model_upload: true`.  
Also set **`prediction_data_mode`** here (no separate endpoint):

| Value | Use case |
|-------|----------|
| `"historical"` | Backtest / Postman replay (default). Prepare from canonical raw; `use_joined_features` allowed on `/decide`. |
| `"live_hybrid"` | Same-day live scoring. Priors from historical; same-day bars from `/feed/minute` live parquet; joined cache blocked. |

```json
POST /models/load
{
  "model_upload": true,
  "prediction_data_mode": "historical"
}
```
→ **latest published** OOT folder on disk + historical prediction mode.  
Response includes `prediction_data_mode`, OOT range (`prediction_start` / `prediction_end` = Mon–Fri), plus `predict_from` / `predict_to`.  
`/session/prepare` with a `trade_date` outside that range → **400**.

```json
POST /models/load
{
  "model_upload": true,
  "prediction_data_mode": "live_hybrid",
  "year": 2026,
  "month": "Dec",
  "week": 1
}
```
→ load that OOT week for **live** same-day scoring.

```json
POST /models/load
{"model_upload": true, "prediction_data_mode": "historical", "year": 2026, "month": "Oct", "week": 2}
```
→ requires exact OOT folder `2026-10-12`. If missing → **400** (no silent fallback).

Also: `{"model_upload": true, "week":"2026-08-24"}` or `"asof":"2026-08-24"`.  
Omit `prediction_data_mode` → keep current mode / `config.PREDICTION_DATA_MODE` default (`historical`).

**2) Prepare day** — **auto-loads / builds** everything day-static from disk:

```json
POST /session/prepare
{"trade_date": "2026-11-04", "expiry": "2026-11-09"}
```

| Auto | Source |
|------|--------|
| 09:15–09:44 spot/VIX | `NIFTY_SPOT.csv` + `INDIA_VIX_1m_*` |
| `prior_eod_spot` / vix / range / `r5_norm` | prior session @ 15:15 |
| `wing_winrates` | target `…NEXT_NEAREST…_0945_1400_*.parquet` |
| `prior_eod_wings` | `NIFTY_OPTION_PROCESSED_{year}.parquet` @ prior 15:15 |

Response `disk_hydrate` shows counts (`n_wing_winrates`, `n_prior_eod_wings`, anchors).  
Optional: `{"auto_from_disk": false}` to skip disk. `/cache/upsert` if files are missing/stale.

**3) Live `/decide` — realtime only, 09:45–14:00**  
(spot CSV currently ends ~2026-11-04; for a live day after that, keep raw files updated or use `/cache/upsert`.)

Required: `expiry`, `datetime`, `spot_close`, wings…  
Do **not** send `spot_0915` / `spot_0916`.

```json
{
  "datetime": "2026-10-15 09:45:00",
  "expiry": "2026-10-21",
  "spot_close": 24100.0,
  "spot_high": 24105.0,
  "spot_low": 24095.0,
  "vix_close": 12.5,
  "wings": [
    {"side":"CE","wing_k":0,"strike":24100,"option_close":118.5,
     "iv":0.11,"abs_delta":0.51,"vega":4.8,"gamma":0.0012,"oi":120000,"volume":900}
  ]
}
```

**Entry input must include all 22 wings** — CE and PE for `wing_k` **0..10**, each with:
`side`, `wing_k`, `strike`, `option_close`, `iv`, `abs_delta` (or `delta`), `vega`, `gamma`, **`oi`**, **`volume`**.

Aliases: `OI` / `OpenInterest` for oi; `Volume` for volume.  
(Stored on the session; current one-leg models do not score oi/volume.)

Missing any wing / field → `400`. Response `action`: `enter` | `exit` | `hold` | `no_entry`.

**Mandatory order**
1. `POST /models/load` with `model_upload` **before** prepare/decide.
2. `POST /session/prepare` for that `trade_date` — **required**; fails if models not loaded or `trade_date` is outside the loaded OOT week (Mon–Fri).
3. `POST /decide` entry — prepare mandatory; full **22 wings**.
4. On `enter`, store **`entry_details`**. Exit: pass `entry_details` + **only the entered wing** (or `mark_option_close`); full chain not required.

**Daily entry cap:** app tracks `entries_today` (max **2**). Counter resets automatically on a new `trade_date`. When cap hit → `no_entry` / `max_entries_reached`. Responses include `entries_today`, `max_entries_per_day`, `entries_remaining`.

```json
// enter response (excerpt)
"entry_details": {
  "side": "CE", "wing_k": 1, "strike": 24150.0, "expiry": "2026-09-01",
  "entry_ts": "2026-08-25 09:50:00", "entry_premium": 118.38, "entry_spot": 24109.0, "entry_i": 1
}

// later exit request
{
  "mode": "exit",
  "datetime": "2026-08-25 10:00:00",
  "expiry": "2026-09-01",
  "spot_close": 24120.0,
  "entry_details": { "...same object from enter..." },
  "wings": [ ... ]
}
```

- Entry signals only inside **09:46–14:00** (strategy lock).
- On `enter`, treat as **lag-1 signal** → fill next minute.

## Per-minute feed archive + live parquet

`POST /feed/minute` — call every minute to **store** spot + VIX + expiry + timestamp + 22 wings (with oi/volume).

Writes:
1. **JSONL archive:** `data/live_feed/v1/nifty/one_leg_andgate_minute/{trade_date}.jsonl`
2. **1m parquet (for training):** under `data/live_feed/v1/nifty/parquet/`
   - day shards: `spot/days/`, `vix/days/`, `options/{year}/days/`
   - compacted (weekly job): `spot/NIFTY_SPOT_1m.parquet`, `vix/INDIA_VIX_1m.parquet`, `options/NIFTY_OPTION_1m_{year}.parquet`
3. Mirrors into DayCache; if session prepared, updates STATE.

### Prediction data switch (same-day scoring vs historical testing)

Set on **`POST /models/load`** (or default from `config.PREDICTION_DATA_MODE`). Separate from training `DATA_SOURCE_MODE`.

| `prediction_data_mode` | Behavior |
|------------------------|----------|
| `historical` (default) | `/session/prepare` loads morning/priors from canonical raw. `/decide` may use `use_joined_features` for backtest replay. |
| `live_hybrid` | Priors / prior EOD / winrates from **historical**; same-day morning + intraday from **live day parquet** written by `/feed/minute`. `/decide` always builds features on-the-fly (joined cache blocked). |

```json
POST /models/load
{
  "model_upload": true,
  "prediction_data_mode": "live_hybrid",
  "year": 2026,
  "month": "Dec",
  "week": 1
}
```

Status also on `GET /health`, `GET /data/source`, and the `/models/load` response. Live day files stay under `data/live_feed/v1/nifty/parquet/.../days/`. Promoting them into canonical raw is a **separate cron** (not this API).

### Data-source switch (training)

In `config.py`:

| `DATA_SOURCE_MODE` | Behavior |
|--------------------|----------|
| `historical_only` (default) | Pipeline uses canonical historical files only |
| `hybrid` | Dates `< LIVE_CUTOVER_DATE` historical; `>=` from live parquet |
| `live_only` | Live parquet only |

Flip to `hybrid` + set `LIVE_CUTOVER_DATE` (e.g. `"2026-12-01"`) when live saved data should enter training. Eventually `live_only`.

`GET /data/source` · `POST /data/parquet/compact` · `POST /data/overlay/materialize`

### Weekly train (Flask scheduler)

- Job: compact live parquet → materialize hybrid overlay → run a **from-raw patched** copy of  
  `pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb`
- From-raw policy each weekly run: rebuild **target** from raw options (`FORCE_REBUILD`),
  rebuild **combine** with raw spot + latest VIX (`COMBINE_SKIP_EXISTING=False`),
  delete/rebuild **joined cache**, then train missing OOT week(s)
- Config: `WEEKLY_TRAIN_ENABLED` (default **False**), day/hour in `config.py`;
  `WEEKLY_TRAIN_MODEL_GROUP` matches the aug24–nov2026 pipeline notebook output tree
- Manual: `POST /train/weekly` `{"execute_notebook": false}` (compact+overlay only) or `true` (also execute notebook; needs papermill/jupyter)
- Status: `GET /train/weekly/status`
- Validate vs pipeline outputs: `GET /train/validate` (or `python validate_train_pipeline.py`)
- Serving note: `MODEL_DIR` still points at the prod rolling tree; promote/copy new weeks or retarget `MODEL_DIR` to serve pipeline weeks

```json
POST /feed/minute
{
  "datetime": "2026-11-04 10:00:00",
  "expiry": "2026-11-09",
  "spot_close": 23850.0,
  "spot_high": 23855.0,
  "spot_low": 23845.0,
  "vix_close": 15.5,
  "wings": [ /* 22 wings with oi + volume */ ]
}
```

`GET /feed/status` · `GET /feed/minute?datetime=2026-11-04 10:00:00`

## Endpoints

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | active week + session |
| GET | `/strategy/config` | knobs + feature tiers |
| POST | `/models/load` | one OOT week into RAM + optional `prediction_data_mode` |
| POST | `/session/prepare` | day-static features + anchors |
| POST | `/feed/minute` | **archive** each minute (JSONL + live parquet) |
| GET | `/feed/status` | feed store summary |
| GET | `/feed/minute` | fetch one stored minute |
| GET | `/data/source` | prediction + training data-source status |
| POST | `/data/parquet/compact` | merge day shards → year/single parquet |
| POST | `/data/overlay/materialize` | write hybrid training overlay |
| POST | `/train/weekly` | run weekly compact + pipeline train job |
| GET | `/train/weekly/status` | last weekly job status |
| GET | `/train/validate` | check API train wiring vs pipeline outputs |
| POST | `/session/tick` | ingest minute only (session rings) |
| POST | `/decide` | ingest + score + enter/exit |
| POST | `/features/preview` | debug feature rows |
| POST | `/trade/force_flat` | clear open trade |

## Postman / scenario testing

Full verified flows with **complete JSON I/O**: [`API_TESTING.md`](API_TESTING.md), [`API_TESTING.doc`](API_TESTING.doc), [`API_TESTING.docx`](API_TESTING.docx). Fixtures: `_postman_*.json`.

| Scenario | What it proves |
|----------|----------------|
| **A** | 2 entries OK → 3rd blocked (`max_entries_reached`) |
| **B** | Enter + `take_profit` (~+6%) |
| **B-alt** | Positive `hold_15m` exit |
| **C** | Re-entry blocked for 15m (`in_cooldown_period` / `free_at`) |
| **D** | Edges: no prepare, outside 09:45–14:00, missing wings, `already_in_trade`, `hold`, `andgate_not_met` |

Automated live run (server on `:8088`):

```bash
python _run_scenario_tests.py
# -> _scenario_test_results.json
```

## Smoke

```bash
python smoke_test.py
```
