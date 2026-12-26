# Directional buy API (AND-gate next-nearest one-leg)

This document is for the **directional buy** strategy: buy one CE or PE on the **next-nearest** Nifty expiry.

One **week of models** stays in RAM. Day-static features are prepared once in the morning. Each new minute from **09:45** only builds on-the-fly features and scores.

Strategy lock = `backtest_andgate_buy_next_nearest_…_tuned_dsp005_tp6_rev005_max2_cd15`.

## Server addresses

| Env | Base URL |
|-----|----------|
| **Live VM** | `http://34.93.14.93:8101` |
| Local Flask | `http://127.0.0.1:8088` |

Health: `GET http://34.93.14.93:8101/health`  
Gunicorn on the VM must run with **1 worker** (`-w 1`) so load / prepare / decide share the same in-memory session.

## Design

| Layer | When | What |
|-------|------|------|
| **Models** | **09:30** | `POST /models/load` → one Monday folder × 4 horizons + `prediction_data_mode` |
| **Prepare** | **09:30** | `POST /session/prepare` → anchors/priors (client does **not** send 09:16) |
| **Day cache** | Host / feed | historical raw **or** live day parquet (depends on mode) |
| **Feed** | Every minute 09:45–14:00 | `POST /feed/minute` → JSONL + live day parquet |
| **Decide** | Every minute **09:45–14:00** | `POST /decide` → score enter/exit |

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
| feed start / entry window | **09:45–14:00** inclusive |

## Models (no `group`)

Single tree: `data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/<OOT-Monday>/`.  
Only **one OOT week** (4 boosters) is loaded — never multiple rolling sets.

## Day flow

```bash
cd api_creation
pip install -r requirements.txt
python app.py   # local :8088
# live: http://34.93.14.93:8101
```

**Live clock (Asia/Kolkata)**

| Time | Call |
|------|------|
| **09:30** | `POST /models/load` then `POST /session/prepare` with `"reset_entries": true` |
| **09:45 → 14:00** | `POST /decide` every minute (and `/feed/minute` in `live_hybrid`) |
| After **14:00** | `/decide` is outside the API window |

`/decide` accepts `datetime` from **09:45 through 14:00** inclusive. Entry uses the same window.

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
{"trade_date": "2026-12-22", "expiry": "2026-12-29", "reset_entries": true}
```

Same-day prepare keeps `entries_today` unless `"reset_entries": true`. A new `trade_date` starts a clean day budget automatically.

### Which expiry to pass

Directional buy always trades the **next-nearest** weekly expiry, not the nearest one. Pass that date as `expiry` on prepare / feed / decide, and send wings from **that** contract.

Nifty weekly expiry is **Tuesday**. If that Tuesday is a trading holiday, NSE moves expiry to the previous trading day. Next-nearest is the second upcoming expiry still open on the trade date (`ExpiryDate >= trade_date`).

| Trade date | Day | Nearest expiry | **Pass this (next-nearest)** | Contract to send |
|------------|-----|----------------|------------------------------|------------------|
| 2026-12-21 | Mon | 2026-12-22 | **2026-12-29** | 29 Dec weekly |
| **2026-12-22** | **Tue (expiry day)** | 2026-12-22 | **2026-12-29** | **29 Dec weekly** |
| 2026-12-23 | Wed | 2026-12-29 | **2027-01-05** | 5 Jan weekly |
| 2026-12-24 | Thu | 2026-12-29 | **2027-01-05** | 5 Jan weekly |
| 2026-08-12 | Wed | 2026-08-18 | **2026-08-25** | 25 Aug weekly |
| 2026-08-19 | Wed | 2026-08-25 | **2026-09-01** | 1 Sep weekly |

**Edge case — Tuesday 22 Dec 2026 is itself expiry.** Nearest contract is 22 Dec. Directional buy skips that expiring series and uses **29 Dec 2026**. Do not pass `2026-12-22`.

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
`oi` / `volume` are **not required**. The directional-buy model does not use them.

**Entry input must include all 22 wings** — CE and PE for `wing_k` **0..10**, each in **raw option style** (no IV/greeks):

| Field | Aliases | Notes |
|-------|---------|--------|
| `side` | `CE_PE`, `CE/PE` | `CE` or `PE` |
| `wing_k` | | `0..10` |
| `strike` | `StrikePrice` | |
| `option_close` | `Close`, `Option_Close` | last price |

**Do not send** `iv` / `delta` / `abs_delta` / `vega` / `gamma` — if present they are **ignored**. The API fills greeks:

| Mode | Greek source |
|------|----------------|
| `historical` | Prefer `data/features/v1/nifty/NIFTY_OPTION_PROCESSED_{year}.parquet` at that minute; else Black–Scholes compute from spot + option_close |
| `live_hybrid` | Always **compute on the fly** (same BS formulas as the processed-options notebook) |

Canonical full body (22 wings): **`_postman_real_enter.json`**. Verified live I/O:

```json
POST /decide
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
    {"side":"CE","wing_k":0,"strike":24300.0,"option_close":255.6},
    {"side":"CE","wing_k":1,"strike":24350.0,"option_close":225.6},
    "... CE wing_k 2..10 + PE wing_k 0..10 — see _postman_real_enter.json ..."
  ]
}
```

```json
// response (excerpt)
{
  "ok": true,
  "feature_source": "joined_cache",
  "result": {
    "action": "enter",
    "side": "PE",
    "wing_k": 6,
    "strike": 24000.0,
    "entry_premium": 74.1,
    "entry_ts": "2026-08-12 11:05:00",
    "pred": {"10m": 0.631, "15m": 0.6037, "20m": 0.6146, "30m": 0.745},
    "thr": {"10m": 0.6, "15m": 0.6, "20m": 0.6, "30m": 0.7},
    "rank_score": 0.6486,
    "entry_details": {
      "side": "PE", "wing_k": 6, "strike": 24000.0, "expiry": "2026-08-25",
      "entry_ts": "2026-08-12 11:05:00", "entry_premium": 74.1,
      "entry_spot": 24296.75, "entry_i": 1
    },
    "note": "lag-1: treat this bar as SIGNAL; fill next minute. Pass entry_details on every exit call."
  }
}
```

Exit (only the traded leg + `entry_details` from enter):

```json
{
  "mode": "exit",
  "datetime": "2026-08-12 11:21:00",
  "expiry": "2026-08-25",
  "spot_close": 24307.25,
  "vix_close": 11.9,
  "entry_details": {
    "side": "PE", "wing_k": 6, "strike": 24000.0, "expiry": "2026-08-25",
    "entry_ts": "2026-08-12 11:05:00", "entry_premium": 74.1,
    "entry_spot": 24296.75, "entry_i": 1
  },
  "wings": [
    {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 70.85}
  ]
}
```

```json
// exit response (excerpt)
{
  "action": "exit",
  "exit_reason": "hold_15m",
  "exit_premium": 70.85,
  "held_minutes": 16,
  "premium_return_pct": -5.34,
  "free_at": "2026-08-12 11:36:00"
}
```

Missing any required raw wing field → `400`.

When `/decide` tries to enter and the strategy does **not** open a trade, `result.action` is **`no_entry`**, not `hold`. `hold` is only for an already-open trade that is still inside the 15m / TP / rev rules.

```json
POST /decide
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
    {"side":"CE","wing_k":0,"strike":24300.0,"option_close":255.6},
    "... remaining CE wing_k 1..10 and PE wing_k 0..10, 22 wings total ..."
  ]
}
```

```json
{
  "ok": true,
  "datetime": "2026-08-12 14:00:00",
  "mode": "entry",
  "result": {
    "action": "no_entry",
    "reason": "andgate_not_met",
    "n_candidates": 22,
    "n_exact_atm_wings": 22,
    "n_wings_in": 22,
    "entries_today": 0,
    "entries_remaining": 2,
    "max_entries_per_day": 2,
    "week": "2026-08-10"
  }
}
```

| `result.action` | When |
|-----------------|------|
| `enter` | AND-gate passed; store `entry_details` |
| `no_entry` | Tried to enter, no trade opened. `reason` is one of `andgate_not_met`, `outside_entry_window`, `max_entries_reached`, `in_cooldown_period`, `already_in_trade` |
| `hold` | Already in a trade; keep passing `entry_details` |
| `exit` | Open trade closed (`take_profit` / `hold_15m` / `rev_spot`) |

**Mandatory order**
1. `POST /models/load` with `model_upload` **before** prepare/decide.
2. `POST /session/prepare` for that `trade_date` — **required**; fails if models not loaded or `trade_date` is outside the loaded OOT week (Mon–Fri).
3. `POST /decide` entry — prepare mandatory; full **22 raw wings**.
4. On `enter`, store **`entry_details`**. Exit: pass `entry_details` + **only the entered wing** (or `mark_option_close`); full chain not required.

**Daily entry cap:** app tracks `entries_today` (max **2**). Counter resets automatically on a new `trade_date`. When cap hit → `no_entry` / `max_entries_reached`. Responses include `entries_today`, `max_entries_per_day`, `entries_remaining`.

- Entry signals only inside **09:45–14:00** (strategy lock).
- On `enter`, treat as **lag-1 signal** → fill next minute (BT `entry_premium` is fill; API premium is signal-bar close).

### Backtest parity (raw wings)

Against `…tuned_dsp005_tp6_rev005_max2_cd15/trade_sheet_all_latest.csv`, multi-date check (`python _parity_multi_date.py`) matched **side / wing_k / strike / pred_p_15m** on all sampled 2026 dates (e.g. Jan–Aug including 2026-08-12 PE6 and 2026-08-19 PE10). Full table + I/O: [`API_TESTING.md`](API_TESTING.md).

## Per-minute feed archive + live parquet

`POST /feed/minute` — call every minute to **store** spot + VIX + expiry + timestamp + 22 **raw-style** wings (option_close; API adds IV/greeks). `oi` / `volume` are optional.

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

### Cron jobs (APScheduler inside Flask — all ON)

Timezone: **Asia/Kolkata**. Requires `apscheduler`. Schedulers start under both `python app.py` and `gunicorn app:app`; the first API process to start takes `data/live_feed/v1/nifty/parquet/scheduler.lock`, so only one process schedules (restart the API after changing `config.py`). Status: `GET /data/daily/status` (jobs + next run times + today's step state), `GET /data/source` → `scheduler`, `GET /train/weekly/status`.

| Job id | Flag in `config.py` | Schedule | What it does |
|--------|---------------------|----------|--------------|
| `daily_fetch_nifty` | `DAILY_DATA_PIPELINE_ENABLED` | Mon–Fri **17:00** | `nifty_current_day_fno_spot_data.py DM372 <today>` → `data/algotrading/nifty_{spot,future,option}_data/<today>.csv` |
| `daily_fetch_vix` | `DAILY_DATA_PIPELINE_ENABLED` | Mon–Fri **17:15** | `indiavix_current_day_spot_data.py DM372 <today>` → `data/algotrading/indiavix_spot_data/<today>.csv` |
| `daily_promote` | `DAILY_DATA_PIPELINE_ENABLED` | Mon–Fri **17:30** | `promote_algotrading_daily_to_raw.py --date <today>` → `NIFTY_OPTION_{year}.parquet`, `NIFTY_SPOT.csv`, `INDIA_VIX_1m_*` (dates already present are skipped) |
| `daily_eod` | `EOD_PROCESSED_ENABLED` / `EOD_TARGET_ENABLED` | Mon–Fri **18:00** | `eod_data_jobs.py`: append new minutes into `NIFTY_OPTION_PROCESSED_{year}`, then label every PROCESSED day missing from the one-leg **next_nearest** target |
| `weekly_train` | `WEEKLY_TRAIN_ENABLED` | **Sun 18:30** | Append missing PROCESSED / target / combine through Friday → train next Monday's OOT week into `MODEL_DIR` (`weekly_train_job.py`) |

#### Daily data pipeline (`daily_data_jobs.py`)

- **Holidays:** every daily step first checks the NSE calendar (Upstox holiday list, cached in `nse_holidays/<year>.json`, plus weekday). Holiday/weekend → logs `SKIP … market closed` and runs nothing. NSE special sessions (e.g. Muhurat) count as trading days.
- **No duplicates:** a step that already succeeded for a date is not re-run (`state/<date>.json`); per-step file locks block overlapping runs; promote/PROCESSED/target only append missing dates/minutes.
- **Ordering:** promote waits for a still-running fetch; eod waits for a still-running promote.
- **Checks:** fetch = that day's CSVs exist with rows (the fetch scripts exit 0 even on errors); promote = raw options/spot/VIX contain the day; eod = target reaches the day.
- **Needs** `REDIS_CLIENT_PNL_PASSWORD` in the API process environment (fetch fails fast with a clear log line otherwise). Client id: `DAILY_FETCH_CLIENT_ID`.
- **Logs** → `data/api_logs/v1/nifty/directional_buy/daily_data/`: `daily_data.log`, `runs.jsonl`, `last_status.json`, `state/<date>.json`, `output/<date>/<step>.log` (full script output), plus `daily_data_<step>` events in the API `events.log`.
- **CLI:** `python daily_data_jobs.py --step all|fetch_nifty|fetch_vix|promote|eod [--date YYYY-MM-DD] [--force]` · `--check-calendar --date …` · `--status`.

#### EOD job details

No HTTP trigger — Flask `BackgroundScheduler` (`daily_eod`, run as a subprocess via `daily_data_jobs.py`).

After the day’s **raw** `NIFTY_OPTION_{year}.parquet` (+ spot) is updated by the 17:30 promote, the job does:

1. **PROCESSED** (`EOD_PROCESSED_ENABLED`) — latest year only: if raw max `Datetime` ≤ PROCESSED max → **skip (no write)**; else append only newer minutes (same BS path as `process_nifty_option_data.ipynb`).
2. **Target** (`EOD_TARGET_ENABLED`) — labels every PROCESSED day not yet in  
   `target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400` (missing minutes only). Needed for `wing_winrate_*`.

Idempotent: no latest data → neither step rewrites files; no duplicate bars / target rows.
Target labels every PROCESSED day after the latest labelled day, so a missed run is caught up next time (no gaps).

CLI (ignores the EOD_* flags): `python eod_data_jobs.py` · `--trade-date YYYY-MM-DD` · `--status`.
Logs → `data/api_logs/v1/nifty/directional_buy/eod_data/` (`eod_data.log`, `runs.jsonl`, `last_status.json`)
plus an `eod_data_refresh` event in the API `events.log`.

#### Weekly train details

Scheduled Sunday 18:30 (any time after Friday close works; raw options/spot/VIX promoted and daily EOD target normally already appended).
Prediction week = Monday after the last completed Friday; `train_end` = that Friday.

1. Compact live day-parquet shards.
2. Append-only catch-up through `train_end` — nothing is rebuilt:
   raw → `NIFTY_OPTION_PROCESSED_{year}` (newer minutes only) → target (unlabelled days/minutes only)
   → combine (only target minutes missing from combine; existing combine rows reused, dedup on write).
3. Guard: the week ending `train_end` must be in PROCESSED, target and combine, else the job fails
   (no training on stale data).
4. Train the 4 horizons for the prediction week from existing target + combine
   (joins only the quarters covering the 6-month window; same Part C config/helpers as
   `pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb`).
5. Publish atomically to `MODEL_DIR/<OOT Monday>/{10m,15m,20m,30m}/` (`lgbm_binary_pos.pkl`,
   `features.csv`, `summary.json`, thresholds, importance). Then `POST /models/load` that week.

Idempotent: a second run appends nothing and skips an already-published week (`force` retrains;
the old week folder is kept under `MODEL_DIR/_replaced_weeks/`). Training runs in a child process;
manifest → `data/live_feed/v1/nifty/parquet/train_runs/manifest_<OOT>.json`.

```bash
python weekly_train_job.py --plan-only        # read-only plan + data readiness
python weekly_train_job.py                    # catch-up + train next week
python weekly_train_job.py --oot-monday 2026-12-28 --force
python weekly_train_job.py --status           # last run success/failure + recent log lines
```

Logs (append-only) → `data/api_logs/v1/nifty/directional_buy/weekly_train/`:
`weekly_train.log` (START / step lines / SUCCESS or FAILED), `runs.jsonl` (one summary per run),
`last_status.json` (running / success / failed), `runs/<run_id>.log` (full console output).
Each run also appends a `weekly_train` event to the API `events.jsonl` / `events.log`.
`GET /train/weekly/status` returns `last_status`.

Manual via API: `POST /train/weekly` `{"plan_only": true}` (read-only), `{}` (full run),
`{"train": false}` (data catch-up only), `{"oot_monday": "YYYY-MM-DD", "force": true}`.

#### Standalone backlog trainer (not Flask)

`train_models_backlog.py` — CLI only. Scans API `MODEL_DIR` for the last complete OOT week
(`10m/15m/20m/30m` each with `lgbm_binary_pos.pkl`), then trains every missing week through the
**Monday after the last completed Friday** (prediction week). Before training (and even when
models are already current), it catch-ups **PROCESSED** from raw and appends any missing days
into the next_nearest **target** parquet (skips `TradeDate`s already present — no duplicates).
Uses the same pipeline notebook as weekly train, patched for from-raw combine + joined-cache
rebuild, writing into `MODEL_DIR`. If models + target already through `data_through` → no-op.

```bash
cd api_creation
python train_models_backlog.py --plan-only          # JSON plan + target pending days
python train_models_backlog.py --dry-run            # patch notebook, do not execute
python train_models_backlog.py                      # PROCESSED/target catch-up + train
python train_models_backlog.py --skip-target-catchup  # models only
```

```json
POST /feed/minute
{
  "datetime": "2026-11-04 10:00:00",
  "expiry": "2026-11-09",
  "spot_close": 23850.0,
  "spot_high": 23855.0,
  "spot_low": 23845.0,
  "vix_close": 15.5,
  "wings": [ /* 22 wings: side, wing_k, strike, option_close */ ]
}
```

`GET /feed/status` · `GET /feed/minute?datetime=2026-11-04 10:00:00`

## Endpoints

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | active week + session |
| GET | `/strategy/config` | knobs + feature tiers |
| POST | `/models/load` | one OOT week into RAM + optional `prediction_data_mode` |
| POST | `/session/prepare` | day-static features + anchors; send `"reset_entries": true` to wipe entries |
| POST | `/feed/minute` | **archive** each minute (JSONL + live parquet) |
| GET | `/feed/status` | feed store summary |
| GET | `/feed/minute` | fetch one stored minute |
| GET | `/data/source` | prediction + training + EOD cron flags |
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
| **D** | Edges: no prepare, outside 09:45–14:00, missing wings, `already_in_trade`, `hold`, `andgate_not_met` (`action=no_entry`) |

Automated live run (local `:8088`, or live `http://34.93.14.93:8101`):

```bash
python _run_scenario_tests.py
python test_local_api_full.py --base-url http://34.93.14.93:8101 --n 10 --seed 42
# -> _scenario_test_results.json / _test_local_api_full_results.json
```

## Smoke

```bash
python smoke_test.py
```
