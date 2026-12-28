# Directional buy API (AND-gate next-nearest one-leg)

This document is for the **directional buy** strategy: buy one CE or PE on the **next-nearest** Nifty expiry.

Strategy lock: `backtest_andgate_buy_next_nearest_…_tuned_dsp005_tp6_rev005_max2_cd15`.

## Server addresses

| Env | Base URL |
|-----|----------|
| **Live VM** | `http://34.93.14.93:8101` |
| Local Flask | `http://127.0.0.1:8088` |

Health: `GET http://34.93.14.93:8101/health`
Gunicorn on the VM must run with **1 worker** (`-w 1`) so load, prepare and decide share the same in-memory session.

```bash
cd api_creation
pip install -r requirements.txt
python app.py   # local :8088
```

## Daily timeline (IST)

`POST /models/load` and then `POST /session/prepare` **must** be called before the first `/decide` of the day.

| Time | What happens |
|------|--------------|
| **09:00** (recommended) | `POST /models/load` for this week's models |
| **09:05** (recommended) | `POST /session/prepare` for today and the next-nearest expiry |
| **09:15** | First `POST /decide`. Keep calling it **every minute** |
| 09:15–09:45 | Warm-up: minutes are only stored to build rolling features |
| **09:46** | First possible entry |
| 09:46–14:00 | Entry window, checked every minute |
| **14:00** | Last possible entry |
| While in a trade | Exit is checked every minute |
| **14:15** | Last `/decide` and last possible exit (a 14:00 entry held for 15 minutes) |

`/decide` accepts `datetime` from **09:15 through 14:15** inclusive. Outside that range it returns HTTP 400.

Live entry uses the previous minute's signal. The 09:46 call scores the 09:45 minute and enters at the 09:46 price, so act on an `enter` response straight away.

## Strategy

| Knob | Value |
|------|-------|
| AND-gate | 10m, 15m and 20m scores >= 0.60, 30m score >= 0.70 |
| Direction | CE only if spot is at least 0.05% above its 09:16 value; PE only if at least 0.05% below |
| Exit | Take profit +6%, adverse spot move of 0.05%, or 15 minutes held |
| Max entries | 2 per day, with a 15-minute cooldown after each exit |
| Slippage | 0.5% on each side |

Models: `data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/<OOT-Monday>/`. One week (4 models) is loaded at a time.

## Upstox token

The API uses Upstox only to fill option prices that `/decide` did not supply. Set `UPSTOX_ACCESS_TOKEN` in the service environment or in a `.env` file in `api_creation/`, the workspace root, or `algotrademodel/fetch_data_script/`.

## 1) Load models — `POST /models/load`

Recommended at **09:00**. Required before `/session/prepare` and `/decide`.

```json
{"model_upload": true, "prediction_data_mode": "live_hybrid", "week": "2026-08-10"}
```

Response (main fields):

```json
{
  "ok": true,
  "oot_week": "2026-08-10",
  "predict_from": "2026-08-10",
  "predict_to": "2026-08-14",
  "prediction_data_mode": "live_hybrid",
  "horizons": [
    "10m",
    "15m",
    "20m",
    "30m"
  ]
}
```

- `week` is the Monday of the trading week. `asof` (any date in that week) or `year`/`month`/`week` also work. Leave them out to load the latest week on disk.
- A missing week returns HTTP 400.

| `prediction_data_mode` | Use |
|------------------------|-----|
| `live_hybrid` (default) | Live trading. Same-day data comes from `/decide`, prior days from disk |
| `historical` | Replay of past days from stored data |

## 2) Prepare the session — `POST /session/prepare`

Recommended at **09:05**, after `/models/load`. Required before `/decide`.

```json
{"trade_date": "2026-08-12", "expiry": "2026-08-25"}
```

Response (main fields):

```json
{
  "ok": true,
  "oot_week": "2026-08-10",
  "disk_hydrate": {
    "expiry": "2026-08-25",
    "n_prior_eod_wings": 22,
    "n_wing_winrates": 22,
    "prediction_data_mode": "live_hybrid",
    "priors": {
      "prior_day_range": 146.25,
      "prior_eod_spot": 24450.25,
      "prior_eod_vix": 11.88,
      "r5_norm": 0.00490053474832967
    },
    "source": "live_hybrid",
    "trade_date": "2026-08-12",
    "wrote_priors": true
  },
  "live_inputs": {
    "prior_eod_strikes": 97,
    "upstox": {
      "source": "upstox",
      "token_set": true,
      "token_var": "UPSTOX_ACCESS_TOKEN"
    }
  },
  "entries_today": 0,
  "entries_remaining": 2,
  "stored_minutes": {
    "first_minute": null,
    "last_minute": null,
    "n_minutes": 0,
    "trade_date": "2026-08-12"
  }
}
```

- `trade_date` must fall inside the loaded week (Monday–Friday).
- Prepare loads prior-session spot, VIX and option data and the wing win rates from disk.
- A new `trade_date` starts with a fresh entry count. Calling prepare again on the same day keeps stored minutes, the entry count and any open trade, so use the same body after a restart. Add `"reset_entries": true` only to wipe the day's trades.

### Which expiry to pass

Pass the **next-nearest** weekly expiry: the second expiry on or after `trade_date`. Send wings from that contract. Nifty weekly expiry is Tuesday, moved to the previous trading day on a holiday.

| Trade date | Day | Nearest expiry | **Pass this (next-nearest)** |
|------------|-----|----------------|------------------------------|
| 2026-12-21 | Mon | 2026-12-22 | **2026-12-29** |
| 2026-12-22 | Tue (expiry day) | 2026-12-22 | **2026-12-29** |
| 2026-12-23 | Wed | 2026-12-29 | **2027-01-05** |
| 2026-12-24 | Thu | 2026-12-29 | **2027-01-05** |
| 2026-08-12 | Wed | 2026-08-18 | **2026-08-25** |
| 2026-08-19 | Wed | 2026-08-25 | **2026-09-01** |

## 3) Decide — `POST /decide`

Call once per minute from **09:15 to 14:15**. Every call stores that minute. The API builds all features itself and decides whether to enter, hold or exit.

| Field | Required | Meaning |
|-------|----------|---------|
| `datetime` | yes | Minute in IST, `YYYY-MM-DD HH:MM:00` |
| `expiry` | recommended | Same expiry as prepare |
| `spot_close` | yes | Nifty spot close for the minute |
| `spot_high`, `spot_low` | recommended | Minute high and low; default to `spot_close` |
| `vix_close` | yes (live) | India VIX close for the minute |
| `wings` | yes | CE and PE wings 0–10 (22 rows), each with `side`, `wing_k`, `strike`, `option_close` |
| `entry` | while in a trade | The `entry` object returned by the `enter` response |

ATM is spot rounded to the nearest 50, with ties going to the lower strike. CE wing `k` is ATM + 50k and PE wing `k` is ATM − 50k. OI, volume and greeks are not inputs.

The 09:16 call is required, because the direction filter is measured from that minute.

### Entry call

Shortened to 6 of the 22 wings. Send all CE and PE wings 0–10.

```json
{
  "datetime": "2026-08-12 11:06:00",
  "expiry": "2026-08-25",
  "spot_close": 24305.8,
  "spot_high": 24305.85,
  "spot_low": 24295.55,
  "vix_close": 11.94,
  "wings": [
    {"side": "CE", "wing_k": 0, "strike": 24300.0, "option_close": 257.3},
    {"side": "CE", "wing_k": 1, "strike": 24350.0, "option_close": 227.25},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 56.5},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 161.65},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 142.2},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 40.45}
  ]
}
```

Response:

```json
{
  "ok": true,
  "datetime": "2026-08-12 11:06:00",
  "action": "enter",
  "reason": "enter",
  "wing_k": 6,
  "entry": {
    "side": "PE",
    "strike": 24000.0,
    "entry_premium": 72.6
  },
  "pred": {
    "10m": 0.63099960457732,
    "15m": 0.6036873224542799,
    "20m": 0.614595792361673,
    "30m": 0.7449943538302136
  },
  "d_spot_pct_0916": -0.42111518678661364
}
```

### Exit call

Same body plus `entry` on every call while the trade is open. You can replace `entry_premium` with your actual fill price.

```json
{
  "datetime": "2026-08-12 11:21:00",
  "expiry": "2026-08-25",
  "spot_close": 24307.25,
  "spot_high": 24310.25,
  "spot_low": 24305.75,
  "vix_close": 11.94,
  "wings": [
    {"side": "CE", "wing_k": 0, "strike": 24300.0, "option_close": 259.0},
    {"side": "CE", "wing_k": 1, "strike": 24350.0, "option_close": 229.25},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 56.3},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 158.15},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 139.6},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 39.8}
  ],
  "entry": {"side": "PE", "strike": 24000.0, "entry_premium": 72.6}
}
```

Response:

```json
{
  "ok": true,
  "datetime": "2026-08-12 11:21:00",
  "action": "exit",
  "reason": "hold_15m",
  "entry": {
    "side": "PE",
    "strike": 24000.0,
    "entry_premium": 72.6
  },
  "return_pct": -3.3815,
  "held_minutes": 15,
  "exit_premium": 70.85
}
```

If the entered strike is no longer in wings 0–10, the API fetches its current price from Upstox. After an `exit`, stop sending `entry`.

### Responses

| `action` | `reason` | Meaning |
|----------|----------|---------|
| `no_entry` | `warmup` | 09:15–09:45; minute stored |
| `no_entry` | `stored` | After 14:00 with no open trade |
| `no_entry` | `andgate_not_met` | No wing passed the entry rules |
| `no_entry` | `in_cooldown_period` | Waiting for `free_at` |
| `no_entry` | `max_entries_reached` | Both entries used |
| `no_entry` | `missing_signal_minute`, `missing_spot_0916` | The previous minute or the 09:16 minute was not sent |
| `no_entry` | `no_exact_wings`, `no_fill_price` | Needed option prices were unavailable |
| `enter` | `enter` | Open the trade and keep `entry` |
| `hold` | `hold` | Stay in the trade; `exit_at` is the latest exit time |
| `exit` | `take_profit`, `rev_spot`, `hold_15m` | Close the trade |

## Training data and scheduled jobs

### Data-source switch (training)

In `config.py`:

| `DATA_SOURCE_MODE` | Behavior |
|--------------------|----------|
| `historical_only` (default) | Pipeline uses canonical historical files only |
| `hybrid` | Dates `< LIVE_CUTOVER_DATE` historical; `>=` from live parquet |
| `live_only` | Live parquet only |

Flip to `hybrid` + set `LIVE_CUTOVER_DATE` (e.g. `"2026-12-01"`) when live saved data should enter training. Eventually `live_only`.

`GET /data/source` · `POST /data/parquet/compact` · `POST /data/overlay/materialize`

### Cron jobs (APScheduler inside Flask)

Timezone: **Asia/Kolkata**. Requires `apscheduler`. Schedulers start under both `python app.py` and `gunicorn app:app`; the first API process to start takes `data/live_feed/v1/nifty/parquet/scheduler.lock`, so only one process schedules (restart the API after changing `config.py`). Status: `GET /data/daily/status` (jobs + next run times + today's step state), `GET /data/source` → `scheduler`, `GET /train/weekly/status`.

> **Raw data comes from the data-fetch API:** the 17:00 NIFTY fetch, 17:15 VIX fetch and 17:30
> promote run in `niftyspotfutureoptioncurrentdaydatafetchcode_/data_fetch_api.py` (port **8103**,
> service `nifty-data-fetch-api.service`, logs `data/api_logs/v1/nifty/data_fetch/`), not in this API.

| Job id | Flag in `config.py` | Schedule | What it does |
|--------|---------------------|----------|--------------|
| `daily_eod` | `EOD_PROCESSED_ENABLED` / `EOD_TARGET_ENABLED` | Mon–Fri **18:00** | `eod_data_jobs.py`: append new minutes into `NIFTY_OPTION_PROCESSED_{year}`, then label every PROCESSED day missing from the one-leg **next_nearest** target |
| `weekly_train` | `WEEKLY_TRAIN_ENABLED` | **Sun 18:30** | Append missing PROCESSED / target / combine through Friday → train next Monday's OOT week into `MODEL_DIR` (`weekly_train_job.py`) |

#### Daily 18:00 step (`daily_data_jobs.py`)

- **Holidays:** first checks the NSE calendar (Upstox holiday list, cached in `nse_holidays/<year>.json`, plus weekday). Holiday/weekend → logs `SKIP … market closed` and runs nothing. NSE special sessions (e.g. Muhurat) count as trading days.
- **No duplicates:** not re-run once it succeeded for a date (`state/<date>.json`); a file lock blocks overlapping runs; PROCESSED/target only append missing minutes/days.
- **Ordering:** waits while the data-fetch API's promote is still running (its `data_fetch/locks/promote.lock`), then checks raw options/spot/VIX contain the day.
- **Checks:** target reaches the day (fails if the day's raw options were never promoted).
- **Logs** → `data/api_logs/v1/nifty/directional_buy/daily_data/`: `daily_data.log`, `runs.jsonl`, `last_status.json`, `state/<date>.json`, `output/<date>/eod.log` (full output), plus `daily_data_eod` events in the API `events.log`.
- **CLI:** `python daily_data_jobs.py --step eod [--date YYYY-MM-DD] [--force]` · `--check-calendar --date …` · `--status`.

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

## Endpoints

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | Loaded week, mode and session |
| GET | `/strategy/config` | Strategy settings and API time window |
| POST | `/models/load` | Load one week's models |
| POST | `/session/prepare` | Prepare the trading day |
| POST | `/session/reset` | Prepare and wipe the day's trades |
| GET | `/session/status` | Session state and stored minutes |
| POST | `/decide` | Store the minute and enter, hold or exit |
| POST | `/trade/force_flat` | Clear the open trade |
| GET | `/cache/status` | Day cache contents |
| POST | `/cache/upsert` | Supply prior-day data by hand |
| POST | `/cache/clear` | Clear the day cache |
| GET | `/data/source` | Data mode and schedule |
| GET | `/data/daily/status` | Scheduled jobs, next runs and last daily result |
| POST | `/data/parquet/compact` | Merge day shards into yearly files |
| POST | `/data/overlay/materialize` | Write the hybrid training overlay |
| POST | `/train/weekly` | Manual weekly training |
| GET | `/train/weekly/status` | Last weekly run |
| GET | `/train/validate` | Check the training setup |

## Testing

```bash
python smoke_test.py
python test_local_api_full.py --inprocess --n 5
python test_live_hybrid_day.py 2026-12-23   # against a running API
```

Full request and response examples are in `API_TESTING.md` (also `API_TESTING.docx` and `API_TESTING.doc`, rebuilt with `python _md_to_doc.py`).
