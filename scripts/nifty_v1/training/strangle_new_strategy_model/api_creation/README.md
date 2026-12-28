# Short-strangle API (3 models, weekly threshold and wing set)

Live Flask API for the locked backtest `backtest/backtest_strangle_3model_dyn_wing0_5m_sl.ipynb`
(tag `3model_prepick04_min_dyn_w0_lb60_delta0_w1234_sr5`). It sells a Nifty strangle on the **nearest** expiry.

## Server addresses

| Env | Base URL |
|-----|----------|
| **Live VM** | `http://34.93.14.93:8102` |
| Local Flask | `http://127.0.0.1:8089` |

Health: `GET http://34.93.14.93:8102/health`. The directional buy API is on `http://34.93.14.93:8101`.
Gunicorn on the VM must run with **1 worker** (`-w 1`) so load, prepare and decide share the same in-memory session.

```bash
cd api_creation
pip install -r requirements.txt
python app.py   # local :8089
```

## Daily timeline (IST)

`POST /models/load` and then `POST /session/prepare` **must** be called before the first `/decide` of the day.

| Time | What happens |
|------|--------------|
| **09:00** (recommended) | `POST /models/load` for this week's models |
| **09:05** (recommended) | `POST /session/prepare` for today and the nearest expiry |
| **09:15** | First `POST /decide`. Keep calling it **every minute** |
| 09:15–09:44 | Warm-up: minutes are only stored to build rolling features |
| **09:45** | First possible entry |
| 09:45–13:15 | Entry window, checked every 15 minutes (09:45, 10:00, 10:15, …, 13:15) |
| **13:15** | Last possible entry |
| While in a trade | Exit is checked every 5 minutes (:00, :05, …) |
| **15:15** | Last `/decide` and last possible exit. Any open trade is closed |

`/decide` accepts `datetime` from **09:15 through 15:15** inclusive. Outside that range it returns HTTP 400.

## Strategy

| Piece | Value |
|-------|-------|
| Models | entry 90m (`p90`), entry 120m (`p120`), path (`p_path`), one set per OOT Monday |
| Entry pick | Score wings 0–4 and take the wing with the highest `min(p90, p120)` |
| Entry gate | Picked wing is in the week's wing set and `p120 >=` the week's threshold |
| Weekly threshold | `clip(0.72 + 0.70 × (raw − 0.72), 0.75, 0.90)`, fitted on the prior 60 days |
| Weekly wing set | Wings 1–4, or 0–4 when adding wing 0 did better over the prior 60 days |
| Trend filters | No session break, no 15m range break, `sr_mins_15 <= 5` |
| Stop loss | Capital return below −4%, checked on 5m bars |
| Path exit | `p_path < 0.45` schedules an exit 60 minutes later |
| Max entries | 2 per day, with a 15-minute cooldown after each exit |
| Sizing | Capital 225,000, lot 65, slippage 0.5% on each side |

Path checks run at entry + 120m, + 180m, + 240m and + 300m, and no later than 14:15. A low score sets `exit_at` to 60 minutes after the check.

Model folders under `data/models/v1/nifty/`:

- `strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_6m/<OOT-Monday>/`
- `strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m/<OOT-Monday>/`
- `strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m/<OOT-Monday>/`

## Upstox token

The API reads option OI from Upstox, and uses Upstox prices only when `/decide` did not supply one. Set `UPSTOX_ACCESS_TOKEN` in the service environment or in a `.env` file in `api_creation/`, the workspace root, or `algotrademodel/fetch_data_script/`.

## 1) Load models — `POST /models/load`

Recommended at **09:00**. Required before `/session/prepare` and `/decide`.

```json
{"model_upload": true, "prediction_data_mode": "live_hybrid", "week": "2026-11-16"}
```

Response (main fields):

```json
{
  "ok": true,
  "oot_week": "2026-11-16",
  "predict_from": "2026-11-16",
  "predict_to": "2026-11-20",
  "prediction_data_mode": "live_hybrid",
  "week_params": {
    "fine_tuned": true,
    "oot_monday": "2026-11-16",
    "thr_applied": 0.75,
    "wings_allow": [
      1,
      2,
      3,
      4
    ]
  }
}
```

- `week` is the Monday of the trading week. `asof` (any date in that week) also works. Leave both out to load the latest week on disk.
- Check that `week_params.fine_tuned` is `true`. If that week was not fine-tuned, the API falls back to threshold 0.75 and wings 1–4.

| `prediction_data_mode` | Use |
|------------------------|-----|
| `live_hybrid` (default) | Live trading. Same-day data comes from `/decide`, OI from Upstox, prior days from disk |
| `historical` | Replay of past days from stored data |

## 2) Prepare the session — `POST /session/prepare`

Recommended at **09:05**, after `/models/load`. Required before `/decide`.

```json
{"trade_date": "2026-11-17", "expiry": "2026-11-17"}
```

Response (main fields):

```json
{
  "ok": true,
  "prepared": {
    "entries_preserved": false,
    "entries_today": 0,
    "expiry": "2026-11-17",
    "spot_0916": null,
    "trade_date": "2026-11-17"
  },
  "live_inputs": {
    "n_winrate_rows": 473,
    "oi": {
      "expiries_loaded": [
        "2026-11-17"
      ],
      "source": "upstox",
      "token_set": true,
      "token_var": "UPSTOX_ACCESS_TOKEN"
    },
    "prior_session": "2026-11-16"
  },
  "thr_applied": 0.75,
  "wings_allow": [
    1,
    2,
    3,
    4
  ],
  "entries_today": 0,
  "entries_remaining": 2,
  "stored_minutes": {
    "first_minute": null,
    "last_minute": null,
    "n_minutes": 0,
    "trade_date": "2026-11-17"
  }
}
```

- `trade_date` must fall inside the loaded week (Monday–Friday).
- `expiry` is the **nearest** Nifty expiry on or after `trade_date`. On expiry day, pass that same day.
- Prepare loads prior-session data and the Upstox contract list. Check `live_inputs.oi.token_set`.
- A new `trade_date` starts with a fresh entry count. Calling prepare again on the same day keeps stored minutes, the entry count and any open trade, so use the same body after a restart. Add `"reset_entries": true` only to wipe the day's trades.

## 3) Decide — `POST /decide`

Call once per minute from **09:15 to 15:15**. Every call stores that minute. The API builds all features itself and decides whether to enter, hold or exit.

| Field | Required | Meaning |
|-------|----------|---------|
| `datetime` | yes | Minute in IST, `YYYY-MM-DD HH:MM:00` |
| `expiry` | recommended | Same expiry as prepare |
| `spot_close` | yes | Nifty spot close for the minute |
| `spot_high`, `spot_low` | recommended | Minute high and low; default to `spot_close` |
| `vix_close` | yes (live) | India VIX close for the minute |
| `wings` | yes | Wings 0–10, each with `wing_k`, `pe_strike`, `ce_strike`, `pe_close`, `ce_close` |
| `entry` | while in a trade | The `entry` object returned by the `enter` response |

Wing `k` is PE at ATM − 50k and CE at ATM + 50k, where ATM is spot rounded to the nearest 50. Only wings 0–4 are traded; wings 5–10 give the API more stored prices. OI, volume and greeks are not inputs.

The 09:15 call is required, because features are anchored to that minute.

### Entry call

Shortened to 3 of the 11 wings. Send all of wings 0–10.

```json
{
  "datetime": "2026-11-17 10:00:00",
  "expiry": "2026-11-17",
  "spot_close": 25369.65,
  "spot_high": 25375.3,
  "spot_low": 25369.15,
  "vix_close": 14.99,
  "wings": [
    {"wing_k": 0, "pe_strike": 25350.0, "ce_strike": 25350.0, "pe_close": 43.5, "ce_close": 65.3},
    {"wing_k": 1, "pe_strike": 25300.0, "ce_strike": 25400.0, "pe_close": 27.2, "ce_close": 40.45},
    {"wing_k": 10, "pe_strike": 24850.0, "ce_strike": 25850.0, "pe_close": 1.5, "ce_close": 0.65}
  ]
}
```

Response:

```json
{
  "ok": true,
  "datetime": "2026-11-17 10:00:00",
  "action": "enter",
  "reason": "enter",
  "wing_k": 1,
  "entry": {
    "pe_strike": 25300.0,
    "ce_strike": 25400.0,
    "entry_pe": 27.2,
    "entry_ce": 40.45
  },
  "p90": 0.833487215340728,
  "p120": 0.8789685559375516,
  "thr": 0.75
}
```

### Exit call

Same body plus `entry` on every call while the trade is open. You can replace `entry_pe` and `entry_ce` with your actual fill prices.

```json
{
  "datetime": "2026-11-17 13:00:00",
  "expiry": "2026-11-17",
  "spot_close": 25445.45,
  "spot_high": 25453.65,
  "spot_low": 25443.75,
  "vix_close": 15.47,
  "wings": [
    {"wing_k": 0, "pe_strike": 25450.0, "ce_strike": 25450.0, "pe_close": 41.25, "ce_close": 43.5},
    {"wing_k": 1, "pe_strike": 25400.0, "ce_strike": 25500.0, "pe_close": 22.35, "ce_close": 22.95},
    {"wing_k": 10, "pe_strike": 24950.0, "ce_strike": 25950.0, "pe_close": 0.95, "ce_close": 0.55}
  ],
  "entry": {"pe_strike": 25300.0, "ce_strike": 25400.0, "entry_pe": 27.2, "entry_ce": 40.45}
}
```

Response:

```json
{
  "ok": true,
  "datetime": "2026-11-17 13:00:00",
  "action": "exit",
  "reason": "path_exit",
  "entry": {
    "pe_strike": 25300.0,
    "ce_strike": 25400.0,
    "entry_pe": 27.2,
    "entry_ce": 40.45
  },
  "return_pct": -0.3491,
  "p_path": 0.055859169842181804,
  "exit_pe": 5.5,
  "exit_ce": 73.5
}
```

If the entered strikes are no longer in wings 0–10, the API fetches their current prices from Upstox. After an `exit`, stop sending `entry`.

### Responses

| `action` | `reason` | Meaning |
|----------|----------|---------|
| `no_entry` | `warmup` | Before 09:45; minute stored |
| `no_entry` | `stored` | Not an entry clock; minute stored |
| `no_entry` | `andgate_not_met` | `p120` below the week's threshold |
| `no_entry` | `picked_wing_not_allowed` | Best wing is outside the week's wing set |
| `no_entry` | `sess_break`, `roll15_break`, `sr_mins_15` | Blocked by a trend filter |
| `no_entry` | `in_cooldown_period`, `max_entries_reached` | Daily limits |
| `no_entry` | `no_exact_wings` | None of wings 0–4 were in the request |
| `enter` | `enter` | Open the trade and keep `entry` |
| `hold` | `stored` | Between 5m bars; minute stored |
| `hold` | `hold` | Stay in the trade. `exit_at` appears once a path exit is scheduled |
| `exit` | `stop_loss_5m`, `path_exit`, `hold_to_last_path` | Close the trade |

A `warning` field means a path check could not be scored; it is retried on the next 5m bar.

## Endpoints

| Method | Path | Role |
|--------|------|------|
| GET | `/health` | Loaded week, mode and session |
| GET | `/strategy/config` | Strategy settings and threshold status |
| POST | `/models/load` | Load one week's three models, threshold and wing set |
| POST | `/session/prepare` | Prepare the trading day |
| POST | `/session/reset` | Prepare and wipe the day's trades |
| GET | `/session/status` | Session state and stored minutes |
| POST | `/decide` | Store the minute and enter, hold or exit |
| POST | `/trade/force_flat` | Clear the open trade |
| GET | `/data/source` | Data mode, thresholds and schedule |
| GET | `/data/daily/status` | Scheduled jobs, next runs and last daily result |
| GET | `/train/validate` | Check the training setup |
| GET | `/train/validate_thr` | Check the threshold setup |
| POST | `/train/weekly` | Manual weekly train and fine-tune |
| GET | `/train/weekly/status` | Last weekly run |
| POST | `/finetune/weekly` | Manual threshold and wing-set fine-tune |
| GET | `/finetune/weekly/status` | Last fine-tune and a week's parameters |

## Scheduled jobs (IST)

Jobs start with the API under `python app.py` and gunicorn. One process holds the scheduler lock. Each job runs 30 minutes after the matching directional API job and waits if that job is still running.

| Job | When | What it does |
|-----|------|--------------|
| `daily_eod` | Mon–Fri **18:30** | Appends new minutes to `NIFTY_OPTION_PROCESSED_{year}`, labels every missing day in the strangle target and rebuilds `strangle_wing_winrate_120m.parquet`. Skips NSE holidays |
| `weekly_train` | Sunday **19:00** | Catches up data through Friday, trains the three models for next Monday's week, then fine-tunes that week's threshold and wing set |

Raw data is fetched and promoted at 17:30 by the separate data-fetch API (port 8103).

### Daily job

- Target folder: `data/features/v1/nifty/target_variable_strangle_pnl_90_120_hourly_1515_0930_1430`.
- A missed day is caught up on the next run. A day that already succeeded is not rerun.
- Logs: `data/api_logs/v1/nifty/strangle_sell/daily_data/` and `.../strangle_sell/eod_data/`.

```bash
python daily_data_jobs.py --step eod [--date YYYY-MM-DD] [--force]
python daily_data_jobs.py --check-calendar --date YYYY-MM-DD
python daily_data_jobs.py --status
python eod_data_jobs.py --status
```

### Weekly training and fine-tune

1. Checks that raw option, spot and VIX data cover the week just finished.
2. Catches up processed data, target, win rate and the entry and path feature files.
3. Trains any missing weeks with `training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb`.
4. Runs `weekly_finetune_job.py` for the same week and saves the threshold and wing set to `data/live_feed/v1/nifty/strangle_3model_dyn_wing0_weekly/weekly_params.parquet`.

Fine-tune runs only after training succeeds. Run records are in `data/live_feed/v1/nifty/strangle_weekly_train_runs/`.

```bash
python weekly_train_job.py --dry-run
python weekly_train_job.py
python weekly_finetune_job.py --oot-monday 2027-01-04
python train_models_backlog.py --plan-only
python validate_train_pipeline.py
python validate_thr_pipeline.py
```

`POST /train/weekly` is a dry run unless the body has `"execute_notebook": true`.

## Testing

```bash
python smoke_test.py   # against a running local API
python test_local_api_full.py --inprocess --n 5
python test_live_hybrid_day.py 2026-12-23   # against a running API, needs an expiry Upstox still lists
```

Full request and response examples are in `API_TESTING.md` (also `API_TESTING.docx` and `API_TESTING.doc`, rebuilt with `python _md_to_doc.py`).
