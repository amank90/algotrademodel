# Strangle API testing guide (`:8089` / live `:8102`)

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

Examples below are a live-mode replay of 2026-11-17.

## Example 1: warm-up at 09:15

The first call of the day. The minute is stored.

Input `POST /decide`:

```json
{
  "datetime": "2026-11-17 09:15:00",
  "expiry": "2026-11-17",
  "spot_close": 25323.1,
  "spot_high": 25329.5,
  "spot_low": 25267.3,
  "vix_close": 15.33,
  "wings": [
    {"wing_k": 0, "pe_strike": 25300.0, "ce_strike": 25300.0, "pe_close": 57.75, "ce_close": 84.8},
    {"wing_k": 1, "pe_strike": 25250.0, "ce_strike": 25350.0, "pe_close": 38.1, "ce_close": 59.15},
    {"wing_k": 2, "pe_strike": 25200.0, "ce_strike": 25400.0, "pe_close": 25.0, "ce_close": 39.85},
    {"wing_k": 3, "pe_strike": 25150.0, "ce_strike": 25450.0, "pe_close": 16.45, "ce_close": 24.3},
    {"wing_k": 4, "pe_strike": 25100.0, "ce_strike": 25500.0, "pe_close": 10.1, "ce_close": 16.0},
    {"wing_k": 5, "pe_strike": 25050.0, "ce_strike": 25550.0, "pe_close": 6.75, "ce_close": 9.6},
    {"wing_k": 6, "pe_strike": 25000.0, "ce_strike": 25600.0, "pe_close": 4.55, "ce_close": 4.95},
    {"wing_k": 7, "pe_strike": 24950.0, "ce_strike": 25650.0, "pe_close": 3.25, "ce_close": 3.5},
    {"wing_k": 8, "pe_strike": 24900.0, "ce_strike": 25700.0, "pe_close": 2.45, "ce_close": 2.45},
    {"wing_k": 9, "pe_strike": 24850.0, "ce_strike": 25750.0, "pe_close": 1.85, "ce_close": 1.95},
    {"wing_k": 10, "pe_strike": 24800.0, "ce_strike": 25800.0, "pe_close": 1.65, "ce_close": 1.6}
  ]
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 09:15:00",
  "action": "no_entry",
  "reason": "warmup"
}
```

## Example 2: entry clock with no trade

The models scored the wings, but a trend filter blocked the entry.

Input `POST /decide`: the same body for `2026-11-17 09:45:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 09:45:00",
  "action": "no_entry",
  "reason": "sess_break",
  "wing_k": 1,
  "p90": 0.8231205608161233,
  "p120": 0.852348728063262,
  "thr": 0.75
}
```

## Example 3: between entry clocks

Only 15-minute clocks can open a trade.

Input `POST /decide`: the same body for `2026-11-17 09:46:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 09:46:00",
  "action": "no_entry",
  "reason": "stored"
}
```

## Example 4: entry

Keep the returned `entry` object.

Input `POST /decide`:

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
    {"wing_k": 2, "pe_strike": 25250.0, "ce_strike": 25450.0, "pe_close": 16.4, "ce_close": 23.45},
    {"wing_k": 3, "pe_strike": 25200.0, "ce_strike": 25500.0, "pe_close": 10.25, "ce_close": 13.15},
    {"wing_k": 4, "pe_strike": 25150.0, "ce_strike": 25550.0, "pe_close": 6.25, "ce_close": 6.65},
    {"wing_k": 5, "pe_strike": 25100.0, "ce_strike": 25600.0, "pe_close": 4.3, "ce_close": 3.45},
    {"wing_k": 6, "pe_strike": 25050.0, "ce_strike": 25650.0, "pe_close": 3.1, "ce_close": 1.95},
    {"wing_k": 7, "pe_strike": 25000.0, "ce_strike": 25700.0, "pe_close": 2.4, "ce_close": 1.2},
    {"wing_k": 8, "pe_strike": 24950.0, "ce_strike": 25750.0, "pe_close": 1.9, "ce_close": 0.85},
    {"wing_k": 9, "pe_strike": 24900.0, "ce_strike": 25800.0, "pe_close": 1.65, "ce_close": 0.75},
    {"wing_k": 10, "pe_strike": 24850.0, "ce_strike": 25850.0, "pe_close": 1.5, "ce_close": 0.65}
  ]
}
```

Output (HTTP 200):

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

## Example 5: hold between 5m bars

Send `entry` on every call while the trade is open.

Input `POST /decide`:

```json
{
  "datetime": "2026-11-17 10:01:00",
  "expiry": "2026-11-17",
  "spot_close": 25367.1,
  "spot_high": 25371.75,
  "spot_low": 25363.55,
  "vix_close": 15.02,
  "wings": [
    {"wing_k": 0, "pe_strike": 25350.0, "ce_strike": 25350.0, "pe_close": 42.55, "ce_close": 67.2},
    {"wing_k": 1, "pe_strike": 25300.0, "ce_strike": 25400.0, "pe_close": 26.3, "ce_close": 41.7},
    {"wing_k": 2, "pe_strike": 25250.0, "ce_strike": 25450.0, "pe_close": 15.85, "ce_close": 24.0},
    {"wing_k": 3, "pe_strike": 25200.0, "ce_strike": 25500.0, "pe_close": 10.1, "ce_close": 13.2},
    {"wing_k": 4, "pe_strike": 25150.0, "ce_strike": 25550.0, "pe_close": 6.2, "ce_close": 6.6},
    {"wing_k": 5, "pe_strike": 25100.0, "ce_strike": 25600.0, "pe_close": 4.3, "ce_close": 3.45},
    {"wing_k": 6, "pe_strike": 25050.0, "ce_strike": 25650.0, "pe_close": 3.1, "ce_close": 1.9},
    {"wing_k": 7, "pe_strike": 25000.0, "ce_strike": 25700.0, "pe_close": 2.45, "ce_close": 1.25},
    {"wing_k": 8, "pe_strike": 24950.0, "ce_strike": 25750.0, "pe_close": 2.0, "ce_close": 0.85},
    {"wing_k": 9, "pe_strike": 24900.0, "ce_strike": 25800.0, "pe_close": 1.7, "ce_close": 0.7},
    {"wing_k": 10, "pe_strike": 24850.0, "ce_strike": 25850.0, "pe_close": 1.5, "ce_close": 0.6}
  ],
  "entry": {"pe_strike": 25300.0, "ce_strike": 25400.0, "entry_pe": 27.2, "entry_ce": 40.45}
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 10:01:00",
  "action": "hold",
  "reason": "stored"
}
```

## Example 6: hold on a 5m bar

The stop loss is checked and `return_pct` is reported.

Input `POST /decide`: the same body for `2026-11-17 10:05:00` with `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 10:05:00",
  "action": "hold",
  "reason": "hold",
  "return_pct": -0.0152
}
```

## Example 7: path check

`p_path` is below 0.45, so an exit is scheduled for `exit_at`.

Input `POST /decide`: the same body for `2026-11-17 12:00:00` with `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 12:00:00",
  "action": "hold",
  "reason": "hold",
  "return_pct": -1.7282,
  "p_path": 0.055859169842181804,
  "exit_at": "2026-11-17 13:00:00"
}
```

## Example 8: exit

Close the trade and stop sending `entry`.

Input `POST /decide`:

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
    {"wing_k": 2, "pe_strike": 25350.0, "ce_strike": 25550.0, "pe_close": 11.1, "ce_close": 10.5},
    {"wing_k": 3, "pe_strike": 25300.0, "ce_strike": 25600.0, "pe_close": 5.5, "ce_close": 4.65},
    {"wing_k": 4, "pe_strike": 25250.0, "ce_strike": 25650.0, "pe_close": 2.85, "ce_close": 2.1},
    {"wing_k": 5, "pe_strike": 25200.0, "ce_strike": 25700.0, "pe_close": 1.95, "ce_close": 1.3},
    {"wing_k": 6, "pe_strike": 25150.0, "ce_strike": 25750.0, "pe_close": 1.4, "ce_close": 0.9},
    {"wing_k": 7, "pe_strike": 25100.0, "ce_strike": 25800.0, "pe_close": 1.2, "ce_close": 0.8},
    {"wing_k": 8, "pe_strike": 25050.0, "ce_strike": 25850.0, "pe_close": 1.1, "ce_close": 0.65},
    {"wing_k": 9, "pe_strike": 25000.0, "ce_strike": 25900.0, "pe_close": 1.0, "ce_close": 0.55},
    {"wing_k": 10, "pe_strike": 24950.0, "ce_strike": 25950.0, "pe_close": 0.95, "ce_close": 0.55}
  ],
  "entry": {"pe_strike": 25300.0, "ce_strike": 25400.0, "entry_pe": 27.2, "entry_ce": 40.45}
}
```

Output (HTTP 200):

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

## Example 9: second entry

The 15-minute cooldown has passed and 13:15 is the last entry clock.

Input `POST /decide`: the same body for `2026-11-17 13:15:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 13:15:00",
  "action": "enter",
  "reason": "enter",
  "wing_k": 1,
  "entry": {
    "pe_strike": 25350.0,
    "ce_strike": 25450.0,
    "entry_pe": 20.25,
    "entry_ce": 18.3
  },
  "p90": 0.7993381385544637,
  "p120": 0.881314997068374,
  "thr": 0.75
}
```

## Example 10: last call at 15:15

Any trade still open is closed on this call.

Input `POST /decide`:

```json
{
  "datetime": "2026-11-17 15:15:00",
  "expiry": "2026-11-17",
  "spot_close": 25413.0,
  "spot_high": 25413.0,
  "spot_low": 25413.0,
  "vix_close": 15.54,
  "wings": [
    {"wing_k": 0, "pe_strike": 25400.0, "ce_strike": 25400.0, "pe_close": 7.75, "ce_close": 44.0},
    {"wing_k": 1, "pe_strike": 25350.0, "ce_strike": 25450.0, "pe_close": 1.35, "ce_close": 15.45},
    {"wing_k": 2, "pe_strike": 25300.0, "ce_strike": 25500.0, "pe_close": 0.6, "ce_close": 3.9},
    {"wing_k": 3, "pe_strike": 25250.0, "ce_strike": 25550.0, "pe_close": 0.5, "ce_close": 1.2},
    {"wing_k": 4, "pe_strike": 25200.0, "ce_strike": 25600.0, "pe_close": 0.35, "ce_close": 0.6},
    {"wing_k": 5, "pe_strike": 25150.0, "ce_strike": 25650.0, "pe_close": 0.25, "ce_close": 0.35},
    {"wing_k": 6, "pe_strike": 25100.0, "ce_strike": 25700.0, "pe_close": 0.2, "ce_close": 0.2},
    {"wing_k": 7, "pe_strike": 25050.0, "ce_strike": 25750.0, "pe_close": 0.15, "ce_close": 0.2},
    {"wing_k": 8, "pe_strike": 25000.0, "ce_strike": 25800.0, "pe_close": 0.15, "ce_close": 0.15},
    {"wing_k": 9, "pe_strike": 24950.0, "ce_strike": 25850.0, "pe_close": 0.15, "ce_close": 0.15},
    {"wing_k": 10, "pe_strike": 24900.0, "ce_strike": 25900.0, "pe_close": 0.1, "ce_close": 0.15}
  ],
  "entry": {"pe_strike": 25350.0, "ce_strike": 25450.0, "entry_pe": 20.25, "entry_ce": 18.3}
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-11-17 15:15:00",
  "action": "exit",
  "reason": "path_exit",
  "entry": {
    "pe_strike": 25350.0,
    "ce_strike": 25450.0,
    "entry_pe": 20.25,
    "entry_ce": 18.3
  },
  "return_pct": 0.6203,
  "p_path": 0.42312345828781245,
  "exit_pe": 1.35,
  "exit_ce": 15.45
}
```

## Errors

### `/decide` before `/models/load`

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "POST /models/load with {\"model_upload\": true} first"
}
```

### `/decide` before `/session/prepare`

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "POST /session/prepare is mandatory before /decide"
}
```

### `/decide` outside 09:15–15:15

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "datetime 15:16 outside 09:15-15:15"
}
```

### 09:15 minute missing

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "spot@09:15 missing: call /decide every minute from 09:15"
}
```

## Responses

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

Rebuild the Word copies with `python _md_to_doc.py`.
