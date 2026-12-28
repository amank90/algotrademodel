# Directional buy API testing guide (`:8088` / live `:8101`)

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

Examples below are a live-mode replay of 2026-08-12.

## Example 1: warm-up at 09:15

The first call of the day. The minute is stored.

Input `POST /decide`:

```json
{
  "datetime": "2026-08-12 09:15:00",
  "expiry": "2026-08-25",
  "spot_close": 24441.45,
  "spot_high": 24469.8,
  "spot_low": 24439.65,
  "vix_close": 11.94,
  "wings": [
    {"side": "CE", "wing_k": 0, "strike": 24450.0, "option_close": 248.95},
    {"side": "CE", "wing_k": 1, "strike": 24500.0, "option_close": 222.65},
    {"side": "CE", "wing_k": 2, "strike": 24550.0, "option_close": 196.35},
    {"side": "CE", "wing_k": 3, "strike": 24600.0, "option_close": 171.05},
    {"side": "CE", "wing_k": 4, "strike": 24650.0, "option_close": 148.5},
    {"side": "CE", "wing_k": 5, "strike": 24700.0, "option_close": 127.5},
    {"side": "CE", "wing_k": 6, "strike": 24750.0, "option_close": 109.15},
    {"side": "CE", "wing_k": 7, "strike": 24800.0, "option_close": 92.0},
    {"side": "CE", "wing_k": 8, "strike": 24850.0, "option_close": 78.8},
    {"side": "CE", "wing_k": 9, "strike": 24900.0, "option_close": 65.85},
    {"side": "CE", "wing_k": 10, "strike": 24950.0, "option_close": 54.7},
    {"side": "PE", "wing_k": 0, "strike": 24450.0, "option_close": 170.8},
    {"side": "PE", "wing_k": 1, "strike": 24400.0, "option_close": 148.6},
    {"side": "PE", "wing_k": 2, "strike": 24350.0, "option_close": 132.8},
    {"side": "PE", "wing_k": 3, "strike": 24300.0, "option_close": 115.9},
    {"side": "PE", "wing_k": 4, "strike": 24250.0, "option_close": 101.65},
    {"side": "PE", "wing_k": 5, "strike": 24200.0, "option_close": 90.3},
    {"side": "PE", "wing_k": 6, "strike": 24150.0, "option_close": 78.35},
    {"side": "PE", "wing_k": 7, "strike": 24100.0, "option_close": 69.65},
    {"side": "PE", "wing_k": 8, "strike": 24050.0, "option_close": 60.25},
    {"side": "PE", "wing_k": 9, "strike": 24000.0, "option_close": 52.2},
    {"side": "PE", "wing_k": 10, "strike": 23950.0, "option_close": 47.0}
  ]
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 09:15:00",
  "action": "no_entry",
  "reason": "warmup"
}
```

## Example 2: first possible entry

The 09:45 signal is scored. No wing passed the entry rules.

Input `POST /decide`: the same body for `2026-08-12 09:46:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 09:46:00",
  "action": "no_entry",
  "reason": "andgate_not_met"
}
```

## Example 3: entry

The 11:05 signal passed and the trade is entered at the 11:06 price. Keep the returned `entry` object.

Input `POST /decide`:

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
    {"side": "CE", "wing_k": 2, "strike": 24400.0, "option_close": 200.9},
    {"side": "CE", "wing_k": 3, "strike": 24450.0, "option_close": 175.65},
    {"side": "CE", "wing_k": 4, "strike": 24500.0, "option_close": 152.2},
    {"side": "CE", "wing_k": 5, "strike": 24550.0, "option_close": 131.05},
    {"side": "CE", "wing_k": 6, "strike": 24600.0, "option_close": 112.1},
    {"side": "CE", "wing_k": 7, "strike": 24650.0, "option_close": 95.15},
    {"side": "CE", "wing_k": 8, "strike": 24700.0, "option_close": 80.6},
    {"side": "CE", "wing_k": 9, "strike": 24750.0, "option_close": 67.65},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 56.5},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 161.65},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 142.2},
    {"side": "PE", "wing_k": 2, "strike": 24200.0, "option_close": 125.5},
    {"side": "PE", "wing_k": 3, "strike": 24150.0, "option_close": 109.75},
    {"side": "PE", "wing_k": 4, "strike": 24100.0, "option_close": 96.0},
    {"side": "PE", "wing_k": 5, "strike": 24050.0, "option_close": 84.0},
    {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 72.6},
    {"side": "PE", "wing_k": 7, "strike": 23950.0, "option_close": 62.95},
    {"side": "PE", "wing_k": 8, "strike": 23900.0, "option_close": 54.05},
    {"side": "PE", "wing_k": 9, "strike": 23850.0, "option_close": 46.65},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 40.45}
  ]
}
```

Output (HTTP 200):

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

## Example 4: hold

Send `entry` on every call while the trade is open.

Input `POST /decide`:

```json
{
  "datetime": "2026-08-12 11:07:00",
  "expiry": "2026-08-25",
  "spot_close": 24304.35,
  "spot_high": 24310.2,
  "spot_low": 24300.1,
  "vix_close": 11.95,
  "wings": [
    {"side": "CE", "wing_k": 0, "strike": 24300.0, "option_close": 257.65},
    {"side": "CE", "wing_k": 1, "strike": 24350.0, "option_close": 227.0},
    {"side": "CE", "wing_k": 2, "strike": 24400.0, "option_close": 199.95},
    {"side": "CE", "wing_k": 3, "strike": 24450.0, "option_close": 174.65},
    {"side": "CE", "wing_k": 4, "strike": 24500.0, "option_close": 151.85},
    {"side": "CE", "wing_k": 5, "strike": 24550.0, "option_close": 130.65},
    {"side": "CE", "wing_k": 6, "strike": 24600.0, "option_close": 111.75},
    {"side": "CE", "wing_k": 7, "strike": 24650.0, "option_close": 95.65},
    {"side": "CE", "wing_k": 8, "strike": 24700.0, "option_close": 80.35},
    {"side": "CE", "wing_k": 9, "strike": 24750.0, "option_close": 67.6},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 56.25},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 163.3},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 144.75},
    {"side": "PE", "wing_k": 2, "strike": 24200.0, "option_close": 127.5},
    {"side": "PE", "wing_k": 3, "strike": 24150.0, "option_close": 111.5},
    {"side": "PE", "wing_k": 4, "strike": 24100.0, "option_close": 97.45},
    {"side": "PE", "wing_k": 5, "strike": 24050.0, "option_close": 85.15},
    {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 73.8},
    {"side": "PE", "wing_k": 7, "strike": 23950.0, "option_close": 64.7},
    {"side": "PE", "wing_k": 8, "strike": 23900.0, "option_close": 55.65},
    {"side": "PE", "wing_k": 9, "strike": 23850.0, "option_close": 48.35},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 41.6}
  ],
  "entry": {"side": "PE", "strike": 24000.0, "entry_premium": 72.6}
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 11:07:00",
  "action": "hold",
  "reason": "hold",
  "return_pct": 0.6414,
  "held_minutes": 1,
  "exit_at": "2026-08-12 11:21:00"
}
```

## Example 5: exit

Close the trade and stop sending `entry`.

Input `POST /decide`:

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
    {"side": "CE", "wing_k": 2, "strike": 24400.0, "option_close": 201.0},
    {"side": "CE", "wing_k": 3, "strike": 24450.0, "option_close": 176.6},
    {"side": "CE", "wing_k": 4, "strike": 24500.0, "option_close": 152.55},
    {"side": "CE", "wing_k": 5, "strike": 24550.0, "option_close": 131.25},
    {"side": "CE", "wing_k": 6, "strike": 24600.0, "option_close": 112.35},
    {"side": "CE", "wing_k": 7, "strike": 24650.0, "option_close": 95.8},
    {"side": "CE", "wing_k": 8, "strike": 24700.0, "option_close": 80.65},
    {"side": "CE", "wing_k": 9, "strike": 24750.0, "option_close": 67.6},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 56.3},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 158.15},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 139.6},
    {"side": "PE", "wing_k": 2, "strike": 24200.0, "option_close": 122.75},
    {"side": "PE", "wing_k": 3, "strike": 24150.0, "option_close": 105.8},
    {"side": "PE", "wing_k": 4, "strike": 24100.0, "option_close": 93.75},
    {"side": "PE", "wing_k": 5, "strike": 24050.0, "option_close": 80.2},
    {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 70.85},
    {"side": "PE", "wing_k": 7, "strike": 23950.0, "option_close": 60.5},
    {"side": "PE", "wing_k": 8, "strike": 23900.0, "option_close": 52.8},
    {"side": "PE", "wing_k": 9, "strike": 23850.0, "option_close": 44.95},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 39.8}
  ],
  "entry": {"side": "PE", "strike": 24000.0, "entry_premium": 72.6}
}
```

Output (HTTP 200):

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

## Example 6: cooldown

No new entry before `free_at`.

Input `POST /decide`: the same body for `2026-08-12 11:22:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 11:22:00",
  "action": "no_entry",
  "reason": "in_cooldown_period",
  "free_at": "2026-08-12 11:36:00"
}
```

## Example 7: second entry

The second and last entry of the day.

Input `POST /decide`: the same body for `2026-08-12 13:44:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 13:44:00",
  "action": "enter",
  "reason": "enter",
  "wing_k": 8,
  "entry": {
    "side": "PE",
    "strike": 23900.0,
    "entry_premium": 53.6
  },
  "pred": {
    "10m": 0.6487967104844106,
    "15m": 0.6924151903670216,
    "20m": 0.705765818869696,
    "30m": 0.7073201278186099
  },
  "d_spot_pct_0916": -0.4528781327486242
}
```

## Example 8: second exit

The second trade closes.

Input `POST /decide`: the same body for `2026-08-12 13:59:00` with `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 13:59:00",
  "action": "exit",
  "reason": "hold_15m",
  "entry": {
    "side": "PE",
    "strike": 23900.0,
    "entry_premium": 53.6
  },
  "return_pct": -0.4409,
  "held_minutes": 15,
  "exit_premium": 53.9
}
```

## Example 9: last entry minute

14:00 is the last possible entry. Here both entries were already used.

Input `POST /decide`: the same body for `2026-08-12 14:00:00` without `entry`.

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 14:00:00",
  "action": "no_entry",
  "reason": "max_entries_reached"
}
```

## Example 10: last call at 14:15

With no open trade, the minute is only stored. An open trade would be closed by this call.

Input `POST /decide`:

```json
{
  "datetime": "2026-08-12 14:15:00",
  "expiry": "2026-08-25",
  "spot_close": 24283.3,
  "spot_high": 24283.85,
  "spot_low": 24277.45,
  "vix_close": 11.95,
  "wings": [
    {"side": "CE", "wing_k": 0, "strike": 24300.0, "option_close": 239.7},
    {"side": "CE", "wing_k": 1, "strike": 24350.0, "option_close": 211.3},
    {"side": "CE", "wing_k": 2, "strike": 24400.0, "option_close": 185.0},
    {"side": "CE", "wing_k": 3, "strike": 24450.0, "option_close": 161.0},
    {"side": "CE", "wing_k": 4, "strike": 24500.0, "option_close": 139.45},
    {"side": "CE", "wing_k": 5, "strike": 24550.0, "option_close": 119.65},
    {"side": "CE", "wing_k": 6, "strike": 24600.0, "option_close": 101.5},
    {"side": "CE", "wing_k": 7, "strike": 24650.0, "option_close": 85.95},
    {"side": "CE", "wing_k": 8, "strike": 24700.0, "option_close": 72.05},
    {"side": "CE", "wing_k": 9, "strike": 24750.0, "option_close": 60.0},
    {"side": "CE", "wing_k": 10, "strike": 24800.0, "option_close": 50.25},
    {"side": "PE", "wing_k": 0, "strike": 24300.0, "option_close": 164.55},
    {"side": "PE", "wing_k": 1, "strike": 24250.0, "option_close": 143.85},
    {"side": "PE", "wing_k": 2, "strike": 24200.0, "option_close": 127.0},
    {"side": "PE", "wing_k": 3, "strike": 24150.0, "option_close": 109.15},
    {"side": "PE", "wing_k": 4, "strike": 24100.0, "option_close": 96.6},
    {"side": "PE", "wing_k": 5, "strike": 24050.0, "option_close": 83.0},
    {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 71.5},
    {"side": "PE", "wing_k": 7, "strike": 23950.0, "option_close": 61.55},
    {"side": "PE", "wing_k": 8, "strike": 23900.0, "option_close": 53.4},
    {"side": "PE", "wing_k": 10, "strike": 23800.0, "option_close": 39.95}
  ]
}
```

Output (HTTP 200):

```json
{
  "ok": true,
  "datetime": "2026-08-12 14:15:00",
  "action": "no_entry",
  "reason": "stored"
}
```

## Errors

### `/decide` before `/models/load`

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "POST /models/load is mandatory first — send {\"model_upload\": true, \"week\": \"YYYY-MM-DD\"} (or year/month/week / asof) before /session/prepare or /decide"
}
```

### `/decide` before `/session/prepare`

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "POST /session/prepare is mandatory before /decide — send {\"trade_date\": \"YYYY-MM-DD\", \"expiry\": \"YYYY-MM-DD\"} first"
}
```

### `/decide` outside 09:15–14:15

Output (HTTP 400):

```json
{
  "ok": false,
  "error": "datetime 14:16 outside 09:15-14:15"
}
```

## Responses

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

## Scheduled jobs (IST)

| Job | When | What it does |
|-----|------|--------------|
| `daily_eod` | Mon–Fri **18:00** | Updates processed options and labels missing days in the target. Skips NSE holidays |
| `weekly_train` | Sunday **18:30** | Trains next Monday's models |

Check them with `GET /data/daily/status` and `GET /train/weekly/status`. Details are in `README.md`.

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

Rebuild the Word copies with `python _md_to_doc.py`.
