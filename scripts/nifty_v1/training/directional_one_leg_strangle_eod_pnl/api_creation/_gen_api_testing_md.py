"""Generate API_TESTING.md with full verified JSON bodies."""
from __future__ import annotations

import json
from pathlib import Path

root = Path(__file__).resolve().parent


def jload(name: str):
    return json.loads((root / name).read_text(encoding="utf-8"))


def jdump(obj) -> str:
    return json.dumps(obj, indent=2)


enter1 = jload("_postman_real_enter.json")
enter2 = jload("_postman_real_enter2.json")
third = jload("_postman_third_entry_fail.json")
tp_enter = jload("_postman_positive_tp_entry.json")
tp_exit = jload("_postman_positive_tp_exit.json")
hold = jload("_postman_hold.json")
cooldown = jload("_postman_cooldown_entry.json")
hold_enter = jload("_postman_positive_hold_entry.json")
hold_exit = jload("_postman_positive_hold_exit.json")

exit1 = {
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
        "entry_i": 1,
    },
    "wings": [
        {"side": "PE", "wing_k": 6, "strike": 24000.0, "option_close": 70.85}
    ],
}
exit2 = {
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
        "entry_i": 2,
    },
    "wings": [
        {"side": "PE", "wing_k": 8, "strike": 23900.0, "option_close": 53.9}
    ],
}

edge_outside = dict(enter1)
edge_outside["datetime"] = "2026-08-12 14:05:00"

edge_missing_wings = {
    "mode": "entry",
    "use_joined_features": True,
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
            "volume": 1,
        }
    ],
}

edge_no_oi = {
    "mode": "entry",
    "use_joined_features": True,
    "datetime": "2026-08-12 11:05:00",
    "expiry": "2026-08-25",
    "spot_close": 24296.75,
    "spot_high": 24296.75,
    "spot_low": 24296.75,
    "vix_close": 11.9,
    "wings": [
        {
            "side": side,
            "wing_k": wk,
            "strike": (24300.0 + wk * 50) if side == "CE" else (24300.0 - wk * 50),
            "option_close": 100.0,
            # intentionally missing oi/volume (and no client greeks)
        }
        for side in ("CE", "PE")
        for wk in range(0, 11)
    ],
}

edge_exit_no_details = {
    "mode": "exit",
    "datetime": "2026-08-19 10:10:00",
    "expiry": "2026-09-01",
    "spot_close": 24093.65,
    "vix_close": 11.49,
    "wings": [
        {"side": "PE", "wing_k": 10, "strike": 23600.0, "option_close": 31.75}
    ],
}

edge_wrong_week_prepare = {"trade_date": "2026-09-01", "expiry": "2026-09-08"}

(root / "_postman_scenario_a_exit1.json").write_text(jdump(exit1), encoding="utf-8")
(root / "_postman_scenario_a_exit2.json").write_text(jdump(exit2), encoding="utf-8")
(root / "_postman_edge_outside_window.json").write_text(jdump(edge_outside), encoding="utf-8")
(root / "_postman_edge_missing_wings.json").write_text(
    jdump(edge_missing_wings), encoding="utf-8"
)
(root / "_postman_edge_missing_oi_volume.json").write_text(jdump(edge_no_oi), encoding="utf-8")
(root / "_postman_edge_exit_no_entry_details.json").write_text(
    jdump(edge_exit_no_details), encoding="utf-8"
)

outputs = {}
_out_fp = root / "_api_scenario_outputs.json"
if _out_fp.is_file():
    outputs = json.loads(_out_fp.read_text(encoding="utf-8"))

_sc = outputs.get("scenarios") or {}
_a = _sc.get("A") or {}
_b = _sc.get("B") or {}
_c = _sc.get("C") or {}
_d = _sc.get("D") or {}
out_a1 = (_a.get("A1_enter") or {}).get("result")
out_a2 = (_a.get("A2_exit") or {}).get("result")
out_a3 = (_a.get("A3_enter") or {}).get("result")
out_a4 = (_a.get("A4_exit") or {}).get("result")
out_a5 = (_a.get("A5_third") or {}).get("result")
out_b1 = (_b.get("B1_enter") or {}).get("result")
out_b2 = (_b.get("B2_hold") or {}).get("result")
out_b3 = (_b.get("B3_tp_exit") or {}).get("result")
out_c1 = (_c.get("C1_cooldown_entry") or {}).get("result")
out_parity = outputs.get("parity") or []
out_parity_aug19 = outputs.get("parity_aligned_aug19") or {}
out_parity_note = ((outputs.get("parity_aug19_note") or {}).get("explanation") or "")

more_parity = {}
_more_fp = root / "_parity_more_examples.json"
if _more_fp.is_file():
    more_parity = json.loads(_more_fp.read_text(encoding="utf-8"))

multi_parity = {}
_multi_fp = root / "_parity_multi_date_results.json"
if _multi_fp.is_file():
    multi_parity = json.loads(_multi_fp.read_text(encoding="utf-8"))


def _fmt_multi_table(mp: dict) -> str:
    lines = [
        "| Date | Signal | BT side/wing/strike | API action | p15 BT / API | prem BT (fill) / API (signal) | Match |",
        "|------|--------|---------------------|------------|--------------|-------------------------------|-------|",
    ]
    for r in mp.get("results") or []:
        if not r.get("enter_match") and r.get("stage"):
            lines.append(
                f"| {r.get('trade_date')} | - | - | FAIL ({r.get('stage')}) | - | - | NO |"
            )
            continue
        bt = r.get("bt") or {}
        api = r.get("api") or {}
        pred = api.get("pred") or {}
        p15a = pred.get("15m")
        wing = f"{bt.get('side')}/{bt.get('wing_k')}/{int(bt.get('strike', 0))}"
        p15 = f"{float(bt.get('pred_p_15m', 0)):.4f} / {float(p15a):.4f}" if p15a is not None else "-"
        prem = f"{bt.get('entry_premium')} / {api.get('entry_premium')}"
        ok = "OK" if r.get("enter_match") and r.get("pred_p_15m_match") else "NO"
        lines.append(
            f"| {r.get('trade_date')} | {r.get('signal_bar')} | {wing} | "
            f"{api.get('action')} {api.get('side')}:{api.get('wing_k')} | {p15} | {prem} | {ok} |"
        )
    header = (
        f"Flask test-client parity (`_parity_multi_date_results.json`, regen: "
        f"`python _parity_multi_date.py`): "
        f"**{mp.get('enter_match')}/{mp.get('n')}** enter side·wing·strike, "
        f"**{mp.get('pred_p_15m_match')}/{mp.get('n')}** `pred_p_15m`."
    )
    return header + "\n\n" + "\n".join(lines)


multi_parity_md = (
    _fmt_multi_table(multi_parity)
    if multi_parity
    else "_Run `python _parity_multi_date.py` to generate._"
)


def _fmt_more_table(mp: dict) -> str:
    lines = [
        "| Date | i | BT signal | BT side/wing/strike | API match wing | preds | exit_reason BT -> API | fill_return~BT |",
        "|------|---|-----------|---------------------|----------------|-------|-----------------------|----------------|",
    ]
    for e in mp.get("examples") or []:
        if not e.get("ok"):
            err = str(e.get("error") or "")[:60].replace("|", "/")
            lines.append(
                f"| {e.get('trade_date')} | {e.get('entry_i')} | {e.get('signal_bar','')} | - | FAIL | - | {err} | - |"
            )
            continue
        bt = e["backtest"]
        api = e["api"]
        wing = f"{bt['side']}/{int(bt['wing_k'])}/{int(bt['strike'])}"
        lines.append(
            "| {date} | {i} | {sig} | {wing} | {mw} | {mp} | {er} | {fr} |".format(
                date=e["trade_date"],
                i=e["entry_i"],
                sig=bt["signal_bar"],
                wing=wing,
                mw="YES" if e.get("match_side_wing_strike") else "NO",
                mp="YES" if e.get("match_preds") else "NO",
                er=f"{bt.get('exit_reason')} -> {api.get('exit_reason')}",
                fr="YES" if (e.get("lag1_check") or {}).get("fill_return_matches_bt") else "NO",
            )
        )
    summ = mp.get("n_compared"), mp.get("n_match_side_wing_strike"), mp.get("n_match_preds"), mp.get("n_match_exit_reason")
    header = (
        f"Extended live run (`_parity_more_examples.json`): "
        f"compared={summ[0]}, wing_match={summ[1]}, pred_match={summ[2]}, exit_reason_match={summ[3]}."
    )
    return header + "\n\n" + "\n".join(lines)

more_parity_md = _fmt_more_table(more_parity) if more_parity else "_Run `python _parity_more_examples.py` to generate._"

md = f"""# API testing guide - AND-gate live Flask (`:8088` / live `:8101`)

Verified against strategy lock  
`backtest_andgate_..._tuned_dsp005_tp6_rev005_max2_cd15`  
(**max 2 entries/day | 15m re-entry cooldown | TP +6% | hold 15m | rev 0.05%**).

**Live VM:** `http://34.93.14.93:8101`  
**Local Flask:** `http://127.0.0.1:8088`  
Base URL for the captured examples below: `http://127.0.0.1:8088` (same paths on the live VM).  
All `/decide` bodies below are **full JSON** (22 wings where required). Matching fixtures also live next to this file as `_postman_*.json`.  
Each step shows **Input** then the captured live **Output** immediately below (from `_api_scenario_outputs.json`).

### Wing wire format (raw options — no client greeks)

Entry / feed wings must look like the raw option tape (price + OI + volume). **Do not pass IV/delta/vega/gamma** — the API strips any client greeks and fills them from:

- **`historical`:** `NIFTY_OPTION_PROCESSED_*` at that minute (fallback: Black–Scholes compute)
- **`live_hybrid`:** Black–Scholes compute on the fly from `spot_close` + `option_close`

Required per wing: `side`, `wing_k`, `strike` (or `StrikePrice`), `option_close` (or `Close`), `oi` / `OpenInterest`, `volume` / `Volume`.  
Canonical full entry body: `_postman_real_enter.json` (CE+PE `wing_k` 0..10 = **22 wings**).

---

## 0) Start server

```bash
cd api_creation
python app.py                 # local http://127.0.0.1:8088
# live VM: http://34.93.14.93:8101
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
{{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}}
```

**Live same-day:**

```http
POST /models/load
```

```json
{{
  "model_upload": true,
  "prediction_data_mode": "live_hybrid",
  "week": "2026-08-10"
}}
```

Then: `/session/prepare` → `/feed/minute` every minute → `/decide` (no `use_joined_features`).  
Status: `GET /health`, `GET /data/source`, and the `/models/load` response field `prediction_data_mode`.

---

## Minute store (`POST /feed/minute`)

Call **every minute** to archive live market data (no model / no decide).

### Where it is stored

1. **On disk (persistent):**  
   `data/live_feed/v1/nifty/one_leg_andgate_minute/{{trade_date}}.jsonl`  
   Example: `.../one_leg_andgate_minute/2026-08-19.jsonl`  
   One JSON object per line (append). Config: `MINUTE_FEED_DIR` in `config.py`.
2. **In RAM:** `MINUTE_STORE.by_ts` for the active trade date (for `GET /feed/minute` / `/feed/status`).
3. **Also mirrored** into `DayCache`. If `/session/prepare` was done for that day, optionally updates `STATE` rings (`update_session`, default true).

### Input example (`POST /feed/minute`)

Full 22-wing body: `_postman_feed_minute.json`.

```json
{{
  "datetime": "2026-08-19 10:05:00",
  "expiry": "2026-09-01",
  "spot_close": 24096.3,
  "spot_high": 24096.3,
  "spot_low": 24096.3,
  "vix_close": 11.49,
  "update_session": true,
  "wings": [ "/* CE/PE wing_k 0..10 with oi+volume — see _postman_feed_minute.json */" ]
}}
```

### Output example (live)

```json
{{
  "ok": true,
  "stored": true,
  "datetime": "2026-08-19 10:05:00",
  "trade_date": "2026-08-19",
  "expiry": "2026-09-01",
  "n_wings": 22,
  "path": ".../data/live_feed/v1/nifty/one_leg_andgate_minute/2026-08-19.jsonl",
  "n_minutes_in_memory": 1,
  "session_note": "session_not_prepared_skip_STATE",
  "feed": {{
    "trade_date": "2026-08-19",
    "n_minutes_in_memory": 1,
    "store_dir": ".../data/live_feed/v1/nifty/one_leg_andgate_minute",
    "day_file": ".../2026-08-19.jsonl"
  }}
}}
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
{{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}}
```

```http
POST /session/reset
```

```json
{{
  "trade_date": "2026-08-12",
  "expiry": "2026-08-25"
}}
```

### A1 - entry #1 (full)

```http
POST /decide
```

**Input**

```json
{jdump(enter1)}
```

**Output** (`result` from live run)

```json
{jdump(out_a1)}
```

### A2 - exit #1 (full)

```http
POST /decide
```

**Input**

```json
{jdump(exit1)}
```

**Output** (`result` from live run)

```json
{jdump(out_a2)}
```

### A3 - entry #2 (full)

```http
POST /decide
```

**Input**

```json
{jdump(enter2)}
```

**Output** (`result` from live run)

```json
{jdump(out_a3)}
```

### A4 - exit #2 (full)

```http
POST /decide
```

**Input**

```json
{jdump(exit2)}
```

**Output** (`result` from live run)

```json
{jdump(out_a4)}
```

### A5 - entry #3 blocked (full)

```http
POST /decide
```

**Input**

```json
{jdump(third)}
```

**Output** (`result` from live run)

```json
{jdump(out_a5)}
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
{{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-17"
}}
```

```http
POST /session/reset
```

```json
{{
  "trade_date": "2026-08-19",
  "expiry": "2026-09-01"
}}
```

### B1 - entry (full)

```http
POST /decide
```

**Input**

```json
{jdump(tp_enter)}
```

**Output** (`result` from live run)

```json
{jdump(out_b1)}
```

### B2 - hold (optional, full)

```http
POST /decide
```

**Input**

```json
{jdump(hold)}
```

**Output** (`result` from live run)

```json
{jdump(out_b2)}
```

### B3 - take-profit exit (full)

```http
POST /decide
```

**Input**

```json
{jdump(tp_exit)}
```

**Output** (`result` from live run)

```json
{jdump(out_b3)}
```

Fixture files: `_postman_positive_tp_entry.json`, `_postman_hold.json`, `_postman_positive_tp_exit.json`.

### B-alt - positive `hold_15m` exit (week of Scenario A)

Setup = **A0**. Then entry + exit below (~**+1.86%**).

#### B-alt entry (full)

```http
POST /decide
```

```json
{jdump(hold_enter)}
```

#### B-alt exit (full)

```http
POST /decide
```

```json
{jdump(hold_exit)}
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
{jdump(cooldown)}
```

**Output** (`result` from live run)

```json
{jdump(out_c1)}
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
{{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}}
```

```http
POST /session/prepare
```

**Input**

```json
{jdump(edge_wrong_week_prepare)}
```

**Output** (live run)

```json
{jdump(_d.get('D2_wrong_week'))}
```

### D3 - outside feed / entry window (full entry shape)

Requires A0 first (same day prepared).

```http
POST /decide
```

**Input**

```json
{jdump(edge_outside)}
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
{jdump(edge_missing_wings)}
```

**Output** (live run)

```json
{jdump(_d.get('D4_missing_wings'))}
```

Fixture: `_postman_edge_missing_wings.json`.

### D5 - full 22 wings but missing `oi` / `volume`

Requires A0.

```http
POST /decide
```

**Input**

```json
{jdump(edge_no_oi)}
```

**Output** (live run)

```json
{jdump(_d.get('D5_missing_oi'))}
```

Fixture: `_postman_edge_missing_oi_volume.json`.

### D6 - exit without `entry_details`

Requires B0 (models + session for that day) or any prepared session.

```http
POST /decide
```

**Input**

```json
{jdump(edge_exit_no_details)}
```

**Output** (live run)

```json
{jdump(_d.get('D6_exit_no_details'))}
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
{{
  "model_upload": true,
  "prediction_data_mode": "historical",
  "week": "2026-08-10"
}}
```

```http
POST /session/reset
```

```json
{{
  "trade_date": "2026-08-12",
  "expiry": "2026-08-25"
}}
```

```http
POST /decide
```

**Input**

```json
{jdump(third)}
```

**Output** (live run)

```json
{jdump(_d.get('D8_andgate'))}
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

{multi_parity_md}

### Extended examples (more days / exits)

{more_parity_md}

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
{jdump(out_parity)}
```

### 2026-08-19 - aligned signal 09:49

```json
{jdump(out_parity_aug19)}
```

Scenario B (enter @ 10:05 then TP) is a **mechanics demo**, not the BT day path:

```text
{out_parity_note}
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
"""

out = root / "API_TESTING.md"
out.write_text(md, encoding="utf-8")
print("wrote", out, "chars", len(md))
