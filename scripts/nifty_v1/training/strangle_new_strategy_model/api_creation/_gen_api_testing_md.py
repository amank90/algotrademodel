"""Regenerate API_TESTING.md from _api_scenario_outputs.json (Input + Output)."""
from __future__ import annotations

import json
from pathlib import Path

root = Path(__file__).resolve().parent
cap = json.loads((root / "_api_scenario_outputs.json").read_text(encoding="utf-8"))


def dumps(obj) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False)


def section(title: str, key: str, blurb: str = "") -> str:
    c = cap[key]
    lines = [f"## {title}", ""]
    if blurb:
        lines += [blurb, ""]
    lines += [f"```http", f"{c['method']} {c['path']}", "```", ""]
    if c.get("input") is not None:
        lines += ["### Input", "", "```json", dumps(c["input"]), "```", ""]
    else:
        lines += ["### Input", "", "_none (GET)_", ""]
    lines += [
        f"### Output (live, HTTP {c['http']})",
        "",
        "```json",
        dumps(c["output"]),
        "```",
        "",
        "---",
        "",
    ]
    return "\n".join(lines)


parts = [
    """# API testing guide — short-strangle week60 + 5m SL (`:8089` / live `:8102`)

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
Do not re-call `/session/prepare` mid-scenario unless you want a clean day (`/session/reset` or `reset_entries: true`).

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

`/session/prepare` and `/session/reset` warm that day’s rows from  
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

""",
    section(
        "1) Load models + thr",
        "models_load",
        "Loads entry120 + path LightGBM for the OOT Monday and returns `thr_applied` for that week.",
    ),
    section(
        "2) Prepare session (warms path scores)",
        "session_prepare",
        "`/session/reset` = prepare with entries wipe. Also warms that day’s scored path `p_path` rows "
        "(`path_scores_warmed` in output). `trade_date` must sit in the loaded week Mon–Fri.",
    ),
    section(
        "3) Enter (wings 1–4)",
        "decide_enter",
        "Send **all** locked wings `{1,2,3,4}` as raw legs only (no `p120` / trend filters — API fills). "
        "`prefer_lower_wing` picks lowest wing among those that pass thr + filters. "
        "Canonical raw fixture: `_postman_raw_enter.json`.",
    ),
    section(
        "4) Hold (open trade, path not due yet)",
        "decide_hold",
        "Same premiums ≈ entry → capital return near 0; path checkpoint not due yet → `hold`.",
    ),
    section(
        "5) Stop loss 5m",
        "decide_stop_loss",
        "Exit premiums ~170/170 with entry ~100/100 → return ≈ −4.12% &lt; −4 → `stop_loss_5m`. Sets 15m cooldown. `path_model.path_action=skipped_sl`.",
    ),
    section(
        "6) Cooldown block",
        "decide_cooldown",
        "Re-entry before `free_at` → `in_cooldown_period`.",
    ),
    section(
        "7) Max entries (3rd blocked)",
        "decide_max_entries",
        "After 2 entries that day → `max_entries_reached`.",
    ),
    section(
        "8) Path before first kick",
        "decide_path_before",
        "Exit @ 10:30 after 10:00 entry → path not due. `path_action=skipped_not_due`, `called=false`, next pred `12:00`.",
    ),
    section(
        "9) Path hold (auto `p_path`, no body field)",
        "decide_path_hold",
        "Entry @ 10:00 → path pred @ 12:00. **Do not send `p_path`.** "
        "API uses scored book warmed at prepare (`source=scored_book`, ~0.555 ≥ 0.45) → `path_action=hold`.",
    ),
    section(
        "10) Enter 09:45 (setup for path latch)",
        "decide_enter_0945_for_path_latch",
        "Reset + enter @ 09:45 so first path pred is **11:45** (scored latch day).",
    ),
    section(
        "11) Path soft-exit latch (auto `p_path`)",
        "decide_path_latch",
        "Exit @ 11:45 **without** `p_path`. Scored book ~0.239 &lt; 0.45 → `path_action=latch_exit`, "
        "`source=scored_book`; decide `action=hold` until soft exit 12:45.",
    ),
    section(
        "12) Path exit (soft-exit time)",
        "decide_path_exit",
        "At/after latched exit time → `action=exit`, `exit_reason=path_exit`, `path_action=exit`. Still no `p_path` required.",
    ),
    section(
        "13) Exit off 5m grid → 400",
        "decide_exit_off_5m",
        "`10:07` is between 5m bars → HTTP 400 (exit/SL/path only on 5m).",
    ),
    section(
        "14) Feed minute",
        "feed_minute",
        "Archives JSONL + live day parquet; warms session rings if prepared.",
    ),
    section(
        "15) Scored-book entry",
        "decide_scored_book",
        "`use_scored_book: true` still **requires** `pe_close` + `ce_close` on the request.",
    ),
    section(
        "16) Train validate",
        "train_validate",
        "Entry+path layout + nested week60 thr checks (no retrain).",
    ),
    section(
        "17) Weekly train dry-run",
        "train_weekly_dry",
        "Patches rolling-train notebook for OOT Monday; `execute_notebook: true` would retrain.",
    ),
    """## Thr fine-tune (weekly) + EOD thr calibration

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
""",
]

(root / "API_TESTING.md").write_text("".join(parts), encoding="utf-8")
print("wrote API_TESTING.md")
