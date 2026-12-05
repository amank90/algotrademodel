"""Capture live Input/Output pairs for API_TESTING.md."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8089"
WEEK, TD, EXPIRY = "2026-08-10", "2026-08-12", "2026-08-25"
out: dict[str, Any] = {}


def post(path: str, body: dict | None = None) -> tuple[int, dict, dict | None]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read().decode()), body
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode())
        except Exception:
            payload = {"error": str(e)}
        return e.code, payload, body


def get(path: str) -> tuple[int, dict]:
    with urllib.request.urlopen(base + path, timeout=60) as r:
        return r.status, json.loads(r.read().decode())


def save(name: str, method: str, path: str, code: int, body: dict | None, resp: dict) -> None:
    # strip bulky nested tails for readability where needed
    clean = json.loads(json.dumps(resp, default=str))
    if isinstance(clean.get("available_weeks_tail"), list):
        clean["available_weeks_tail"] = clean["available_weeks_tail"][-3:]
    if isinstance(clean.get("checks"), list) and len(clean["checks"]) > 3:
        clean = {
            "ok": clean.get("ok"),
            "n_pass": clean.get("n_pass"),
            "n_fail": clean.get("n_fail"),
            "sample_week": clean.get("sample_week"),
            "summary_or_thr": clean.get("summary") or (clean.get("thr") or {}).get("summary"),
            "failed": [c.get("id") for c in clean.get("checks", []) if not c.get("ok")],
            "note": "full checks omitted in capture; call endpoint for complete payload",
        }
    out[name] = {
        "method": method,
        "path": path,
        "http": code,
        "input": body,
        "output": clean,
    }
    print(f"captured {name} http={code}")


def cand(**kw):
    row = {
        "wing_k": 1,
        "pe_strike": 23950.0,
        "ce_strike": 24050.0,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "spot_close": 24000.0,
        "p120": 0.95,
        "broke_sess_high": 0,
        "broke_sess_low": 0,
        "broke_roll15_high": 0,
        "broke_roll15_low": 0,
        "mins_below_support_15": 0.0,
        "mins_above_resist_15": 0.0,
        "expiry": EXPIRY,
    }
    row.update(kw)
    return row


def candidates_wings_1_4() -> list[dict[str, Any]]:
    """Production-shaped payload: all locked wings (prefer_lower_wing → wing 1)."""
    return [
        cand(wing_k=4, pe_strike=23800.0, ce_strike=24200.0, pe_close=55.0, ce_close=55.0, p120=0.99),
        cand(wing_k=3, pe_strike=23850.0, ce_strike=24150.0, pe_close=70.0, ce_close=70.0, p120=0.97),
        cand(wing_k=2, pe_strike=23900.0, ce_strike=24100.0, pe_close=85.0, ce_close=85.0, p120=0.96),
        cand(wing_k=1, pe_strike=23950.0, ce_strike=24050.0, pe_close=100.0, ce_close=100.0, p120=0.90),
    ]


def main() -> None:
    code, h = get("/health")
    save("health", "GET", "/health", code, None, h)

    code, cfg = get("/strategy/config")
    # slim strategy clocks already strings
    save("strategy_config", "GET", "/strategy/config", code, None, cfg)

    load_body = {
        "model_upload": True,
        "prediction_data_mode": "historical",
        "week": WEEK,
    }
    code, load, _ = post("/models/load", load_body)
    save("models_load", "POST", "/models/load", code, load_body, load)

    prep_body = {"trade_date": TD, "expiry": EXPIRY, "reset_entries": True}
    code, prep, _ = post("/session/reset", prep_body)
    save("session_prepare", "POST", "/session/reset", code, prep_body, prep)

    enter_body = {
        "mode": "entry",
        "datetime": f"{TD} 10:00:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "vix_close": 12.0,
        "candidates": candidates_wings_1_4(),
    }
    code, enter, _ = post("/decide", enter_body)
    save("decide_enter", "POST", "/decide", code, enter_body, enter)
    ed = enter.get("entry_details") or (enter.get("result") or {}).get("entry_details")

    hold_body = {
        "mode": "exit",
        "datetime": f"{TD} 10:05:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": ed,
    }
    code, hold, _ = post("/decide", hold_body)
    save("decide_hold", "POST", "/decide", code, hold_body, hold)

    # SL on 5m; free_at = 10:10 + 15m = 10:25
    sl_body = {
        "mode": "exit",
        "datetime": f"{TD} 10:10:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "pe_close": 170.0,
        "ce_close": 170.0,
        "entry_details": ed,
    }
    code, sl, _ = post("/decide", sl_body)
    save("decide_stop_loss", "POST", "/decide", code, sl_body, sl)

    # Entry only on 15m; 10:15 is still before free_at 10:25 → cooldown
    cd_body = {
        "mode": "entry",
        "datetime": f"{TD} 10:15:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "candidates": [cand()],
    }
    code, cd, _ = post("/decide", cd_body)
    save("decide_cooldown", "POST", "/decide", code, cd_body, cd)

    # 2nd entry after cooldown clears (free_at 10:25 → next 15m slot 10:30)
    code, e2, _ = post(
        "/decide",
        {
            "mode": "entry",
            "datetime": f"{TD} 10:30:00",
            "expiry": EXPIRY,
            "spot_close": 24000.0,
            "candidates": [cand()],
        },
    )
    ed2 = e2.get("entry_details") or (e2.get("result") or {}).get("entry_details")
    post(
        "/decide",
        {
            "mode": "exit",
            "datetime": f"{TD} 10:35:00",
            "expiry": EXPIRY,
            "pe_close": 170.0,
            "ce_close": 170.0,
            "entry_details": ed2,
        },
    )
    third_body = {
        "mode": "entry",
        "datetime": f"{TD} 11:00:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "candidates": [cand()],
    }
    code, third, _ = post("/decide", third_body)
    save("decide_max_entries", "POST", "/decide", code, third_body, third)

    post("/session/reset", prep_body)
    code, pe, _ = post("/decide", enter_body)
    edp = pe.get("entry_details") or (pe.get("result") or {}).get("entry_details")

    # Path model not due yet (before first pred clock 12:00 for 10:00 entry)
    path_before_body = {
        "mode": "exit",
        "datetime": f"{TD} 10:30:00",
        "expiry": EXPIRY,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": edp,
    }
    code, pb, _ = post("/decide", path_before_body)
    save("decide_path_before", "POST", "/decide", code, path_before_body, pb)

    # Path kick HOLD @ 12:00 — no p_path; auto from scored_book warmed at prepare (~0.555)
    path_hold_body = {
        "mode": "exit",
        "datetime": f"{TD} 12:00:00",
        "expiry": EXPIRY,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": edp,
    }
    code, ph, _ = post("/decide", path_hold_body)
    save("decide_path_hold", "POST", "/decide", code, path_hold_body, ph)

    # Path kick LATCH — enter 09:45 so first pred is 11:45; scored p_path ~0.239 < 0.45
    # NO p_path in body — resolved automatically (source=scored_book)
    enter_0945 = dict(enter_body)
    enter_0945["datetime"] = f"{TD} 09:45:00"
    post("/session/reset", prep_body)
    code, pe_latch, _ = post("/decide", enter_0945)
    save("decide_enter_0945_for_path_latch", "POST", "/decide", code, enter_0945, pe_latch)
    ed_latch = pe_latch.get("entry_details") or (pe_latch.get("result") or {}).get("entry_details")
    path_latch_body = {
        "mode": "exit",
        "datetime": f"{TD} 11:45:00",
        "expiry": EXPIRY,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": ed_latch,
    }
    code, pl, _ = post("/decide", path_latch_body)
    save("decide_path_latch", "POST", "/decide", code, path_latch_body, pl)
    path_exit_body = {
        "mode": "exit",
        "datetime": f"{TD} 12:45:00",
        "expiry": EXPIRY,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": (
            pl.get("entry_details")
            or (pl.get("result") or {}).get("entry_details")
            or ed_latch
        ),
    }
    code, px, _ = post("/decide", path_exit_body)
    save("decide_path_exit", "POST", "/decide", code, path_exit_body, px)

    # Off 5m grid -> HTTP 400
    post("/session/reset", prep_body)
    code, pe2, _ = post("/decide", enter_body)
    edp2 = pe2.get("entry_details") or (pe2.get("result") or {}).get("entry_details")
    off5_body = {
        "mode": "exit",
        "datetime": f"{TD} 10:07:00",
        "expiry": EXPIRY,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": edp2,
    }
    code, off5, _ = post("/decide", off5_body)
    save("decide_exit_off_5m", "POST", "/decide", code, off5_body, off5)

    feed_body = {
        "datetime": f"{TD} 10:30:00",
        "expiry": EXPIRY,
        "spot_close": 24010.0,
        "vix_close": 12.5,
        "pe_close": 90.0,
        "ce_close": 88.0,
        "pe_strike": 23950.0,
        "ce_strike": 24050.0,
    }
    post("/session/reset", prep_body)
    code, feed, _ = post("/feed/minute", feed_body)
    save("feed_minute", "POST", "/feed/minute", code, feed_body, feed)

    scored_body = {
        "mode": "entry",
        "use_scored_book": True,
        "datetime": f"{TD} 10:00:00",
        "expiry": EXPIRY,
        "spot_close": 24300.0,
        "pe_close": 80.0,
        "ce_close": 75.0,
    }
    code, scored, _ = post("/decide", scored_body)
    save("decide_scored_book", "POST", "/decide", code, scored_body, scored)

    code, tv = get("/train/validate")
    save("train_validate", "GET", "/train/validate", code, None, tv)

    weekly_body = {"oot_monday": WEEK, "execute_notebook": False}
    code, wk, _ = post("/train/weekly", weekly_body)
    save("train_weekly_dry", "POST", "/train/weekly", code, weekly_body, wk)

    fp = root / "_api_scenario_outputs.json"
    fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("wrote", fp, "keys", list(out))


if __name__ == "__main__":
    main()
