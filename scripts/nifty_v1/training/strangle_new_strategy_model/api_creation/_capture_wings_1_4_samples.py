"""Capture live Input/Output with candidates wings 1–4."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

base = "http://127.0.0.1:8089"
WEEK, TD, EXP = "2026-08-10", "2026-08-12", "2026-08-25"
root = Path(__file__).resolve().parent


def post(path: str, body: dict | None = None):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"} if body is not None else {},
        method="POST" if body is not None else "GET",
    )
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode())
        except Exception:
            payload = {"error": str(e)}
        return e.code, payload


def wing(k, pe_s, ce_s, pe, ce, p120):
    return {
        "wing_k": k,
        "pe_strike": pe_s,
        "ce_strike": ce_s,
        "pe_close": pe,
        "ce_close": ce,
        "spot_close": 24000.0,
        "p120": p120,
        "broke_sess_high": 0,
        "broke_sess_low": 0,
        "broke_roll15_high": 0,
        "broke_roll15_low": 0,
        "mins_below_support_15": 0.0,
        "mins_above_resist_15": 0.0,
        "expiry": EXP,
    }


CANDS = [
    wing(1, 23950, 24050, 100, 100, 0.90),
    wing(2, 23900, 24100, 85, 85, 0.96),
    wing(3, 23850, 24150, 70, 70, 0.97),
    wing(4, 23800, 24200, 55, 55, 0.99),
]


def main() -> None:
    out: dict = {}
    post("/models/load", {"model_upload": True, "prediction_data_mode": "historical", "week": WEEK})
    post("/session/reset", {"trade_date": TD, "expiry": EXP, "reset_entries": True})

    load_in = {"model_upload": True, "prediction_data_mode": "historical", "week": WEEK}
    code, load = post("/models/load", load_in)
    out["models_load"] = {"http": code, "input": load_in, "output": load}

    prep_in = {"trade_date": TD, "expiry": EXP, "reset_entries": True}
    code, prep = post("/session/reset", prep_in)
    out["session_prepare"] = {"http": code, "input": prep_in, "output": prep}

    enter_in = {
        "mode": "entry",
        "datetime": f"{TD} 10:00:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "vix_close": 12.0,
        "candidates": CANDS,
    }
    code, enter = post("/decide", enter_in)
    ed = enter.get("entry_details") or (enter.get("result") or {}).get("entry_details")
    out["enter"] = {"http": code, "input": enter_in, "output": enter}

    hold_in = {
        "mode": "exit",
        "datetime": f"{TD} 10:10:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "entry_details": ed,
    }
    code, hold = post("/decide", hold_in)
    out["hold"] = {"http": code, "input": hold_in, "output": hold}

    sl_in = {
        "mode": "exit",
        "datetime": f"{TD} 10:15:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "pe_close": 170.0,
        "ce_close": 170.0,
        "entry_details": ed,
    }
    code, sl = post("/decide", sl_in)
    out["stop_loss"] = {"http": code, "input": sl_in, "output": sl}

    cd_in = {
        "mode": "entry",
        "datetime": f"{TD} 10:20:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "vix_close": 12.0,
        "candidates": CANDS,
    }
    code, cd = post("/decide", cd_in)
    out["cooldown"] = {"http": code, "input": cd_in, "output": cd}

    post("/session/reset", {"trade_date": TD, "expiry": EXP, "reset_entries": True})
    code, pe = post("/decide", enter_in)
    edp = pe.get("entry_details") or (pe.get("result") or {}).get("entry_details")
    latch_in = {
        "mode": "exit",
        "datetime": f"{TD} 12:00:00",
        "expiry": EXP,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "p_path": 0.30,
        "entry_details": edp,
    }
    code, latch = post("/decide", latch_in)
    out["path_latch"] = {"http": code, "input": latch_in, "output": latch}

    exit_in = {
        "mode": "exit",
        "datetime": f"{TD} 13:00:00",
        "expiry": EXP,
        "pe_close": 100.0,
        "ce_close": 100.0,
        "p_path": 0.30,
    }
    code, px = post("/decide", exit_in)
    out["path_exit"] = {"http": code, "input": exit_in, "output": px}

    # second enter after cooldown then third blocked (max 2)
    post("/session/reset", {"trade_date": TD, "expiry": EXP, "reset_entries": True})
    post("/decide", enter_in)
    # exit1 SL
    post(
        "/decide",
        {
            "mode": "exit",
            "datetime": f"{TD} 10:20:00",
            "expiry": EXP,
            "pe_close": 170.0,
            "ce_close": 170.0,
        },
    )
    # enter2 after cooldown
    e2_in = {
        "mode": "entry",
        "datetime": f"{TD} 10:40:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "candidates": CANDS,
    }
    code, e2 = post("/decide", e2_in)
    out["enter_2"] = {"http": code, "input": e2_in, "output": e2}
    post(
        "/decide",
        {
            "mode": "exit",
            "datetime": f"{TD} 11:00:00",
            "expiry": EXP,
            "pe_close": 170.0,
            "ce_close": 170.0,
        },
    )
    max_in = {
        "mode": "entry",
        "datetime": f"{TD} 11:20:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "candidates": CANDS,
    }
    code, mx = post("/decide", max_in)
    out["max_entries"] = {"http": code, "input": max_in, "output": mx}

    fp = root / "_api_samples_wings_1_4.json"
    fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("wrote", fp)
    for k, v in out.items():
        r = (v["output"].get("result") or {})
        print(
            k,
            "->",
            r.get("action"),
            r.get("reason") or r.get("exit_reason"),
            "wing",
            (v["output"].get("entry_details") or r.get("entry_details") or {}).get("wing_k"),
        )


if __name__ == "__main__":
    main()
