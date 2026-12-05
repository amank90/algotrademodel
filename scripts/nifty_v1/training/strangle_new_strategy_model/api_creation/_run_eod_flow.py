"""Live enter@10:00 -> path holds -> EOD exit; write full I/O."""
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
            return e.code, json.loads(e.read().decode())
        except Exception:
            return e.code, {"error": str(e)}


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


def main() -> None:
    cands = [
        wing(1, 23950, 24050, 100, 100, 0.90),
        wing(2, 23900, 24100, 85, 85, 0.96),
        wing(3, 23850, 24150, 70, 70, 0.97),
        wing(4, 23800, 24200, 55, 55, 0.99),
    ]
    flow = []

    inp = {"model_upload": True, "prediction_data_mode": "historical", "week": WEEK}
    code, out = post("/models/load", inp)
    flow.append(
        {
            "step": "1_load",
            "endpoint": "POST /models/load",
            "http": code,
            "input": inp,
            "output": out,
        }
    )

    inp = {"trade_date": TD, "expiry": EXP, "reset_entries": True}
    code, out = post("/session/reset", inp)
    flow.append(
        {
            "step": "2_reset",
            "endpoint": "POST /session/reset",
            "http": code,
            "input": inp,
            "output": out,
        }
    )

    inp = {
        "mode": "entry",
        "datetime": f"{TD} 10:00:00",
        "expiry": EXP,
        "spot_close": 24000.0,
        "vix_close": 12.0,
        "candidates": cands,
    }
    code, out = post("/decide", inp)
    ed = out.get("entry_details") or (out.get("result") or {}).get("entry_details")
    flow.append(
        {
            "step": "3_enter_1000",
            "endpoint": "POST /decide",
            "http": code,
            "input": inp,
            "output": out,
        }
    )

    # 10:00 entry path preds: 12:00 / 13:00 / 14:00 / 14:15, then EOD 15:15
    for t in ["12:00:00", "13:00:00", "14:00:00", "14:15:00", "15:15:00"]:
        inp = {
            "mode": "exit",
            "datetime": f"{TD} {t}",
            "expiry": EXP,
            "pe_close": 100.0,
            "ce_close": 100.0,
            "entry_details": ed,
        }
        code, out = post("/decide", inp)
        ed = (
            out.get("entry_details")
            or (out.get("result") or {}).get("entry_details")
            or ed
        )
        r = out.get("result") or {}
        pm = out.get("path_model") or r.get("path_model") or {}
        flow.append(
            {
                "step": f"exit_{t.replace(':', '')}",
                "endpoint": "POST /decide",
                "http": code,
                "input": inp,
                "output": out,
            }
        )
        print(
            t,
            "action=",
            r.get("action"),
            "reason=",
            r.get("exit_reason") or r.get("reason"),
            "p_path=",
            out.get("p_path"),
            "path_action=",
            out.get("path_action"),
            "source=",
            pm.get("source"),
        )
        if r.get("action") == "exit":
            break

    fp = root / "_eod_flow_io.json"
    fp.write_text(json.dumps(flow, indent=2, default=str), encoding="utf-8")
    print("wrote", fp, "n_steps=", len(flow))


if __name__ == "__main__":
    main()
