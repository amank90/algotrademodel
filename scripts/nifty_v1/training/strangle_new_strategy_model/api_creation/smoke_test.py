"""Smoke: load latest week, prepare a day in window, optional scored-book decide."""
from __future__ import annotations

import json
import urllib.error
import urllib.request

from config import API_PORT

base = f"http://127.0.0.1:{API_PORT}"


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
    except Exception as e:
        return 0, {"error": str(e)}


def main() -> None:
    print("1) health")
    try:
        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            h = json.loads(r.read().decode())
        print("  ", h.get("ok"), "oot", h.get("oot_week"), "mode", h.get("prediction_data_mode"))
    except Exception as e:
        print("  FAIL — is app.py running on", API_PORT, "?", e)
        return

    print("2) models/load latest historical")
    code, load = post(
        "/models/load",
        {"model_upload": True, "prediction_data_mode": "historical"},
    )
    print("  ", code, load.get("oot_week"), "thr", load.get("thr_applied"), load.get("error"))
    if code != 200:
        return
    week = load["oot_week"]
    # use Monday of that week as trade_date
    trade_date = week
    expiry = "2026-11-09"  # placeholder; prepare only needs a string for cache

    print("3) session/prepare", trade_date)
    code, prep = post(
        "/session/prepare",
        {"trade_date": trade_date, "expiry": expiry},
    )
    print("  ", code, prep.get("ok"), prep.get("error") or prep.get("prepared", {}).get("spot_0916"))

    print("4) strategy/config tag")
    code, cfg = post("/strategy/config") if False else (200, None)
    with urllib.request.urlopen(base + "/strategy/config", timeout=30) as r:
        cfg = json.loads(r.read().decode())
    print("  ", cfg.get("strategy", {}).get("tag"), "sl", cfg.get("strategy", {}).get("sl_5m"))

    print("5) decide synthetic candidate (may no_entry on filters)")
    code, dec = post(
        "/decide",
        {
            "mode": "entry",
            "datetime": f"{trade_date} 10:00:00",
            "expiry": expiry,
            "spot_close": 24000.0,
            "candidates": [
                {
                    "wing_k": 1,
                    "pe_strike": 23950,
                    "ce_strike": 24050,
                    "pe_close": 100.0,
                    "ce_close": 100.0,
                    "spot_close": 24000.0,
                    "p120": 0.95,
                    "broke_sess_high": 0,
                    "broke_sess_low": 0,
                    "broke_roll15_high": 0,
                    "broke_roll15_low": 0,
                    "mins_below_support_15": 0,
                    "mins_above_resist_15": 0,
                }
            ],
        },
    )
    res = (dec.get("result") or {})
    print("  ", code, res.get("action"), res.get("reason") or res.get("exit_reason"), dec.get("error"))
    print("done")


if __name__ == "__main__":
    main()
