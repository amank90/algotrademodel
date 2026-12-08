"""Smoke: on-the-fly features → decide enter vs BT p120."""
from __future__ import annotations

import json
from pathlib import Path

import app as A

c = A.app.test_client()
print(
    "load",
    c.post(
        "/models/load",
        json={
            "model_upload": True,
            "prediction_data_mode": "historical",
            "week": "2026-08-31",
        },
    ).status_code,
)
print(
    "prep",
    c.post(
        "/session/prepare",
        json={
            "trade_date": "2026-09-04",
            "expiry": "2026-09-08",
            "reset_entries": True,
        },
    ).status_code,
)
body = json.loads(Path("_postman_raw_enter.json").read_text(encoding="utf-8"))
r = c.post("/decide", json=body)
o = r.get_json() or {}
print("http", r.status_code)
print("feature_source", o.get("feature_source"))
print("signals_meta", json.dumps(o.get("signals_meta"), indent=2, default=str)[:800])
res = o.get("result") or {}
print("action", res.get("action"), "p120", res.get("p120"), "wing", (res.get("entry_details") or {}).get("wing_k"))
print("error", o.get("error"))
