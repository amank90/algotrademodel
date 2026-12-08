"""Parity for weeks where thr_applied != 0.75 floor."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

import app as A
from config import BT_OUT_DIR, STRATEGY
from _parity_raw_vs_bt import _raw_candidates
from market_data import load_spot, load_vix

OUT = Path(__file__).resolve().parent / "_parity_raw_vs_bt_thr_ne075.json"


def main() -> None:
    sheet = pd.read_csv(BT_OUT_DIR / "trade_sheet_all.csv")
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"]).dt.strftime("%Y-%m-%d")
    sheet["entry_datetime"] = pd.to_datetime(sheet["entry_datetime"])
    sheet["ExpiryDate"] = pd.to_datetime(sheet["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    sheet["oot_monday"] = pd.to_datetime(sheet["oot_monday"]).dt.strftime("%Y-%m-%d")
    ne = sheet.loc[sheet["thr_entry"].round(6) != 0.75].copy()

    picks = []
    for _, g in ne.groupby(ne["thr_entry"].round(6)):
        picks.append(g.sort_values("TradeDate").tail(1))
    trades = pd.concat(picks, ignore_index=True).sort_values("thr_entry")
    print("picked", len(trades), "thr levels:", trades["thr_entry"].round(6).tolist())

    client = A.app.test_client()
    spot = load_spot()
    vix = load_vix()
    wings = list(STRATEGY["wings_allow"])
    rows = []

    for _, tr in trades.iterrows():
        week = tr["oot_monday"]
        td = tr["TradeDate"]
        exp = tr["ExpiryDate"]
        entry_ts = pd.Timestamp(tr["entry_datetime"]).floor("min")
        client.post(
            "/models/load",
            json={
                "model_upload": True,
                "prediction_data_mode": "historical",
                "week": week,
            },
        )
        client.post(
            "/session/prepare",
            json={"trade_date": td, "expiry": exp, "reset_entries": True},
        )
        cands = _raw_candidates(entry_ts, exp, wings)
        srow = spot.loc[spot["Datetime"] == entry_ts]
        vrow = vix.loc[vix["Datetime"] == entry_ts]
        if srow.empty or not cands:
            print(td, float(tr["thr_entry"]), "SKIP")
            continue
        body = {
            "mode": "entry",
            "datetime": str(entry_ts),
            "expiry": exp,
            "spot_close": float(srow["Close"].iloc[0]),
            "spot_high": float(srow["High"].iloc[0]),
            "spot_low": float(srow["Low"].iloc[0]),
            "vix_close": float(vrow["vix_close"].iloc[0]) if len(vrow) else None,
            "candidates": cands,
        }
        r = client.post("/decide", json=body)
        ent = r.get_json() or {}
        res = ent.get("result") or {}
        ed = ent.get("entry_details") or res.get("entry_details")
        entered = res.get("action") == "enter" and ed is not None
        ok = (
            entered
            and int(ed["wing_k"]) == int(tr["wing_k"])
            and abs(float(ed["p120"]) - float(tr["p120"])) < 1e-6
            and abs(float(ed["thr_applied"]) - float(tr["thr_entry"])) < 1e-9
        )
        print(
            td,
            "PASS" if ok else "FAIL",
            f"thr={float(tr['thr_entry']):.3f}",
            f"bt_w={tr['wing_k']} api_w={None if not ed else ed.get('wing_k')}",
            f"api_thr={None if not ed else ed.get('thr_applied')}",
            f"action={res.get('action')}",
        )
        rows.append(
            {
                "TradeDate": td,
                "oot_monday": week,
                "bt_thr": float(tr["thr_entry"]),
                "api_thr": None if not ed else ed.get("thr_applied"),
                "pass": ok,
                "bt_wing": int(tr["wing_k"]),
                "api_wing": None if not ed else ed.get("wing_k"),
                "bt_p120": float(tr["p120"]),
                "api_p120": None if not ed else ed.get("p120"),
            }
        )

    print("summary", sum(x["pass"] for x in rows), "/", len(rows))
    OUT.write_text(json.dumps(rows, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
