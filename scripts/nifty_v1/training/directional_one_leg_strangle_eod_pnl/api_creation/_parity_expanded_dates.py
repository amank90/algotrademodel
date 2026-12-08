"""Broader one-leg onthefly vs BT parity across 2024–2026."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from _validate_raw_wings_vs_bt import (
    BT_SHEET,
    _build_raw_wings_from_processed,
    _oot_monday,
    _spot_vix_at,
)
from app import app
from option_greeks import _load_processed_minute, clear_processed_minute_cache


def _pick_days(sheet: pd.DataFrame) -> list[pd.Timestamp]:
    pools: list[pd.Timestamp] = []
    windows = [
        ("2024-01-01", "2025-01-01", 8),
        ("2025-01-01", "2026-01-01", 8),
        ("2026-01-01", "2099-01-01", 16),
    ]
    for start, end, n in windows:
        recent = sheet.loc[
            (sheet["TradeDate"] >= start) & (sheet["TradeDate"] < end)
        ]
        days = sorted(recent["TradeDate"].dt.normalize().unique())
        if not days:
            continue
        idx = np.linspace(0, len(days) - 1, num=min(n, len(days)), dtype=int)
        pools.extend(pd.Timestamp(days[i]).normalize() for i in idx)
    for extra in (
        "2024-06-12",
        "2024-11-05",
        "2025-03-18",
        "2025-09-10",
        "2026-02-11",
        "2026-04-02",
        "2026-07-01",
        "2026-09-16",
        "2026-10-15",
        "2026-11-03",
    ):
        e = pd.Timestamp(extra)
        if (sheet["TradeDate"].dt.normalize() == e).any():
            pools.append(e)
    return sorted(set(pools))


def main() -> None:
    sheet = pd.read_csv(BT_SHEET)
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    picked = _pick_days(sheet)
    print("picked", len(picked), "days")

    client = app.test_client()
    results: list[dict] = []

    for d in picked:
        sub = sheet.loc[sheet["TradeDate"].dt.normalize() == d].sort_values(
            "entry_clock"
        )
        if sub.empty:
            continue
        tr = sub.iloc[0]
        td = pd.Timestamp(tr["TradeDate"]).date()
        sig = str(tr["signal_bar"])
        if len(sig) <= 5:
            signal_ts = pd.Timestamp.combine(td, pd.Timestamp(sig).time())
        else:
            signal_ts = pd.Timestamp(f"{td} {sig}")
        signal_ts = signal_ts.floor("min")
        expiry = pd.Timestamp(tr["ExpiryDate"])
        week = _oot_monday(td)

        try:
            spot_px, vix_px = _spot_vix_at(signal_ts)
            clear_processed_minute_cache()
            pdf = _load_processed_minute(int(signal_ts.year), str(signal_ts))
            if not pdf.empty:
                exp = expiry.normalize()
                subp = pdf.loc[pdf["ExpiryDate"].dt.normalize() == exp]
                if not subp.empty and pd.notna(subp.iloc[0]["Spot_Close"]):
                    spot_px = float(subp.iloc[0]["Spot_Close"])
            wings = _build_raw_wings_from_processed(
                signal_ts=signal_ts, expiry=expiry, spot_close=spot_px
            )
        except Exception as e:
            print(td, "WINGS FAIL", e)
            results.append(
                {"trade_date": str(td), "enter_match": False, "error": str(e)}
            )
            continue

        r = client.post(
            "/models/load",
            json={
                "model_upload": True,
                "prediction_data_mode": "historical",
                "week": week,
            },
        )
        if r.status_code != 200 or not (r.get_json() or {}).get("ok"):
            print(td, "LOAD FAIL")
            continue
        r = client.post(
            "/session/reset",
            json={
                "trade_date": str(td),
                "expiry": str(expiry.date()),
                "reset_entries": True,
            },
        )
        if r.status_code != 200 or not (r.get_json() or {}).get("ok"):
            print(td, "PREP FAIL", (r.get_json() or {}).get("error"))
            continue

        body = {
            "mode": "entry",
            "use_joined_features": False,
            "datetime": str(signal_ts),
            "expiry": str(expiry.date()),
            "spot_close": float(spot_px),
            "spot_high": float(spot_px),
            "spot_low": float(spot_px),
            "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
            "wings": wings,
        }
        dec = client.post("/decide", json=body).get_json() or {}
        result = dec.get("result") or {}
        ed = dec.get("entry_details") or result.get("entry_details") or {}

        bt_side = str(tr["side"]).upper()
        bt_wing = int(float(tr["wing_k"]))
        bt_strike = float(tr["strike"])
        api_side = str(ed.get("side") or result.get("side") or "").upper() or None
        api_wing = ed.get("wing_k")
        if api_wing is None:
            api_wing = result.get("wing_k")
        api_wing = int(api_wing) if api_wing is not None else None
        action = result.get("action")
        pred = result.get("pred") or {}
        p15 = pred.get("15m")
        p15_ok = p15 is not None and abs(float(p15) - float(tr["pred_p_15m"])) < 1e-4
        enter_match = action == "enter" and api_side == bt_side and api_wing == bt_wing

        case = {
            "trade_date": str(td),
            "signal": str(signal_ts.time()),
            "bt": f"{bt_side}{bt_wing}@{bt_strike:.0f}",
            "api": f"{action} {api_side}:{api_wing}",
            "enter_match": bool(enter_match),
            "p15_match": bool(p15_ok),
            "reason": result.get("reason"),
            "src": dec.get("feature_source"),
            "error": dec.get("error"),
        }
        results.append(case)
        print(
            f"{td} {signal_ts.time()} BT {case['bt']} | API {case['api']} | "
            f"match={enter_match} p15={p15_ok}"
        )

    n = len(results)
    n_ok = sum(1 for c in results if c.get("enter_match"))
    n_p = sum(1 for c in results if c.get("p15_match"))
    fails = [c for c in results if not c.get("enter_match")]
    out = Path(__file__).resolve().parent / "_parity_expanded_results.json"
    out.write_text(
        json.dumps(
            {
                "n": n,
                "enter_match": n_ok,
                "p15_match": n_p,
                "fails": fails,
                "results": results,
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"SUMMARY {n_ok}/{n} enter_match, {n_p}/{n} p15_match -> {out}")
    if fails:
        print("FAILS:")
        for f in fails:
            print(" ", f)


if __name__ == "__main__":
    main()
