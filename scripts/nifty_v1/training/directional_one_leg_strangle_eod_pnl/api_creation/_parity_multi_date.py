"""Compare API /decide entry vs tuned BT sheet on several distinct trade dates."""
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


def main() -> None:
    sheet = pd.read_csv(BT_SHEET)
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    recent = sheet.loc[sheet["TradeDate"] >= "2026-01-01"].copy()
    days = sorted(recent["TradeDate"].dt.normalize().unique())
    idx = np.linspace(0, len(days) - 1, num=min(8, len(days)), dtype=int)
    picked = {pd.Timestamp(days[i]).normalize() for i in idx}
    for extra in ("2026-08-12", "2026-08-19", "2026-10-15", "2026-11-04"):
        e = pd.Timestamp(extra)
        if (recent["TradeDate"].dt.normalize() == e).any():
            picked.add(e)
    picked_days = sorted(picked)
    print("picked days", [str(d.date()) for d in picked_days])

    picks = []
    for d in picked_days:
        sub = recent.loc[recent["TradeDate"].dt.normalize() == d].sort_values("entry_clock")
        if len(sub):
            picks.append(sub.iloc[0])
    picks = pd.DataFrame(picks)
    print("n picks", len(picks))

    client = app.test_client()
    results: list[dict] = []

    for _, tr in picks.iterrows():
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
                sub = pdf.loc[pdf["ExpiryDate"].dt.normalize() == exp]
                if not sub.empty and pd.notna(sub.iloc[0]["Spot_Close"]):
                    spot_px = float(sub.iloc[0]["Spot_Close"])
            wings = _build_raw_wings_from_processed(
                signal_ts=signal_ts, expiry=expiry, spot_close=spot_px
            )
        except Exception as e:
            results.append(
                {"trade_date": str(td), "ok": False, "stage": "wings", "error": str(e)}
            )
            print(td, "WINGS FAIL", e)
            continue

        r = client.post(
            "/models/load",
            json={
                "model_upload": True,
                "prediction_data_mode": "historical",
                "week": week,
            },
        )
        load = r.get_json()
        if r.status_code != 200 or not load.get("ok"):
            results.append(
                {"trade_date": str(td), "ok": False, "stage": "load", "error": load}
            )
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
        prep = r.get_json()
        if r.status_code != 200 or not prep.get("ok"):
            results.append(
                {
                    "trade_date": str(td),
                    "ok": False,
                    "stage": "prepare",
                    "error": (prep or {}).get("error"),
                }
            )
            print(td, "PREP FAIL", (prep or {}).get("error"))
            continue

        body = {
            "mode": "entry",
            # on-the-fly features (joined cache disabled as serve path)
            "use_joined_features": False,
            "datetime": str(signal_ts),
            "expiry": str(expiry.date()),
            "spot_close": float(spot_px),
            "spot_high": float(spot_px),
            "spot_low": float(spot_px),
            "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
            "wings": wings,
        }
        r = client.post("/decide", json=body)
        dec = r.get_json() or {}
        result = dec.get("result") or {}
        ed = dec.get("entry_details") or result.get("entry_details") or {}

        bt_side = str(tr["side"]).upper()
        bt_wing = int(float(tr["wing_k"]))
        bt_strike = float(tr["strike"])
        api_side = str(ed.get("side") or result.get("side") or "").upper() or None
        api_wing = ed.get("wing_k")
        api_wing = int(api_wing) if api_wing is not None else None
        api_strike = ed.get("strike")
        api_strike = float(api_strike) if api_strike is not None else None
        action = result.get("action")
        pred = result.get("pred") or {}
        p15 = pred.get("15m")
        p15_ok = p15 is not None and abs(float(p15) - float(tr["pred_p_15m"])) < 1e-4
        enter_match = action == "enter" and api_side == bt_side and api_wing == bt_wing
        strike_ok = api_strike is not None and abs(api_strike - bt_strike) < 0.51

        case = {
            "trade_date": str(td),
            "signal_bar": str(signal_ts.time()),
            "week": week,
            "n_wings": len(wings),
            "bt": {
                "side": bt_side,
                "wing_k": bt_wing,
                "strike": bt_strike,
                "pred_p_15m": float(tr["pred_p_15m"]),
                "entry_premium": float(tr["entry_premium"])
                if pd.notna(tr.get("entry_premium"))
                else None,
                "exit_reason": tr.get("exit_reason"),
                "exit_return_pct": float(tr["exit_return_pct"])
                if pd.notna(tr.get("exit_return_pct"))
                else None,
            },
            "api": {
                "action": action,
                "side": api_side,
                "wing_k": api_wing,
                "strike": api_strike,
                "entry_premium": ed.get("entry_premium"),
                "pred": pred,
                "rank_score": result.get("rank_score"),
                "reason": result.get("reason"),
                "feature_source": dec.get("feature_source"),
            },
            "enter_match": bool(enter_match),
            "strike_match": bool(strike_ok) if action == "enter" else False,
            "pred_p_15m_match": bool(p15_ok),
            "error": dec.get("error"),
        }
        results.append(case)
        print(
            f"{td} {signal_ts.time()} BT {bt_side}{bt_wing}@{bt_strike:.0f} | "
            f"API {action} {api_side}:{api_wing} | "
            f"match={enter_match} p15={p15_ok} src={dec.get('feature_source')}"
        )

    out = Path(__file__).resolve().parent / "_parity_multi_date_results.json"
    n_ok = sum(1 for c in results if c.get("enter_match"))
    n_p = sum(1 for c in results if c.get("pred_p_15m_match"))
    summary = {
        "n": len(results),
        "enter_match": n_ok,
        "pred_p_15m_match": n_p,
        "bt_sheet": str(BT_SHEET),
        "results": results,
    }
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"SUMMARY {n_ok}/{len(results)} enter_match, {n_p}/{len(results)} p15_match -> {out}")


if __name__ == "__main__":
    main()
