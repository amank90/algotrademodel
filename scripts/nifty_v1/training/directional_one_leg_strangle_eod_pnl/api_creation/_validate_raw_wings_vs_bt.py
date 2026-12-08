"""
Validate raw-style wing inputs (no client greeks) vs tuned AND-gate backtest sheet.

Builds 22 wings from NIFTY_OPTION_PROCESSED at the signal bar (price/OI/volume only),
lets the API fill IV/greeks, then compares enter side/wing_k (+ probs) to
trade_sheet_all_latest.csv from
…_tuned_dsp005_tp6_rev005_max2_cd15.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import REPO_DIR, STRATEGY
from feature_builder import atm_strike, wing_strike
from model_store import ModelStore
from option_greeks import _load_processed_minute, clear_processed_minute_cache

BT_SHEET = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "trade_sheet_all_latest.csv"
)


def _oot_monday(d: pd.Timestamp) -> str:
    return ModelStore.monday_of(d).isoformat()


def _build_raw_wings_from_processed(
    *,
    signal_ts: pd.Timestamp,
    expiry: pd.Timestamp,
    spot_close: float,
) -> list[dict]:
    """Raw-style 22 wings from PROCESSED minute (no IV/greeks in payload)."""
    clear_processed_minute_cache()
    df = _load_processed_minute(int(signal_ts.year), str(signal_ts.floor("min")))
    if df.empty:
        raise RuntimeError(f"no PROCESSED rows at {signal_ts}")
    exp = pd.Timestamp(expiry).normalize()
    day = df.loc[df["ExpiryDate"].dt.normalize() == exp].copy()
    if day.empty:
        raise RuntimeError(f"no PROCESSED rows for expiry {exp.date()} at {signal_ts}")

    wings: list[dict] = []
    for side in ("CE", "PE"):
        for k in range(0, 11):
            strike = wing_strike(float(spot_close), side, k)
            hit = day.loc[
                (day["CE_PE"] == side) & (day["StrikePrice"].astype(float) == float(strike))
            ]
            if hit.empty:
                # nearest strike on that side
                sub = day.loc[day["CE_PE"] == side]
                if sub.empty:
                    raise RuntimeError(f"no {side} rows")
                idx = (sub["StrikePrice"].astype(float) - float(strike)).abs().idxmin()
                row = sub.loc[idx]
                strike = float(row["StrikePrice"])
            else:
                row = hit.iloc[0]
            wings.append(
                {
                    "side": side,
                    "wing_k": k,
                    "strike": float(strike),
                    "option_close": float(row["Option_Close"]),
                    "oi": float(row["OpenInterest"])
                    if pd.notna(row["OpenInterest"])
                    else 0.0,
                    "volume": float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0,
                }
            )
    return wings


def _spot_vix_at(ts: pd.Timestamp) -> tuple[float, float]:
    from market_data import load_spot, load_vix

    spot = load_spot()
    vix = load_vix()
    scol = "Close" if "Close" in spot.columns else "Spot_Close"
    vcol = "vix_close" if "vix_close" in vix.columns else "Close"
    srow = spot.loc[spot["Datetime"] == ts]
    if srow.empty:
        prior = spot.loc[spot["Datetime"] <= ts]
        if prior.empty:
            raise RuntimeError(f"no spot at/before {ts}")
        spot_px = float(prior.iloc[-1][scol])
    else:
        spot_px = float(srow.iloc[0][scol])
    vrow = vix.loc[vix["Datetime"] == ts] if "Datetime" in vix.columns else pd.DataFrame()
    if vrow.empty and "Datetime" in vix.columns:
        prior = vix.loc[vix["Datetime"] <= ts]
        vix_px = float(prior.iloc[-1][vcol]) if len(prior) else float("nan")
    elif not vrow.empty:
        vix_px = float(vrow.iloc[0][vcol])
    else:
        vix_px = float("nan")
    return spot_px, vix_px


def main(n_trades: int = 5) -> None:
    from app import app

    if not BT_SHEET.is_file():
        raise SystemExit(f"missing BT sheet: {BT_SHEET}")
    sheet = pd.read_csv(BT_SHEET)
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    # prefer recent years with PROCESSED present
    sheet = sheet.sort_values(["TradeDate", "entry_clock"]).reset_index(drop=True)
    # pick trades from 2024+ if possible
    recent = sheet.loc[sheet["TradeDate"] >= "2024-01-01"]
    use = recent if len(recent) >= n_trades else sheet
    picks = use.tail(n_trades)

    client = app.test_client()
    results = []

    for _, tr in picks.iterrows():
        td = pd.Timestamp(tr["TradeDate"]).date()
        # signal bar is lag-1 of entry fill in BT
        sig = str(tr["signal_bar"])
        if len(sig) <= 5:
            signal_ts = pd.Timestamp.combine(td, pd.Timestamp(sig).time())
        else:
            signal_ts = pd.Timestamp(f"{td} {sig}")
        signal_ts = signal_ts.floor("min")
        expiry = pd.Timestamp(tr["ExpiryDate"])
        week = _oot_monday(td)

        spot_px, vix_px = _spot_vix_at(signal_ts)
        # prefer PROCESSED spot if available for ATM alignment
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
        # ensure no greeks in payload
        for w in wings:
            assert "iv" not in w and "gamma" not in w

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
            results.append({"trade": str(td), "ok": False, "stage": "load", "resp": load})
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
            results.append({"trade": str(td), "ok": False, "stage": "prepare", "resp": prep})
            continue

        from option_greeks import enrich_wings_with_greeks, lookup_processed_greeks

        enriched = enrich_wings_with_greeks(
            wings,
            datetime=signal_ts,
            expiry=expiry,
            spot_close=spot_px,
            prefer_processed=True,
        )
        greek_src = enriched[0].get("greek_source") if enriched else None
        # Spot-check: enriched IV matches PROCESSED for BT wing strike
        bt_side = str(tr["side"]).upper()
        bt_wing = int(float(tr["wing_k"]))
        bt_strike = float(tr["strike"])
        proc = lookup_processed_greeks(
            datetime=signal_ts, expiry=expiry, strike=bt_strike, side=bt_side
        )
        enr_bt = next(
            (
                w
                for w in enriched
                if str(w["side"]).upper() == bt_side and int(w["wing_k"]) == bt_wing
            ),
            None,
        )
        greek_iv_match = None
        if proc is not None and enr_bt is not None:
            greek_iv_match = abs(float(enr_bt["iv"]) - float(proc["iv"])) < 1e-9

        # BT parity: raw wings (no client greeks) + joined feature cache
        body = {
            "mode": "entry",
            "use_joined_features": True,
            "datetime": str(signal_ts),
            "expiry": str(expiry.date()),
            "spot_close": float(spot_px),
            "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
            "wings": wings,
        }
        r = client.post("/decide", json=body)
        dec = r.get_json()
        result = (dec or {}).get("result") or {}
        ed = (dec or {}).get("entry_details") or result.get("entry_details") or {}

        api_side = str(ed.get("side") or result.get("side") or "").upper() or None
        api_wing = ed.get("wing_k")
        if api_wing is not None:
            api_wing = int(api_wing)

        action = result.get("action")
        side_ok = api_side == bt_side if action == "enter" else False
        wing_ok = api_wing == bt_wing if action == "enter" else False
        pred = result.get("pred") or {}
        probs = {h: pred.get(h) for h in ("10m", "15m", "20m", "30m")}
        p15 = probs.get("15m")
        p15_ok = (
            p15 is not None and abs(float(p15) - float(tr["pred_p_15m"])) < 1e-4
        )

        case = {
            "trade_date": str(td),
            "signal_bar": str(signal_ts),
            "week": week,
            "bt_side": bt_side,
            "bt_wing_k": bt_wing,
            "bt_strike": bt_strike,
            "api_action": action,
            "api_side": api_side,
            "api_wing_k": api_wing,
            "greek_source": greek_src,
            "greek_iv_match_processed": greek_iv_match,
            "atm": float(atm_strike(spot_px)),
            "side_match": side_ok,
            "wing_match": wing_ok,
            "pred_p_15m_match": bool(p15_ok),
            "enter_match": bool(action == "enter" and side_ok and wing_ok),
            "http": r.status_code,
            "reason": result.get("reason"),
            "feature_source": (dec or {}).get("feature_source"),
            "bt_pred_p_15m": float(tr["pred_p_15m"]),
            "api_probs": probs,
            "error": (dec or {}).get("error"),
        }
        results.append(case)
        print(
            f"{td} {signal_ts.time()} BT {bt_side}:{bt_wing} -> "
            f"API {action} {api_side}:{api_wing} "
            f"enter_match={case['enter_match']} p15_match={p15_ok} "
            f"greek={greek_src} iv_match={greek_iv_match}"
        )

    out = Path(__file__).resolve().parent / "_validate_raw_wings_vs_bt_results.json"
    n_ok = sum(1 for c in results if c.get("enter_match"))
    summary = {
        "n": len(results),
        "enter_match": n_ok,
        "greek_sources": sorted({c.get("greek_source") for c in results if c.get("greek_source")}),
        "results": results,
    }
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("SUMMARY", f"{n_ok}/{len(results)} enter_match", "->", out)


if __name__ == "__main__":
    main(5)
