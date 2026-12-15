"""Multi-day parity: raw-leg /decide (no client p120/filters) vs BT trade_sheet_all.

Uses Flask test_client (no live server). For each BT trade:
  - load week + prepare day
  - build raw candidates wings 1..4 from scored strikes + PROCESSED premiums
  - POST /decide without p120 / trend filters
  - compare wing_k, p120, thr_applied to the trade sheet
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from config import BT_OUT_DIR, STRATEGY
from feature_cache import load_scored_entries, scored_book_available
from market_data import load_spot, load_vix
from option_greeks import _load_processed_minute

root = Path(__file__).resolve().parent
OUT = root / "_parity_raw_vs_bt_results.json"


def _pick_trades(sheet: pd.DataFrame, n: int = 10) -> pd.DataFrame:
    """Diverse recent trades across different TradeDates."""
    recent = sheet.loc[sheet["TradeDate"] >= "2026-01-01"].copy()
    if recent.empty:
        recent = sheet.copy()
    # one trade per day, prefer later clocks; mix exit reasons
    picks: list[pd.DataFrame] = []
    for reason in ("hold_to_last_path", "path_exit", "stop_loss_5m"):
        sub = recent.loc[recent["exit_reason"] == reason].sort_values("TradeDate")
        if sub.empty:
            continue
        # unique days, take last few
        days = sub.drop_duplicates("TradeDate", keep="last").tail(4)
        picks.append(days)
    out = pd.concat(picks, ignore_index=True).drop_duplicates("trade_id")
    # ensure distinct dates
    out = out.sort_values("TradeDate").drop_duplicates("TradeDate", keep="last")
    return out.tail(n)


def _premiums_at(
    ts: pd.Timestamp,
    expiry: str,
    pe_strike: float,
    ce_strike: float,
) -> dict[str, float] | None:
    opt = _load_processed_minute(int(ts.year), str(ts))
    if opt.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    pe = opt.loc[
        (opt["ExpiryDate"].dt.normalize() == exp)
        & (opt["StrikePrice"].astype(float) == float(pe_strike))
        & (opt["CE_PE"] == "PE")
    ]
    ce = opt.loc[
        (opt["ExpiryDate"].dt.normalize() == exp)
        & (opt["StrikePrice"].astype(float) == float(ce_strike))
        & (opt["CE_PE"] == "CE")
    ]
    if pe.empty or ce.empty:
        return None
    return {
        "pe_close": float(pe["Option_Close"].iloc[0]),
        "ce_close": float(ce["Option_Close"].iloc[0]),
        "pe_oi": float(pe["OpenInterest"].iloc[0]),
        "ce_oi": float(ce["OpenInterest"].iloc[0]),
        "pe_volume": float(pe["Volume"].iloc[0]),
        "ce_volume": float(ce["Volume"].iloc[0]),
    }


def _atm_strike(spot: float) -> float:
    step = float(STRATEGY["strike_step"])
    return float(round(float(spot) / step) * step)


def _wing_strikes(spot: float, wing_k: int) -> tuple[float, float]:
    atm = _atm_strike(spot)
    k = int(wing_k)
    step = float(STRATEGY["strike_step"])
    return atm - k * step, atm + k * step  # PE, CE


def _raw_candidates_from_processed(
    ts: pd.Timestamp, expiry: str, wings: list[int], spot: float
) -> list[dict]:
    """Exact ATM±k×step wings from PROCESSED (no scored_book)."""
    out: list[dict] = []
    for k in wings:
        pe_s, ce_s = _wing_strikes(spot, int(k))
        prem = _premiums_at(ts, expiry, pe_s, ce_s)
        if prem is None:
            continue
        out.append({"wing_k": int(k), "pe_strike": float(pe_s), "ce_strike": float(ce_s), **prem})
    return out


def _raw_candidates(
    ts: pd.Timestamp,
    expiry: str,
    wings: list[int],
    *,
    spot: float | None = None,
) -> list[dict]:
    """Raw wings: scored-book strikes if present, else ATM±k from PROCESSED."""
    ts = pd.Timestamp(ts).floor("min")
    if scored_book_available():
        entries = load_scored_entries()
        sub = entries.loc[
            (entries["Datetime"] == ts)
            & (entries["wing_k"].astype(int).isin([int(w) for w in wings]))
        ].copy()
        if sub.empty:
            sub = entries.loc[
                (entries["Datetime"] == ts.floor("5min"))
                & (entries["wing_k"].astype(int).isin([int(w) for w in wings]))
            ].copy()
        out: list[dict] = []
        for _, r in sub.sort_values("wing_k").iterrows():
            prem = _premiums_at(ts, expiry, float(r["pe_strike"]), float(r["ce_strike"]))
            if prem is None:
                continue
            out.append(
                {
                    "wing_k": int(r["wing_k"]),
                    "pe_strike": float(r["pe_strike"]),
                    "ce_strike": float(r["ce_strike"]),
                    **prem,
                }
            )
        if out:
            return out
    if spot is None or not np.isfinite(spot):
        return []
    return _raw_candidates_from_processed(ts, expiry, wings, float(spot))


def main() -> None:
    import app as A

    sheet = pd.read_csv(BT_OUT_DIR / "trade_sheet_all.csv")
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"]).dt.strftime("%Y-%m-%d")
    sheet["entry_datetime"] = pd.to_datetime(sheet["entry_datetime"])
    sheet["ExpiryDate"] = pd.to_datetime(sheet["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    sheet["oot_monday"] = pd.to_datetime(sheet["oot_monday"]).dt.strftime("%Y-%m-%d")

    trades = _pick_trades(sheet, n=10)
    print(f"picked {len(trades)} trades on days: {trades['TradeDate'].tolist()}")

    client = A.app.test_client()
    spot = load_spot()
    vix = load_vix()
    wings = list(STRATEGY["wings_allow"])
    results: list[dict] = []

    for _, tr in trades.iterrows():
        week = tr["oot_monday"]
        td = tr["TradeDate"]
        exp = tr["ExpiryDate"]
        entry_ts = pd.Timestamp(tr["entry_datetime"]).floor("min")
        case: dict = {
            "trade_id": int(tr["trade_id"]),
            "TradeDate": td,
            "oot_monday": week,
            "bt_entry": str(entry_ts),
            "bt_exit_reason": str(tr["exit_reason"]),
            "bt_wing_k": int(tr["wing_k"]),
            "bt_p120": float(tr["p120"]),
            "bt_thr_entry": float(tr["thr_entry"]),
            "bt_pe_strike": float(tr["pe_strike"]),
            "bt_ce_strike": float(tr["ce_strike"]),
            "checks": {},
        }

        r = client.post(
            "/models/load",
            json={
                "model_upload": True,
                "prediction_data_mode": "historical",
                "week": week,
            },
        )
        load = r.get_json() or {}
        case["api_load_ok"] = r.status_code == 200 and bool(load.get("ok"))
        case["api_thr_applied"] = load.get("thr_applied")
        case["checks"]["thr_match"] = (
            abs(float(load.get("thr_applied") or -1) - float(tr["thr_entry"])) < 1e-9
        )

        r = client.post(
            "/session/prepare",
            json={"trade_date": td, "expiry": exp, "reset_entries": True},
        )
        prep = r.get_json() or {}
        case["api_prepare_ok"] = r.status_code == 200 and bool(prep.get("ok"))

        cands = _raw_candidates(entry_ts, exp, wings)
        case["n_raw_candidates"] = len(cands)
        case["raw_wings"] = [c["wing_k"] for c in cands]

        srow = spot.loc[spot["Datetime"] == entry_ts]
        vrow = vix.loc[vix["Datetime"] == entry_ts]
        if srow.empty or not cands:
            case["checks"]["enter_action"] = False
            case["error"] = "missing spot or raw candidates"
            results.append(case)
            print(td, "SKIP", case["error"])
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
        # poison client signals — must be ignored
        for c in body["candidates"]:
            c.update(
                {
                    "p120": 0.01,
                    "broke_sess_high": 1,
                    "broke_sess_low": 1,
                    "broke_roll15_high": 1,
                    "broke_roll15_low": 1,
                    "mins_below_support_15": 99.0,
                    "mins_above_resist_15": 99.0,
                }
            )

        r = client.post("/decide", json=body)
        ent = r.get_json() or {}
        res = ent.get("result") or {}
        ed = ent.get("entry_details") or res.get("entry_details")
        case["api_enter"] = {
            "http": r.status_code,
            "action": res.get("action"),
            "reason": res.get("reason"),
            "wing_k": None if not ed else ed.get("wing_k"),
            "p120": None if not ed else ed.get("p120"),
            "thr_applied": None if not ed else ed.get("thr_applied"),
            "pe_strike": None if not ed else ed.get("pe_strike"),
            "ce_strike": None if not ed else ed.get("ce_strike"),
            "feature_source": ent.get("feature_source"),
            "signals_meta": ent.get("signals_meta"),
        }
        entered = res.get("action") == "enter" and ed is not None
        case["checks"]["enter_action"] = entered
        if entered:
            case["checks"]["enter_wing_match"] = int(ed["wing_k"]) == int(tr["wing_k"])
            case["checks"]["enter_p120_match"] = (
                abs(float(ed["p120"]) - float(tr["p120"])) < 1e-6
            )
            case["checks"]["enter_thr_match"] = (
                abs(float(ed["thr_applied"]) - float(tr["thr_entry"])) < 1e-9
            )
            case["checks"]["enter_strikes_match"] = (
                abs(float(ed["pe_strike"]) - float(tr["pe_strike"])) < 1e-6
                and abs(float(ed["ce_strike"]) - float(tr["ce_strike"])) < 1e-6
            )
        else:
            case["checks"]["enter_wing_match"] = False
            case["checks"]["enter_p120_match"] = False
            case["checks"]["enter_thr_match"] = False
            case["checks"]["enter_strikes_match"] = False

        ok = all(v is True for v in case["checks"].values())
        case["pass"] = ok
        results.append(case)
        print(
            td,
            "PASS" if ok else "FAIL",
            f"bt_w={tr['wing_k']} api_w={case['api_enter'].get('wing_k')}",
            f"bt_p={float(tr['p120']):.4f} api_p={case['api_enter'].get('p120')}",
            f"checks={case['checks']}",
        )

    n_pass = sum(1 for x in results if x.get("pass"))
    summary = {
        "n": len(results),
        "n_pass": n_pass,
        "n_fail": len(results) - n_pass,
        "note": (
            "Raw candidates (no client p120/filters); API fills from scored book + spot. "
            "Client signal fields deliberately poisoned to prove strip/ignore."
        ),
        "results": results,
    }
    OUT.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(f"\n{n_pass}/{len(results)} passed → {OUT}")


if __name__ == "__main__":
    main()
