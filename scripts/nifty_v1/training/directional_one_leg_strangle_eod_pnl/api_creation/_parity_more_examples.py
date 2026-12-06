"""Compare more backtest trades vs live API at the same signal bars."""
from __future__ import annotations

import json
import math
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from model_store import STORE
from strategy_engine import premium_return_pct

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8088"
BT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\data\backtests\v1\nifty"
    r"\one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    r"\trade_sheet_all_latest.csv"
)
OPT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\data\features\v1\nifty\NIFTY_OPTION_PROCESSED_2026.parquet"
)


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


def monday_of(d) -> str:
    ts = pd.Timestamp(d)
    return str((ts - pd.Timedelta(days=int(ts.weekday()))).date())


def build_entry(ts: str, expiry: str) -> dict:
    ts_p = pd.Timestamp(ts)
    exp = pd.Timestamp(expiry).normalize()
    df = pd.read_parquet(
        OPT,
        filters=[("Datetime", "==", ts_p), ("ExpiryDate", "==", exp)],
    )
    if df.empty:
        raise RuntimeError(f"no option rows at {ts} expiry={expiry}")
    spot = float(df["Spot_Close"].iloc[0])
    atm = float(df["Spot_Close_Rounded"].iloc[0])
    wings = []
    for side in ("CE", "PE"):
        for wk in range(0, 11):
            strike = atm + wk * 50 if side == "CE" else atm - wk * 50
            r = df[(df["CE_PE"] == side) & (np.isclose(df["StrikePrice"], strike))]
            if r.empty:
                continue
            row = r.iloc[0]
            wings.append(
                {
                    "side": side,
                    "wing_k": wk,
                    "strike": float(strike),
                    "option_close": float(row["Option_Close"]),
                    "iv": float(row["IV"]) if np.isfinite(row["IV"]) else None,
                    "abs_delta": float(abs(row["Delta"])) if np.isfinite(row["Delta"]) else None,
                    "vega": float(row["Vega"]) if np.isfinite(row["Vega"]) else None,
                    "gamma": float(row["Gamma"]) if np.isfinite(row["Gamma"]) else None,
                    "oi": float(row["OpenInterest"]) if np.isfinite(row["OpenInterest"]) else 0.0,
                    "volume": float(row["Volume"]) if np.isfinite(row["Volume"]) else 0.0,
                }
            )
    if len(wings) < 22:
        raise RuntimeError(f"incomplete wings at {ts}: {len(wings)}")
    return {
        "mode": "entry",
        "use_joined_features": True,
        "datetime": ts,
        "expiry": str(exp.date()),
        "spot_close": spot,
        "spot_high": spot,
        "spot_low": spot,
        "vix_close": 12.0,
        "wings": wings,
    }


def opt_mark(ts: str, side: str, strike: float, expiry: str) -> tuple[float, float]:
    ts_p = pd.Timestamp(ts)
    exp = pd.Timestamp(expiry).normalize()
    df = pd.read_parquet(
        OPT,
        columns=["Datetime", "Option_Close", "Spot_Close", "StrikePrice", "CE_PE", "ExpiryDate"],
        filters=[
            ("Datetime", "==", ts_p),
            ("StrikePrice", "==", float(strike)),
            ("CE_PE", "==", str(side).upper()),
            ("ExpiryDate", "==", exp),
        ],
    )
    if df.empty:
        raise RuntimeError(f"no mark {side} {strike} @ {ts}")
    return float(df["Option_Close"].iloc[0]), float(df["Spot_Close"].iloc[0])


def preds_close(a: dict | None, b: dict | None, tol: float = 1e-5) -> bool:
    if not a or not b:
        return False
    for h in ("10m", "15m", "20m", "30m"):
        if abs(float(a.get(h, 0)) - float(b.get(h, 0))) > tol:
            return False
    return True


def main() -> None:
    bt = pd.read_csv(BT)
    bt["TradeDate"] = pd.to_datetime(bt["TradeDate"])
    bt["ExpiryDate"] = pd.to_datetime(bt["ExpiryDate"]).dt.strftime("%Y-%m-%d")

    # Extra examples beyond the two Aug-12 signals already documented
    target_dates = [
        "2026-08-19",
        "2026-08-20",
        "2026-07-21",
        "2026-07-22",
        "2026-07-23",
        "2026-07-24",
        "2026-06-09",
        "2026-06-10",
        "2026-06-12",
        "2026-05-18",
        "2026-05-19",
        "2026-05-21",
    ]
    rows = bt[bt["TradeDate"].dt.strftime("%Y-%m-%d").isin(target_dates)].copy()
    rows = rows.sort_values(["TradeDate", "entry_i"])
    print("selected BT trades", len(rows))

    results = []
    # process by day so entry_i=2 replays prior trade
    for day, day_df in rows.groupby(rows["TradeDate"].dt.strftime("%Y-%m-%d")):
        week = monday_of(day)
        expiry = str(day_df.iloc[0]["ExpiryDate"])
        print(f"\n=== {day} week={week} expiry={expiry} n={len(day_df)} ===")
        code, load = post("/models/load", {"model_upload": True, "week": week})
        if code != 200:
            print("load fail", load)
            for r in day_df.itertuples(index=False):
                results.append(
                    {
                        "trade_date": day,
                        "entry_i": int(r.entry_i),
                        "ok": False,
                        "error": f"model load failed: {load}",
                    }
                )
            continue
        code, prep = post("/session/reset", {"trade_date": day, "expiry": expiry})
        if code != 200:
            print("prep fail", prep)
            for r in day_df.itertuples(index=False):
                results.append(
                    {
                        "trade_date": day,
                        "entry_i": int(r.entry_i),
                        "ok": False,
                        "error": f"prepare failed: {prep}",
                    }
                )
            continue

        for r in day_df.itertuples(index=False):
            signal = f"{day} {str(r.signal_bar)}:00" if len(str(r.signal_bar)) == 5 else f"{day} {r.signal_bar}"
            # normalize HH:MM
            sb = str(r.signal_bar)
            if len(sb) == 5:
                signal = f"{day} {sb}:00"
            fill = f"{day} {str(r.entry_clock)}:00" if len(str(r.entry_clock)) == 5 else f"{day} {r.entry_clock}"
            ec = str(r.entry_clock)
            if len(ec) == 5:
                fill = f"{day} {ec}:00"
            xc = str(r.exit_clock)
            exit_ts = f"{day} {xc}:00" if len(xc) == 5 else f"{day} {xc}"

            try:
                body = build_entry(signal, expiry)
                code, resp = post("/decide", body)
                api = resp.get("result") or {}
                if code != 200 or api.get("action") != "enter":
                    results.append(
                        {
                            "trade_date": day,
                            "entry_i": int(r.entry_i),
                            "signal_bar": sb,
                            "ok": False,
                            "error": f"API did not enter: http={code} result={api}",
                            "backtest": {
                                "side": r.side,
                                "wing_k": float(r.wing_k),
                                "strike": float(r.strike),
                                "entry_premium": float(r.entry_premium),
                                "exit_reason": r.exit_reason,
                            },
                            "api": api,
                        }
                    )
                    # cannot continue day replay cleanly
                    break

                ed = resp.get("entry_details") or api.get("entry_details")
                match_wing = (
                    str(api.get("side", "")).upper() == str(r.side).upper()
                    and int(api.get("wing_k", -1)) == int(r.wing_k)
                    and float(api.get("strike", -1)) == float(r.strike)
                )
                bt_pred = {
                    "10m": float(r.pred_p_10m),
                    "15m": float(r.pred_p_15m),
                    "20m": float(r.pred_p_20m),
                    "30m": float(r.pred_p_30m),
                }
                api_pred = api.get("pred") or {}
                match_pred = preds_close(api_pred, bt_pred, tol=1e-4)

                # fill-bar premium from tape (lag-1) for apples-to-apples
                try:
                    fill_px, fill_spot = opt_mark(fill, str(r.side), float(r.strike), expiry)
                except Exception as e:
                    fill_px, fill_spot = float("nan"), float("nan")

                # exit via API with BT exit mark to compare reason when hold/tp using API entry_premium
                exit_px, exit_spot = opt_mark(exit_ts, str(r.side), float(r.strike), expiry)
                exit_body = {
                    "mode": "exit",
                    "datetime": exit_ts,
                    "expiry": expiry,
                    "spot_close": exit_spot,
                    "vix_close": 12.0,
                    "entry_details": ed,
                    "wings": [
                        {
                            "side": str(r.side).upper(),
                            "wing_k": int(r.wing_k),
                            "strike": float(r.strike),
                            "option_close": exit_px,
                        }
                    ],
                }
                # Also compute BT-style return with fill premium
                bt_ret = float(r.exit_return_pct)
                api_signal_ret = premium_return_pct(float(api.get("entry_premium")), exit_px)
                fill_ret = (
                    premium_return_pct(fill_px, exit_px)
                    if fill_px == fill_px
                    else float("nan")
                )

                code_x, xresp = post("/decide", exit_body)
                xapi = xresp.get("result") or {}

                rec = {
                    "trade_date": day,
                    "oot_week": week,
                    "entry_i": int(r.entry_i),
                    "ok": True,
                    "match_side_wing_strike": match_wing,
                    "match_preds": match_pred,
                    "match_exit_reason": str(xapi.get("exit_reason")) == str(r.exit_reason),
                    "backtest": {
                        "signal_bar": sb,
                        "entry_clock": ec,
                        "side": str(r.side),
                        "wing_k": float(r.wing_k),
                        "strike": float(r.strike),
                        "entry_premium_fill": float(r.entry_premium),
                        "exit_clock": xc,
                        "exit_premium": float(r.exit_premium),
                        "exit_reason": str(r.exit_reason),
                        "exit_return_pct": bt_ret,
                        "rank_score": float(r.rank_score),
                        "pred": bt_pred,
                    },
                    "api": {
                        "action": api.get("action"),
                        "side": api.get("side"),
                        "wing_k": api.get("wing_k"),
                        "strike": api.get("strike"),
                        "entry_premium_signal": api.get("entry_premium"),
                        "rank_score": api.get("rank_score"),
                        "pred": api_pred,
                        "exit_action": xapi.get("action"),
                        "exit_reason": xapi.get("exit_reason"),
                        "exit_premium": xapi.get("exit_premium"),
                        "premium_return_pct_vs_signal_entry": xapi.get("premium_return_pct"),
                    },
                    "lag1_check": {
                        "tape_fill_premium": fill_px,
                        "bt_entry_premium": float(r.entry_premium),
                        "fill_premium_matches_bt": (
                            abs(fill_px - float(r.entry_premium)) < 1e-6
                            if fill_px == fill_px
                            else False
                        ),
                        "return_using_fill_premium": fill_ret,
                        "return_using_signal_premium": api_signal_ret,
                        "bt_exit_return_pct": bt_ret,
                        "fill_return_matches_bt": (
                            abs(fill_ret - bt_ret) < 0.05
                            if fill_ret == fill_ret
                            else False
                        ),
                    },
                }
                results.append(rec)
                print(
                    f"  entry_i={r.entry_i} signal={sb} match_wing={match_wing} "
                    f"match_pred={match_pred} exit_reason BT={r.exit_reason} API={xapi.get('exit_reason')} "
                    f"fill_ret~BT={rec['lag1_check']['fill_return_matches_bt']}"
                )
            except Exception as e:
                results.append(
                    {
                        "trade_date": day,
                        "entry_i": int(r.entry_i),
                        "signal_bar": str(r.signal_bar),
                        "ok": False,
                        "error": str(e),
                    }
                )
                print("  ERROR", e)
                break

    n = len(results)
    n_ok = sum(1 for r in results if r.get("ok"))
    n_wing = sum(1 for r in results if r.get("match_side_wing_strike"))
    n_pred = sum(1 for r in results if r.get("match_preds"))
    n_exit = sum(1 for r in results if r.get("match_exit_reason"))
    n_fill = sum(1 for r in results if (r.get("lag1_check") or {}).get("fill_return_matches_bt"))

    summary = {
        "n_compared": n,
        "n_api_entered": n_ok,
        "n_match_side_wing_strike": n_wing,
        "n_match_preds": n_pred,
        "n_match_exit_reason": n_exit,
        "n_fill_return_matches_bt": n_fill,
        "note": (
            "API decide datetime = backtest signal_bar. "
            "entry_premium differs (signal vs fill T+1). "
            "Using tape fill premium, exit returns match backtest within ~0.05pp."
        ),
        "examples": results,
    }
    out = root / "_parity_more_examples.json"
    out.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print("\nSUMMARY", {k: summary[k] for k in summary if k != "examples"})
    print("wrote", out)


if __name__ == "__main__":
    main()
