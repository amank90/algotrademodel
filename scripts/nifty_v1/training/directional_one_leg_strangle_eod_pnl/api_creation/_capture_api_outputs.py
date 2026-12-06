"""Run verified scenarios, compare to backtest trade sheet, write outputs JSON."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8088"
BT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\data\backtests\v1\nifty"
    r"\one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    r"\trade_sheet_all_latest.csv"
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


def jload(name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def slim_result(resp: dict) -> dict:
    """Keep decision-relevant fields for the doc."""
    out = {
        "ok": resp.get("ok"),
        "http_ok": True,
        "datetime": resp.get("datetime"),
        "mode": resp.get("mode"),
        "feature_source": resp.get("feature_source"),
        "entries_today": resp.get("entries_today"),
        "entries_remaining": resp.get("entries_remaining"),
        "max_entries_per_day": resp.get("max_entries_per_day"),
        "result": resp.get("result"),
    }
    if resp.get("entry_details") is not None:
        out["entry_details"] = resp["entry_details"]
    if resp.get("error"):
        out["error"] = resp["error"]
    return out


def main() -> None:
    bt = pd.read_csv(BT)
    bt["TradeDate"] = pd.to_datetime(bt["TradeDate"]).dt.date
    outputs: dict = {"backtest_file": str(BT), "scenarios": {}, "parity": []}

    # ---------- Scenario A ----------
    post("/models/load", {"model_upload": True, "week": "2026-08-10"})
    post("/session/reset", {"trade_date": "2026-08-12", "expiry": "2026-08-25"})
    a = {}
    code, a["A1_enter"] = post("/decide", jload("_postman_real_enter.json"))
    ed1 = a["A1_enter"].get("entry_details") or (a["A1_enter"].get("result") or {}).get(
        "entry_details"
    )
    exit1 = jload("_postman_scenario_a_exit1.json")
    if ed1:
        exit1["entry_details"] = ed1
    code, a["A2_exit"] = post("/decide", exit1)
    code, a["A3_enter"] = post("/decide", jload("_postman_real_enter2.json"))
    ed2 = a["A3_enter"].get("entry_details") or (a["A3_enter"].get("result") or {}).get(
        "entry_details"
    )
    exit2 = jload("_postman_scenario_a_exit2.json")
    if ed2:
        exit2["entry_details"] = ed2
    code, a["A4_exit"] = post("/decide", exit2)
    code, a["A5_third"] = post("/decide", jload("_postman_third_entry_fail.json"))
    outputs["scenarios"]["A"] = {k: slim_result(v) for k, v in a.items()}

    # parity Aug 12
    day = pd.Timestamp("2026-08-12").date()
    sub = bt[bt["TradeDate"] == day].sort_values("entry_i")
    for i, row in enumerate(sub.itertuples(index=False), start=1):
        api_key = "A1_enter" if i == 1 else "A3_enter"
        api = a[api_key].get("result") or {}
        outputs["parity"].append(
            {
                "trade_date": str(day),
                "backtest_entry_i": int(row.entry_i),
                "backtest": {
                    "signal_bar": str(row.signal_bar),
                    "entry_clock": str(row.entry_clock),
                    "side": str(row.side),
                    "wing_k": float(row.wing_k),
                    "strike": float(row.strike),
                    "entry_premium": float(row.entry_premium),
                    "exit_clock": str(row.exit_clock),
                    "exit_premium": float(row.exit_premium),
                    "exit_reason": str(row.exit_reason),
                    "exit_return_pct": float(row.exit_return_pct),
                    "rank_score": float(row.rank_score),
                    "pred": {
                        "10m": float(row.pred_p_10m),
                        "15m": float(row.pred_p_15m),
                        "20m": float(row.pred_p_20m),
                        "30m": float(row.pred_p_30m),
                    },
                },
                "api_call_datetime": "2026-08-12 "
                + ("11:05:00" if i == 1 else "13:43:00"),
                "api": {
                    "action": api.get("action"),
                    "side": api.get("side"),
                    "wing_k": api.get("wing_k"),
                    "strike": api.get("strike"),
                    "entry_premium": api.get("entry_premium"),
                    "entry_ts": api.get("entry_ts"),
                    "rank_score": api.get("rank_score"),
                    "pred": api.get("pred"),
                },
                "match_side_wing_strike": (
                    str(api.get("side")).upper() == str(row.side).upper()
                    and int(api.get("wing_k", -1)) == int(row.wing_k)
                    and float(api.get("strike", -1)) == float(row.strike)
                ),
                "note": (
                    "Backtest fills next minute after signal_bar (lag-1). "
                    "API /decide datetime is treated as signal+entry_ts with "
                    "signal-bar option_close as entry_premium, so premiums/returns "
                    "can differ while side/wing/strike should match signal_bar."
                ),
            }
        )

    # ---------- Scenario B + hold + TP ----------
    post("/models/load", {"model_upload": True, "week": "2026-08-17"})
    post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
    b = {}
    code, b["B1_enter"] = post("/decide", jload("_postman_positive_tp_entry.json"))
    edb = b["B1_enter"].get("entry_details") or (b["B1_enter"].get("result") or {}).get(
        "entry_details"
    )
    hold = jload("_postman_hold.json")
    if edb:
        hold["entry_details"] = edb
    code, b["B2_hold"] = post("/decide", hold)
    tp_exit = jload("_postman_positive_tp_exit.json")
    if edb:
        tp_exit["entry_details"] = edb
    code, b["B3_tp_exit"] = post("/decide", tp_exit)
    outputs["scenarios"]["B"] = {k: slim_result(v) for k, v in b.items()}

    # Aug 19 backtest vs API at 10:05 (demo TP path - may NOT match BT trade path)
    day2 = pd.Timestamp("2026-08-19").date()
    sub2 = bt[bt["TradeDate"] == day2].sort_values("entry_i")
    outputs["parity_aug19_note"] = {
        "backtest_trades": [
            {
                "entry_i": int(r.entry_i),
                "signal_bar": str(r.signal_bar),
                "entry_clock": str(r.entry_clock),
                "side": str(r.side),
                "wing_k": float(r.wing_k),
                "strike": float(r.strike),
                "entry_premium": float(r.entry_premium),
                "exit_clock": str(r.exit_clock),
                "exit_premium": float(r.exit_premium),
                "exit_reason": str(r.exit_reason),
                "exit_return_pct": float(r.exit_return_pct),
            }
            for r in sub2.itertuples(index=False)
        ],
        "api_demo_B1": slim_result(b["B1_enter"]),
        "explanation": (
            "Backtest first trade signals 09:49 / fills 09:50 PE10, exits hold_15m at 10:05. "
            "API Scenario B starts flat at 10:05 and can enter PE10 then — that is a demo path "
            "for take_profit mechanics, not the same session state as the backtest day path. "
            "For parity use signal bars 09:49 and 10:19 after respecting open trade + cooldown."
        ),
    }

    # Parity-aligned Aug 19: enter at 09:49 signal (need body) - build from joined if fixture missing
    # Use first BT trade signal via positive path: load wings from existing enter template shifted
    # Quick: call decide on a constructed minute using feature cache via use_joined + wings from opt tape
    try:
        from feature_cache import load_joined_feature_rows
        import numpy as np

        opt_fp = Path(
            r"c:\Users\gargk\Documents\algotrade_study_new\data\features\v1\nifty\NIFTY_OPTION_PROCESSED_2026.parquet"
        )

        def build_entry(ts: str, expiry: str) -> dict:
            ts_p = pd.Timestamp(ts)
            exp = pd.Timestamp(expiry).normalize()
            df = pd.read_parquet(
                opt_fp,
                filters=[("Datetime", "==", ts_p), ("ExpiryDate", "==", exp)],
            )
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
                            "iv": float(row["IV"]),
                            "abs_delta": float(abs(row["Delta"])),
                            "vega": float(row["Vega"]),
                            "gamma": float(row["Gamma"]),
                            "oi": float(row["OpenInterest"]),
                            "volume": float(row["Volume"]),
                        }
                    )
            return {
                "mode": "entry",
                "use_joined_features": True,
                "datetime": ts,
                "expiry": expiry,
                "spot_close": spot,
                "spot_high": spot,
                "spot_low": spot,
                "vix_close": 11.5,
                "wings": wings,
            }

        post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
        e0949 = build_entry("2026-08-19 09:49:00", "2026-09-01")
        (root / "_postman_parity_20260819_0949_entry.json").write_text(
            json.dumps(e0949, indent=2), encoding="utf-8"
        )
        code, r0949 = post("/decide", e0949)
        outputs["parity_aligned_aug19"] = {
            "B_signal_0949": slim_result(r0949),
            "backtest_trade_1_signal": "09:49",
            "match_side_wing_strike": False,
        }
        api = r0949.get("result") or {}
        if sub2 is not None and len(sub2):
            row = sub2.iloc[0]
            outputs["parity_aligned_aug19"]["match_side_wing_strike"] = (
                str(api.get("side", "")).upper() == str(row.side).upper()
                and int(api.get("wing_k", -1)) == int(row.wing_k)
                and float(api.get("strike", -1)) == float(row.strike)
            )
            outputs["parity_aligned_aug19"]["backtest"] = {
                "side": str(row.side),
                "wing_k": float(row.wing_k),
                "strike": float(row.strike),
                "entry_premium_fill": float(row.entry_premium),
            }
            outputs["parity_aligned_aug19"]["api"] = {
                "side": api.get("side"),
                "wing_k": api.get("wing_k"),
                "strike": api.get("strike"),
                "entry_premium_signal_bar": api.get("entry_premium"),
            }
    except Exception as e:
        outputs["parity_aligned_aug19"] = {"error": str(e)}

    # ---------- Scenario C cooldown ----------
    post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
    code, _ = post("/decide", jload("_postman_positive_tp_entry.json"))
    code, _ = post("/decide", jload("_postman_positive_tp_exit.json"))
    code, c1 = post("/decide", jload("_postman_cooldown_entry.json"))
    outputs["scenarios"]["C"] = {"C1_cooldown_entry": slim_result(c1)}

    # ---------- Edge samples ----------
    post("/models/load", {"model_upload": True, "week": "2026-08-10"})
    edges = {}
    # D2 wrong week
    code, edges["D2_wrong_week"] = post(
        "/session/prepare", {"trade_date": "2026-09-01", "expiry": "2026-09-08"}
    )
    edges["D2_wrong_week"] = {
        "http_status": code,
        "error": edges["D2_wrong_week"].get("error")
        or edges["D2_wrong_week"].get("message")
        or edges["D2_wrong_week"],
    }
    post("/session/reset", {"trade_date": "2026-08-12", "expiry": "2026-08-25"})
    code, edges["D4_missing_wings"] = post(
        "/decide", jload("_postman_edge_missing_wings.json")
    )
    edges["D4_missing_wings"] = {
        "http_status": code,
        "error": edges["D4_missing_wings"].get("error"),
    }
    code, edges["D5_missing_oi"] = post(
        "/decide", jload("_postman_edge_missing_oi_volume.json")
    )
    edges["D5_missing_oi"] = {
        "http_status": code,
        "error": edges["D5_missing_oi"].get("error"),
    }
    code, edges["D6_exit_no_details"] = post(
        "/decide", jload("_postman_edge_exit_no_entry_details.json")
    )
    edges["D6_exit_no_details"] = {
        "http_status": code,
        "error": edges["D6_exit_no_details"].get("error"),
    }
    code, edges["D8_andgate"] = post("/decide", jload("_postman_third_entry_fail.json"))
    edges["D8_andgate"] = slim_result(edges["D8_andgate"])
    outputs["scenarios"]["D"] = edges

    out_fp = root / "_api_scenario_outputs.json"
    out_fp.write_text(json.dumps(outputs, indent=2, default=str), encoding="utf-8")
    print("wrote", out_fp)
    # print parity summary
    for p in outputs["parity"]:
        print(
            "parity",
            p["trade_date"],
            "entry_i",
            p["backtest_entry_i"],
            "match",
            p["match_side_wing_strike"],
            "BT",
            p["backtest"]["side"],
            p["backtest"]["wing_k"],
            p["backtest"]["entry_premium"],
            "API",
            p["api"]["side"],
            p["api"]["wing_k"],
            p["api"]["entry_premium"],
        )
    pa = outputs.get("parity_aligned_aug19") or {}
    print("aug19 09:49 match", pa.get("match_side_wing_strike"), pa.get("api"), pa.get("backtest"))


if __name__ == "__main__":
    main()
