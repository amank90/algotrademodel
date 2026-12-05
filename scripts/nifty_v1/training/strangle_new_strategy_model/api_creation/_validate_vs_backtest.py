"""Compare API decide vs locked trade_sheet_all.csv on several real trades."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

from config import BT_OUT_DIR, SCORED_BOOK_DIR, STRATEGY
from feature_cache import p_path_from_scored_book, warm_path_scores_for_day
from thr_store import THR

base = "http://127.0.0.1:8089"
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
    except Exception as e:
        return 0, {"error": str(e)}


def pick_trades(df: pd.DataFrame, *, thr_ne_075: bool = False) -> pd.DataFrame:
    """Pick diverse trades. If thr_ne_075, only rows with thr_entry != 0.75."""
    base = df
    if thr_ne_075:
        base = df.loc[df["thr_entry"].round(6) != 0.75].copy()
        if base.empty:
            raise RuntimeError("no trades with thr_entry != 0.75")
        # diversify thr levels + exit reasons
        picks = []
        # one per distinct thr (up to 5), prefer path_exit then EOD then SL
        for thr, g in base.groupby(base["thr_entry"].round(6)):
            g = g.sort_values("TradeDate")
            pe = g.loc[g["exit_reason"] == "path_exit"]
            eod = g.loc[g["exit_reason"] == "hold_to_last_path"]
            sl = g.loc[g["exit_reason"] == "stop_loss_5m"]
            if len(pe):
                picks.append(pe.tail(1))
            elif len(eod):
                picks.append(eod.tail(1))
            elif len(sl):
                picks.append(sl.tail(1))
        out = pd.concat(picks, ignore_index=True).drop_duplicates(subset=["trade_id"])
        # ensure at least one path_exit and one SL if available in non-0.75 set
        extra = []
        pe_all = base.loc[base["exit_reason"] == "path_exit"].sort_values("TradeDate")
        sl_all = base.loc[base["exit_reason"] == "stop_loss_5m"].sort_values("TradeDate")
        if len(pe_all) and not (out["exit_reason"] == "path_exit").any():
            extra.append(pe_all.tail(1))
        if len(sl_all) and not (out["exit_reason"] == "stop_loss_5m").any():
            extra.append(sl_all.tail(1))
        if extra:
            out = pd.concat([out] + extra, ignore_index=True).drop_duplicates(
                subset=["trade_id"]
            )
        return out.head(8)

    rows = []
    for reason, n in [("hold_to_last_path", 2), ("path_exit", 2), ("stop_loss_5m", 1)]:
        sub = base.loc[base["exit_reason"] == reason].sort_values("TradeDate")
        recent = sub.loc[sub["TradeDate"] >= "2024-01-01"]
        use = recent if len(recent) >= n else sub
        rows.append(use.tail(n))
    return pd.concat(rows, ignore_index=True)


def expected_path_soft_exit(entry_ts: str, wing_k: int) -> dict:
    """Mirror BT: first horizon with p_path < thr_path latches that step's exit_datetime."""
    warm_path_scores_for_day(pd.Timestamp(entry_ts).date())
    entry_ts = str(pd.Timestamp(entry_ts).floor("min"))
    thr_p = float(STRATEGY["thr_path"])
    schedule = []
    for h in STRATEGY["path_horizons_min"]:
        # same formula as strategy_engine.path_model_schedule
        from strategy_engine import path_model_schedule

        break
    from strategy_engine import path_model_schedule

    for row in path_model_schedule(pd.Timestamp(entry_ts)):
        pred = row["pred_datetime"]
        exit_dt = row["scheduled_exit_datetime"]
        hit = p_path_from_scored_book(
            entry_ts=entry_ts,
            pred_ts=pred,
            wing_k=int(wing_k),
            horizon_min=int(row["horizon_min"]),
        )
        p = None if hit is None else float(hit["p_path"])
        schedule.append(
            {
                "horizon_min": int(row["horizon_min"]),
                "pred": pred,
                "exit": exit_dt,
                "p_path": p,
                "below": None if p is None else p < thr_p,
            }
        )
        if p is not None and p < thr_p:
            return {
                "expected_exit_reason": "path_exit",
                "expected_exit_datetime": exit_dt,
                "latch_p_path": p,
                "latch_pred": pred,
                "schedule": schedule,
            }
    return {
        "expected_exit_reason": "hold_to_last_path",
        "expected_exit_datetime": str(
            pd.Timestamp(entry_ts).normalize()
            + pd.Timedelta(hours=15, minutes=15)
        ),
        "latch_p_path": None,
        "latch_pred": None,
        "schedule": schedule,
    }


def main() -> None:
    sheet = pd.read_csv(BT_OUT_DIR / "trade_sheet_all.csv")
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"]).dt.strftime("%Y-%m-%d")
    sheet["entry_datetime"] = pd.to_datetime(sheet["entry_datetime"])
    sheet["exit_datetime"] = pd.to_datetime(sheet["exit_datetime"])
    sheet["ExpiryDate"] = pd.to_datetime(sheet["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    sheet["oot_monday"] = pd.to_datetime(sheet["oot_monday"]).dt.strftime("%Y-%m-%d")

    import sys

    thr_ne = "--thr-ne-075" in sys.argv
    trades = pick_trades(sheet, thr_ne_075=thr_ne)
    print(
        f"picked {len(trades)} trades"
        + (" (thr_entry != 0.75)" if thr_ne else "")
        + f": thr={sorted(trades['thr_entry'].round(6).unique().tolist())}"
    )
    results = []

    for _, tr in trades.iterrows():
        week = tr["oot_monday"]
        td = tr["TradeDate"]
        exp = tr["ExpiryDate"]
        entry_ts = str(tr["entry_datetime"].floor("min"))
        case = {
            "trade_id": int(tr["trade_id"]),
            "TradeDate": td,
            "oot_monday": week,
            "bt_entry": entry_ts,
            "bt_exit": str(tr["exit_datetime"].floor("min")),
            "bt_exit_reason": tr["exit_reason"],
            "bt_wing_k": int(tr["wing_k"]),
            "bt_p120": float(tr["p120"]),
            "bt_thr_entry": float(tr["thr_entry"]),
            "checks": {},
        }

        # thr parquet vs sheet
        api_thr = float(THR.thr_for_week(week))
        case["api_thr_applied"] = api_thr
        case["checks"]["thr_match"] = abs(api_thr - float(tr["thr_entry"])) < 1e-9

        # path expectation from scored book (independent of Flask)
        path_exp = expected_path_soft_exit(entry_ts, int(tr["wing_k"]))
        case["path_from_scored_book"] = {
            k: path_exp[k] for k in path_exp if k != "schedule"
        }
        case["path_schedule"] = path_exp["schedule"]

        if tr["exit_reason"] != "stop_loss_5m":
            # soft path / EOD should match BT exit reason + time
            case["checks"]["path_reason_match"] = (
                path_exp["expected_exit_reason"] == tr["exit_reason"]
            )
            case["checks"]["path_exit_time_match"] = (
                path_exp["expected_exit_datetime"]
                == str(tr["exit_datetime"].floor("min"))
            )
        else:
            # SL cuts path: scored-book path reason may be path/EOD; BT is SL
            case["checks"]["path_reason_match"] = None
            case["checks"]["path_exit_time_match"] = None
            case["checks"]["sl_note"] = (
                "BT exited stop_loss_5m; path soft-exit expectation is informational only"
            )

        # Live API: load + prepare + scored-book enter
        code, load = post(
            "/models/load",
            {
                "model_upload": True,
                "prediction_data_mode": "historical",
                "week": week,
            },
        )
        case["api_load_ok"] = code == 200 and bool(load.get("ok"))
        case["checks"]["load_thr_match"] = abs(
            float(load.get("thr_applied") or -1) - float(tr["thr_entry"])
        ) < 1e-9

        code, prep = post(
            "/session/reset",
            {"trade_date": td, "expiry": exp, "reset_entries": True},
        )
        case["api_prepare_ok"] = code == 200 and bool(prep.get("ok"))

        # Dummy premiums (needed by API); decision uses scored p120 + filters
        code, ent = post(
            "/decide",
            {
                "mode": "entry",
                "use_scored_book": True,
                "datetime": entry_ts,
                "expiry": exp,
                "spot_close": float(tr["pe_strike"]) + 50.0,  # rough ATM-ish
                "pe_close": 80.0,
                "ce_close": 80.0,
            },
        )
        r = (ent.get("result") or {}) if isinstance(ent, dict) else {}
        ed = ent.get("entry_details") or r.get("entry_details")
        case["api_enter"] = {
            "http": code,
            "action": r.get("action"),
            "reason": r.get("reason"),
            "wing_k": None if not ed else ed.get("wing_k"),
            "p120": None if not ed else ed.get("p120"),
            "thr_applied": None if not ed else ed.get("thr_applied"),
        }
        entered = r.get("action") == "enter" and ed is not None
        case["checks"]["enter_action"] = entered
        if entered:
            case["checks"]["enter_wing_match"] = int(ed["wing_k"]) == int(tr["wing_k"])
            case["checks"]["enter_p120_match"] = (
                abs(float(ed["p120"]) - float(tr["p120"])) < 1e-6
            )
            case["checks"]["enter_thr_match"] = (
                abs(float(ed["thr_applied"]) - float(tr["thr_entry"])) < 1e-9
            )
        else:
            case["checks"]["enter_wing_match"] = False
            case["checks"]["enter_p120_match"] = False
            case["checks"]["enter_thr_match"] = False

        # API path kick / EOD for non-SL (no p_path; scored_book)
        if entered and tr["exit_reason"] != "stop_loss_5m":
            ed_cur = ed
            path_steps_api = []
            first_match = True
            seen_preds: set[str] = set()
            # walk every path pred clock so later-horizon latch is applied
            # (skip duplicate pred timestamps, e.g. 300/360 both capped to 14:15)
            for step in path_exp["schedule"]:
                if not step.get("pred"):
                    continue
                pred_key = str(step["pred"])
                if pred_key in seen_preds:
                    continue
                seen_preds.add(pred_key)
                code, px = post(
                    "/decide",
                    {
                        "mode": "exit",
                        "datetime": step["pred"],
                        "expiry": exp,
                        "pe_close": 80.0,
                        "ce_close": 80.0,
                        "entry_details": ed_cur,
                    },
                )
                pm = px.get("path_model") or (px.get("result") or {}).get("path_model") or {}
                ed_cur = (
                    px.get("entry_details")
                    or (px.get("result") or {}).get("entry_details")
                    or ed_cur
                )
                path_steps_api.append(
                    {
                        "http": code,
                        "datetime": step["pred"],
                        "p_path": px.get("p_path"),
                        "path_action": px.get("path_action"),
                        "source": pm.get("source"),
                        "scored_p_path": step["p_path"],
                    }
                )
                if step["p_path"] is not None and px.get("p_path") is not None:
                    if abs(float(px["p_path"]) - float(step["p_path"])) >= 1e-6:
                        first_match = False
                elif step["p_path"] is not None:
                    first_match = False
                if px.get("path_action") == "latch_exit":
                    break
            case["api_path_steps"] = path_steps_api
            if path_steps_api:
                case["api_first_path"] = path_steps_api[0]
            case["checks"]["path_p_path_match"] = first_match

            # final exit at BT exit / soft_exit time
            exit_at = str(tr["exit_datetime"].floor("min"))
            soft = (ed_cur or {}).get("soft_exit_at")
            if soft and tr["exit_reason"] == "path_exit":
                exit_at = soft
            code, ex = post(
                "/decide",
                {
                    "mode": "exit",
                    "datetime": exit_at,
                    "expiry": exp,
                    "pe_close": 80.0,
                    "ce_close": 80.0,
                    "entry_details": ed_cur,
                },
            )
            rx = ex.get("result") or {}
            case["api_final_exit"] = {
                "http": code,
                "action": rx.get("action"),
                "exit_reason": rx.get("exit_reason") or rx.get("reason"),
                "p_path": ex.get("p_path"),
                "datetime": exit_at,
            }
            case["checks"]["final_exit_reason_match"] = (
                rx.get("exit_reason") == tr["exit_reason"]
            )
        elif entered and tr["exit_reason"] == "stop_loss_5m":
            # Force SL with premiums ~170/170 on entry ~80/80 -> ~-4%+; use entry credit scale
            # entry_pe/ce unknown; use 100/100 -> 170/170 like smoke
            code, sl = post(
                "/decide",
                {
                    "mode": "exit",
                    "datetime": str(tr["exit_datetime"].floor("min")),
                    "expiry": exp,
                    "pe_close": 170.0,
                    "ce_close": 170.0,
                    "entry_details": {
                        **ed,
                        "entry_pe": 100.0,
                        "entry_ce": 100.0,
                        "entry_credit": 200.0,
                    },
                },
            )
            rx = sl.get("result") or {}
            case["api_sl_probe"] = {
                "http": code,
                "action": rx.get("action"),
                "exit_reason": rx.get("exit_reason"),
                "premium_return_pct": rx.get("premium_return_pct"),
            }
            case["checks"]["sl_api_fires"] = rx.get("exit_reason") == "stop_loss_5m"

        # overall
        bool_checks = {
            k: v for k, v in case["checks"].items() if isinstance(v, bool)
        }
        case["all_bool_pass"] = all(bool_checks.values()) if bool_checks else False
        results.append(case)
        print(
            f"trade {case['trade_id']} {td} {tr['exit_reason']}: "
            f"pass={case['all_bool_pass']} checks={bool_checks}"
        )

    out = {
        "n": len(results),
        "n_pass": sum(1 for r in results if r["all_bool_pass"]),
        "n_fail": sum(1 for r in results if not r["all_bool_pass"]),
        "results": results,
    }
    fp = root / (
        "_validate_vs_backtest_thr_ne075_results.json"
        if thr_ne
        else "_validate_vs_backtest_results.json"
    )
    fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
    print("wrote", fp)
    print(f"SUMMARY {out['n_pass']}/{out['n']} passed")


if __name__ == "__main__":
    main()
