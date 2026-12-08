"""
Full local One-leg buy API test (port 8088).

1) Hits every HTTP endpoint with real inputs and records outputs
2) Random-date /decide parity vs tuned AND-gate backtest sheet

Usage (server running: python app.py):
  python test_local_api_full.py
  python test_local_api_full.py --base-url http://127.0.0.1:8088 --n 10 --seed 42

No server (in-process Flask test_client):
  python test_local_api_full.py --inprocess

Options:
  --skip-parity   skip BT random check
  --skip-heavy    skip weekly-train dry-run / validate / parquet compact / overlay
  --n N           random BT trades (default 10)
"""
from __future__ import annotations

import argparse
import json
import sys
import traceback
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from _validate_raw_wings_vs_bt import (
    BT_SHEET,
    _build_raw_wings_from_processed,
    _oot_monday,
    _spot_vix_at,
)
from option_greeks import _load_processed_minute, clear_processed_minute_cache

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_test_local_api_full_results.json"
DEFAULT_BASE = "http://127.0.0.1:8088"


class ApiClient:
    def __init__(self, base_url: str | None = None, *, inprocess: bool = False):
        self.inprocess = bool(inprocess)
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        self._tc = None
        if self.inprocess:
            from app import app

            self._tc = app.test_client()

    def _http(
        self,
        method: str,
        path: str,
        *,
        json_body: dict | None = None,
        query: dict | None = None,
    ) -> tuple[int, dict[str, Any]]:
        if self.inprocess:
            assert self._tc is not None
            if query:
                path = path + "?" + urllib.parse.urlencode(query)
            if method == "GET":
                r = self._tc.get(path)
            else:
                r = self._tc.open(path, method=method, json=json_body)
            body = r.get_json(silent=True)
            if body is None:
                try:
                    body = {"_raw": r.get_data(as_text=True)[:2000]}
                except Exception:
                    body = {}
            return int(r.status_code), body if isinstance(body, dict) else {"_body": body}

        url = self.base_url + path
        if query:
            url += "?" + urllib.parse.urlencode(query)
        data = None
        headers = {"Accept": "application/json"}
        if json_body is not None:
            data = json.dumps(json_body).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                try:
                    parsed = json.loads(raw) if raw else {}
                except Exception:
                    parsed = {"_raw": raw[:2000]}
                return int(resp.status), parsed if isinstance(parsed, dict) else {"_body": parsed}
        except urllib.error.HTTPError as e:
            raw = e.read().decode("utf-8", errors="replace")
            try:
                parsed = json.loads(raw) if raw else {}
            except Exception:
                parsed = {"_raw": raw[:2000], "error": str(e)}
            return int(e.code), parsed if isinstance(parsed, dict) else {"_body": parsed}

    def get(self, path: str, **query: Any) -> tuple[int, dict]:
        q = {k: v for k, v in query.items() if v is not None} or None
        return self._http("GET", path, query=q)

    def post(self, path: str, body: dict | None = None) -> tuple[int, dict]:
        return self._http("POST", path, json_body=body or {})


def _ok_http(code: int) -> bool:
    return 200 <= int(code) < 300


def _record(
    results: list[dict],
    *,
    name: str,
    method: str,
    path: str,
    code: int,
    body: dict,
    expect_ok: bool = True,
    input_summary: Any = None,
) -> bool:
    ok_flag = body.get("ok")
    if expect_ok:
        passed = _ok_http(code) and (ok_flag is not False)
    else:
        passed = (not _ok_http(code)) or (ok_flag is False)
    slim = {
        k: body.get(k)
        for k in (
            "ok",
            "error",
            "note",
            "feature_source",
            "oot_week",
            "prediction_data_mode",
            "entries_today",
            "entries_remaining",
            "upserted_bars",
            "n",
            "joined_features_blocked",
        )
        if k in body
    }
    if "result" in body and isinstance(body["result"], dict):
        slim["result_action"] = body["result"].get("action")
        slim["result_reason"] = body["result"].get("reason")
    if "entry_details" in body:
        ed = body["entry_details"] or {}
        slim["entry"] = {
            "side": ed.get("side"),
            "wing_k": ed.get("wing_k"),
            "strike": ed.get("strike"),
            "pred": (body.get("result") or {}).get("pred"),
        }
    row = {
        "name": name,
        "method": method,
        "path": path,
        "http": code,
        "pass": bool(passed),
        "input": input_summary,
        "output": slim,
    }
    results.append(row)
    flag = "PASS" if passed else "FAIL"
    print(f"  [{flag}] {method} {path} -> {code} {slim.get('error') or slim.get('result_action') or ''}")
    return passed


def _pick_bt_trade(sheet: pd.DataFrame) -> pd.Series:
    recent = sheet.loc[pd.to_datetime(sheet["TradeDate"]) >= "2025-01-01"].copy()
    if recent.empty:
        recent = sheet.copy()
    return recent.sort_values("TradeDate").iloc[-1]


def _signal_ts(tr: pd.Series) -> pd.Timestamp:
    td = pd.Timestamp(tr["TradeDate"]).date()
    sig = str(tr["signal_bar"])
    if len(sig) <= 5:
        return pd.Timestamp.combine(td, pd.Timestamp(sig).time()).floor("min")
    return pd.Timestamp(f"{td} {sig}").floor("min")


def _wings_at(
    signal_ts: pd.Timestamp, expiry: pd.Timestamp, spot_px: float
) -> tuple[list[dict], float]:
    clear_processed_minute_cache()
    pdf = _load_processed_minute(int(signal_ts.year), str(signal_ts))
    if not pdf.empty:
        sub = pdf.loc[pdf["ExpiryDate"].dt.normalize() == expiry.normalize()]
        if not sub.empty and pd.notna(sub.iloc[0].get("Spot_Close")):
            spot_px = float(sub.iloc[0]["Spot_Close"])
    wings = _build_raw_wings_from_processed(
        signal_ts=signal_ts, expiry=expiry, spot_close=float(spot_px)
    )
    return wings, float(spot_px)


def run_endpoint_suite(client: ApiClient, *, skip_heavy: bool) -> dict[str, Any]:
    rows: list[dict] = []
    sheet = pd.read_csv(BT_SHEET)
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    tr = _pick_bt_trade(sheet)
    td = pd.Timestamp(tr["TradeDate"]).date()
    expiry = pd.Timestamp(tr["ExpiryDate"])
    week = _oot_monday(td)
    signal_ts = _signal_ts(tr)
    spot_px, vix_px = _spot_vix_at(signal_ts)
    wings, spot_px = _wings_at(signal_ts, expiry, spot_px)

    print(
        f"\n=== ENDPOINT SUITE (one-leg) trade_date={td} week={week} signal={signal_ts} ==="
    )

    for name, path in [
        ("health", "/health"),
        ("cache_status", "/cache/status"),
        ("strategy_config", "/strategy/config"),
        ("data_source", "/data/source"),
        ("feed_status", "/feed/status"),
        ("session_status", "/session/status"),
        ("train_weekly_status", "/train/weekly/status"),
    ]:
        code, body = client.get(path)
        _record(rows, name=name, method="GET", path=path, code=code, body=body)

    # Negative load
    code, body = client.post("/models/load", {"week": week})
    _record(
        rows,
        name="models_load_reject",
        method="POST",
        path="/models/load",
        code=code,
        body=body,
        expect_ok=False,
        input_summary={"model_upload": "missing"},
    )

    load_body = {
        "model_upload": True,
        "prediction_data_mode": "historical",
        "week": week,
    }
    code, body = client.post("/models/load", load_body)
    _record(
        rows,
        name="models_load",
        method="POST",
        path="/models/load",
        code=code,
        body=body,
        input_summary=load_body,
    )

    prep = {
        "trade_date": str(td),
        "expiry": str(expiry.date()),
        "reset_entries": True,
        "auto_from_disk": True,
    }
    code, body = client.post("/session/prepare", prep)
    _record(
        rows,
        name="session_prepare",
        method="POST",
        path="/session/prepare",
        code=code,
        body=body,
        input_summary=prep,
    )
    code, body = client.post("/session/reset", prep)
    _record(
        rows,
        name="session_reset",
        method="POST",
        path="/session/reset",
        code=code,
        body=body,
        input_summary=prep,
    )

    # cache upsert (minimal bar) + clear later
    cache_body = {
        "trade_date": str(td),
        "expiry": str(expiry.date()),
        "bars": [
            {
                "datetime": str(signal_ts),
                "spot_close": float(spot_px),
                "spot_high": float(spot_px),
                "spot_low": float(spot_px),
                "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
            }
        ],
    }
    code, body = client.post("/cache/upsert", cache_body)
    _record(
        rows,
        name="cache_upsert",
        method="POST",
        path="/cache/upsert",
        code=code,
        body=body,
        input_summary={"trade_date": str(td), "n_bars": 1},
    )

    # Re-prepare so session stays consistent after cache touch
    code, body = client.post("/session/reset", prep)
    _record(
        rows,
        name="session_reset_after_cache",
        method="POST",
        path="/session/reset",
        code=code,
        body=body,
        input_summary=prep,
    )

    snap = {
        "datetime": str(signal_ts),
        "expiry": str(expiry.date()),
        "spot_close": float(spot_px),
        "spot_high": float(spot_px),
        "spot_low": float(spot_px),
        "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
        "wings": wings,
    }
    code, body = client.post("/session/tick", snap)
    _record(
        rows,
        name="session_tick",
        method="POST",
        path="/session/tick",
        code=code,
        body=body,
        input_summary={"datetime": str(signal_ts), "n_wings": len(wings)},
    )

    feed_body = {**snap, "update_session": True}
    code, body = client.post("/feed/minute", feed_body)
    _record(
        rows,
        name="feed_minute",
        method="POST",
        path="/feed/minute",
        code=code,
        body=body,
        input_summary={"datetime": str(signal_ts), "n_wings": len(wings)},
    )
    code, body = client.get("/feed/minute", datetime=str(signal_ts))
    _record(
        rows,
        name="feed_minute_get",
        method="GET",
        path="/feed/minute",
        code=code,
        body=body,
        input_summary={"datetime": str(signal_ts)},
    )

    code, body = client.post("/features/preview", snap)
    _record(
        rows,
        name="features_preview",
        method="POST",
        path="/features/preview",
        code=code,
        body=body,
        input_summary={"datetime": str(signal_ts), "n_wings": len(wings)},
    )

    decide_body = {
        "mode": "entry",
        "use_joined_features": False,
        **snap,
    }
    code, body = client.post("/decide", decide_body)
    _record(
        rows,
        name="decide_entry",
        method="POST",
        path="/decide",
        code=code,
        body=body,
        input_summary={
            "mode": "entry",
            "datetime": str(signal_ts),
            "n_wings": len(wings),
            "bt": f"{tr['side']}{int(tr['wing_k'])}",
        },
    )
    entry_details = body.get("entry_details") or (body.get("result") or {}).get("entry_details")
    if not entry_details:
        # fabricate from BT for exit endpoint coverage
        hit = next(
            (
                w
                for w in wings
                if str(w["side"]).upper() == str(tr["side"]).upper()
                and int(w["wing_k"]) == int(tr["wing_k"])
            ),
            wings[0],
        )
        entry_details = {
            "side": str(tr["side"]).upper(),
            "wing_k": int(tr["wing_k"]),
            "strike": float(hit["strike"]),
            "expiry": str(expiry.date()),
            "entry_ts": str(signal_ts),
            "entry_premium": float(hit["option_close"]),
            "entry_spot": float(spot_px),
            "entry_i": 1,
        }

    exit_ts = signal_ts + pd.Timedelta(minutes=1)
    exit_wing = {
        "side": entry_details["side"],
        "wing_k": int(entry_details["wing_k"]),
        "strike": float(entry_details["strike"]),
        "option_close": float(entry_details.get("entry_premium", wings[0]["option_close"])),
        "oi": 0.0,
        "volume": 0.0,
    }
    exit_body = {
        "mode": "exit",
        "datetime": str(exit_ts),
        "expiry": str(expiry.date()),
        "spot_close": float(spot_px),
        "spot_high": float(spot_px),
        "spot_low": float(spot_px),
        "vix_close": float(vix_px) if np.isfinite(vix_px) else None,
        "entry_details": entry_details,
        "wings": [exit_wing],
        "mark_option_close": float(exit_wing["option_close"]),
    }
    code, body = client.post("/decide", exit_body)
    _record(
        rows,
        name="decide_exit",
        method="POST",
        path="/decide",
        code=code,
        body=body,
        input_summary={"mode": "exit", "datetime": str(exit_ts)},
    )

    code, body = client.post("/trade/force_flat", {})
    _record(rows, name="force_flat", method="POST", path="/trade/force_flat", code=code, body=body)

    code, body = client.post("/cache/clear", {})
    _record(rows, name="cache_clear", method="POST", path="/cache/clear", code=code, body=body)

    if not skip_heavy:
        code, body = client.get("/train/validate")
        _record(rows, name="train_validate", method="GET", path="/train/validate", code=code, body=body)
        code, body = client.post("/data/parquet/compact", {})
        _record(
            rows,
            name="parquet_compact",
            method="POST",
            path="/data/parquet/compact",
            code=code,
            body=body,
        )
        code, body = client.post("/data/overlay/materialize", {})
        _record(
            rows,
            name="overlay_materialize",
            method="POST",
            path="/data/overlay/materialize",
            code=code,
            body=body,
        )
        weekly = {"oot_monday": week, "execute_notebook": False}
        code, body = client.post("/train/weekly", weekly)
        _record(
            rows,
            name="train_weekly_dry",
            method="POST",
            path="/train/weekly",
            code=code,
            body=body,
            input_summary=weekly,
        )

    n_pass = sum(1 for r in rows if r.get("pass"))
    return {
        "trade_date": str(td),
        "week": week,
        "signal_ts": str(signal_ts),
        "n": len(rows),
        "n_pass": n_pass,
        "n_fail": len(rows) - n_pass,
        "cases": rows,
    }


def run_random_parity(client: ApiClient, *, n: int, seed: int) -> dict[str, Any]:
    print(f"\n=== RANDOM BT PARITY n={n} seed={seed} ===")
    rng = np.random.default_rng(seed)
    sheet = pd.read_csv(BT_SHEET)
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    recent = sheet.loc[sheet["TradeDate"] >= "2024-01-01"].copy()
    days = sorted(recent["TradeDate"].dt.normalize().unique())
    if len(days) > n:
        pick_idx = sorted(rng.choice(len(days), size=n, replace=False).tolist())
        picked = [pd.Timestamp(days[i]).normalize() for i in pick_idx]
    else:
        picked = [pd.Timestamp(d).normalize() for d in days]
    print("days:", [str(d.date()) for d in picked])

    results: list[dict] = []
    for d in picked:
        sub = recent.loc[recent["TradeDate"].dt.normalize() == d].sort_values("entry_clock")
        if sub.empty:
            continue
        tr = sub.iloc[int(rng.integers(0, len(sub)))]
        td = pd.Timestamp(tr["TradeDate"]).date()
        signal_ts = _signal_ts(tr)
        expiry = pd.Timestamp(tr["ExpiryDate"])
        week = _oot_monday(td)
        case: dict[str, Any] = {
            "trade_date": str(td),
            "signal": str(signal_ts.time()),
            "bt": f"{str(tr['side']).upper()}{int(tr['wing_k'])}",
        }
        try:
            spot_px, vix_px = _spot_vix_at(signal_ts)
            wings, spot_px = _wings_at(signal_ts, expiry, spot_px)
        except Exception as e:
            case["enter_match"] = False
            case["error"] = str(e)
            results.append(case)
            print(td, "WINGS FAIL", e)
            continue

        code, load = client.post(
            "/models/load",
            {"model_upload": True, "prediction_data_mode": "historical", "week": week},
        )
        if code != 200 or not load.get("ok"):
            case["enter_match"] = False
            case["error"] = f"load fail {code}"
            results.append(case)
            print(td, "LOAD FAIL")
            continue
        code, prep = client.post(
            "/session/reset",
            {
                "trade_date": str(td),
                "expiry": str(expiry.date()),
                "reset_entries": True,
            },
        )
        if code != 200 or not prep.get("ok"):
            case["enter_match"] = False
            case["error"] = f"prep fail {(prep or {}).get('error')}"
            results.append(case)
            print(td, "PREP FAIL", case["error"])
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
        code, dec = client.post("/decide", body)
        result = dec.get("result") or {}
        ed = dec.get("entry_details") or result.get("entry_details") or {}
        bt_side = str(tr["side"]).upper()
        bt_wing = int(float(tr["wing_k"]))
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
        case.update(
            {
                "api": f"{action} {api_side}:{api_wing}",
                "enter_match": bool(enter_match),
                "p15_match": bool(p15_ok),
                "reason": result.get("reason"),
                "src": dec.get("feature_source"),
                "http": code,
            }
        )
        results.append(case)
        print(
            f"{td} {signal_ts.time()} BT {case['bt']} | API {case['api']} | "
            f"match={enter_match} p15={p15_ok}"
        )

    n_tot = len(results)
    n_ok = sum(1 for c in results if c.get("enter_match"))
    n_p = sum(1 for c in results if c.get("p15_match"))
    return {
        "n": n_tot,
        "n_pass": n_ok,
        "n_fail": n_tot - n_ok,
        "p15_match": n_p,
        "results": results,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="One-leg local API full test")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--inprocess", action="store_true")
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-heavy", action="store_true")
    args = ap.parse_args()

    inprocess = bool(args.inprocess)
    if not inprocess:
        probe = ApiClient(args.base_url, inprocess=False)
        try:
            code, _ = probe.get("/health")
            if not _ok_http(code):
                raise RuntimeError(f"health http {code}")
            print(f"Using live server {args.base_url}")
        except Exception as e:
            print(f"Live server not reachable ({e}); falling back to --inprocess")
            inprocess = True

    client = ApiClient(args.base_url, inprocess=inprocess)
    report: dict[str, Any] = {
        "api": "one_leg",
        "base_url": None if inprocess else args.base_url,
        "inprocess": inprocess,
        "seed": args.seed,
    }

    try:
        report["endpoints"] = run_endpoint_suite(client, skip_heavy=bool(args.skip_heavy))
    except Exception as e:
        report["endpoints"] = {"error": str(e), "traceback": traceback.format_exc()}
        print("ENDPOINT SUITE ERROR:", e)

    if not args.skip_parity:
        try:
            report["parity"] = run_random_parity(client, n=int(args.n), seed=int(args.seed))
        except Exception as e:
            report["parity"] = {"error": str(e), "traceback": traceback.format_exc()}
            print("PARITY ERROR:", e)

    ep = report.get("endpoints") or {}
    pr = report.get("parity") or {}
    report["summary"] = {
        "endpoints_pass": f"{ep.get('n_pass', 0)}/{ep.get('n', 0)}",
        "parity_pass": f"{pr.get('n_pass', 0)}/{pr.get('n', 0)}" if pr else "skipped",
        "p15_pass": f"{pr.get('p15_match', 0)}/{pr.get('n', 0)}" if pr else "skipped",
    }
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nSUMMARY", report["summary"], "->", OUT)

    ep_fail = int(ep.get("n_fail") or 0) if "n_fail" in ep else 1
    pr_fail = int(pr.get("n_fail") or 0) if pr and "n_fail" in pr else 0
    return 0 if ep_fail == 0 and pr_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
