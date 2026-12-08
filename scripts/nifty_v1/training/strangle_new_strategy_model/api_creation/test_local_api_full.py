"""
Full local Strangle API test (port 8089).

1) Hits every HTTP endpoint with real inputs and records outputs
2) Random-date /decide parity vs backtest trade sheet

Usage (server running: python app.py):
  python test_local_api_full.py
  python test_local_api_full.py --base-url http://127.0.0.1:8089 --n 10 --seed 42

No server (in-process Flask test_client):
  python test_local_api_full.py --inprocess

Options:
  --skip-parity   skip BT random check
  --skip-heavy    skip weekly-train dry-run / validate / thr validate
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

from config import API_PORT, BT_OUT_DIR, STRATEGY
from market_data import load_spot, load_vix

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "_test_local_api_full_results.json"
DEFAULT_BASE = f"http://127.0.0.1:{API_PORT}"


class ApiClient:
    """HTTP client for live server, or Flask test_client when --inprocess."""

    def __init__(self, base_url: str | None = None, *, inprocess: bool = False):
        self.inprocess = bool(inprocess)
        self.base_url = (base_url or DEFAULT_BASE).rstrip("/")
        self._tc = None
        if self.inprocess:
            import app as A

            self._tc = A.app.test_client()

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
            kw: dict[str, Any] = {}
            if json_body is not None:
                kw["json"] = json_body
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
    passed = _ok_http(code) and (ok_flag is not False if expect_ok else True)
    if expect_ok is False:
        passed = (not _ok_http(code)) or (ok_flag is False)
    slim = {
        k: body.get(k)
        for k in (
            "ok",
            "error",
            "note",
            "feature_source",
            "oot_week",
            "thr_applied",
            "prediction_data_mode",
            "entries_today",
            "entries_remaining",
            "action",
        )
        if k in body
    }
    if "result" in body and isinstance(body["result"], dict):
        slim["result_action"] = body["result"].get("action")
        slim["result_reason"] = body["result"].get("reason")
    if "entry_details" in body:
        ed = body["entry_details"] or {}
        slim["entry"] = {
            "wing_k": ed.get("wing_k"),
            "p120": ed.get("p120"),
            "pe_strike": ed.get("pe_strike"),
            "ce_strike": ed.get("ce_strike"),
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


def _raw_candidates_for(ts: pd.Timestamp, expiry: str, wings: list[int]) -> list[dict]:
    from _parity_raw_vs_bt import _raw_candidates

    return _raw_candidates(ts, expiry, wings)


def run_endpoint_suite(client: ApiClient, *, skip_heavy: bool) -> dict[str, Any]:
    rows: list[dict] = []
    sheet = pd.read_csv(BT_OUT_DIR / "trade_sheet_all.csv")
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"]).dt.strftime("%Y-%m-%d")
    sheet["entry_datetime"] = pd.to_datetime(sheet["entry_datetime"])
    sheet["ExpiryDate"] = pd.to_datetime(sheet["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    sheet["oot_monday"] = pd.to_datetime(sheet["oot_monday"]).dt.strftime("%Y-%m-%d")
    tr = _pick_bt_trade(sheet)
    td = str(tr["TradeDate"])
    exp = str(tr["ExpiryDate"])
    week = str(tr["oot_monday"])
    entry_ts = pd.Timestamp(tr["entry_datetime"]).floor("min")
    wings = list(STRATEGY["wings_allow"])

    print(f"\n=== ENDPOINT SUITE (strangle) trade_date={td} week={week} entry={entry_ts} ===")

    # GET health / config / data / feed / train status (pre-load)
    for name, path in [
        ("health", "/health"),
        ("strategy_config", "/strategy/config"),
        ("data_source", "/data/source"),
        ("feed_status", "/feed/status"),
        ("session_status", "/session/status"),
        ("train_weekly_status", "/train/weekly/status"),
    ]:
        code, body = client.get(path)
        _record(rows, name=name, method="GET", path=path, code=code, body=body)

    # Negative: models/load without flag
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

    # Load models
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

    # Prepare / reset
    prep = {"trade_date": td, "expiry": exp, "reset_entries": True}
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
    code, body = client.get("/session/status")
    _record(rows, name="session_status_after", method="GET", path="/session/status", code=code, body=body)

    # Spot / VIX + candidates for feed + decide
    spot = load_spot()
    vix = load_vix()
    srow = spot.loc[spot["Datetime"] == entry_ts]
    vrow = vix.loc[vix["Datetime"] == entry_ts]
    if srow.empty:
        raise RuntimeError(f"no spot at {entry_ts}")
    spot_px = float(srow["Close"].iloc[0])
    spot_hi = float(srow["High"].iloc[0])
    spot_lo = float(srow["Low"].iloc[0])
    vix_px = float(vrow["vix_close"].iloc[0]) if len(vrow) else None
    cands = _raw_candidates_for(entry_ts, exp, wings)
    if not cands:
        raise RuntimeError(f"no raw candidates at {entry_ts}")

    feed_body = {
        "datetime": str(entry_ts),
        "expiry": exp,
        "spot_close": spot_px,
        "spot_high": spot_hi,
        "spot_low": spot_lo,
        "vix_close": vix_px if vix_px is not None else 15.0,
        "pe_close": float(cands[0]["pe_close"]),
        "ce_close": float(cands[0]["ce_close"]),
        "pe_strike": float(cands[0]["pe_strike"]),
        "ce_strike": float(cands[0]["ce_strike"]),
        "update_session": True,
    }
    code, body = client.post("/feed/minute", feed_body)
    _record(
        rows,
        name="feed_minute",
        method="POST",
        path="/feed/minute",
        code=code,
        body=body,
        input_summary={k: feed_body[k] for k in ("datetime", "expiry", "spot_close", "vix_close")},
    )
    code, body = client.get("/feed/minute", datetime=str(entry_ts))
    _record(
        rows,
        name="feed_minute_get",
        method="GET",
        path="/feed/minute",
        code=code,
        body=body,
        input_summary={"datetime": str(entry_ts)},
    )

    # Entry decide
    decide_body = {
        "mode": "entry",
        "datetime": str(entry_ts),
        "expiry": exp,
        "spot_close": spot_px,
        "spot_high": spot_hi,
        "spot_low": spot_lo,
        "vix_close": vix_px,
        "candidates": cands,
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
            "datetime": str(entry_ts),
            "n_candidates": len(cands),
            "wings": [c["wing_k"] for c in cands],
        },
    )
    entry_details = body.get("entry_details") or (body.get("result") or {}).get("entry_details")

    # Exit decide (if we have entry_details from enter, else fabricate from BT)
    if not entry_details:
        entry_details = {
            "wing_k": int(tr["wing_k"]),
            "pe_strike": float(tr["pe_strike"]),
            "ce_strike": float(tr["ce_strike"]),
            "entry_ts": str(entry_ts),
            "entry_premium": float(tr.get("entry_premium", cands[0]["pe_close"] + cands[0]["ce_close"])),
            "p120": float(tr["p120"]),
            "thr_applied": float(tr["thr_entry"]),
        }
    # next 5m mark for exit clock
    exit_ts = entry_ts + pd.Timedelta(minutes=5)
    exit_body = {
        "mode": "exit",
        "datetime": str(exit_ts),
        "expiry": exp,
        "spot_close": spot_px,
        "vix_close": vix_px,
        "pe_close": float(cands[0]["pe_close"]),
        "ce_close": float(cands[0]["ce_close"]),
        "entry_details": entry_details,
        "p_path": 0.99,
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

    if not skip_heavy:
        code, body = client.get("/train/validate")
        _record(rows, name="train_validate", method="GET", path="/train/validate", code=code, body=body)
        code, body = client.get("/train/validate_thr")
        _record(
            rows, name="train_validate_thr", method="GET", path="/train/validate_thr", code=code, body=body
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
        "trade_date": td,
        "week": week,
        "entry_ts": str(entry_ts),
        "n": len(rows),
        "n_pass": n_pass,
        "n_fail": len(rows) - n_pass,
        "cases": rows,
    }


def run_random_parity(client: ApiClient, *, n: int, seed: int) -> dict[str, Any]:
    """Random BT days via live / HTTP decide (same checks as _parity_raw_vs_bt)."""
    from _parity_raw_vs_bt import _raw_candidates

    print(f"\n=== RANDOM BT PARITY n={n} seed={seed} ===")
    sheet = pd.read_csv(BT_OUT_DIR / "trade_sheet_all.csv")
    sheet["TradeDate"] = pd.to_datetime(sheet["TradeDate"])
    sheet["entry_datetime"] = pd.to_datetime(sheet["entry_datetime"])
    sheet["ExpiryDate"] = pd.to_datetime(sheet["ExpiryDate"]).dt.strftime("%Y-%m-%d")
    sheet["oot_monday"] = pd.to_datetime(sheet["oot_monday"]).dt.strftime("%Y-%m-%d")

    rng = np.random.default_rng(seed)
    recent = sheet.loc[sheet["TradeDate"] >= "2024-01-01"].copy()
    if recent.empty:
        recent = sheet.copy()
    days = sorted(recent["TradeDate"].dt.normalize().unique())
    if len(days) > n:
        pick_idx = sorted(rng.choice(len(days), size=n, replace=False).tolist())
        picked = [pd.Timestamp(days[i]).normalize() for i in pick_idx]
    else:
        picked = [pd.Timestamp(d).normalize() for d in days]
    print("days:", [str(d.date()) for d in picked])

    spot = load_spot()
    vix = load_vix()
    wings = list(STRATEGY["wings_allow"])
    results: list[dict] = []

    for d in picked:
        sub = recent.loc[recent["TradeDate"].dt.normalize() == d]
        if sub.empty:
            continue
        tr = sub.iloc[int(rng.integers(0, len(sub)))]
        td = pd.Timestamp(tr["TradeDate"]).strftime("%Y-%m-%d")
        exp = str(tr["ExpiryDate"])
        week = str(tr["oot_monday"])
        entry_ts = pd.Timestamp(tr["entry_datetime"]).floor("min")
        case: dict[str, Any] = {
            "TradeDate": td,
            "bt_wing_k": int(tr["wing_k"]),
            "bt_p120": float(tr["p120"]),
            "checks": {},
        }

        code, load = client.post(
            "/models/load",
            {"model_upload": True, "prediction_data_mode": "historical", "week": week},
        )
        case["load_ok"] = code == 200 and bool(load.get("ok"))
        case["checks"]["thr_match"] = abs(float(load.get("thr_applied") or -1) - float(tr["thr_entry"])) < 1e-9

        code, prep = client.post(
            "/session/prepare",
            {"trade_date": td, "expiry": exp, "reset_entries": True},
        )
        case["prepare_ok"] = code == 200 and bool(prep.get("ok"))

        cands = _raw_candidates(entry_ts, exp, wings)
        srow = spot.loc[spot["Datetime"] == entry_ts]
        vrow = vix.loc[vix["Datetime"] == entry_ts]
        if srow.empty or not cands:
            case["pass"] = False
            case["error"] = "missing spot or candidates"
            results.append(case)
            print(td, "FAIL", case["error"])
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
        code, ent = client.post("/decide", body)
        res = ent.get("result") or {}
        ed = ent.get("entry_details") or res.get("entry_details") or {}
        entered = res.get("action") == "enter" and bool(ed)
        case["api"] = {
            "action": res.get("action"),
            "wing_k": ed.get("wing_k"),
            "p120": ed.get("p120"),
            "feature_source": ent.get("feature_source"),
        }
        case["checks"]["enter_action"] = entered
        if entered:
            case["checks"]["enter_wing_match"] = int(ed["wing_k"]) == int(tr["wing_k"])
            case["checks"]["enter_p120_match"] = abs(float(ed["p120"]) - float(tr["p120"])) < 1e-6
            case["checks"]["enter_thr_match"] = (
                abs(float(ed.get("thr_applied", load.get("thr_applied"))) - float(tr["thr_entry"]))
                < 1e-9
            )
            case["checks"]["enter_strikes_match"] = (
                abs(float(ed["pe_strike"]) - float(tr["pe_strike"])) < 1e-6
                and abs(float(ed["ce_strike"]) - float(tr["ce_strike"])) < 1e-6
            )
        else:
            for k in (
                "enter_wing_match",
                "enter_p120_match",
                "enter_thr_match",
                "enter_strikes_match",
            ):
                case["checks"][k] = False
        case["pass"] = all(v is True for v in case["checks"].values())
        results.append(case)
        print(
            td,
            "PASS" if case["pass"] else "FAIL",
            f"bt_w={tr['wing_k']} api_w={case['api'].get('wing_k')} "
            f"bt_p={float(tr['p120']):.4f} api_p={case['api'].get('p120')}",
        )

    n_pass = sum(1 for x in results if x.get("pass"))
    return {"n": len(results), "n_pass": n_pass, "n_fail": len(results) - n_pass, "results": results}


def main() -> int:
    ap = argparse.ArgumentParser(description="Strangle local API full test")
    ap.add_argument("--base-url", default=DEFAULT_BASE)
    ap.add_argument("--inprocess", action="store_true", help="use Flask test_client (no live server)")
    ap.add_argument("--n", type=int, default=10, help="random BT trades")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--skip-parity", action="store_true")
    ap.add_argument("--skip-heavy", action="store_true")
    args = ap.parse_args()

    inprocess = bool(args.inprocess)
    if not inprocess:
        # probe server; fall back to in-process with a clear note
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
        "api": "strangle",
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
    }
    OUT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("\nSUMMARY", report["summary"], "->", OUT)

    ep_fail = int(ep.get("n_fail") or 0) if "n_fail" in ep else 1
    pr_fail = int(pr.get("n_fail") or 0) if pr and "n_fail" in pr else 0
    return 0 if ep_fail == 0 and pr_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
