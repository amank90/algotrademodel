"""Live API scenario suite: max-entries, cooldown, TP, edges."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8088"


def post(path: str, body: dict | None = None) -> tuple[int, dict]:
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
    except Exception as e:
        return 0, {"error": str(e)}


def jload(name: str) -> dict:
    return json.loads((root / name).read_text(encoding="utf-8"))


def action(resp: dict) -> str | None:
    r = resp.get("result") or {}
    return r.get("action") or resp.get("action")


def reason(resp: dict) -> str | None:
    r = resp.get("result") or {}
    return r.get("reason") or r.get("exit_reason") or resp.get("reason") or resp.get("exit_reason")


def entry_details(resp: dict) -> dict | None:
    return resp.get("entry_details") or (resp.get("result") or {}).get("entry_details")


def check(name: str, ok: bool, detail: str, rows: list[dict]) -> None:
    rows.append({"scenario": name, "pass": ok, "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}: {detail}")


def load_hist(week: str) -> tuple[int, dict]:
    return post(
        "/models/load",
        {
            "model_upload": True,
            "prediction_data_mode": "historical",
            "week": week,
        },
    )


def main() -> None:
    rows: list[dict[str, Any]] = []

    try:
        with urllib.request.urlopen(base + "/health", timeout=10) as r:
            health = json.loads(r.read().decode())
            code = r.status
    except Exception as e:
        check("health", False, str(e), rows)
        _write(rows)
        return
    check(
        "health",
        code == 200 and health.get("ok") is True,
        f"prediction_data_mode={health.get('prediction_data_mode')} oot={health.get('oot_week')}",
        rows,
    )

    # ========== A: max 2 entries, 3rd blocked ==========
    code, load = load_hist("2026-08-10")
    check("A0_load", code == 200 and load.get("ok"), f"week={load.get('oot_week')} mode={load.get('prediction_data_mode')}", rows)
    post("/session/reset", {"trade_date": "2026-08-12", "expiry": "2026-08-25"})

    code, a1 = post("/decide", jload("_postman_real_enter.json"))
    ed1 = entry_details(a1)
    check(
        "A1_enter",
        action(a1) == "enter" and (a1.get("entries_today") == 1),
        f"action={action(a1)} entries={a1.get('entries_today')} wing={None if not ed1 else (ed1.get('side'), ed1.get('wing_k'))}",
        rows,
    )

    exit1 = jload("_postman_scenario_a_exit1.json")
    if ed1:
        exit1["entry_details"] = ed1
    code, a2 = post("/decide", exit1)
    check(
        "A2_exit",
        action(a2) == "exit" and a2.get("entries_today") == 1,
        f"action={action(a2)} reason={reason(a2)} entries={a2.get('entries_today')}",
        rows,
    )

    code, a3 = post("/decide", jload("_postman_real_enter2.json"))
    ed2 = entry_details(a3)
    check(
        "A3_enter2",
        action(a3) == "enter" and a3.get("entries_today") == 2,
        f"action={action(a3)} entries={a3.get('entries_today')} remaining={a3.get('entries_remaining')}",
        rows,
    )

    exit2 = jload("_postman_scenario_a_exit2.json")
    if ed2:
        exit2["entry_details"] = ed2
    code, a4 = post("/decide", exit2)
    check(
        "A4_exit2",
        action(a4) == "exit" and a4.get("entries_today") == 2,
        f"action={action(a4)} reason={reason(a4)} entries={a4.get('entries_today')}",
        rows,
    )

    code, a5 = post("/decide", jload("_postman_third_entry_fail.json"))
    check(
        "A5_third_blocked",
        action(a5) == "no_entry" and reason(a5) == "max_entries_reached" and a5.get("entries_remaining") == 0,
        f"action={action(a5)} reason={reason(a5)} remaining={a5.get('entries_remaining')}",
        rows,
    )

    # ========== B: take-profit ==========
    load_hist("2026-08-17")
    post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
    code, b1 = post("/decide", jload("_postman_positive_tp_entry.json"))
    edb = entry_details(b1)
    check(
        "B1_enter",
        action(b1) == "enter",
        f"action={action(b1)} entries={b1.get('entries_today')} details={None if not edb else (edb.get('side'), edb.get('wing_k'), edb.get('entry_premium'))}",
        rows,
    )
    tp_exit = jload("_postman_positive_tp_exit.json")
    if edb:
        tp_exit["entry_details"] = edb
    code, b2 = post("/decide", tp_exit)
    check(
        "B2_take_profit",
        action(b2) == "exit" and reason(b2) == "take_profit",
        f"action={action(b2)} reason={reason(b2)} ret={(b2.get('result') or {}).get('exit_return_pct')}",
        rows,
    )

    # ========== C: cooldown 15m (after B exit free_at ~ exit+15) ==========
    # B exit fixture is 10:20 -> free_at 10:35; cooldown body at 10:25
    code, c1 = post("/decide", jload("_postman_cooldown_entry.json"))
    r = c1.get("result") or {}
    check(
        "C1_cooldown",
        action(c1) == "no_entry" and reason(c1) == "in_cooldown_period",
        f"action={action(c1)} reason={reason(c1)} free_at={r.get('free_at')} mins_left={r.get('minutes_remaining')} msg={r.get('message')}",
        rows,
    )

    # After free_at, cooldown should clear (may still andgate_not_met / enter)
    after = jload("_postman_cooldown_entry.json")
    after["datetime"] = "2026-08-19 10:35:00"
    code, c2 = post("/decide", after)
    check(
        "C2_after_cooldown",
        reason(c2) != "in_cooldown_period",
        f"action={action(c2)} reason={reason(c2)} (cooldown cleared)",
        rows,
    )

    # ========== D edges ==========
    # D1: decide without prepare — load week then decide on different unset day without prepare
    # Use a fresh process state: reset isn't enough; need trade_date not prepared.
    # Force by loading and calling decide for a day without prepare after clearing via prepare fail path.
    # Simplest: session reset for day A then decide on another day without prepare for that day.
    load_hist("2026-08-10")
    # prepared for 08-12 earlier may still be active — reset 08-12 then decide 08-11 without prepare
    post("/session/reset", {"trade_date": "2026-08-12", "expiry": "2026-08-25"})
    body = jload("_postman_real_enter.json")
    body["datetime"] = "2026-08-11 11:05:00"  # same week, different day, not prepared
    code, d1 = post("/decide", body)
    check(
        "D1_no_prepare",
        code == 400 and "prepare" in str(d1.get("error", "")).lower(),
        f"http={code} error={d1.get('error')}",
        rows,
    )

    # D2: outside feed window
    post("/session/reset", {"trade_date": "2026-08-12", "expiry": "2026-08-25"})
    outside = jload("_postman_edge_outside_window.json")
    code, d2 = post("/decide", outside)
    ok_out = code == 400 or action(d2) == "no_entry" or "outside" in str(
        d2.get("error") or reason(d2) or ""
    ).lower()
    check(
        "D2_outside_window",
        ok_out,
        f"http={code} action={action(d2)} reason={reason(d2)} error={d2.get('error')}",
        rows,
    )

    # D3: missing wings
    code, d3 = post("/decide", jload("_postman_edge_missing_wings.json"))
    check(
        "D3_missing_wings",
        code == 400,
        f"http={code} error={d3.get('error')}",
        rows,
    )

    # D4: already in trade
    post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
    load_hist("2026-08-17")
    post("/session/reset", {"trade_date": "2026-08-19", "expiry": "2026-09-01"})
    code, d4a = post("/decide", jload("_postman_positive_tp_entry.json"))
    code, d4b = post("/decide", jload("_postman_positive_tp_entry.json"))
    check(
        "D4_already_in_trade",
        action(d4a) == "enter" and action(d4b) == "no_entry" and reason(d4b) == "already_in_trade",
        f"first={action(d4a)} second={action(d4b)} reason={reason(d4b)}",
        rows,
    )

    # D5: hold (open trade, no exit trigger yet)
    hold_exit = jload("_postman_hold.json")
    ed = entry_details(d4a)
    if ed:
        hold_exit["entry_details"] = ed
    code, d5 = post("/decide", hold_exit)
    check(
        "D5_hold",
        action(d5) == "hold",
        f"action={action(d5)} reason={reason(d5)}",
        rows,
    )

    _write(rows)


def _write(rows: list[dict]) -> None:
    n_pass = sum(1 for r in rows if r["pass"])
    n_fail = sum(1 for r in rows if not r["pass"])
    out = {
        "ok": n_fail == 0,
        "n_pass": n_pass,
        "n_fail": n_fail,
        "results": rows,
    }
    fp = root / "_scenario_test_results.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed -> {fp}")


if __name__ == "__main__":
    main()
