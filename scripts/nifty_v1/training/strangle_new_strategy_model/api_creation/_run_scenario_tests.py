"""Live API scenario suite for short-strangle week60 + 5m SL (:8089)."""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

root = Path(__file__).resolve().parent
base = "http://127.0.0.1:8089"

WEEK = "2026-08-10"
TD = "2026-08-12"  # Wed in OOT week
EXPIRY = "2026-08-25"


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


def get(path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(base + path, timeout=30) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        try:
            payload = json.loads(e.read().decode())
        except Exception:
            payload = {"error": str(e)}
        return e.code, payload
    except Exception as e:
        return 0, {"error": str(e)}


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
    print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")


def cand(
    *,
    wing_k: int = 1,
    pe_close: float = 100.0,
    ce_close: float = 100.0,
    p120: float = 0.95,
    broke_sess: int = 0,
    broke_roll: int = 0,
    sr_mins: float = 0.0,
) -> dict[str, Any]:
    return {
        "wing_k": wing_k,
        "pe_strike": 23950.0,
        "ce_strike": 24050.0,
        "pe_close": pe_close,
        "ce_close": ce_close,
        "spot_close": 24000.0,
        "p120": p120,
        "broke_sess_high": broke_sess,
        "broke_sess_low": 0,
        "broke_roll15_high": broke_roll,
        "broke_roll15_low": 0,
        "mins_below_support_15": sr_mins / 2.0,
        "mins_above_resist_15": sr_mins / 2.0,
        "expiry": EXPIRY,
    }


def decide_entry(dt: str, candidates: list[dict] | None = None, **extra: Any) -> tuple[int, dict]:
    body: dict[str, Any] = {
        "mode": "entry",
        "datetime": dt,
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "vix_close": 12.0,
        "candidates": candidates or [cand()],
    }
    body.update(extra)
    return post("/decide", body)


def decide_exit(
    dt: str,
    *,
    pe: float,
    ce: float,
    ed: dict | None = None,
    p_path: float | None = None,
    mode: str = "exit",
) -> tuple[int, dict]:
    body: dict[str, Any] = {
        "mode": mode,
        "datetime": dt,
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "pe_close": pe,
        "ce_close": ce,
    }
    if ed is not None:
        body["entry_details"] = ed
    if p_path is not None:
        body["p_path"] = p_path
    return post("/decide", body)


def load_hist(week: str = WEEK) -> tuple[int, dict]:
    return post(
        "/models/load",
        {"model_upload": True, "prediction_data_mode": "historical", "week": week},
    )


def prepare(td: str = TD, reset: bool = True) -> tuple[int, dict]:
    path = "/session/reset" if reset else "/session/prepare"
    return post(path, {"trade_date": td, "expiry": EXPIRY, "reset_entries": reset})


def main() -> None:
    rows: list[dict[str, Any]] = []

    code, health = get("/health")
    check(
        "H1_health",
        code == 200 and health.get("ok") is True,
        f"mode={health.get('prediction_data_mode')} oot={health.get('oot_week')} tag={health.get('strategy_tag')}",
        rows,
    )
    if code != 200:
        _write(rows)
        return

    code, cfg = get("/strategy/config")
    s = (cfg.get("strategy") or {}) if code == 200 else {}
    check(
        "H2_strategy_config",
        code == 200
        and s.get("tag") == "b072_a070_lb60_w1234_sr5"
        and float(s.get("sl_5m", 0)) == -4.0
        and int(s.get("max_entries_per_day", 0)) == 2
        and int(s.get("reentry_cooldown_min", 0)) == 15,
        f"tag={s.get('tag')} sl={s.get('sl_5m')} max={s.get('max_entries_per_day')} cd={s.get('reentry_cooldown_min')}",
        rows,
    )

    code, load = load_hist()
    check(
        "H3_models_load",
        code == 200 and load.get("ok") and load.get("oot_week") == WEEK,
        f"week={load.get('oot_week')} thr={load.get('thr_applied')} n_entry={load.get('n_entry_features')} err={load.get('error')}",
        rows,
    )

    code, prep = prepare()
    check(
        "H4_prepare",
        code == 200 and prep.get("ok") and prep.get("prepared", {}).get("spot_0916") is not None,
        f"spot_0916={prep.get('prepared', {}).get('spot_0916')} err={prep.get('error')}",
        rows,
    )

    # ========== A: max 2 entries ==========
    prepare()
    code, a1 = decide_entry(f"{TD} 10:00:00")
    ed1 = entry_details(a1)
    check(
        "A1_enter",
        action(a1) == "enter" and a1.get("entries_today") == 1,
        f"action={action(a1)} entries={a1.get('entries_today')} wing={None if not ed1 else ed1.get('wing_k')}",
        rows,
    )

    # Close via 5m SL so free_at is set (path/EOD not due yet)
    code, a2 = decide_exit(f"{TD} 10:20:00", pe=170.0, ce=170.0, ed=ed1)
    check(
        "A2_exit",
        action(a2) == "exit" and a2.get("entries_today") == 1 and reason(a2) == "stop_loss_5m",
        f"action={action(a2)} reason={reason(a2)} entries={a2.get('entries_today')}",
        rows,
    )

    # After exit @10:20 free_at=10:35 — next 15m entry clock is 10:45
    code, a3 = decide_entry(f"{TD} 10:45:00")
    ed2 = entry_details(a3)
    check(
        "A3_enter2",
        action(a3) == "enter" and a3.get("entries_today") == 2,
        f"action={action(a3)} reason={reason(a3)} entries={a3.get('entries_today')} remaining={a3.get('entries_remaining')}",
        rows,
    )

    code, a4 = decide_exit(f"{TD} 11:00:00", pe=170.0, ce=170.0, ed=ed2)
    check(
        "A4_exit2",
        action(a4) == "exit" and a4.get("entries_today") == 2 and reason(a4) == "stop_loss_5m",
        f"action={action(a4)} reason={reason(a4)} entries={a4.get('entries_today')}",
        rows,
    )

    # 11:30 is next valid 15m entry clock after 2nd exit @11:00 (free_at 11:15)
    code, a5 = decide_entry(f"{TD} 11:30:00")
    check(
        "A5_third_blocked",
        action(a5) == "no_entry" and reason(a5) == "max_entries_reached" and a5.get("entries_remaining") == 0,
        f"action={action(a5)} reason={reason(a5)} remaining={a5.get('entries_remaining')}",
        rows,
    )

    # ========== B: 5m stop loss ==========
    prepare()
    code, b1 = decide_entry(f"{TD} 10:00:00")
    edb = entry_details(b1)
    check("B1_enter", action(b1) == "enter", f"action={action(b1)}", rows)
    # pe+ce=340 -> ret ~ -4.12% < -4
    code, b2 = decide_exit(f"{TD} 10:05:00", pe=170.0, ce=170.0, ed=edb)
    ret = (b2.get("result") or {}).get("premium_return_pct")
    check(
        "B2_stop_loss_5m",
        action(b2) == "exit" and reason(b2) == "stop_loss_5m",
        f"action={action(b2)} reason={reason(b2)} ret={ret}",
        rows,
    )

    # ========== C: cooldown 15m ==========
    # free_at after B2 @10:05 = 10:20; next 15m entry clock while still cooling = 10:15
    code, c1 = decide_entry(f"{TD} 10:15:00")
    r = c1.get("result") or {}
    check(
        "C1_cooldown",
        action(c1) == "no_entry" and reason(c1) == "in_cooldown_period",
        f"action={action(c1)} reason={reason(c1)} free_at={r.get('free_at')} mins={r.get('minutes_remaining')} http={code} err={c1.get('error')}",
        rows,
    )
    # 10:30 is first 15m entry clock at/after free_at 10:20
    code, c2 = decide_entry(f"{TD} 10:30:00")
    check(
        "C2_after_cooldown",
        reason(c2) != "in_cooldown_period" and code == 200,
        f"action={action(c2)} reason={reason(c2)} http={code}",
        rows,
    )

    # ========== D: path soft exit ==========
    prepare()
    code, d0 = decide_entry(f"{TD} 10:00:00")
    edp = entry_details(d0)
    check("D0_enter_for_path", action(d0) == "enter", f"action={action(d0)}", rows)
    # first horizon 180 -> pred 12:00, exit 13:00; latch with p_path<0.45
    code, d1 = decide_exit(f"{TD} 12:00:00", pe=100.0, ce=100.0, ed=edp, p_path=0.30)
    soft = None
    sess = d1.get("session") or {}
    ot = sess.get("open_trade") or (d1.get("result") or {}).get("entry_details")
    if isinstance(ot, dict):
        soft = ot.get("soft_exit_at")
    pm1 = d1.get("path_model") or (d1.get("result") or {}).get("path_model") or {}
    check(
        "D1_path_latch",
        action(d1) == "hold"
        and soft is not None
        and "13:00" in str(soft)
        and pm1.get("called") is True
        and pm1.get("path_action") == "latch_exit"
        and float(pm1.get("p_path") or 0) == 0.30,
        f"action={action(d1)} soft_exit_at={soft} path_model={pm1}",
        rows,
    )
    code, d2 = decide_exit(f"{TD} 13:00:00", pe=100.0, ce=100.0, p_path=0.30)
    pm2 = d2.get("path_model") or (d2.get("result") or {}).get("path_model") or {}
    check(
        "D2_path_exit",
        action(d2) == "exit"
        and reason(d2) == "path_exit"
        and pm2.get("path_action") == "exit",
        f"action={action(d2)} reason={reason(d2)} path_model={pm2}",
        rows,
    )

    # ========== E: filters / thr / already-in-trade / hold ==========
    prepare()
    code, e1 = decide_entry(f"{TD} 10:00:00", [cand(p120=0.50)])  # thr floor 0.75
    check(
        "E1_below_thr",
        action(e1) == "no_entry" and reason(e1) == "andgate_not_met",
        f"action={action(e1)} reason={reason(e1)}",
        rows,
    )

    code, e2 = decide_entry(f"{TD} 10:00:00", [cand(broke_sess=1)])
    check(
        "E2_sess_break",
        action(e2) == "no_entry" and reason(e2) == "andgate_not_met",
        f"action={action(e2)} reason={reason(e2)}",
        rows,
    )

    code, e3 = decide_entry(f"{TD} 10:00:00", [cand(sr_mins=6.0)])
    check(
        "E3_sr_mins",
        action(e3) == "no_entry" and reason(e3) == "andgate_not_met",
        f"action={action(e3)} reason={reason(e3)}",
        rows,
    )

    code, e4a = decide_entry(f"{TD} 10:00:00")
    code, e4b = decide_entry(f"{TD} 10:15:00")  # next 15m clock, still open
    check(
        "E4_already_in_trade",
        action(e4a) == "enter" and action(e4b) == "no_entry" and reason(e4b) == "already_in_trade",
        f"first={action(e4a)} second={action(e4b)} reason={reason(e4b)} http={code}",
        rows,
    )

    code, e5 = decide_exit(f"{TD} 10:10:00", pe=100.0, ce=100.0, mode="auto")
    check(
        "E5_hold",
        action(e5) == "hold",
        f"action={action(e5)} reason={reason(e5)} ret={(e5.get('result') or {}).get('premium_return_pct')}",
        rows,
    )

    # prefer lower wing
    post("/trade/force_flat", {})
    prepare()
    code, e6 = decide_entry(
        f"{TD} 10:00:00",
        [cand(wing_k=3, p120=0.99), cand(wing_k=1, p120=0.90)],
    )
    ed6 = entry_details(e6)
    check(
        "E6_prefer_lower_wing",
        action(e6) == "enter" and ed6 is not None and int(ed6.get("wing_k", -1)) == 1,
        f"action={action(e6)} wing={None if not ed6 else ed6.get('wing_k')}",
        rows,
    )

    # ========== F: edges ==========
    # F1: decide without prepare for another day
    prepare(TD)
    body = {
        "mode": "entry",
        "datetime": "2026-08-11 11:00:00",
        "expiry": EXPIRY,
        "spot_close": 24000.0,
        "candidates": [cand()],
    }
    code, f1 = post("/decide", body)
    check(
        "F1_no_prepare",
        code == 400 and "prepare" in str(f1.get("error", "")).lower(),
        f"http={code} error={f1.get('error')}",
        rows,
    )

    # F2: outside feed / entry window
    prepare()
    code, f2 = post(
        "/decide",
        {
            "mode": "entry",
            "datetime": f"{TD} 09:00:00",
            "expiry": EXPIRY,
            "spot_close": 24000.0,
            "candidates": [cand()],
        },
    )
    ok_out = code == 400 or "outside" in str(f2.get("error") or reason(f2) or "").lower()
    check(
        "F2_outside_window",
        ok_out,
        f"http={code} action={action(f2)} reason={reason(f2)} error={f2.get('error')}",
        rows,
    )

    # F3: outside entry window but inside feed (14:00) — HTTP 400 or no_entry
    code, f3 = decide_entry(f"{TD} 14:00:00")
    ok_f3 = (
        (action(f3) == "no_entry" and reason(f3) == "outside_entry_window")
        or (code == 400 and "09:45" in str(f3.get("error", "")))
        or (code == 400 and "outside_entry" in str(f3.get("error", "")).lower())
    )
    check(
        "F3_outside_entry_window",
        ok_f3,
        f"http={code} action={action(f3)} reason={reason(f3)} error={f3.get('error')}",
        rows,
    )

    # F3b: between 15m entry clocks (10:05) — not allowed
    code, f3b = decide_entry(f"{TD} 10:05:00")
    ok_mid = code == 400 and (
        "15m" in str(f3b.get("error", "")).lower()
        or "entry clock" in str(f3b.get("error", "")).lower()
        or "not_on_entry" in str(f3b.get("error", "")).lower()
    )
    check(
        "F3b_between_entry_clocks",
        ok_mid or (action(f3b) == "no_entry" and reason(f3b) == "not_on_entry_clock"),
        f"http={code} action={action(f3b)} reason={reason(f3b)} error={f3b.get('error')}",
        rows,
    )

    # F4: scored book without premiums
    code, f4 = post(
        "/decide",
        {
            "mode": "entry",
            "use_scored_book": True,
            "datetime": f"{TD} 10:00:00",
            "expiry": EXPIRY,
            "spot_close": 24000.0,
        },
    )
    check(
        "F4_scored_book_needs_premiums",
        code == 400 and "pe_close" in str(f4.get("error", "")).lower(),
        f"http={code} error={f4.get('error')}",
        rows,
    )

    # F5: exit missing marks
    prepare()
    decide_entry(f"{TD} 10:00:00")
    code, f5 = post(
        "/decide",
        {"mode": "exit", "datetime": f"{TD} 10:05:00", "expiry": EXPIRY, "spot_close": 24000.0},
    )
    check(
        "F5_exit_missing_marks",
        code == 400 and "pe_close" in str(f5.get("error", "")).lower(),
        f"http={code} error={f5.get('error')}",
        rows,
    )

    # F6: feed/minute + status
    code, f6 = post(
        "/feed/minute",
        {
            "datetime": f"{TD} 10:30:00",
            "expiry": EXPIRY,
            "spot_close": 24010.0,
            "vix_close": 12.5,
            "pe_close": 90.0,
            "ce_close": 88.0,
        },
    )
    code2, f6s = get("/feed/status")
    check(
        "F6_feed_minute",
        code == 200 and f6.get("ok") and code2 == 200,
        f"feed_ok={f6.get('ok')} note={f6.get('session_note')} status_ok={f6s.get('ok')}",
        rows,
    )

    # F7: prediction mode switch via /models/load
    code, f7 = post(
        "/models/load",
        {"model_upload": True, "prediction_data_mode": "live_hybrid", "week": WEEK},
    )
    code_h, hh = get("/health")
    check(
        "F7_live_hybrid_mode",
        code == 200
        and f7.get("prediction_data_mode") == "live_hybrid"
        and hh.get("prediction_data_mode") == "live_hybrid",
        f"load_mode={f7.get('prediction_data_mode')} health_mode={hh.get('prediction_data_mode')}",
        rows,
    )
    # restore historical for cleanliness
    post("/models/load", {"model_upload": True, "prediction_data_mode": "historical", "week": WEEK})

    # F8: EOD exit
    prepare()
    decide_entry(f"{TD} 10:00:00")
    code, f8 = decide_exit(f"{TD} 15:15:00", pe=100.0, ce=100.0)
    check(
        "F8_eod_exit",
        action(f8) == "exit" and reason(f8) == "hold_to_last_path",
        f"action={action(f8)} reason={reason(f8)}",
        rows,
    )

    # F9: exit between 5m bars not allowed
    prepare()
    decide_entry(f"{TD} 10:00:00")
    code, f9 = decide_exit(f"{TD} 10:07:00", pe=100.0, ce=100.0)
    ok_f9 = code == 400 and (
        "5m" in str(f9.get("error", "")).lower()
        or "not_on_5m" in str(f9.get("error", "")).lower()
        or "in-between" in str(f9.get("error", "")).lower()
    )
    check(
        "F9_exit_between_5m",
        ok_f9,
        f"http={code} error={f9.get('error')}",
        rows,
    )

    # F10: path hold (p_path above thr) returns path_model
    prepare()
    decide_entry(f"{TD} 10:00:00")
    code, f10 = decide_exit(f"{TD} 12:00:00", pe=100.0, ce=100.0, p_path=0.60)
    pm10 = f10.get("path_model") or (f10.get("result") or {}).get("path_model") or {}
    check(
        "F10_path_hold_output",
        action(f10) == "hold"
        and pm10.get("called") is True
        and pm10.get("path_action") == "hold"
        and float(pm10.get("p_path") or 0) == 0.60,
        f"action={action(f10)} path_model={pm10}",
        rows,
    )

    _write(rows)


def _write(rows: list[dict]) -> None:
    n_pass = sum(1 for r in rows if r["pass"])
    n_fail = sum(1 for r in rows if not r["pass"])
    out = {"ok": n_fail == 0, "n_pass": n_pass, "n_fail": n_fail, "results": rows}
    fp = root / "_scenario_test_results.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print()
    print(f"SUMMARY: {n_pass} passed, {n_fail} failed -> {fp}")
    if n_fail:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
