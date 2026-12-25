"""Replay one full day through the short-strangle API in live_hybrid mode.

Usage (API already running):
  python test_live_hybrid_day.py 2026-12-23

The only argument is the trade date. The script finds the local API on
8102 (server) or 8089 (local Flask), loads that week's model, feeds raw
minutes, and decides on the locked entry/exit clocks through 15:15.
"""
from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

from config import REPO_DIR, STRATEGY
from market_data import load_spot, load_vix
from strategy_engine import wing_pair_strikes

ROOT = Path(__file__).resolve().parent
PORTS = (8102, 8089)
TIMEOUT_SEC = 300
WINGS = tuple(int(k) for k in STRATEGY["wings_allow"])


def _post(base: str, path: str, body: dict[str, Any]) -> tuple[int, dict[str, Any]]:
    req = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT_SEC) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except Exception:
            payload = {"error": str(exc)}
        return int(exc.code), payload if isinstance(payload, dict) else {"error": str(payload)}
    except Exception as exc:
        return 0, {"error": str(exc)}


def _get(base: str, path: str) -> tuple[int, dict[str, Any]]:
    try:
        with urllib.request.urlopen(base + path, timeout=5) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except Exception as exc:
        return 0, {"error": str(exc)}


def find_api() -> str:
    for port in PORTS:
        base = f"http://127.0.0.1:{port}"
        code, body = _get(base, "/health")
        if code == 200 and body.get("ok", True):
            return base
    raise SystemExit(
        "strangle API is not reachable on 127.0.0.1:8102 or :8089. "
        "Start it, then rerun with the trade date."
    )


def _monday(day: pd.Timestamp) -> str:
    return str((day - pd.Timedelta(days=int(day.weekday()))).date())


def _raw_day(day: pd.Timestamp) -> pd.DataFrame:
    fp = REPO_DIR / "data" / "raw_data" / "nifty" / f"NIFTY_OPTION_{day.year}.parquet"
    if not fp.is_file():
        raise SystemExit(f"raw options missing: {fp}")
    table = pq.read_table(
        fp,
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Close", "Volume", "OpenInterest"],
        filters=[
            ("Datetime", ">=", pd.Timestamp(f"{day.date()} 09:15")),
            ("Datetime", "<=", pd.Timestamp(f"{day.date()} 15:15")),
        ],
    )
    opt = table.to_pandas()
    if opt.empty:
        raise SystemExit(f"no raw option rows for {day.date()}")
    opt["Datetime"] = pd.to_datetime(opt["Datetime"]).dt.floor("min")
    opt["ExpiryDate"] = pd.to_datetime(opt["ExpiryDate"]).dt.normalize()
    opt["CE_PE"] = opt["CE/PE"].astype(str).str.upper()
    return opt


def next_nearest_expiry(opt: pd.DataFrame, day: pd.Timestamp) -> str:
    expiries = sorted(pd.Timestamp(x).normalize() for x in opt["ExpiryDate"].dropna().unique())
    open_exps = [e for e in expiries if e >= day.normalize()]
    if len(open_exps) < 2:
        raise SystemExit(
            f"need next-nearest expiry on {day.date()}; found {[str(e.date()) for e in open_exps]}"
        )
    return str(open_exps[1].date())


def _index_spot_vix(day: str, spot: pd.DataFrame, vix: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str, str]:
    sd = spot.loc[pd.to_datetime(spot["Datetime"]).dt.strftime("%Y-%m-%d") == day].copy()
    vd = vix.loc[pd.to_datetime(vix["Datetime"]).dt.strftime("%Y-%m-%d") == day].copy()
    if sd.empty:
        raise SystemExit(f"no NIFTY_SPOT bars for {day}")
    if vd.empty:
        raise SystemExit(f"no India VIX bars for {day}")
    vcol = "vix_close" if "vix_close" in vd.columns else "Close"
    sd["Datetime"] = pd.to_datetime(sd["Datetime"]).dt.floor("min")
    vd["Datetime"] = pd.to_datetime(vd["Datetime"]).dt.floor("min")
    return sd.set_index("Datetime"), vd.set_index("Datetime"), "Close", vcol


def _row_at(frame: pd.DataFrame, ts: pd.Timestamp) -> pd.Series:
    if ts not in frame.index:
        raise KeyError(str(ts))
    row = frame.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def _leg(minute: pd.DataFrame, side: str, strike: float) -> pd.Series | None:
    hit = minute.loc[(minute["CE_PE"] == side) & (minute["StrikePrice"].astype(float) == float(strike))]
    if hit.empty:
        return None
    return hit.iloc[-1]


def build_minutes(day: str, expiry: str, spot: pd.DataFrame, vix: pd.DataFrame, opt: pd.DataFrame) -> dict[str, dict]:
    spot_i, vix_i, scol, vcol = _index_spot_vix(day, spot, vix)
    book = opt.loc[opt["ExpiryDate"] == pd.Timestamp(expiry)]
    minutes: dict[str, dict] = {}
    for ts in pd.date_range(f"{day} 09:45", f"{day} 15:15", freq="min"):
        try:
            srow = _row_at(spot_i, ts)
            vrow = _row_at(vix_i, ts)
        except KeyError:
            continue
        px = float(srow[scol])
        minute = book.loc[book["Datetime"] == ts]
        candidates: list[dict[str, Any]] = []
        quotes: dict[tuple[str, float], float] = {}
        for side in ("CE", "PE"):
            side_rows = minute.loc[minute["CE_PE"] == side]
            for _, row in side_rows.iterrows():
                quotes[(side, float(row["StrikePrice"]))] = float(row["Close"])
        for wing_k in WINGS:
            pe_strike, ce_strike = wing_pair_strikes(px, wing_k)
            pe = _leg(minute, "PE", pe_strike)
            ce = _leg(minute, "CE", ce_strike)
            if pe is None or ce is None:
                continue
            candidates.append(
                {
                    "wing_k": int(wing_k),
                    "pe_strike": float(pe_strike),
                    "ce_strike": float(ce_strike),
                    "pe_close": float(pe["Close"]),
                    "ce_close": float(ce["Close"]),
                    "pe_oi": float(pe["OpenInterest"]) if pd.notna(pe["OpenInterest"]) else 0.0,
                    "ce_oi": float(ce["OpenInterest"]) if pd.notna(ce["OpenInterest"]) else 0.0,
                    "pe_volume": float(pe["Volume"]) if pd.notna(pe["Volume"]) else 0.0,
                    "ce_volume": float(ce["Volume"]) if pd.notna(ce["Volume"]) else 0.0,
                }
            )
        minutes[str(ts)] = {
            "datetime": str(ts),
            "expiry": expiry,
            "spot_close": px,
            "spot_high": float(srow["High"]) if "High" in srow and pd.notna(srow["High"]) else px,
            "spot_low": float(srow["Low"]) if "Low" in srow and pd.notna(srow["Low"]) else px,
            "vix_close": float(vrow[vcol]),
            "candidates": candidates,
            "quotes": quotes,
        }
    return minutes


def _is_entry_clock(ts: pd.Timestamp) -> bool:
    t = ts.time()
    if t < STRATEGY["entry_clock_start"] or t > STRATEGY["entry_clock_end"]:
        return False
    minute = ts.hour * 60 + ts.minute
    start = STRATEGY["entry_clock_start"].hour * 60 + STRATEGY["entry_clock_start"].minute
    step = int(STRATEGY["entry_clock_step_min"])
    return (minute - start) % step == 0


def _is_5m(ts: pd.Timestamp) -> bool:
    return int(ts.minute) % int(STRATEGY["decide_bar_min"]) == 0


def _marks(payload: dict[str, Any], entry: dict[str, Any]) -> tuple[float, float] | None:
    quotes = payload.get("quotes") or {}
    pe = quotes.get(("PE", float(entry["pe_strike"])))
    ce = quotes.get(("CE", float(entry["ce_strike"])))
    if pe is None or ce is None:
        return None
    return float(pe), float(ce)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if len(args) != 1:
        raise SystemExit("usage: python test_live_hybrid_day.py YYYY-MM-DD")
    day = str(pd.Timestamp(args[0]).date())
    day_ts = pd.Timestamp(day)
    week = _monday(day_ts)

    base = find_api()
    print(f"api {base}  day {day}  week {week}  mode live_hybrid", flush=True)

    print("loading spot/vix/raw options", flush=True)
    spot = load_spot()
    vix = load_vix()
    opt = _raw_day(day_ts)
    expiry = next_nearest_expiry(opt, day_ts)
    print(f"expiry {expiry}", flush=True)
    minutes = build_minutes(day, expiry, spot, vix, opt)

    code, loaded = _post(
        base,
        "/models/load",
        {"model_upload": True, "prediction_data_mode": "live_hybrid", "week": week},
    )
    print(
        "load",
        code,
        loaded.get("oot_week") or loaded.get("week"),
        loaded.get("prediction_data_mode"),
        loaded.get("error"),
        flush=True,
    )
    if code != 200 or not loaded.get("ok"):
        return 1

    code, prep = _post(
        base,
        "/session/prepare",
        {"trade_date": day, "expiry": expiry, "reset_entries": True},
    )
    hyd = prep.get("disk_hydrate") or {}
    print(
        "prepare",
        code,
        prep.get("error"),
        hyd.get("morning_source"),
        hyd.get("spot_0916"),
        flush=True,
    )
    if code != 200 or not prep.get("ok"):
        return 1

    actions: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    events: list[dict[str, Any]] = []
    fails: list[dict[str, Any]] = []
    entry: dict[str, Any] | None = None
    stamps = [str(ts) for ts in pd.date_range(f"{day} 09:45", f"{day} 15:15", freq="min")]
    n_decide = 0
    for i, key in enumerate(stamps):
        ts = pd.Timestamp(key)
        payload = minutes.get(key)
        if payload is None:
            fails.append({"datetime": key, "step": "data", "error": "spot/vix minute missing"})
            continue
        feed_body = {
            "datetime": key,
            "expiry": expiry,
            "spot_close": payload["spot_close"],
            "spot_high": payload["spot_high"],
            "spot_low": payload["spot_low"],
            "vix_close": payload["vix_close"],
            "candidates": payload["candidates"],
        }
        if entry is not None:
            marks = _marks(payload, entry)
            if marks is not None:
                feed_body["pe_close"] = marks[0]
                feed_body["ce_close"] = marks[1]
                feed_body["pe_strike"] = float(entry["pe_strike"])
                feed_body["ce_strike"] = float(entry["ce_strike"])
        fc, fb = _post(base, "/feed/minute", feed_body)
        if fc != 200:
            fails.append({"datetime": key, "step": "feed", "error": fb.get("error") or fb})
            continue

        decide_body: dict[str, Any] | None = None
        if entry is None and _is_entry_clock(ts):
            if not payload["candidates"]:
                fails.append({"datetime": key, "step": "data", "error": "no exact strangle wings"})
                continue
            decide_body = {
                "mode": "auto",
                "datetime": key,
                "expiry": expiry,
                "spot_close": payload["spot_close"],
                "spot_high": payload["spot_high"],
                "spot_low": payload["spot_low"],
                "vix_close": payload["vix_close"],
                "candidates": payload["candidates"],
            }
        elif entry is not None and _is_5m(ts):
            marks = _marks(payload, entry)
            if marks is None:
                fails.append({"datetime": key, "step": "decide", "error": "open-leg marks missing"})
                continue
            decide_body = {
                "mode": "auto",
                "datetime": key,
                "expiry": expiry,
                "spot_close": payload["spot_close"],
                "vix_close": payload["vix_close"],
                "pe_close": marks[0],
                "ce_close": marks[1],
                "entry_details": entry,
            }
        if decide_body is None:
            continue

        dc, db = _post(base, "/decide", decide_body)
        n_decide += 1
        if dc != 200 or not db.get("ok"):
            fails.append({"datetime": key, "step": "decide", "error": db.get("error") or db})
            continue
        res = db.get("result") or {}
        action = str(res.get("action"))
        actions[action] += 1
        if res.get("reason"):
            reasons[str(res.get("reason"))] += 1
        if res.get("exit_reason"):
            reasons["exit:" + str(res.get("exit_reason"))] += 1
        if action == "enter":
            entry = res.get("entry_details") or db.get("entry_details")
            events.append(
                {
                    "datetime": key,
                    "action": "enter",
                    "wing_k": (entry or {}).get("wing_k"),
                    "pe_strike": (entry or {}).get("pe_strike"),
                    "ce_strike": (entry or {}).get("ce_strike"),
                    "feature_source": db.get("feature_source"),
                }
            )
            print("ENTER", key, (entry or {}).get("wing_k"), flush=True)
        elif action == "exit":
            events.append(
                {
                    "datetime": key,
                    "action": "exit",
                    "exit_reason": res.get("exit_reason"),
                    "premium_return_pct": res.get("premium_return_pct"),
                }
            )
            print("EXIT", key, res.get("exit_reason"), flush=True)
            entry = None
        if n_decide % 6 == 0:
            print(f"replay {key} action={action} entries={db.get('entries_today')}", flush=True)

    report = {
        "api": "strangle_sell",
        "base_url": base,
        "trade_date": day,
        "oot_week": week,
        "expiry": expiry,
        "prediction_data_mode": "live_hybrid",
        "prepare_ok": True,
        "morning_source": hyd.get("morning_source"),
        "n_decide": n_decide,
        "n_fail": len(fails),
        "fails": fails[:20],
        "actions": dict(actions),
        "reasons": dict(reasons),
        "events": events,
        "open_at_close": entry is not None,
    }
    out = ROOT / f"live_hybrid_day_{day}.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("DAY_DONE", day, dict(actions), "fails", len(fails), flush=True)
    print("WROTE", out, flush=True)
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
