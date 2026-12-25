"""Replay one full day through the directional buy API in live_hybrid mode.

Usage (API already running):
  python test_live_hybrid_day.py 2026-12-23

The only argument is the trade date. The script finds the local API on
8101 (server) or 8088 (local Flask), loads that week's model, feeds raw
minutes, and calls /decide from 09:45 through 14:00.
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

from config import REPO_DIR
from feature_builder import wing_strike
from market_data import load_spot, load_vix

ROOT = Path(__file__).resolve().parent
PORTS = (8101, 8088)
TIMEOUT_SEC = 180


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
        "directional API is not reachable on 127.0.0.1:8101 or :8088. "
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
            ("Datetime", "<=", pd.Timestamp(f"{day.date()} 14:00")),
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
    scol = "Close" if "Close" in spot.columns else "Spot_Close"
    vcol = "vix_close" if "vix_close" in vix.columns else "Close"
    sd = spot.loc[pd.to_datetime(spot["Datetime"]).dt.strftime("%Y-%m-%d") == day].copy()
    vd = vix.loc[pd.to_datetime(vix["Datetime"]).dt.strftime("%Y-%m-%d") == day].copy()
    if sd.empty:
        raise SystemExit(f"no NIFTY_SPOT bars for {day}")
    if vd.empty:
        raise SystemExit(f"no India VIX bars for {day}")
    sd["Datetime"] = pd.to_datetime(sd["Datetime"]).dt.floor("min")
    vd["Datetime"] = pd.to_datetime(vd["Datetime"]).dt.floor("min")
    return sd.set_index("Datetime"), vd.set_index("Datetime"), scol, vcol


def _row_at(frame: pd.DataFrame, ts: pd.Timestamp) -> pd.Series:
    if ts not in frame.index:
        raise KeyError(str(ts))
    row = frame.loc[ts]
    if isinstance(row, pd.DataFrame):
        row = row.iloc[-1]
    return row


def build_minutes(day: str, expiry: str, spot: pd.DataFrame, vix: pd.DataFrame, opt: pd.DataFrame) -> dict[str, dict]:
    spot_i, vix_i, scol, vcol = _index_spot_vix(day, spot, vix)
    exp = pd.Timestamp(expiry)
    book = opt.loc[opt["ExpiryDate"] == exp]
    minutes: dict[str, dict] = {}
    for ts in pd.date_range(f"{day} 09:15", f"{day} 14:00", freq="min"):
        try:
            srow = _row_at(spot_i, ts)
            vrow = _row_at(vix_i, ts)
        except KeyError:
            continue
        px = float(srow[scol])
        minute = book.loc[book["Datetime"] == ts]
        wings: list[dict[str, Any]] = []
        for side in ("CE", "PE"):
            for k in range(11):
                strike = float(wing_strike(px, side, k))
                hit = minute.loc[
                    (minute["CE_PE"] == side) & (minute["StrikePrice"].astype(float) == strike)
                ]
                if hit.empty:
                    continue
                row = hit.iloc[-1]
                wings.append(
                    {
                        "side": side,
                        "wing_k": k,
                        "strike": strike,
                        "option_close": float(row["Close"]),
                        "oi": float(row["OpenInterest"]) if pd.notna(row["OpenInterest"]) else 0.0,
                        "volume": float(row["Volume"]) if pd.notna(row["Volume"]) else 0.0,
                    }
                )
        minutes[str(ts)] = {
            "datetime": str(ts),
            "expiry": expiry,
            "spot_close": px,
            "spot_high": float(srow["High"]) if "High" in srow and pd.notna(srow["High"]) else px,
            "spot_low": float(srow["Low"]) if "Low" in srow and pd.notna(srow["Low"]) else px,
            "vix_close": float(vrow[vcol]),
            "wings": wings,
        }
    return minutes


def _traded_wing(payload: dict[str, Any], entry: dict[str, Any]) -> dict[str, Any] | None:
    side = str(entry.get("side") or "").upper()
    wing_k = int(entry["wing_k"])
    strike = float(entry["strike"])
    for wing in payload.get("wings") or []:
        if str(wing.get("side")).upper() == side and int(wing.get("wing_k")) == wing_k:
            return wing
        if str(wing.get("side")).upper() == side and float(wing.get("strike")) == strike:
            return wing
    return None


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
        loaded.get("oot_week"),
        loaded.get("train_end"),
        loaded.get("prediction_data_mode"),
        loaded.get("error"),
        flush=True,
    )
    if code != 200 or not loaded.get("ok"):
        return 1

    morning_fail = 0
    for ts in pd.date_range(f"{day} 09:15", f"{day} 09:44", freq="min"):
        payload = minutes.get(str(ts))
        if payload is None or not payload["wings"]:
            morning_fail += 1
            print("morning skip", ts, flush=True)
            continue
        fc, fb = _post(base, "/feed/minute", payload)
        if fc != 200:
            morning_fail += 1
            print("morning feed fail", ts, fb.get("error"), flush=True)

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
    stamps = [str(ts) for ts in pd.date_range(f"{day} 09:45", f"{day} 14:00", freq="min")]
    n_decide = 0
    for i, key in enumerate(stamps):
        payload = minutes.get(key)
        if payload is None:
            fails.append({"datetime": key, "step": "data", "error": "spot/vix minute missing"})
            continue
        if not payload["wings"] and entry is None:
            fails.append({"datetime": key, "step": "data", "error": "no exact wings"})
            continue
        fc, fb = _post(base, "/feed/minute", payload)
        if fc != 200:
            fails.append({"datetime": key, "step": "feed", "error": fb.get("error") or fb})
            continue
        if entry is None:
            dc, db = _post(base, "/decide", {**payload, "mode": "auto"})
        else:
            wing = _traded_wing(payload, entry)
            if wing is None:
                fails.append({"datetime": key, "step": "decide", "error": "traded wing missing"})
                continue
            dc, db = _post(
                base,
                "/decide",
                {
                    "mode": "auto",
                    "datetime": key,
                    "expiry": expiry,
                    "spot_close": payload["spot_close"],
                    "spot_high": payload["spot_high"],
                    "spot_low": payload["spot_low"],
                    "vix_close": payload["vix_close"],
                    "entry_details": entry,
                    "wings": [wing],
                },
            )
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
                    "side": res.get("side"),
                    "wing_k": res.get("wing_k"),
                    "strike": res.get("strike"),
                    "entry_premium": res.get("entry_premium"),
                    "feature_source": db.get("feature_source"),
                }
            )
            print("ENTER", key, res.get("side"), res.get("wing_k"), res.get("strike"), flush=True)
        elif action == "exit":
            events.append(
                {
                    "datetime": key,
                    "action": "exit",
                    "exit_reason": res.get("exit_reason"),
                    "premium_return_pct": res.get("premium_return_pct"),
                }
            )
            print("EXIT", key, res.get("exit_reason"), res.get("premium_return_pct"), flush=True)
            entry = None
        if (i + 1) % 30 == 0 or i + 1 == len(stamps):
            print(
                f"replay {i + 1}/{len(stamps)} action={action} entries={db.get('entries_today')}",
                flush=True,
            )

    report = {
        "api": "directional_buy",
        "base_url": base,
        "trade_date": day,
        "oot_week": week,
        "expiry": expiry,
        "prediction_data_mode": "live_hybrid",
        "prepare_ok": True,
        "morning_source": hyd.get("morning_source"),
        "morning_feed_fails": morning_fail,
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
