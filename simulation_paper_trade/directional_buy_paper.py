"""
Paper-trade the hosted directional-buy API from the live Upstox feed.

Places no orders. Each trading day it loads the model, prepares the session,
then posts one /decide minute from 09:15 through 14:15. Trades and the running
result are written under data/simulation/directional_buy.

This client drives the API session. Do not run it while another client is
sending /decide to the same server.

Setup:
  pip install upstox-python-sdk websocket-client requests certifi
Token, first match wins:
  --token-file, upstox_token.txt next to this script, UPSTOX_ACCESS_TOKEN,
  then the repo .env files already used for Upstox.
  Never share the token or commit it.

Run:
  python directional_buy_paper.py
  python directional_buy_paper.py --once
"""
from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote
import math
import os
import threading
import time
import uuid
from datetime import date, datetime, time as dt_time, timedelta, timezone
from pathlib import Path
from typing import Any

import certifi
import requests
import websocket
from upstox_client.feeder.proto import MarketDataFeedV3_pb2 as pb

HERE = Path(__file__).resolve().parent


def find_repo() -> Path:
    p = HERE
    while True:
        if (p / "data").is_dir() and (p / "algotrademodel").is_dir():
            return p
        if p.parent == p:
            raise SystemExit("workspace root not found")
        p = p.parent


REPO = find_repo()
OUT = REPO / "data" / "simulation" / "directional_buy"
API = "https://api.upstox.com"
NIFTY = "NSE_INDEX|Nifty 50"
VIX = "NSE_INDEX|India VIX"
IST = timezone(timedelta(hours=5, minutes=30))
DEFAULT_BASE = "http://34.93.14.93:8101"
STRIKE_STEP = 50.0
WINGS = tuple(range(0, 11))
SUBSCRIBE_POINTS = 2000.0
LOT_SIZE = 65
SLIP = 0.005
FEED_START = dt_time(9, 15)
FEED_END = dt_time(14, 15)
PREPARE_AT = dt_time(9, 5)
LOAD_AT = dt_time(9, 0)
POST_DELAY_SEC = 3

TRADE_COLS = [
    "trade_date", "expiry", "entry_ts", "exit_ts", "side", "wing_k", "strike",
    "entry_premium", "exit_premium", "held_minutes", "reason", "return_pct",
    "pnl_rupees", "lot_size",
]
DAY_COLS = [
    "trade_date", "expiry", "status", "n_minutes", "n_trades", "day_return_pct",
    "day_pnl_rupees", "note",
]


def now_ist() -> datetime:
    return datetime.now(IST)


def log(msg: str) -> None:
    print(f"{now_ist():%H:%M:%S} | {msg}", flush=True)


def read_token(token_file: Path | None) -> str:
    paths = []
    if token_file is not None:
        paths.append(token_file)
    paths.append(HERE / "upstox_token.txt")
    env = (os.environ.get("UPSTOX_ACCESS_TOKEN") or "").strip()
    if env:
        return env
    for path in paths:
        if path.is_file():
            text = path.read_text(encoding="utf-8").strip()
            if text:
                return text
    for path in (
        REPO / ".env",
        REPO / "algotrademodel" / ".env",
        REPO / "algotrademodel" / "fetch_data_script" / ".env",
    ):
        if not path.is_file():
            continue
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            key, sep, value = line.strip().removeprefix("export ").partition("=")
            if sep and key.strip() == "UPSTOX_ACCESS_TOKEN" and value.strip():
                return value.strip().strip('"').strip("'")
    raise SystemExit(
        "Upstox token not found. Put it in upstox_token.txt next to this script, "
        "or set UPSTOX_ACCESS_TOKEN."
    )


def atm_strike(spot: float) -> float:
    return float(math.ceil(float(spot) / STRIKE_STEP - 0.5) * STRIKE_STEP)


def wing_strike(spot: float, side: str, wing_k: int) -> float:
    atm = atm_strike(spot)
    if side == "CE":
        return atm + wing_k * STRIKE_STEP
    return atm - wing_k * STRIKE_STEP


def minute_floor(ts: datetime) -> datetime:
    return ts.replace(second=0, microsecond=0)


def pnl_rupees(entry: float, exit_px: float) -> float:
    buy = entry * (1.0 + SLIP)
    sell = exit_px * (1.0 - SLIP)
    return round((sell - buy) * LOT_SIZE, 2)


class Upstox:
    def __init__(self, token: str) -> None:
        self.token = token

    def get(self, path: str, **params: Any) -> Any:
        r = requests.get(
            API + path,
            params=params,
            timeout=20,
            headers={"Authorization": f"Bearer {self.token}", "Accept": "application/json"},
        )
        if r.status_code == 401:
            raise SystemExit("Upstox rejected the token (401). Check or regenerate it.")
        r.raise_for_status()
        return r.json().get("data")

    def holidays(self, year: int) -> set[str]:
        cache = OUT / f"holidays_{year}.json"
        if cache.is_file():
            try:
                payload = json.loads(cache.read_text(encoding="utf-8"))
                if payload.get("fetched_on") == date.today().isoformat():
                    return set(payload.get("dates") or [])
            except Exception:
                pass
        try:
            r = requests.get(API + "/v2/market/holidays/", headers={"Accept": "application/json"}, timeout=15)
            r.raise_for_status()
            rows = r.json().get("data") or []
        except Exception as e:
            log(f"holiday list unavailable ({type(e).__name__}); weekdays will be treated as trading days")
            return set()
        dates = []
        for h in rows:
            day = str(h.get("date") or "")[:10]
            if not day.startswith(str(year)):
                continue
            if "NSE" in (h.get("closed_exchanges") or []):
                dates.append(day)
        cache.parent.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps({"fetched_on": date.today().isoformat(), "dates": dates}), encoding="utf-8")
        return set(dates)

    def next_nearest(self, trade_date: date) -> tuple[str, float, dict[tuple[float, str], str]]:
        contracts = self.get("/v2/option/contract", instrument_key=NIFTY) or []
        expiries = sorted({str(c.get("expiry") or "")[:10] for c in contracts if str(c.get("expiry") or "")[:10] >= trade_date.isoformat()})
        if len(expiries) < 2:
            raise RuntimeError(f"need next-nearest expiry on {trade_date}; found {expiries}")
        expiry = expiries[1]
        chain = self.get("/v2/option/chain", instrument_key=NIFTY, expiry_date=expiry) or []
        if not chain:
            raise RuntimeError(f"Upstox returned an empty option chain for {expiry}")
        spot = float(chain[0]["underlying_spot_price"])
        keys: dict[tuple[float, str], str] = {}
        for row in chain:
            strike = float(row["strike_price"])
            if abs(strike - spot) > SUBSCRIBE_POINTS:
                continue
            for side_name, side in (("call_options", "CE"), ("put_options", "PE")):
                key = (row.get(side_name) or {}).get("instrument_key")
                if key:
                    keys[(strike, side)] = key
        if len(keys) < 22:
            raise RuntimeError(f"only {len(keys)} next-nearest contracts around spot {spot}")
        return expiry, spot, keys

    def expiry_chain(self, trade_date: date, which: int) -> tuple[str, float, dict[tuple[float, str], str]]:
        """which=0 nearest expiry, which=1 next-nearest. Contracts within SUBSCRIBE_POINTS of spot."""
        contracts = self.get("/v2/option/contract", instrument_key=NIFTY) or []
        expiries = sorted({
            str(c.get("expiry") or "")[:10]
            for c in contracts
            if str(c.get("expiry") or "")[:10] >= trade_date.isoformat()
        })
        if len(expiries) <= which:
            raise RuntimeError(f"need expiry index {which} on {trade_date}; found {expiries}")
        expiry = expiries[which]
        chain = self.get("/v2/option/chain", instrument_key=NIFTY, expiry_date=expiry) or []
        if not chain:
            raise RuntimeError(f"Upstox returned an empty option chain for {expiry}")
        spot = float(chain[0]["underlying_spot_price"])
        keys: dict[tuple[float, str], str] = {}
        for row in chain:
            strike = float(row["strike_price"])
            if abs(strike - spot) > SUBSCRIBE_POINTS:
                continue
            for side_name, side in (("call_options", "CE"), ("put_options", "PE")):
                key = (row.get(side_name) or {}).get("instrument_key")
                if key:
                    keys[(strike, side)] = key
        if len(keys) < 22:
            raise RuntimeError(f"only {len(keys)} contracts for {expiry} around spot {spot}")
        return expiry, spot, keys

    def minute_candles(self, key: str) -> dict[str, tuple[float, float, float]]:
        """Today's 1-minute candles as HH:MM -> (high, low, close)."""
        path = f"/v3/historical-candle/intraday/{quote(key, safe='')}/minutes/1"
        data = self.get(path) or {}
        rows = data.get("candles") if isinstance(data, dict) else data
        out = {}
        for row in rows or []:
            if len(row) < 5 or str(row[0])[:10] != now_ist().date().isoformat():
                continue
            stamp = str(row[0])[11:16]
            out[stamp] = (float(row[2]), float(row[3]), float(row[4]))
        return out


class Feed:
    def __init__(self, upstox: Upstox, names: dict[str, str]) -> None:
        self.upstox = upstox
        self.names = names
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest: dict[str, tuple[float, float]] = {}
        self.ticks: dict[str, list[tuple[datetime, float]]] = {NIFTY: [], VIX: []}
        self.updates = 0
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def close(self) -> None:
        self.stop.set()
        self.thread.join(timeout=5)

    def snapshot(self) -> dict[str, float]:
        with self.lock:
            return {k: px for k, (px, _) in self.latest.items()}

    def age(self) -> float | None:
        with self.lock:
            if not self.latest:
                return None
            now = time.monotonic()
            return min(now - seen for _, seen in self.latest.values())

    def minute_snapshot(self, minute: datetime) -> dict[str, Any] | None:
        """One spot/VIX minute plus the latest price of every subscribed contract."""
        start = minute
        end = minute + timedelta(minutes=1)
        with self.lock:
            spot_ticks = [px for ts, px in self.ticks[NIFTY] if start <= ts < end]
            vix_ticks = [px for ts, px in self.ticks[VIX] if start <= ts < end]
            last = {k: px for k, (px, _) in self.latest.items()}
            self.ticks[NIFTY] = [row for row in self.ticks[NIFTY] if row[0] >= end]
            self.ticks[VIX] = [row for row in self.ticks[VIX] if row[0] >= end]
        spot = spot_ticks[-1] if spot_ticks else last.get(NIFTY)
        vix = vix_ticks[-1] if vix_ticks else last.get(VIX)
        if not spot or not vix or spot <= 0 or vix <= 0:
            return None
        return {
            "datetime": minute.strftime("%Y-%m-%d %H:%M:00"),
            "spot_close": spot,
            "spot_high": max(spot_ticks) if spot_ticks else spot,
            "spot_low": min(spot_ticks) if spot_ticks else spot,
            "vix_close": vix,
            "prices": last,
            "spot_ticks": len(spot_ticks),
            "source": "live",
        }

    def minute_bar(self, minute: datetime, keys: dict[tuple[float, str], str]) -> dict[str, Any] | None:
        start = minute
        end = minute + timedelta(minutes=1)
        with self.lock:
            spot_ticks = [px for ts, px in self.ticks[NIFTY] if start <= ts < end]
            vix_ticks = [px for ts, px in self.ticks[VIX] if start <= ts < end]
            last = {k: px for k, (px, _) in self.latest.items()}
            self.ticks[NIFTY] = [row for row in self.ticks[NIFTY] if row[0] >= end]
            self.ticks[VIX] = [row for row in self.ticks[VIX] if row[0] >= end]
        spot = spot_ticks[-1] if spot_ticks else last.get(NIFTY)
        vix = vix_ticks[-1] if vix_ticks else last.get(VIX)
        if not spot or not vix or spot <= 0 or vix <= 0:
            return None
        high = max(spot_ticks) if spot_ticks else spot
        low = min(spot_ticks) if spot_ticks else spot
        wings = []
        missing = []
        for side in ("CE", "PE"):
            for k in WINGS:
                strike = wing_strike(spot, side, k)
                key = keys.get((strike, side))
                px = last.get(key) if key else None
                if px is None or px <= 0:
                    missing.append(f"{strike:.0f}{side}")
                    continue
                wings.append({"side": side, "wing_k": k, "strike": strike, "option_close": px})
        return {
            "datetime": minute.strftime("%Y-%m-%d %H:%M:00"),
            "spot_close": spot,
            "spot_high": high,
            "spot_low": low,
            "vix_close": vix,
            "wings": wings,
            "missing": missing,
            "spot_ticks": len(spot_ticks),
        }

    def _on_message(self, _ws: Any, message: bytes) -> None:
        response = pb.FeedResponse.FromString(message)
        stamp = now_ist()
        mono = time.monotonic()
        with self.lock:
            for key, feed in response.feeds.items():
                px = _feed_ltp(feed)
                if px is None or px <= 0:
                    continue
                self.latest[key] = (px, mono)
                self.updates += 1
                if key in self.ticks:
                    self.ticks[key].append((stamp, px))

    def _run(self) -> None:
        wait = 1
        while not self.stop.is_set():
            started = time.monotonic()
            try:
                auth = self.upstox.get("/v3/feed/market-data-feed/authorize") or {}
                url = auth.get("authorized_redirect_uri") or auth.get("authorizedRedirectUri")
                if not url:
                    raise RuntimeError("Upstox feed authorize returned no websocket URL")

                def on_open(ws: websocket.WebSocketApp) -> None:
                    log(f"feed connected, subscribing {len(self.names)} instruments")
                    ws.send(
                        json.dumps({
                            "guid": uuid.uuid4().hex,
                            "method": "sub",
                            "data": {"mode": "full", "instrumentKeys": list(self.names)},
                        }),
                        opcode=websocket.ABNF.OPCODE_BINARY,
                    )

                ws = websocket.WebSocketApp(
                    url,
                    on_open=on_open,
                    on_message=self._on_message,
                    on_error=lambda _, e: log(f"feed error: {type(e).__name__}"),
                )
                threading.Thread(target=lambda: (self.stop.wait(), ws.close()), daemon=True).start()
                ws.run_forever(ping_interval=20, ping_timeout=10, sslopt={"ca_certs": certifi.where()})
            except Exception as e:
                log(f"feed disconnected: {type(e).__name__}: {e}")
            if self.stop.is_set():
                break
            wait = 1 if time.monotonic() - started > 60 else min(wait * 2, 30)
            log(f"reconnecting feed in {wait}s")
            self.stop.wait(wait)


def _feed_ltp(feed: Any) -> float | None:
    if feed.fullFeed.HasField("indexFF"):
        return float(feed.fullFeed.indexFF.ltpc.ltp)
    if feed.fullFeed.HasField("marketFF"):
        return float(feed.fullFeed.marketFF.ltpc.ltp)
    if feed.HasField("ltpc"):
        return float(feed.ltpc.ltp)
    return None


class StrategyAPI:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")

    def call(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: int = 60) -> dict[str, Any]:
        r = requests.request(method, self.base + path, json=body, timeout=timeout)
        try:
            # The API health payload can contain NaN, which requests/simplejson rejects.
            payload = json.loads(r.text)
        except Exception:
            payload = {"ok": False, "error": r.text[:300]}
        if r.status_code >= 400 or payload.get("ok") is False:
            raise RuntimeError(payload.get("error") or f"{path} HTTP {r.status_code}")
        return payload

    def health(self) -> dict[str, Any]:
        return self.call("GET", "/health", timeout=20)

    def status(self) -> dict[str, Any]:
        return self.call("GET", "/session/status", timeout=20)


class Store:
    def __init__(self, root: Path | None = None) -> None:
        self.root = Path(root) if root is not None else OUT
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "state.json"
        self.trades_path = self.root / "trades.csv"
        self.days_path = self.root / "days.csv"
        self.summary_path = self.root / "summary.json"

    def state(self) -> dict[str, Any]:
        if not self.state_path.is_file():
            return {}
        try:
            return json.loads(self.state_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save_state(self, state: dict[str, Any]) -> None:
        self.state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")

    def append_jsonl(self, name: str, row: dict[str, Any]) -> None:
        path = self.root / name
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, default=str) + "\n")

    def day_done(self, trade_date: date) -> bool:
        if not self.days_path.is_file():
            return False
        with self.days_path.open(encoding="utf-8") as fh:
            return any(row.get("trade_date") == trade_date.isoformat() for row in csv.DictReader(fh))

    def trades_on(self, trade_date: date) -> list[dict[str, Any]]:
        if not self.trades_path.is_file():
            return []
        with self.trades_path.open(encoding="utf-8") as fh:
            return [row for row in csv.DictReader(fh) if row.get("trade_date") == trade_date.isoformat()]

    def append_csv(self, path: Path, cols: list[str], row: dict[str, Any]) -> None:
        new = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as fh:
            out = csv.DictWriter(fh, cols)
            if new:
                out.writeheader()
            out.writerow({k: row.get(k) for k in cols})

    def rewrite_summary(self) -> dict[str, Any]:
        trades = []
        if self.trades_path.is_file():
            with self.trades_path.open(encoding="utf-8") as fh:
                trades = list(csv.DictReader(fh))
        equity = 0.0
        peak = 0.0
        max_dd = 0.0
        wins = 0
        rets = []
        for row in trades:
            pnl = float(row["pnl_rupees"])
            rets.append(float(row["return_pct"]))
            equity += pnl
            peak = max(peak, equity)
            max_dd = min(max_dd, equity - peak)
            if pnl > 0:
                wins += 1
        days = 0
        if self.days_path.is_file():
            with self.days_path.open(encoding="utf-8") as fh:
                days = len({row.get("trade_date") for row in csv.DictReader(fh)})
        summary = {
            "updated_at": now_ist().isoformat(timespec="seconds"),
            "days": days,
            "trades": len(trades),
            "wins": wins,
            "losses": len(trades) - wins,
            "win_rate_pct": round(100.0 * wins / len(trades), 2) if trades else None,
            "sum_return_pct": round(sum(rets), 4) if rets else 0.0,
            "avg_return_pct": round(sum(rets) / len(rets), 4) if rets else None,
            "sum_pnl_rupees": round(equity, 2),
            "max_drawdown_rupees": round(max_dd, 2),
            "lot_size": LOT_SIZE,
            "slippage_pct_each_side": SLIP * 100.0,
        }
        self.summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def trading_day(day: date, holidays: set[str]) -> bool:
    return day.weekday() < 5 and day.isoformat() not in holidays


def next_trading_morning(after: datetime, holidays: set[str]) -> datetime:
    day = after.date()
    if after.time() >= LOAD_AT or not trading_day(day, holidays):
        day += timedelta(days=1)
    while not trading_day(day, holidays):
        day += timedelta(days=1)
    return datetime.combine(day, LOAD_AT, IST)


def wait_until(target: datetime, stop: threading.Event) -> bool:
    while not stop.is_set():
        left = (target - now_ist()).total_seconds()
        if left <= 0:
            return True
        stop.wait(min(left, 30))
    return False


def guard_session(api: StrategyAPI, store: Store, trade_date: date, take_over: bool) -> None:
    health = api.health()
    session = health.get("session") or {}
    owned = store.state().get("trade_date") == trade_date.isoformat()
    busy = (
        session.get("trade_date") == trade_date.isoformat()
        and (int(session.get("n_spot_bars") or 0) > 0 or session.get("open_trade"))
    )
    if busy and not owned and not take_over:
        raise SystemExit(
            f"{api.base} already has a {trade_date} session with stored minutes or an open trade. "
            "Stop the other client, or rerun with --take-over if this paper run should drive that session."
        )


def load_candle_book(upstox: Upstox, keys: dict[tuple[float, str], str]) -> dict[str, dict[str, tuple[float, float, float]]]:
    wanted = {NIFTY: NIFTY, VIX: VIX}
    for key in keys.values():
        wanted[key] = key
    book: dict[str, dict[str, tuple[float, float, float]]] = {}
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(upstox.minute_candles, key): key for key in wanted}
        for fut, key in futs.items():
            book[key] = fut.result()
    log(f"candle backfill loaded {sum(1 for rows in book.values() if rows)}/{len(wanted)} instruments")
    return book


def candle_bar(
    book: dict[str, dict[str, tuple[float, float, float]]],
    minute: datetime,
    keys: dict[tuple[float, str], str],
    last_px: dict[str, float],
) -> dict[str, Any] | None:
    stamp = minute.strftime("%H:%M")
    spot_row = book.get(NIFTY, {}).get(stamp)
    vix_row = book.get(VIX, {}).get(stamp)
    if not spot_row or not vix_row:
        return None
    spot_high, spot_low, spot = spot_row
    vix = vix_row[2]
    last_px[NIFTY] = spot
    last_px[VIX] = vix
    wings = []
    missing = []
    for side in ("CE", "PE"):
        for k in WINGS:
            strike = wing_strike(spot, side, k)
            key = keys.get((strike, side))
            row = book.get(key, {}).get(stamp) if key else None
            px = row[2] if row else last_px.get(key or "")
            if key and px:
                last_px[key] = px
            if px is None or px <= 0:
                missing.append(f"{strike:.0f}{side}")
                continue
            wings.append({"side": side, "wing_k": k, "strike": strike, "option_close": px})
    return {
        "datetime": minute.strftime("%Y-%m-%d %H:%M:00"),
        "spot_close": spot,
        "spot_high": spot_high,
        "spot_low": spot_low,
        "vix_close": vix,
        "wings": wings,
        "missing": missing,
        "spot_ticks": 1,
        "source": "candle",
    }


def last_closed_minute(now: datetime) -> datetime:
    closed = minute_floor(now) - timedelta(minutes=1)
    if now.second < POST_DELAY_SEC:
        closed -= timedelta(minutes=1)
    return closed


def post_decide(api: StrategyAPI, body: dict[str, Any]) -> dict[str, Any]:
    last_err = None
    for attempt in range(3):
        try:
            return api.call("POST", "/decide", body, timeout=60)
        except Exception as e:
            last_err = e
            log(f"decide {body['datetime']} failed ({e}); retry {attempt + 1}/3")
            time.sleep(2)
    raise RuntimeError(f"decide {body['datetime']} failed: {last_err}")


def run_day(
    api: StrategyAPI,
    upstox: Upstox,
    store: Store,
    trade_date: date,
    take_over: bool,
    stop: threading.Event,
) -> None:
    state = store.state()
    resume = (
        state.get("trade_date") == trade_date.isoformat()
        and state.get("status") in ("running", "incomplete")
        and bool(state.get("last_posted"))
    )
    if store.day_done(trade_date) and not resume:
        log(f"{trade_date} is already recorded")
        return
    late = now_ist().time() >= FEED_START and not resume
    if late and now_ist().time() > FEED_END:
        store.append_csv(store.days_path, DAY_COLS, {
            "trade_date": trade_date.isoformat(),
            "status": "skipped",
            "note": "started after 14:15",
        })
        store.rewrite_summary()
        log("today's session is already over; waiting for the next session")
        return
    if late:
        log("late start: minutes already closed will be filled from Upstox 1-minute candles")

    guard_session(api, store, trade_date, take_over)
    if not wait_until(datetime.combine(trade_date, LOAD_AT, IST), stop):
        return
    log(f"loading models for {trade_date}")
    loaded = api.call("POST", "/models/load", {
        "model_upload": True,
        "prediction_data_mode": "live_hybrid",
        "asof": trade_date.isoformat(),
    }, timeout=180)
    log(f"models loaded, week {loaded.get('oot_week')}")

    expiry, spot, keys = upstox.next_nearest(trade_date)
    if resume and state.get("expiry") and str(state["expiry"]) != expiry:
        raise RuntimeError(f"saved expiry {state['expiry']} does not match next-nearest {expiry}")
    names = {NIFTY: "NIFTY", VIX: "INDIAVIX"}
    for (strike, side), key in keys.items():
        names[key] = f"{strike:.0f}{side}"
    log(f"next-nearest expiry {expiry} | spot {spot} | {len(keys)} contracts")

    feed = Feed(upstox, names)
    feed.start()
    open_entry = state.get("open_entry") if resume else None
    open_trade = state.get("open_trade") if resume else None
    last_posted = state.get("last_posted") if resume else None
    n_minutes = int(state.get("n_minutes") or 0) if resume else 0
    day_trades: list[dict[str, Any]] = [open_trade] if open_trade else []
    note = ""
    status = "done"
    try:
        if not wait_until(datetime.combine(trade_date, PREPARE_AT, IST), stop):
            return
        health = api.health()
        session = health.get("session") or {}
        prepared = session.get("prepared") and session.get("trade_date") == trade_date.isoformat()
        if not prepared:
            prep = api.call("POST", "/session/prepare", {
                "trade_date": trade_date.isoformat(),
                "expiry": expiry,
            }, timeout=180)
            log(f"session prepared, entries remaining {prep.get('entries_remaining')}")
        else:
            log(f"session already prepared for {trade_date}")
        if resume:
            log(f"resuming after {last_posted}")
        store.save_state({
            "trade_date": trade_date.isoformat(),
            "expiry": expiry,
            "status": "running",
            "last_posted": last_posted,
            "open_entry": open_entry,
            "open_trade": open_trade,
            "n_minutes": n_minutes,
        })

        minute = datetime.combine(trade_date, FEED_START, IST)
        end = datetime.combine(trade_date, FEED_END, IST)
        if last_posted:
            minute = datetime.strptime(last_posted, "%Y-%m-%d %H:%M:%S").replace(tzinfo=IST) + timedelta(minutes=1)
        book = None
        last_px: dict[str, float] = {}
        if late or minute <= last_closed_minute(now_ist()):
            book = load_candle_book(upstox, keys)
        while minute <= end and not stop.is_set():
            post_at = minute + timedelta(minutes=1, seconds=POST_DELAY_SEC)
            catching_up = book is not None and minute <= last_closed_minute(now_ist())
            if not catching_up:
                if now_ist() > post_at + timedelta(seconds=45):
                    status = "incomplete"
                    note = f"missed minute {minute:%H:%M}; live feed cannot rebuild it"
                    log(note)
                    break
                if not wait_until(post_at, stop):
                    status = "stopped"
                    note = "stopped before the session finished"
                    break
            bar = None
            if catching_up:
                bar = candle_bar(book, minute, keys, last_px)
                if bar is None and minute < last_closed_minute(now_ist()):
                    book = load_candle_book(upstox, keys)
                    bar = candle_bar(book, minute, keys, last_px)
                if bar is None:
                    # The just-closed candle can lag. The live feed has been running, so use it.
                    bar = feed.minute_bar(minute, keys)
                    if bar:
                        bar["source"] = "live"
            else:
                for _ in range(8):
                    bar = feed.minute_bar(minute, keys)
                    if bar and not bar["missing"] and bar["spot_ticks"] > 0:
                        break
                    time.sleep(1)
            if bar is None:
                status = "incomplete"
                note = f"no spot or VIX for {minute:%H:%M}"
                log(note)
                break
            if bar["missing"]:
                log(f"{minute:%H:%M} missing wings: {', '.join(bar['missing'])}")
            body = {
                "datetime": bar["datetime"],
                "expiry": expiry,
                "spot_close": bar["spot_close"],
                "spot_high": bar["spot_high"],
                "spot_low": bar["spot_low"],
                "vix_close": bar["vix_close"],
                "wings": bar["wings"],
            }
            if open_entry:
                body["entry"] = open_entry
            store.append_jsonl(f"minutes_{trade_date.isoformat()}.jsonl", body)
            res = post_decide(api, body)
            store.append_jsonl(f"decisions_{trade_date.isoformat()}.jsonl", res)
            n_minutes += 1
            action = res.get("action")
            src = bar.get("source") or "live"
            log(f"{minute:%H:%M} {src} {action} {res.get('reason')} spot {bar['spot_close']}")
            if action == "enter":
                open_entry = res.get("entry")
                open_trade = {
                    "trade_date": trade_date.isoformat(),
                    "expiry": expiry,
                    "entry_ts": res.get("datetime"),
                    "side": (open_entry or {}).get("side"),
                    "wing_k": res.get("wing_k"),
                    "strike": (open_entry or {}).get("strike"),
                    "entry_premium": (open_entry or {}).get("entry_premium"),
                }
                day_trades.append(open_trade)
            elif action == "exit" and day_trades:
                trade = day_trades[-1]
                trade.update({
                    "exit_ts": res.get("datetime"),
                    "exit_premium": res.get("exit_premium"),
                    "held_minutes": res.get("held_minutes"),
                    "reason": res.get("reason"),
                    "return_pct": res.get("return_pct"),
                    "lot_size": LOT_SIZE,
                    "pnl_rupees": pnl_rupees(float(trade["entry_premium"]), float(res["exit_premium"])),
                })
                store.append_csv(store.trades_path, TRADE_COLS, trade)
                store.rewrite_summary()
                open_entry = None
                open_trade = None
                log(f"paper exit {trade['side']} {trade['strike']} return {trade['return_pct']}% pnl {trade['pnl_rupees']}")
            elif action == "exit":
                open_entry = None
                open_trade = None
            last_posted = bar["datetime"]
            store.save_state({
                "trade_date": trade_date.isoformat(),
                "expiry": expiry,
                "status": "running",
                "last_posted": last_posted,
                "open_entry": open_entry,
                "open_trade": open_trade,
                "n_minutes": n_minutes,
            })
            minute += timedelta(minutes=1)
        if open_entry and status == "done":
            status = "incomplete"
            note = "session ended with an open paper trade"
    finally:
        feed.close()

    closed = store.trades_on(trade_date)
    day_ret = round(sum(float(t["return_pct"]) for t in closed), 4) if closed else 0.0
    day_pnl = round(sum(float(t["pnl_rupees"]) for t in closed), 2) if closed else 0.0
    store.append_csv(store.days_path, DAY_COLS, {
        "trade_date": trade_date.isoformat(),
        "expiry": expiry,
        "status": status,
        "n_minutes": n_minutes,
        "n_trades": len(closed),
        "day_return_pct": day_ret,
        "day_pnl_rupees": day_pnl,
        "note": note,
    })
    summary = store.rewrite_summary()
    store.save_state({
        "trade_date": trade_date.isoformat(),
        "expiry": expiry,
        "status": status,
        "last_posted": last_posted,
        "open_entry": open_entry,
        "open_trade": open_trade,
        "n_minutes": n_minutes,
    })
    log(
        f"day {status}: {len(closed)} trades, pnl {day_pnl} | "
        f"all days {summary['trades']} trades, pnl {summary['sum_pnl_rupees']}"
    )


def main() -> None:
    args = argparse.ArgumentParser(description="Paper-trade directional buy from the live Upstox feed")
    args.add_argument("--base-url", default=DEFAULT_BASE)
    args.add_argument("--token-file", type=Path)
    args.add_argument("--once", action="store_true", help="run the next session only, then exit")
    args.add_argument("--take-over", action="store_true", help="drive a session another client already started today")
    ns = args.parse_args()

    token = read_token(ns.token_file)
    upstox = Upstox(token)
    api = StrategyAPI(ns.base_url)
    store = Store()
    stop = threading.Event()
    log(f"paper trade -> {ns.base_url}")
    log(f"results -> {OUT}")
    log("no orders are placed; this client drives the API session")
    health = api.health()
    log(f"API health ok, models_loaded={health.get('models_loaded')} week={health.get('oot_week')}")

    try:
        while not stop.is_set():
            today = now_ist().date()
            holidays = upstox.holidays(today.year) | upstox.holidays(today.year + 1)
            state = store.state()
            resume_today = (
                state.get("trade_date") == today.isoformat()
                and state.get("status") in ("running", "incomplete")
                and bool(state.get("last_posted"))
                and now_ist().time() <= dt_time(14, 16)
            )
            already = store.day_done(today) and not resume_today
            if trading_day(today, holidays) and not already and (
                now_ist().time() < FEED_START or resume_today or now_ist().time() <= FEED_END
            ):
                run_day(api, upstox, store, today, ns.take_over, stop)
                if ns.once:
                    break
            elif ns.once:
                if not trading_day(today, holidays):
                    log("today is not a trading day")
                elif already:
                    log(f"{today} is already recorded")
                else:
                    log("today's 09:15-14:15 window is already over")
                break
            nxt = next_trading_morning(now_ist(), holidays)
            log(f"sleeping until {nxt:%Y-%m-%d %H:%M}")
            if not wait_until(nxt, stop):
                break
    except KeyboardInterrupt:
        stop.set()
        log("stopped")


if __name__ == "__main__":
    main()
