"""
Paper-trade the hosted directional-buy and strangle APIs from one Upstox websocket.

Places no orders. One feed supplies both APIs, so the same contracts are not
subscribed twice. Directional buy uses the next-nearest expiry through 14:15.
Strangle uses the nearest expiry through 15:15.

Output:
  data/simulation/directional_buy
  data/simulation/strangle

Run:
  python paper_trade.py
  python paper_trade.py --once
"""
from __future__ import annotations

import argparse
import threading
import time
from datetime import date, datetime, time as dt_time, timedelta
from pathlib import Path
from typing import Any

import directional_buy_paper as base

HERE = Path(__file__).resolve().parent
OUT = base.REPO / "data" / "simulation"
DIR_OUT = OUT / "directional_buy"
STR_OUT = OUT / "strangle"
DIR_BASE = "http://34.93.14.93:8101"
STR_BASE = "http://34.93.14.93:8102"
STR_END = dt_time(15, 15)
CAPITAL = 225_000.0

STR_TRADE_COLS = [
    "trade_date", "expiry", "entry_ts", "exit_ts", "wing_k", "pe_strike", "ce_strike",
    "entry_pe", "entry_ce", "exit_pe", "exit_ce", "reason", "return_pct", "pnl_rupees",
]


def _instrument_keys(*groups: dict) -> dict[str, str]:
    """Candle loader is keyed by instrument. Do not merge the two expiry strike maps."""
    return {key: key for group in groups for key in group.values()}


def price_of(keys: dict[tuple[float, str], str], prices: dict[str, float], strike: float, side: str) -> float | None:
    key = keys.get((float(strike), side))
    px = prices.get(key) if key else None
    if px is None or px <= 0:
        return None
    return float(px)


def directional_wings(spot: float, keys: dict[tuple[float, str], str], prices: dict[str, float]) -> tuple[list[dict], list[str]]:
    wings, missing = [], []
    for side in ("CE", "PE"):
        for k in base.WINGS:
            strike = base.wing_strike(spot, side, k)
            px = price_of(keys, prices, strike, side)
            if px is None:
                missing.append(f"{strike:.0f}{side}")
                continue
            wings.append({"side": side, "wing_k": k, "strike": strike, "option_close": px})
    return wings, missing


def strangle_wings(spot: float, keys: dict[tuple[float, str], str], prices: dict[str, float]) -> tuple[list[dict], list[str]]:
    wings, missing = [], []
    atm = base.atm_strike(spot)
    for k in base.WINGS:
        pe_strike = atm - k * base.STRIKE_STEP
        ce_strike = atm + k * base.STRIKE_STEP
        pe = price_of(keys, prices, pe_strike, "PE")
        ce = price_of(keys, prices, ce_strike, "CE")
        if pe is None or ce is None:
            missing.append(f"wing {k}")
            continue
        wings.append({
            "wing_k": k,
            "pe_strike": pe_strike,
            "ce_strike": ce_strike,
            "pe_close": pe,
            "ce_close": ce,
        })
    return wings, missing


def candle_snapshot(
    books: dict[str, dict[str, tuple[float, float, float]]],
    minute: datetime,
    keys_by_expiry: list[dict[tuple[float, str], str]],
    last_px: dict[str, float],
) -> dict[str, Any] | None:
    stamp = minute.strftime("%H:%M")
    spot_row = books.get(base.NIFTY, {}).get(stamp)
    vix_row = books.get(base.VIX, {}).get(stamp)
    if not spot_row or not vix_row:
        return None
    prices = dict(last_px)
    prices[base.NIFTY] = spot_row[2]
    prices[base.VIX] = vix_row[2]
    for keys in keys_by_expiry:
        for key in keys.values():
            row = books.get(key, {}).get(stamp)
            if row:
                prices[key] = row[2]
    last_px.update(prices)
    return {
        "datetime": minute.strftime("%Y-%m-%d %H:%M:00"),
        "spot_close": spot_row[2],
        "spot_high": spot_row[0],
        "spot_low": spot_row[1],
        "vix_close": vix_row[2],
        "prices": prices,
        "spot_ticks": 1,
        "source": "candle",
    }


def next_minute(last_posted: str | None, trade_date: date) -> datetime:
    if not last_posted:
        return datetime.combine(trade_date, base.FEED_START, base.IST)
    return datetime.strptime(last_posted, "%Y-%m-%d %H:%M:%S").replace(tzinfo=base.IST) + timedelta(minutes=1)


class Leg:
    def __init__(self, name: str, api: base.StrategyAPI, store: base.Store, expiry: str, keys: dict, end: dt_time) -> None:
        self.name = name
        self.api = api
        self.store = store
        self.expiry = expiry
        self.keys = keys
        self.end = end
        state = store.state()
        self.open_entry = state.get("open_entry")
        self.open_trade = state.get("open_trade")
        self.last_posted = state.get("last_posted")
        self.n_minutes = int(state.get("n_minutes") or 0)
        self.status = "running"
        self.note = ""

    def save(self) -> None:
        self.store.save_state({
            "trade_date": self.trade_date,
            "expiry": self.expiry,
            "status": self.status,
            "last_posted": self.last_posted,
            "open_entry": self.open_entry,
            "open_trade": self.open_trade,
            "n_minutes": self.n_minutes,
        })


def prepare_leg(leg: Leg, trade_date: date, take_over: bool) -> None:
    leg.trade_date = trade_date.isoformat()
    base.guard_session(leg.api, leg.store, trade_date, take_over)
    loaded = leg.api.call("POST", "/models/load", {
        "model_upload": True,
        "prediction_data_mode": "live_hybrid",
        "asof": trade_date.isoformat(),
    }, timeout=180)
    base.log(f"{leg.name} models loaded, week {loaded.get('oot_week')}")
    health = leg.api.health()
    session = health.get("session") or {}
    prepared = session.get("prepared") and session.get("trade_date") == trade_date.isoformat()
    if not prepared:
        prep = leg.api.call("POST", "/session/prepare", {
            "trade_date": trade_date.isoformat(),
            "expiry": leg.expiry,
        }, timeout=180)
        base.log(f"{leg.name} session prepared, expiry {leg.expiry}, entries remaining {prep.get('entries_remaining')}")
    else:
        base.log(f"{leg.name} session already prepared for {trade_date}, expiry {leg.expiry}")
    leg.status = "running"
    leg.save()


def post_leg(leg: Leg, snap: dict[str, Any], trade_date: date) -> None:
    if leg.name == "directional":
        wings, missing = directional_wings(snap["spot_close"], leg.keys, snap["prices"])
    else:
        wings, missing = strangle_wings(snap["spot_close"], leg.keys, snap["prices"])
    if missing:
        raise RuntimeError(f"{leg.name} {snap['datetime'][11:16]} missing wings: {', '.join(missing)}")
    stamp = str(snap["datetime"]).replace("T", " ")[:16] + ":00"
    body = {
        "datetime": stamp,
        "expiry": leg.expiry,
        "spot_close": snap["spot_close"],
        "spot_high": snap["spot_high"],
        "spot_low": snap["spot_low"],
        "vix_close": snap["vix_close"],
        "wings": wings,
    }
    if leg.open_entry:
        body["entry"] = leg.open_entry
    leg.store.append_jsonl(f"minutes_{trade_date.isoformat()}.jsonl", body)
    res = base.post_decide(leg.api, body)
    leg.store.append_jsonl(f"decisions_{trade_date.isoformat()}.jsonl", res)
    leg.n_minutes += 1
    action = res.get("action")
    base.log(f"{leg.name} {body['datetime'][11:16]} {snap.get('source')} {action} {res.get('reason')} spot {snap['spot_close']}")
    if action == "enter":
        leg.open_entry = res.get("entry")
        if leg.name == "directional":
            leg.open_trade = {
                "trade_date": trade_date.isoformat(),
                "expiry": leg.expiry,
                "entry_ts": res.get("datetime"),
                "side": (leg.open_entry or {}).get("side"),
                "wing_k": res.get("wing_k"),
                "strike": (leg.open_entry or {}).get("strike"),
                "entry_premium": (leg.open_entry or {}).get("entry_premium"),
            }
        else:
            entry = leg.open_entry or {}
            leg.open_trade = {
                "trade_date": trade_date.isoformat(),
                "expiry": leg.expiry,
                "entry_ts": res.get("datetime"),
                "wing_k": res.get("wing_k"),
                "pe_strike": entry.get("pe_strike"),
                "ce_strike": entry.get("ce_strike"),
                "entry_pe": entry.get("entry_pe"),
                "entry_ce": entry.get("entry_ce"),
            }
    elif action == "exit" and leg.open_trade:
        trade = dict(leg.open_trade)
        ret = res.get("return_pct")
        if leg.name == "directional":
            trade.update({
                "exit_ts": res.get("datetime"),
                "exit_premium": res.get("exit_premium"),
                "held_minutes": res.get("held_minutes"),
                "reason": res.get("reason"),
                "return_pct": ret,
                "lot_size": base.LOT_SIZE,
                "pnl_rupees": base.pnl_rupees(float(trade["entry_premium"]), float(res["exit_premium"])),
            })
            leg.store.append_csv(leg.store.trades_path, base.TRADE_COLS, trade)
        else:
            trade.update({
                "exit_ts": res.get("datetime"),
                "exit_pe": res.get("exit_pe"),
                "exit_ce": res.get("exit_ce"),
                "reason": res.get("reason"),
                "return_pct": ret,
                "pnl_rupees": round(float(ret) / 100.0 * CAPITAL, 2) if ret is not None else None,
            })
            leg.store.append_csv(leg.store.trades_path, STR_TRADE_COLS, trade)
        leg.store.rewrite_summary()
        base.log(f"{leg.name} paper exit return {ret}% pnl {trade.get('pnl_rupees')}")
        leg.open_entry = None
        leg.open_trade = None
    elif action == "exit":
        leg.open_entry = None
        leg.open_trade = None
    leg.last_posted = body["datetime"]
    leg.save()


def finish_leg(leg: Leg, trade_date: date) -> None:
    if leg.open_entry and leg.status == "running":
        leg.status = "incomplete"
        leg.note = "session ended with an open paper trade"
    closed = leg.store.trades_on(trade_date)
    day_ret = round(sum(float(t["return_pct"]) for t in closed), 4) if closed else 0.0
    day_pnl = round(sum(float(t["pnl_rupees"]) for t in closed), 2) if closed else 0.0
    leg.store.append_csv(leg.store.days_path, base.DAY_COLS, {
        "trade_date": trade_date.isoformat(),
        "expiry": leg.expiry,
        "status": leg.status,
        "n_minutes": leg.n_minutes,
        "n_trades": len(closed),
        "day_return_pct": day_ret,
        "day_pnl_rupees": day_pnl,
        "note": leg.note,
    })
    summary = leg.store.rewrite_summary()
    leg.save()
    base.log(
        f"{leg.name} day {leg.status}: {len(closed)} trades, pnl {day_pnl} | "
        f"all days {summary['trades']} trades, pnl {summary['sum_pnl_rupees']}"
    )


def run_day(upstox: base.Upstox, trade_date: date, take_over: bool, stop: threading.Event) -> None:
    dir_store = base.Store(DIR_OUT)
    str_store = base.Store(STR_OUT)
    dir_state = dir_store.state()
    str_state = str_store.state()
    dir_resume = dir_state.get("trade_date") == trade_date.isoformat() and bool(dir_state.get("last_posted"))
    str_resume = str_state.get("trade_date") == trade_date.isoformat() and bool(str_state.get("last_posted"))
    if now_done(trade_date) and not dir_resume and not str_resume:
        base.log("today's paper-trade window is already over")
        return

    if not base.wait_until(datetime.combine(trade_date, base.LOAD_AT, base.IST), stop):
        return

    near_exp, spot, near_keys = upstox.expiry_chain(trade_date, 0)
    next_exp, _, next_keys = upstox.expiry_chain(trade_date, 1)
    base.log(f"nearest {near_exp} for strangle | next-nearest {next_exp} for directional | spot {spot}")

    names = {base.NIFTY: "NIFTY", base.VIX: "INDIAVIX"}
    for keys in (near_keys, next_keys):
        for (strike, side), key in keys.items():
            names[key] = f"{strike:.0f}{side}"
    base.log(f"one feed will subscribe {len(names)} instruments for both strategies")

    feed = base.Feed(upstox, names)
    feed.start()
    directional = Leg("directional", base.StrategyAPI(DIR_BASE), dir_store, next_exp, next_keys, base.FEED_END)
    strangle = Leg("strangle", base.StrategyAPI(STR_BASE), str_store, near_exp, near_keys, STR_END)
    if dir_resume and dir_state.get("expiry"):
        directional.expiry = str(dir_state["expiry"])
    if str_resume and str_state.get("expiry"):
        strangle.expiry = str(str_state["expiry"])

    try:
        if not base.wait_until(datetime.combine(trade_date, base.PREPARE_AT, base.IST), stop):
            return
        prepare_leg(directional, trade_date, take_over)
        prepare_leg(strangle, trade_date, take_over)

        start = min(next_minute(directional.last_posted, trade_date), next_minute(strangle.last_posted, trade_date))
        end = datetime.combine(trade_date, STR_END, base.IST)
        books = None
        last_px: dict[str, float] = {}
        minute = start
        if minute <= base.last_closed_minute(base.now_ist()):
            base.log("minutes already closed will be filled from Upstox 1-minute candles")
            books = base.load_candle_book(upstox, _instrument_keys(near_keys, next_keys))

        while minute <= end and not stop.is_set():
            post_at = minute + timedelta(minutes=1, seconds=base.POST_DELAY_SEC)
            catching_up = books is not None and minute <= base.last_closed_minute(base.now_ist())
            if not catching_up:
                if not base.wait_until(post_at, stop):
                    directional.status = strangle.status = "stopped"
                    directional.note = strangle.note = "stopped before the session finished"
                    break
            snap = None
            if catching_up:
                snap = candle_snapshot(books, minute, [near_keys, next_keys], last_px)
                if snap is None and minute < base.last_closed_minute(base.now_ist()):
                    books = base.load_candle_book(upstox, _instrument_keys(near_keys, next_keys))
                    snap = candle_snapshot(books, minute, [near_keys, next_keys], last_px)
                if snap is None:
                    snap = feed.minute_snapshot(minute)
            else:
                for _ in range(8):
                    snap = feed.minute_snapshot(minute)
                    if snap and snap["spot_ticks"] > 0:
                        break
                    time.sleep(1)
            if snap is None:
                directional.status = strangle.status = "incomplete"
                directional.note = strangle.note = f"no spot or VIX for {minute:%H:%M}"
                base.log(directional.note)
                break

            dir_due = next_minute(directional.last_posted, trade_date)
            str_due = next_minute(strangle.last_posted, trade_date)
            if minute == dir_due and minute.time() <= base.FEED_END and directional.status == "running":
                try:
                    post_leg(directional, snap, trade_date)
                except Exception as e:
                    directional.status = "incomplete"
                    directional.note = str(e)
                    base.log(f"directional stopped: {e}")
            if minute == str_due and minute.time() <= STR_END and strangle.status == "running":
                try:
                    post_leg(strangle, snap, trade_date)
                except Exception as e:
                    strangle.status = "incomplete"
                    strangle.note = str(e)
                    base.log(f"strangle stopped: {e}")
            if directional.status != "running" and strangle.status != "running":
                break
            minute += timedelta(minutes=1)
        else:
            if directional.status == "running":
                directional.status = "done"
            if strangle.status == "running":
                strangle.status = "done"
    finally:
        feed.close()

    if directional.last_posted:
        finish_leg(directional, trade_date)
    if strangle.last_posted or strangle.n_minutes:
        finish_leg(strangle, trade_date)


def now_done(trade_date: date) -> bool:
    return base.now_ist() > datetime.combine(trade_date, STR_END, base.IST) + timedelta(minutes=1)


def main() -> None:
    args = argparse.ArgumentParser(description="Paper-trade directional buy and strangle from one Upstox feed")
    args.add_argument("--token-file", type=Path)
    args.add_argument("--once", action="store_true")
    args.add_argument("--take-over", action="store_true")
    ns = args.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    upstox = base.Upstox(base.read_token(ns.token_file))
    stop = threading.Event()
    base.log("paper trade uses one Upstox websocket for directional buy and strangle")
    base.log(f"results -> {OUT}")
    base.log("no orders are placed")

    try:
        while not stop.is_set():
            today = base.now_ist().date()
            holidays = upstox.holidays(today.year) | upstox.holidays(today.year + 1)
            if base.trading_day(today, holidays) and base.now_ist().time() <= STR_END:
                run_day(upstox, today, ns.take_over, stop)
                if ns.once:
                    break
            elif ns.once:
                base.log("today is not inside the paper-trade window")
                break
            nxt = base.next_trading_morning(base.now_ist(), holidays)
            base.log(f"sleeping until {nxt:%Y-%m-%d %H:%M}")
            if not base.wait_until(nxt, stop):
                break
    except KeyboardInterrupt:
        stop.set()
        base.log("stopped")


if __name__ == "__main__":
    main()
