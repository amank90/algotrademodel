"""
Does Upstox give minute-level absolute OpenInterest for Nifty options?

    pip install requests
    python check_oi.py

The token is read from UPSTOX_ACCESS_TOKEN (environment or fetch_data_script/.env);
if it is not set, paste it when asked (it stays hidden). The script only reads market
data and writes minute-level absolute OpenInterest to nifty_oi_1m.csv.
It uses the latest day's 1-minute candles, so it also works after market hours.
"""
import csv
import getpass
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path
from urllib.parse import quote

import requests

BASE = "https://api.upstox.com"
OUT_CSV = Path(__file__).resolve().parent / "nifty_oi_1m.csv"
ENV_FILE = Path(__file__).resolve().parent / "fetch_data_script" / ".env"


def load_token():
    if ENV_FILE.exists():
        for line in ENV_FILE.read_text(encoding="utf-8").splitlines():
            key, sep, value = line.strip().partition("=")
            if sep and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))
    return os.environ.get("UPSTOX_ACCESS_TOKEN") or getpass.getpass("Upstox token (hidden): ")


def get(token, path, **params):
    reply = requests.get(BASE + path, params=params, timeout=15,
                         headers={"Accept": "application/json", "Authorization": f"Bearer {token}"})
    if reply.status_code == 401:
        sys.exit("Upstox rejected the token. Copy it again with the copy icon.")
    if not reply.ok:
        sys.exit(f"Upstox returned error {reply.status_code}: {reply.text[:300]}")
    return reply.json().get("data")


def candles_for(token, key):
    """Today's 1-minute candles; if there are none, the most recent day's."""
    key = quote(key, safe="")
    rows = (get(token, f"/v3/historical-candle/intraday/{key}/minutes/1") or {}).get("candles") or []
    if not rows:
        today = datetime.now().date()
        path = f"/v3/historical-candle/{key}/minutes/1/{today}/{today - timedelta(days=7)}"
        rows = (get(token, path) or {}).get("candles") or []
    rows.sort(key=lambda r: r[0])
    return [r for r in rows if r[0][:10] == rows[-1][0][:10]]


def report(name, rows):
    print(f"\n{name}")
    if not rows:
        print("  No 1-minute candles returned.")
        return []
    if len(rows[0]) < 7:
        print("  Candles came back without an OI value.")
        return []
    print(f"  {rows[0][0][:10]}: {len(rows)} one-minute candles, "
          f"{rows[0][0][11:16]} to {rows[-1][0][11:16]}")
    print("  Datetime              Volume  OpenInterest")
    out = []
    for r in rows:
        ts = r[0][:19].replace("T", " ")
        volume = int(r[5])
        oi = int(r[6])
        out.append((ts, volume, oi))
    preview = out[:3] + out[-3:] if len(out) > 6 else out
    shown = set()
    for ts, volume, oi in preview:
        if ts in shown:
            continue
        shown.add(ts)
        print(f"  {ts}  {volume:>10,}  {oi:>12,}")
    if len(out) > 6:
        print(f"  ... {len(out) - 6} more minutes in {OUT_CSV.name}")
    return out


def main():
    token = load_token()
    contracts = get(token.strip(), "/v2/option/contract", instrument_key="NSE_INDEX|Nifty 50") or []
    expiries = sorted({c["expiry"][:10] for c in contracts if c.get("expiry")})
    if len(expiries) < 2:
        sys.exit("The token works, but Upstox returned fewer than two Nifty option expiries.")
    labels = ("nearest", "next nearest")
    print("Token works.")
    csv_rows = []
    for label, expiry in zip(labels, expiries[:2]):
        chain = get(token.strip(), "/v2/option/chain", instrument_key="NSE_INDEX|Nifty 50", expiry_date=expiry)
        if not chain:
            sys.exit(f"The token works, but Upstox returned an empty option chain for {expiry}.")
        spot = chain[0]["underlying_spot_price"]
        atm = min(chain, key=lambda s: abs(s["strike_price"] - spot))
        strike = int(atm["strike_price"])
        print(f"\n=== {label} expiry {atm['expiry']} | Nifty {spot} | ATM {strike} ===")
        for kind, side in (("call", "CE"), ("put", "PE")):
            key = atm[f"{kind}_options"]["instrument_key"]
            minutes = report(f"ATM {kind} {expiry}", candles_for(token.strip(), key))
            for ts, volume, oi in minutes:
                csv_rows.append({
                    "Datetime": ts,
                    "ExpiryDate": str(atm["expiry"])[:10],
                    "StrikePrice": strike,
                    "CE_PE": side,
                    "Volume": volume,
                    "OpenInterest": oi,
                })
    with OUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Volume", "OpenInterest"],
        )
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"\nWrote {len(csv_rows)} minute rows to {OUT_CSV}")


if __name__ == "__main__":
    main()
