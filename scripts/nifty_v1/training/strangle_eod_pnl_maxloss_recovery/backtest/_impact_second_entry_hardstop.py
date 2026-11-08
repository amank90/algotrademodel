"""Impact of applying pm_exit hard stop on current recovery reentries.

Does NOT modify the notebook. Writes CSV under reentry_explore_1030_1330.
"""
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
NIFTY = REPO / "data" / "features" / "v1" / "nifty"
RAW = REPO / "data" / "raw_data" / "nifty"
BT = REPO / "data" / "backtests" / "v1" / "nifty" / "strangle_entry_recovery_rolling_trend_er_m_pm_exit"
OUT_BT = BT / "reentry_1030_1330_recovery_bestwing_thr057"
OUT = BT / "reentry_explore_1030_1330"

LOT, CAP = 65, 225000.0
M = CAP / (LOT * 100.0)
SLIP_ENTRY = 0.005
SLIP_EXIT = 0.005
HARD_STOP_SWITCH_T = dt_time(10, 0)
STOP_LOSS_BEFORE = -0.7
STOP_LOSS_AFTER = -0.8
SESSION_EOD_T = dt_time(15, 15)

base_tr = pd.read_csv(BT / "trades_all.csv")
taken = base_tr[base_tr.return_pct.notna()].copy()
taken["TradeDate"] = pd.to_datetime(taken.TradeDate).dt.normalize()
base_rets = taken["return_pct"].astype(float).to_numpy()
base_sum = float(base_rets.sum())
base_pts = float((base_rets * M).mean())
base_2026 = float(
    taken.assign(y=taken.TradeDate.dt.year).groupby("y").return_pct.sum().get(2026, 0)
)
n0 = len(base_rets)

re = pd.read_csv(OUT_BT / "reentries.csv")
re["TradeDate"] = pd.to_datetime(re.TradeDate).dt.normalize()
re["signal_dt"] = pd.to_datetime(re.signal_dt)
re["ExpiryDate"] = pd.to_datetime(re.ExpiryDate).dt.normalize()
re["year"] = re["TradeDate"].dt.year

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT) / float(CAP) * 100.0


def hard_stop_limit(ts: pd.Timestamp):
    if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
        return STOP_LOSS_BEFORE
    return STOP_LOSS_AFTER


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    empty = pd.DataFrame(
        columns=[
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Option_Open",
            "Spot_Close",
        ]
    )
    fp = NIFTY / f"NIFTY_OPTION_PROCESSED_{int(day.year)}.parquet"
    if not fp.exists():
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need | have)
    try:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        tape = tape.loc[tape["StrikePrice"].round().astype(int).isin(strike_ints)]
    if tape.empty:
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
    tape["StrikePrice"] = tape["StrikePrice"].astype(float)
    tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
    # merge opens from raw
    rfp = RAW / f"NIFTY_OPTION_{int(day.year)}.parquet"
    if rfp.exists():
        try:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[
                    ("Datetime", ">=", day),
                    ("Datetime", "<", day + pd.Timedelta(days=1)),
                    ("StrikePrice", "in", strike_ints),
                ],
            )
        except Exception:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
            )
            raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
        if len(raw):
            raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
            raw["Datetime"] = pd.to_datetime(raw["Datetime"])
            raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
            raw["StrikePrice"] = raw["StrikePrice"].astype(float)
            raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
            raw = raw.drop_duplicates(
                ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
            )
            tape = tape.merge(
                raw[["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"]],
                on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"],
                how="left",
            )
        else:
            tape["Option_Open"] = np.nan
    else:
        tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    tape = tape.drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )
    _LEG_CACHE[day] = tape
    return tape


def fill_quote(day, when, expiry, pe_strike, ce_strike) -> dict:
    tape = day_option_tape(day, [pe_strike, ce_strike])
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()

    def one(side, strike):
        sub = tape.loc[
            (tape["CE_PE"] == side)
            & (np.isclose(tape["StrikePrice"], float(strike)))
            & (tape["ExpiryDate"] == exp)
            & (tape["Datetime"] <= when)
        ]
        if sub.empty:
            return float("nan"), float("nan")
        row = sub.sort_values("Datetime").iloc[-1]
        if pd.Timestamp(row["Datetime"]).floor("min") != when.floor("min"):
            return float("nan"), float("nan")
        return float(row["Option_Close"]), float(row["Spot_Close"])

    pe, sp = one("PE", pe_strike)
    ce, sc = one("CE", ce_strike)
    credit = pe + ce if np.isfinite(pe) and np.isfinite(ce) else float("nan")
    spot = sp if np.isfinite(sp) else sc
    return {"pe": pe, "ce": ce, "credit": credit, "spot": spot}


def hard_stop_scan(entry_fill_dt, expiry, pe_strike, ce_strike) -> dict | None:
    day = pd.Timestamp(entry_fill_dt).normalize()
    entry_q = fill_quote(day, entry_fill_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None
    start = pd.Timestamp(entry_fill_dt).floor("min")
    end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= start) & (minutes <= end)].sort_values()
    for m in minutes:
        limit = hard_stop_limit(pd.Timestamp(m))
        if limit is None:
            continue
        hit = None
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in pe.columns or px_col not in ce.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            credit = pe_px + ce_px
            ret = capital_return(float(entry_q["credit"]), credit)
            if np.isfinite(ret) and ret < float(limit):
                hit = (pe_px, ce_px, credit, ret)
                break
        if hit is None:
            continue
        pe_px, ce_px, credit, ret = hit
        return {
            "exit_reason": "stop_loss",
            "exit_datetime": pd.Timestamp(m),
            "return_pct": ret,
            "entry_credit": entry_q["credit"],
            "exit_credit": credit,
        }
    # no stop — EOD mark
    eod = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    eod_q = fill_quote(day, eod, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return {
        "exit_reason": "hold_to_eod",
        "exit_datetime": eod,
        "return_pct": ret,
        "entry_credit": entry_q["credit"],
        "exit_credit": eod_q["credit"],
    }


rows = []
for _, r in re.iterrows():
    hit = hard_stop_scan(r["signal_dt"], r["ExpiryDate"], r["pe_strike"], r["ce_strike"])
    if hit is None:
        rows.append(
            {
                "TradeDate": r["TradeDate"],
                "signal_dt": r["signal_dt"],
                "target_eod_return_pct": float(r["return_pct"]),
                "with_sl_return_pct": np.nan,
                "exit_reason_sl": "no_quote",
                "exit_datetime_sl": pd.NaT,
                "delta_vs_eod_target": np.nan,
            }
        )
        continue
    rows.append(
        {
            "TradeDate": r["TradeDate"],
            "year": int(r["year"]),
            "signal_dt": r["signal_dt"],
            "pred": float(r["pred"]),
            "target_eod_return_pct": float(r["return_pct"]),
            "with_sl_return_pct": float(hit["return_pct"]),
            "exit_reason_sl": hit["exit_reason"],
            "exit_datetime_sl": hit["exit_datetime"],
            "delta_vs_eod_target": float(hit["return_pct"]) - float(r["return_pct"]),
            "entry_credit": hit.get("entry_credit"),
            "exit_credit": hit.get("exit_credit"),
        }
    )

imp = pd.DataFrame(rows)
imp.to_csv(OUT / "second_entry_hardstop_impact.csv", index=False)

ok = imp.dropna(subset=["with_sl_return_pct"])
n_stop = int((ok.exit_reason_sl == "stop_loss").sum())
n_eod = int((ok.exit_reason_sl == "hold_to_eod").sum())

# books
re_eod = re["return_pct"].to_numpy(dtype=float)
re_sl = ok.set_index("TradeDate").reindex(re["TradeDate"])["with_sl_return_pct"].to_numpy(dtype=float)
# align by order
re_sl = ok["with_sl_return_pct"].to_numpy(dtype=float)
# use same order as re via merge
mrg = re.merge(ok[["TradeDate", "with_sl_return_pct", "exit_reason_sl"]], on="TradeDate", how="left")
re_sl = mrg["with_sl_return_pct"].to_numpy(dtype=float)

book_eod = np.concatenate([base_rets, re_eod])
book_sl = np.concatenate([base_rets, re_sl[np.isfinite(re_sl)]])
# if any missing, drop those reentries from SL book
mask = np.isfinite(re_sl)
book_sl = np.concatenate([base_rets, re_sl[mask]])
y26_eod = base_2026 + float(re.loc[re.year == 2026, "return_pct"].sum())
y26_sl = base_2026 + float(
    mrg.loc[(mrg.year == 2026) & mrg.with_sl_return_pct.notna(), "with_sl_return_pct"].sum()
)

print("=== Second-entry hard stop impact (pm_exit rules: -0.7 before 10:00, -0.8 after) ===")
print(f"reentries scored: {len(ok)} / {len(re)} | stopped={n_stop} | held_eod={n_eod}")
print()
print("Reentry sleeve:")
print(
    f"  EOD-only (current): n={len(re_eod)} sum={re_eod.sum():+.3f} "
    f"ppt={ (re_eod*M).mean():.3f} wr={(re_eod>0).mean():.1%}"
)
print(
    f"  With hard SL:       n={mask.sum()} sum={re_sl[mask].sum():+.3f} "
    f"ppt={(re_sl[mask]*M).mean():.3f} wr={(re_sl[mask]>0).mean():.1%}"
)
print(f"  Sleeve delta sum:   {re_sl[mask].sum() - re_eod.sum():+.3f}")
print()
print("Additive book (baseline + reentries):")
print(
    f"  Current EOD:  n={len(book_eod)} ppt={(book_eod*M).mean():.4f} "
    f"sum={book_eod.sum():.3f} y2026={y26_eod:.3f}"
)
print(
    f"  With hard SL: n={len(book_sl)} ppt={(book_sl*M).mean():.4f} "
    f"sum={book_sl.sum():.3f} y2026={y26_sl:.3f}"
)
print(
    f"  Delta ppt: {(book_sl*M).mean() - (book_eod*M).mean():+.4f} | "
    f"delta sum: {book_sl.sum() - book_eod.sum():+.3f} | "
    f"delta 2026: {y26_sl - y26_eod:+.3f}"
)
print()
print("Among trades that HIT stop_loss:")
stopped = ok[ok.exit_reason_sl == "stop_loss"]
if len(stopped):
    print(
        f"  n={len(stopped)} | target EOD sum={stopped.target_eod_return_pct.sum():+.3f} "
        f"ppt={(stopped.target_eod_return_pct*M).mean():.2f}"
    )
    print(
        f"  with SL sum={stopped.with_sl_return_pct.sum():+.3f} "
        f"ppt={(stopped.with_sl_return_pct*M).mean():.2f}"
    )
    print(
        f"  avg delta (SL - EOD target): {stopped.delta_vs_eod_target.mean():+.3f} "
        f"| total delta: {stopped.delta_vs_eod_target.sum():+.3f}"
    )
    # would SL have cut winners that recovered?
    winners_cut = stopped[stopped.target_eod_return_pct > 0]
    print(
        f"  stopped trades that were EOD winners (cut early): {len(winners_cut)} "
        f"EOD sum={winners_cut.target_eod_return_pct.sum():+.3f} "
        f"SL sum={winners_cut.with_sl_return_pct.sum():+.3f}"
    )
    losers_helped = stopped[stopped.target_eod_return_pct < stopped.with_sl_return_pct]
    print(f"  stopped with SL better than EOD path: {len(losers_helped)}")

print("\nSample stopped:")
if len(stopped):
    print(
        stopped[
            [
                "TradeDate",
                "signal_dt",
                "exit_datetime_sl",
                "target_eod_return_pct",
                "with_sl_return_pct",
                "delta_vs_eod_target",
            ]
        ]
        .head(15)
        .to_string(index=False)
    )

print("\nWrote", OUT / "second_entry_hardstop_impact.csv")
