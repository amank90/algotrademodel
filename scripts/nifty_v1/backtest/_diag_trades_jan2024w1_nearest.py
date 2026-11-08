"""Diagnose Jan 2024 w1 nearest-expiry trades — premium vs IV at exit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO / "algotrademodel" / "scripts" / "nifty_v1" / "backtest"))
import baseline_940_w7_sim as core

core.STOP_LOSS_PCT = 8.0
core.TAKE_PROFIT_PCT = 8.0
core.IV_EXPANSION_EXIT_CONFIRM_MINUTES = 3
core.STOP_LOSS_EXIT_CONFIRM_MINUTES = 3

features_dir = REPO / "data" / "features" / "v1" / "nifty"

TRADES = [
    dict(
        name="2024-01-02 nearest",
        date="2024-01-02",
        entry="2024-01-02 10:02:00",
        exit="2024-01-02 10:10:00",
        k_pe=8,
        k_ce=7,
        expiry="2024-01-04",
        num_lots=44,
        credit=24516.8,
        exit_reason="iv_expansion",
        iv_thr=1.02,
    ),
    dict(
        name="2024-01-05 nearest",
        date="2024-01-05",
        entry="2024-01-05 10:29:00",
        exit="2024-01-05 10:46:00",
        k_pe=6,
        k_ce=11,
        expiry="2024-01-11",
        num_lots=30,
        credit=24215.8125,
        exit_reason="stop_loss",
        iv_thr=1.02,
    ),
]


def trace_trade(t: dict) -> None:
    entry_ts = pd.Timestamp(t["entry"])
    exit_ts = pd.Timestamp(t["exit"])
    expiry = pd.Timestamp(t["expiry"])
    day = core.load_option_day(features_dir, pd.Timestamp(t["date"]))
    day["_exp_norm"] = pd.to_datetime(day["ExpiryDate"]).dt.normalize()
    mdf = day[day["Datetime"] == entry_ts]
    picked = core._pick_strangle_legs(mdf, -t["k_pe"], t["k_ce"], expiry)
    if picked is None:
        print("PICK FAILED", t["name"])
        return
    pe_row, ce_row, exp = picked
    legs = core._legs_from_rows(pe_row, ce_row)
    sim_items, credit = core._sim_pack(legs, num_lots=t["num_lots"])
    scale = core._position_scale(t["num_lots"])
    pe_iv0, ce_iv0 = float(pe_row["IV"]), float(ce_row["IV"])
    pe_mid0, ce_mid0 = float(pe_row["Option_Close"]), float(ce_row["Option_Close"])
    entry_pe_eff = core._entry_px_live(pe_mid0)
    entry_ce_eff = core._entry_px_live(ce_mid0)

    print("=" * 80)
    print(t["name"], "|", t["exit_reason"])
    print(
        f"PE {pe_row['StrikePrice']:.0f} (k=-{t['k_pe']}) / "
        f"CE {ce_row['StrikePrice']:.0f} (k=+{t['k_ce']}) exp {exp.date()}"
    )
    print(f"Lots {t['num_lots']} | Sim credit {credit:,.2f} | Notebook credit {t['credit']:,.2f}")
    print(
        f"ENTRY mid -> eff: PE {pe_mid0:.2f}->{entry_pe_eff:.4f} | "
        f"CE {ce_mid0:.2f}->{entry_ce_eff:.4f} | total eff/lot {(entry_pe_eff + entry_ce_eff):.4f}"
    )
    print(f"ENTRY IV: PE {pe_iv0:.6f} CE {ce_iv0:.6f} wing {max(pe_iv0, ce_iv0):.6f}")
    print(f"Spot at entry: {float(pe_row['Spot_Close']):.2f}")

    minutes = sorted(m for m in day["Datetime"].unique() if entry_ts <= pd.Timestamp(m) <= exit_ts)
    rows = []
    iv_streak = sl_streak = 0
    for minute in minutes:
        sub = day[(day["Datetime"] == minute) & (day["_exp_norm"] == expiry.normalize())]
        pe = sub[(sub["Option_Type"] == "PE") & (sub["StrikePrice"] == pe_row["StrikePrice"])]
        ce = sub[(sub["Option_Type"] == "CE") & (sub["StrikePrice"] == ce_row["StrikePrice"])]
        if pe.empty or ce.empty:
            continue
        pe_mid, ce_mid = float(pe.iloc[0]["Option_Close"]), float(ce.iloc[0]["Option_Close"])
        pe_exit, ce_exit = core._exit_px_live(pe_mid), core._exit_px_live(ce_mid)
        spot = float(pe.iloc[0]["Spot_Close"])
        piv, civ = float(pe.iloc[0]["IV"]), float(ce.iloc[0]["IV"])
        pe_pnl = (entry_pe_eff - pe_exit) * scale
        ce_pnl = (entry_ce_eff - ce_exit) * scale
        gross = pe_pnl + ce_pnl
        prem_pct = 100 * gross / credit
        pe_ivx, ce_ivx = piv / pe_iv0, civ / ce_iv0
        iv_breach = pe_ivx >= t["iv_thr"] or ce_ivx >= t["iv_thr"]
        iv_streak = iv_streak + 1 if iv_breach else 0
        sl_breach = prem_pct <= -core.STOP_LOSS_PCT
        sl_streak = sl_streak + 1 if sl_breach else 0
        rows.append(
            dict(
                minute=minute,
                hold_m=(pd.Timestamp(minute) - entry_ts).total_seconds() / 60,
                spot=spot,
                pe_mid=pe_mid,
                ce_mid=ce_mid,
                pe_chg=100 * (pe_mid / pe_mid0 - 1),
                ce_chg=100 * (ce_mid / ce_mid0 - 1),
                pe_pnl=pe_pnl,
                ce_pnl=ce_pnl,
                gross=gross,
                prem_pct=prem_pct,
                pe_iv=piv,
                ce_iv=civ,
                pe_ivx=pe_ivx,
                ce_ivx=ce_ivx,
                iv_breach=iv_breach,
                iv_streak=iv_streak,
                sl_breach=sl_breach,
                sl_streak=sl_streak,
            )
        )

    df = pd.DataFrame(rows)
    print("\nMinute path:")
    cols = [
        "minute",
        "hold_m",
        "spot",
        "pe_mid",
        "ce_mid",
        "pe_chg",
        "ce_chg",
        "prem_pct",
        "pe_ivx",
        "ce_ivx",
        "iv_streak",
        "sl_streak",
    ]
    print(df[cols].to_string(index=False, float_format=lambda x: f"{x:.2f}"))

    last = df.iloc[-1]
    entry_turn = (entry_pe_eff + entry_ce_eff) * scale
    exit_turn = (core._exit_px_live(last.pe_mid) + core._exit_px_live(last.ce_mid)) * scale
    var, fixed = core._live_charges_rupees(entry_turn, exit_turn)
    print(
        f"\nEXIT mid -> eff: PE {last.pe_mid:.2f}->{core._exit_px_live(last.pe_mid):.4f} | "
        f"CE {last.ce_mid:.2f}->{core._exit_px_live(last.ce_mid):.4f}"
    )
    print(
        f"Premium change mid: PE {pe_mid0:.2f}->{last.pe_mid:.2f} ({last.pe_chg:+.2f}%) | "
        f"CE {ce_mid0:.2f}->{last.ce_mid:.2f} ({last.ce_chg:+.2f}%)"
    )
    print(
        f"Leg PnL at exit: PE {last.pe_pnl:+,.1f} | CE {last.ce_pnl:+,.1f} | "
        f"Gross {last.gross:+,.1f} ({last.prem_pct:+.3f}%)"
    )
    print(f"Charges: var {var:.1f} + fixed {fixed:.0f} = {var + fixed:.1f} | Net {last.gross - var - fixed:+,.1f}")
    print(f"IV at exit: PE {last.pe_iv:.6f} (x{last.pe_ivx:.4f}) CE {last.ce_iv:.6f} (x{last.ce_ivx:.4f})")
    print(
        f"Loss driver: PE leg {'losing' if last.pe_pnl < 0 else 'winning'} | "
        f"CE leg {'losing' if last.ce_pnl < 0 else 'winning'}"
    )

    if t["exit_reason"] == "stop_loss":
        sl_hit = df[df.sl_streak >= 3]
        if not sl_hit.empty:
            r = sl_hit.iloc[0]
            print(
                f"SL confirm (3 bars) first at {r.minute} prem%={r.prem_pct:.2f} "
                f"pe_chg={r.pe_chg:.2f}% ce_chg={r.ce_chg:.2f}%"
            )
    if t["exit_reason"] == "iv_expansion":
        iv_hit = df[df.iv_streak >= 3]
        if not iv_hit.empty:
            r = iv_hit.iloc[0]
            print(
                f"IV confirm (3 bars) first at {r.minute} pe_ivx={r.pe_ivx:.4f} "
                f"ce_ivx={r.ce_ivx:.4f} prem%={r.prem_pct:.2f}"
            )


if __name__ == "__main__":
    for trade in TRADES:
        trace_trade(trade)
