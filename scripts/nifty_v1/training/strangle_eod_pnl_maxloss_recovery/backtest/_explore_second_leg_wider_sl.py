"""Wider hard-SL on (A) recovery reentries and (B) best HS same_wing delay15 thr0.53.

Does NOT modify notebooks.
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
print(f"base n={n0} ppt={base_pts:.4f} sum={base_sum:.4f} y2026={base_2026:.4f}")

# ---- sleeve A: current recovery reentries ----
rec = pd.read_csv(OUT_BT / "reentries.csv")
rec["TradeDate"] = pd.to_datetime(rec.TradeDate).dt.normalize()
rec["signal_dt"] = pd.to_datetime(rec.signal_dt)
rec["ExpiryDate"] = pd.to_datetime(rec.ExpiryDate).dt.normalize()
rec["year"] = rec.TradeDate.dt.year
rec["pe_strike"] = rec.pe_strike.astype(float)
rec["ce_strike"] = rec.ce_strike.astype(float)

# ---- sleeve B: hard_stop same_wing delay>=15 thr>=0.53 first_hit ----
cands = pd.read_csv(OUT / "reentry_candidates_raw.csv")
cands["TradeDate"] = pd.to_datetime(cands.TradeDate).dt.normalize()
cands["signal_dt"] = pd.to_datetime(cands.signal_dt)
cands["exit_dt"] = pd.to_datetime(cands.exit_dt)
cands["ExpiryDate"] = pd.to_datetime(cands.get("ExpiryDate", pd.NaT), errors="coerce")
# expiry may be missing on candidates — need from scored? check columns
print("cand cols", cands.columns.tolist())
cands["pred"] = pd.to_numeric(cands.pred, errors="coerce")
cands["eod_return_pct"] = pd.to_numeric(cands.eod_return_pct, errors="coerce")
cands["mins_after_exit"] = (cands.signal_dt - cands.exit_dt).dt.total_seconds() / 60.0
cands["year"] = cands.TradeDate.dt.year

pool = cands[
    (cands["mode"] == "same_wing")
    & (cands.exit_reason == "stop_loss")
    & (cands.mins_after_exit >= 15)
    & (cands.pred >= 0.53)
].copy()
# first_hit per day
hs_hits = (
    pool.sort_values(["TradeDate", "signal_dt"])
    .groupby("TradeDate", sort=False)
    .head(1)
    .copy()
)
print(f"HS sleeve (same_wing delay15 thr0.53 first_hit): n={len(hs_hits)}")
print(
    f"  target EOD sleeve sum={hs_hits.eod_return_pct.sum():+.3f} "
    f"ppt={(hs_hits.eod_return_pct*M).mean():.3f} wr={(hs_hits.eod_return_pct>0).mean():.1%}"
)

# Candidates lack pe/ce/expiry for same_wing — they have wing_k only.
# Need to join from combine or rebuild from explore raw... check if we have strikes
# Looking at raw: no pe_strike on candidates. Must look up from same_wing path differently.
# The explore stored wing_k, pred, eod_return — strikes were in build but not all saved?
# reentry_candidates_raw has: wing_k but NOT pe_strike/ce_strike/ExpiryDate
# For hard stop we NEED strikes. Options:
# 1) Re-read from a join of features at signal_dt for that wing
# 2) Use target parquet at signal for that day
# For same_wing, wing matches first trade — get strikes from baseline trades_all on that day

base_by_day = taken.set_index("TradeDate")
hs_hits["pe_strike"] = hs_hits.TradeDate.map(
    lambda d: float(base_by_day.loc[d, "pe_strike"]) if d in base_by_day.index else np.nan
)
hs_hits["ce_strike"] = hs_hits.TradeDate.map(
    lambda d: float(base_by_day.loc[d, "ce_strike"]) if d in base_by_day.index else np.nan
)
hs_hits["ExpiryDate"] = hs_hits.TradeDate.map(
    lambda d: pd.Timestamp(base_by_day.loc[d, "ExpiryDate"]).normalize()
    if d in base_by_day.index
    else pd.NaT
)
# same_wing should use same strikes as first leg — yes
print(
    "HS strikes coverage",
    hs_hits.pe_strike.notna().mean(),
    "expiry",
    hs_hits.ExpiryDate.notna().mean(),
)

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT) / float(CAP) * 100.0


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes if pd.notna(s)}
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
    if not fp.exists() or not need:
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
    return {"pe": pe, "ce": ce, "credit": credit, "spot": sp if np.isfinite(sp) else sc}


def simulate_path(entry_dt, expiry, pe_strike, ce_strike, stop_before, stop_after):
    """Return (exit_reason, exit_dt, return_pct) under stop_before/after (None=off)."""
    day = pd.Timestamp(entry_dt).normalize()
    entry_q = fill_quote(day, entry_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return "no_quote", pd.NaT, float("nan")
    start = pd.Timestamp(entry_dt).floor("min")
    end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return "no_tape", pd.NaT, float("nan")
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return "no_legs", pd.NaT, float("nan")
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= start) & (minutes <= end)].sort_values()

    def limit_at(ts):
        if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
            return stop_before
        return stop_after

    if stop_before is not None or stop_after is not None:
        for m in minutes:
            lim = limit_at(m)
            if lim is None:
                continue
            for px_col in ("Option_Open", "Option_Close"):
                if px_col not in pe.columns or px_col not in ce.columns:
                    continue
                pe_px = float(pe.at[m, px_col])
                ce_px = float(ce.at[m, px_col])
                if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                    continue
                ret = capital_return(float(entry_q["credit"]), pe_px + ce_px)
                if np.isfinite(ret) and ret < float(lim):
                    return "stop_loss", pd.Timestamp(m), ret

    eod = end
    eod_q = fill_quote(day, eod, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return "hold_to_eod", eod, ret


# SL grids: (before, after) — None means no stop (EOD only)
# Include baseline -0.7/-0.8 and wider
SL_GRID = [
    (None, None),  # EOD only (tape-marked)
    (-0.7, -0.8),  # current first-leg
    (-1.0, -1.0),
    (-1.0, -1.2),
    (-1.2, -1.2),
    (-1.2, -1.5),
    (-1.5, -1.5),
    (-1.5, -2.0),
    (-2.0, -2.0),
    (-2.5, -2.5),
    (-3.0, -3.0),
]


def score_sleeve(rets: np.ndarray, years: np.ndarray) -> dict:
    rets = rets[np.isfinite(rets)]
    if len(rets) == 0:
        return {"n_re": 0}
    book = np.concatenate([base_rets, rets])
    # years aligned to finite — caller passes matching
    return {
        "n_re": int(len(rets)),
        "re_sum": float(rets.sum()),
        "re_ppt": float((rets * M).mean()),
        "re_wr": float((rets > 0).mean()),
        "add_n": int(len(book)),
        "add_ppt": float((book * M).mean()),
        "add_sum": float(book.sum()),
        "d_sum": float(book.sum()) - base_sum,
    }


def run_sleeve(name: str, df: pd.DataFrame, entry_col: str, ret_target_col: str | None):
    print(f"\n{'='*70}\nSLEEVE: {name}  n={len(df)}\n{'='*70}")
    rows = []
    detail_rows = []
    for stop_b, stop_a in SL_GRID:
        rets = []
        years = []
        n_stop = 0
        n_eod = 0
        n_fail = 0
        for _, r in df.iterrows():
            reason, edt, ret = simulate_path(
                r[entry_col],
                r["ExpiryDate"],
                r["pe_strike"],
                r["ce_strike"],
                stop_b,
                stop_a,
            )
            if not np.isfinite(ret):
                n_fail += 1
                # fall back to target eod if available for this SL=None case only
                if ret_target_col and stop_b is None and stop_a is None:
                    ret = float(r[ret_target_col])
                    reason = "target_eod"
                else:
                    continue
            rets.append(ret)
            years.append(int(pd.Timestamp(r["TradeDate"]).year))
            if reason == "stop_loss":
                n_stop += 1
            elif reason in ("hold_to_eod", "target_eod"):
                n_eod += 1
            if stop_b == -1.5 and stop_a == -1.5:  # sample detail once
                detail_rows.append(
                    {
                        "sleeve": name,
                        "TradeDate": r["TradeDate"],
                        "signal_dt": r[entry_col],
                        "target_eod": float(r[ret_target_col]) if ret_target_col else np.nan,
                        "sl_ret": ret,
                        "exit_reason": reason,
                        "exit_dt": edt,
                    }
                )
        rets_a = np.array(rets, dtype=float)
        years_a = np.array(years, dtype=int)
        book = np.concatenate([base_rets, rets_a]) if len(rets_a) else base_rets
        y26 = base_2026 + float(rets_a[years_a == 2026].sum()) if len(rets_a) else base_2026
        label = "EOD_only" if stop_b is None else f"SL_{stop_b}/{stop_a}"
        rows.append(
            {
                "sleeve": name,
                "sl_label": label,
                "stop_before": stop_b if stop_b is not None else np.nan,
                "stop_after": stop_a if stop_a is not None else np.nan,
                "n_re": len(rets_a),
                "n_stopped": n_stop,
                "n_eod": n_eod,
                "n_fail": n_fail,
                "re_sum": float(rets_a.sum()) if len(rets_a) else 0.0,
                "re_ppt": float((rets_a * M).mean()) if len(rets_a) else np.nan,
                "re_wr": float((rets_a > 0).mean()) if len(rets_a) else np.nan,
                "add_ppt": float((book * M).mean()),
                "add_sum": float(book.sum()),
                "add_2026": y26,
                "d_sum": float(book.sum()) - base_sum,
                "d_2026": y26 - base_2026,
            }
        )
    out = pd.DataFrame(rows)
    print(out.to_string(index=False))
    return out, pd.DataFrame(detail_rows)


# Target EOD for recovery sleeve = stored return_pct (from target)
# Also compute tape EOD for fair compare with SL paths
sum_rec, det_rec = run_sleeve(
    "recovery_thr057_firstle012",
    rec,
    "signal_dt",
    "return_pct",
)

# For HS: use eod_return_pct as target; also note tape EOD may differ slightly
# Rename for consistency
hs_hits = hs_hits.rename(columns={"eod_return_pct": "return_pct", "signal_dt": "signal_dt"})
sum_hs, det_hs = run_sleeve(
    "hardstop_samewing_delay15_thr053",
    hs_hits,
    "signal_dt",
    "return_pct",
)

all_sum = pd.concat([sum_rec, sum_hs], ignore_index=True)
all_sum.to_csv(OUT / "second_leg_wider_sl_sweep.csv", index=False)

# vs no-SL within each sleeve
print("\n=== Delta vs EOD_only within sleeve ===")
for sleeve, g in all_sum.groupby("sleeve"):
    base_row = g[g.sl_label == "EOD_only"].iloc[0]
    print(f"\n{sleeve}  (EOD add_ppt={base_row.add_ppt:.4f} sum={base_row.add_sum:.2f})")
    for _, r in g.iterrows():
        if r.sl_label == "EOD_only":
            continue
        print(
            f"  {r.sl_label:16s}  stopped={int(r.n_stopped):2d}/{int(r.n_re)}  "
            f"add_ppt={r.add_ppt:.4f} ({r.add_ppt-base_row.add_ppt:+.4f})  "
            f"d_sum={r.d_sum:+.2f} ({r.add_sum-base_row.add_sum:+.2f} vs EOD)  "
            f"re_ppt={r.re_ppt:.2f}  d2026={r.d_2026:+.3f}"
        )

print("\nWrote", OUT / "second_leg_wider_sl_sweep.csv")
