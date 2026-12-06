"""Offline thr x second-leg SL sweep for recovery_bestwing_thr057.

Does NOT modify the notebook. Maximizes points/trade (additive + reentry sleeve)
and reports per-year breakdowns.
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
EXPLORE = BT / "reentry_explore_1030_1330"
OUT_BT = BT / "reentry_1030_1330_recovery_bestwing_thr057"
TARGET = NIFTY / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
OUT = EXPLORE / "thr057_thr_sl_ppt_by_year"
OUT.mkdir(parents=True, exist_ok=True)

LOT, CAP = 65, 225000.0
M = CAP / (LOT * 100.0)
SLIP_ENTRY = 0.005
SLIP_EXIT = 0.005
HARD_STOP_SWITCH_T = dt_time(10, 0)
SESSION_EOD_T = dt_time(15, 15)
FIRST_RETURN_MAX = -0.12

THR_GRID = sorted(
    {
        round(x, 2)
        for x in list(np.arange(0.50, 0.91, 0.01)) + [0.57]  # include notebook thr
    }
)
# (before, after); None = hold to EOD (target eod return)
SL_GRID = [
    (None, None),
    (-0.5, -0.5),
    (-0.6, -0.6),
    (-0.7, -0.7),
    (-0.7, -0.8),
    (-0.8, -0.8),
    (-1.0, -1.0),
    (-1.0, -1.2),
    (-1.2, -1.2),
    (-1.5, -1.5),
    (-2.0, -2.0),
    (-2.5, -2.5),
    (-3.0, -3.0),
]

# ---- baseline book ----
base_tr = pd.read_csv(BT / "trades_all.csv")
taken = base_tr[base_tr.return_pct.notna()].copy()
taken["TradeDate"] = pd.to_datetime(taken.TradeDate).dt.normalize()
taken["year"] = taken.TradeDate.dt.year
base_rets = taken["return_pct"].astype(float).to_numpy()
base_years = taken["year"].to_numpy()
base_sum = float(base_rets.sum())
base_ppt = float((base_rets * M).mean())
base_by_year = (
    taken.groupby("year")["return_pct"]
    .agg(n="count", sum_ret="sum")
    .assign(ppt=lambda d: d["sum_ret"] / d["n"] * M)
)
print(f"base n={len(base_rets)} ppt={base_ppt:.4f} sum={base_sum:.4f}")
print(base_by_year.to_string())

# ---- recovery best_wing candidates -> one best bar per day (no thr) ----
cands = pd.read_csv(
    EXPLORE / "reentry_candidates_raw.csv",
    parse_dates=["TradeDate", "signal_dt", "exit_dt"],
)
pool = cands[
    (cands["mode"] == "best_wing")
    & (cands["exit_reason"] == "stop_pred")
    & (cands["first_return_pct"] <= FIRST_RETURN_MAX)
].copy()
day_best = (
    pool.sort_values(["TradeDate", "pred", "signal_dt"], ascending=[True, False, True])
    .groupby("TradeDate", sort=False)
    .head(1)
    .reset_index(drop=True)
)
day_best["year"] = day_best.TradeDate.dt.year
day_best["pred"] = pd.to_numeric(day_best.pred, errors="coerce")
day_best["eod_return_pct"] = pd.to_numeric(day_best.eod_return_pct, errors="coerce")
print(
    f"day_best candidates (first_ret<={FIRST_RETURN_MAX}): n={len(day_best)} "
    f"pred[{day_best.pred.min():.2f},{day_best.pred.max():.2f}]"
)

# validate thr=0.57 vs notebook
nb = pd.read_csv(OUT_BT / "reentries.csv", parse_dates=["TradeDate"])
chk = day_best.loc[day_best.pred >= 0.57]
assert len(chk) == len(nb), (len(chk), len(nb))
assert set(chk.TradeDate) == set(nb.TradeDate)
print(f"validated thr0.57 hits={len(chk)} vs notebook")

# ---- attach strikes from target (Datetime + wing_k) ----
need_days = set(day_best.TradeDate)
qset = sorted(
    {
        (int(pd.Timestamp(d).year), int((pd.Timestamp(d).month - 1) // 3 + 1))
        for d in need_days
    }
)
tgt_parts = []
for y, q in qset:
    fp = TARGET / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{y}_Q{q}_1m.parquet"
    if not fp.exists():
        print("missing target", fp.name)
        continue
    t = pd.read_parquet(
        fp,
        columns=[
            "Datetime",
            "TradeDate",
            "pe_strike",
            "ce_strike",
            "ExpiryDate",
            "wing_k",
            "eod_return_pct",
        ],
    )
    t["Datetime"] = pd.to_datetime(t["Datetime"])
    t["TradeDate"] = pd.to_datetime(t["TradeDate"]).dt.normalize()
    t = t.loc[t["TradeDate"].isin(need_days)].copy()
    if len(t):
        tgt_parts.append(t)
tgt = pd.concat(tgt_parts, ignore_index=True)
tgt["ExpiryDate"] = pd.to_datetime(tgt["ExpiryDate"]).dt.normalize()
tgt["wing_k"] = pd.to_numeric(tgt["wing_k"], errors="coerce")
print(f"target rows on candidate days: {len(tgt):,}")

merged = day_best.merge(
    tgt,
    left_on=["TradeDate", "signal_dt", "wing_k"],
    right_on=["TradeDate", "Datetime", "wing_k"],
    how="left",
    suffixes=("", "_tgt"),
)
# if multiple rows (rare), prefer matching eod_return
if merged.duplicated(["TradeDate"]).any():
    merged["_derr"] = (merged["eod_return_pct"] - merged["eod_return_pct_tgt"]).abs()
    merged = (
        merged.sort_values(["TradeDate", "_derr"])
        .groupby("TradeDate", sort=False)
        .head(1)
        .drop(columns=["_derr"])
    )
miss = merged["pe_strike"].isna().sum()
print(f"strike coverage: {len(merged)-miss}/{len(merged)} missing={miss}")
if miss:
    # fallback: match on Datetime + nearest eod_return
    still = merged.loc[merged.pe_strike.isna(), ["TradeDate", "signal_dt", "eod_return_pct"]].copy()
    fix_rows = []
    for _, r in still.iterrows():
        sub = tgt.loc[tgt["Datetime"] == r["signal_dt"]]
        if sub.empty:
            continue
        sub = sub.assign(derr=(sub["eod_return_pct"] - float(r["eod_return_pct"])).abs())
        best = sub.sort_values("derr").iloc[0]
        fix_rows.append(
            {
                "TradeDate": r["TradeDate"],
                "pe_strike": float(best["pe_strike"]),
                "ce_strike": float(best["ce_strike"]),
                "ExpiryDate": best["ExpiryDate"],
            }
        )
    if fix_rows:
        fix = pd.DataFrame(fix_rows).set_index("TradeDate")
        for col in ["pe_strike", "ce_strike", "ExpiryDate"]:
            merged.loc[merged.pe_strike.isna(), col] = merged.loc[
                merged.pe_strike.isna(), "TradeDate"
            ].map(fix[col])
    miss2 = merged["pe_strike"].isna().sum()
    print(f"after fallback missing={miss2}")

day_best = merged[
    [
        "TradeDate",
        "year",
        "signal_dt",
        "wing_k",
        "pred",
        "eod_return_pct",
        "first_return_pct",
        "pe_strike",
        "ce_strike",
        "ExpiryDate",
    ]
].copy()
day_best = day_best.dropna(subset=["pe_strike", "ce_strike", "ExpiryDate"]).reset_index(drop=True)
day_best["ExpiryDate"] = pd.to_datetime(day_best["ExpiryDate"]).dt.normalize()
print(f"usable day_best n={len(day_best)}")

# ---- tape / path sim (reuse logic from wider_sl explore) ----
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

    eod_q = fill_quote(day, end, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return "hold_to_eod", end, ret


# Precompute returns for every day_best x SL (reuse cache if present)
path_cache = OUT / "day_best_path_returns.csv"
if path_cache.exists():
    paths = pd.read_csv(path_cache, parse_dates=["TradeDate"])
    print(f"loaded path cache: {len(paths)} rows from {path_cache.name}")
else:
    print("simulating paths...")
    path_rows = []
    for i, r in day_best.iterrows():
        for stop_b, stop_a in SL_GRID:
            if stop_b is None and stop_a is None:
                reason, edt, ret = "target_eod", pd.NaT, float(r["eod_return_pct"])
            else:
                reason, edt, ret = simulate_path(
                    r["signal_dt"],
                    r["ExpiryDate"],
                    r["pe_strike"],
                    r["ce_strike"],
                    stop_b,
                    stop_a,
                )
                if not np.isfinite(ret):
                    # fall back to target eod if tape fails
                    reason, edt, ret = "target_eod_fallback", pd.NaT, float(r["eod_return_pct"])
            sl_label = "EOD" if stop_b is None else f"SL_{stop_b}/{stop_a}"
            path_rows.append(
                {
                    "TradeDate": r["TradeDate"],
                    "year": int(r["year"]),
                    "pred": float(r["pred"]),
                    "sl_label": sl_label,
                    "stop_before": stop_b if stop_b is not None else np.nan,
                    "stop_after": stop_a if stop_a is not None else np.nan,
                    "exit_reason": reason,
                    "return_pct": float(ret),
                }
            )
        if (i + 1) % 10 == 0 or (i + 1) == len(day_best):
            print(f"  simulated {i+1}/{len(day_best)}")

    paths = pd.DataFrame(path_rows)
    paths.to_csv(path_cache, index=False)
    print("path rows", len(paths))

# ---- thr x SL sweep ----
years = sorted(taken["year"].unique())
rows = []
by_year_rows = []

for thr in THR_GRID:
    for stop_b, stop_a in SL_GRID:
        sl_label = "EOD" if stop_b is None else f"SL_{stop_b}/{stop_a}"
        sub = paths.loc[(paths["pred"] + 1e-12 >= thr) & (paths["sl_label"] == sl_label)].copy()
        re_rets = sub["return_pct"].to_numpy(dtype=float)
        re_years = sub["year"].to_numpy(dtype=int)
        n_re = len(re_rets)
        n_stop = int((sub["exit_reason"] == "stop_loss").sum()) if n_re else 0
        book = np.concatenate([base_rets, re_rets]) if n_re else base_rets
        book_years = np.concatenate([base_years, re_years]) if n_re else base_years
        add_ppt = float((book * M).mean())
        add_sum = float(book.sum())
        re_ppt = float((re_rets * M).mean()) if n_re else float("nan")
        re_sum = float(re_rets.sum()) if n_re else 0.0
        re_wr = float((re_rets > 0).mean()) if n_re else float("nan")
        rows.append(
            {
                "thr": thr,
                "sl_label": sl_label,
                "stop_before": stop_b if stop_b is not None else np.nan,
                "stop_after": stop_a if stop_a is not None else np.nan,
                "n_re": n_re,
                "n_stopped": n_stop,
                "re_ppt": re_ppt,
                "re_sum": re_sum,
                "re_wr": re_wr,
                "add_n": int(len(book)),
                "add_ppt": add_ppt,
                "add_sum": add_sum,
                "d_sum": add_sum - base_sum,
                "d_ppt": add_ppt - base_ppt,
            }
        )
        for y in years:
            mask = book_years == y
            br = book[mask]
            rr = re_rets[re_years == y] if n_re else np.array([])
            by_year_rows.append(
                {
                    "thr": thr,
                    "sl_label": sl_label,
                    "year": int(y),
                    "n_re": int(len(rr)),
                    "re_ppt": float((rr * M).mean()) if len(rr) else float("nan"),
                    "re_sum": float(rr.sum()) if len(rr) else 0.0,
                    "add_n": int(len(br)),
                    "add_ppt": float((br * M).mean()) if len(br) else float("nan"),
                    "add_sum": float(br.sum()) if len(br) else 0.0,
                    "base_ppt": float(base_by_year.loc[y, "ppt"]) if y in base_by_year.index else float("nan"),
                    "base_sum": float(base_by_year.loc[y, "sum_ret"]) if y in base_by_year.index else 0.0,
                }
            )

sweep = pd.DataFrame(rows)
by_year = pd.DataFrame(by_year_rows)
sweep.to_csv(OUT / "thr_sl_sweep.csv", index=False)
by_year.to_csv(OUT / "thr_sl_by_year.csv", index=False)

# ---- report: baseline notebook config ----
ref = sweep[np.isclose(sweep.thr, 0.57) & (sweep.sl_label == "EOD")].iloc[0]
print("\n=== REF notebook thr0.57 EOD ===")
print(
    f"n_re={int(ref.n_re)} re_ppt={ref.re_ppt:.2f} add_ppt={ref.add_ppt:.4f} "
    f"d_sum={ref.d_sum:+.2f}"
)

# Best overall by additive ppt (min trades ok, require n_re>=5)
ok = sweep[sweep.n_re >= 5].copy()
print("\n=== TOP 15 by add_ppt (n_re>=5) ===")
top_add = ok.sort_values(["add_ppt", "d_sum"], ascending=False).head(15)
print(
    top_add[
        ["thr", "sl_label", "n_re", "n_stopped", "re_ppt", "re_wr", "add_ppt", "add_sum", "d_sum"]
    ].to_string(index=False)
)

print("\n=== TOP 15 by reentry sleeve ppt (n_re>=5) ===")
top_re = ok.sort_values(["re_ppt", "re_sum"], ascending=False).head(15)
print(
    top_re[
        ["thr", "sl_label", "n_re", "n_stopped", "re_ppt", "re_wr", "add_ppt", "add_sum", "d_sum"]
    ].to_string(index=False)
)

# Best per year by add_ppt and by re_ppt
print("\n=== BEST thr x SL per YEAR (maximize add_ppt, n_re_year>=2) ===")
best_year_add = []
for y, g in by_year.groupby("year"):
    gg = g[g.n_re >= 2].copy()
    if gg.empty:
        gg = g.copy()
    best = gg.sort_values(["add_ppt", "add_sum"], ascending=False).iloc[0]
    best_year_add.append(best)
    print(
        f"  {int(y)}: thr={best.thr:.2f} {best.sl_label:16s} "
        f"n_re={int(best.n_re):2d} add_ppt={best.add_ppt:.3f} "
        f"(base={best.base_ppt:.3f}) re_ppt={best.re_ppt:.2f} add_sum={best.add_sum:.2f}"
    )
pd.DataFrame(best_year_add).to_csv(OUT / "best_per_year_add_ppt.csv", index=False)

print("\n=== BEST thr x SL per YEAR (maximize reentry sleeve ppt, n_re_year>=2) ===")
best_year_re = []
for y, g in by_year.groupby("year"):
    gg = g[g.n_re >= 2].copy()
    if gg.empty:
        gg = g[g.n_re >= 1].copy()
    if gg.empty:
        continue
    best = gg.sort_values(["re_ppt", "re_sum"], ascending=False).iloc[0]
    best_year_re.append(best)
    print(
        f"  {int(y)}: thr={best.thr:.2f} {best.sl_label:16s} "
        f"n_re={int(best.n_re):2d} re_ppt={best.re_ppt:.2f} re_sum={best.re_sum:.2f} "
        f"add_ppt={best.add_ppt:.3f}"
    )
pd.DataFrame(best_year_re).to_csv(OUT / "best_per_year_re_ppt.csv", index=False)

# Single global config: max add_ppt, show by year
best_global = ok.sort_values(["add_ppt", "d_sum"], ascending=False).iloc[0]
print(
    f"\n=== GLOBAL BEST add_ppt: thr={best_global.thr:.2f} {best_global.sl_label} "
    f"n_re={int(best_global.n_re)} add_ppt={best_global.add_ppt:.4f} ==="
)
gby = by_year[
    np.isclose(by_year.thr, best_global.thr) & (by_year.sl_label == best_global.sl_label)
].sort_values("year")
print(gby[["year", "n_re", "re_ppt", "re_sum", "add_n", "add_ppt", "add_sum", "base_ppt"]].to_string(index=False))

# Also show notebook ref by year vs a few strong thr-only EOD configs
print("\n=== EOD-only thr ladder (no SL) ===")
eod = sweep[sweep.sl_label == "EOD"].sort_values("thr")
print(
    eod[["thr", "n_re", "re_ppt", "re_wr", "add_ppt", "add_sum", "d_sum"]].to_string(index=False)
)

# For each year, show top-3 EOD thr and top-3 with any SL
print("\n=== Per year TOP-3 configs by add_ppt (n_re>=1) ===")
for y, g in by_year.groupby("year"):
    gg = g[g.n_re >= 1].sort_values(["add_ppt", "add_sum"], ascending=False).head(3)
    print(f"\n-- {int(y)} --")
    print(gg[["thr", "sl_label", "n_re", "re_ppt", "add_ppt", "add_sum"]].to_string(index=False))

print("\nWrote", OUT)
