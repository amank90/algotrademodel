"""Explore take-profit on rec075+hs085 hardsl book (first and/or second leg).

Baseline COMBINED: ~643 legs, sum ~+108.3%, max DD ~-7.0%.
TP = capital-return % vs entry credit (same units as return_pct / hard SL).
Chronological with existing hard SL on second leg; first leg = early TP overlay
before the recorded exit (does not rewrite stop_pred / trend logic).

Does NOT modify notebooks.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
NIFTY = REPO / "data" / "features" / "v1" / "nifty"
RAW = REPO / "data" / "raw_data" / "nifty"
BT = REPO / "data" / "backtests" / "v1" / "nifty" / "strangle_reentry_1030_1330_rec075_hs085_m060_hardsl"
OUT = BT / "explore_tp"
OUT.mkdir(parents=True, exist_ok=True)

LOT, CAP = 65, 225000.0
SLIP_ENTRY = 0.005
SLIP_EXIT = 0.005
HARD_STOP_SWITCH_T = dt_time(10, 0)
STOP_BEFORE, STOP_AFTER = -0.7, -0.8
EOD_T = dt_time(15, 15)

# capital-return % take-profit grid (None = off / baseline)
TP_GRID = [None, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
SCOPES = ["second_only", "first_only", "both"]

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT) / float(CAP) * 100.0


def max_drawdown_pct(returns: pd.Series) -> float:
    r = pd.to_numeric(returns, errors="coerce").dropna()
    if r.empty:
        return float("nan")
    eq = r.cumsum()
    return float((eq - eq.cummax()).min())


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


def minute_frame(entry_dt, expiry, pe_strike, ce_strike, end_dt):
    day = pd.Timestamp(entry_dt).normalize()
    entry_q = fill_quote(day, entry_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return None, None
    start = pd.Timestamp(entry_dt).floor("min")
    end = pd.Timestamp(end_dt).floor("min")
    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return entry_q, None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return entry_q, None
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= start) & (minutes <= end)].sort_values()
    return entry_q, (pe, ce, minutes)


def hard_stop_limit(ts: pd.Timestamp):
    if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
        return STOP_BEFORE
    return STOP_AFTER


def sim_second(entry_dt, expiry, pe_strike, ce_strike, tp: float | None):
    """Second-leg: chronological SL / TP / EOD."""
    day = pd.Timestamp(entry_dt).normalize()
    eod = pd.Timestamp.combine(day.date(), EOD_T)
    entry_q, frame = minute_frame(entry_dt, expiry, pe_strike, ce_strike, eod)
    if entry_q is None or frame is None:
        return "no_path", pd.NaT, float("nan")
    pe, ce, minutes = frame
    for m in minutes:
        lim = hard_stop_limit(pd.Timestamp(m))
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in pe.columns or px_col not in ce.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            ret = capital_return(float(entry_q["credit"]), pe_px + ce_px)
            if not np.isfinite(ret):
                continue
            # chronological: check SL then TP on same quote (SL first = adverse priority)
            if lim is not None and ret < float(lim):
                return "stop_loss", pd.Timestamp(m), ret
            if tp is not None and ret >= float(tp):
                return "take_profit", pd.Timestamp(m), ret
    eod_q = fill_quote(day, eod, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return "hold_to_eod", eod, ret


def early_tp_overlay(entry_dt, expiry, pe_strike, ce_strike, orig_exit_dt, orig_ret, orig_reason, tp: float | None):
    """First-leg: if TP hits before recorded exit, take it; else keep original."""
    if tp is None:
        return str(orig_reason), pd.Timestamp(orig_exit_dt), float(orig_ret)
    end = pd.Timestamp(orig_exit_dt)
    entry_q, frame = minute_frame(entry_dt, expiry, pe_strike, ce_strike, end)
    if entry_q is None or frame is None:
        return str(orig_reason), end, float(orig_ret)
    pe, ce, minutes = frame
    for m in minutes:
        if pd.Timestamp(m) > end:
            break
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in pe.columns or px_col not in ce.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            ret = capital_return(float(entry_q["credit"]), pe_px + ce_px)
            if np.isfinite(ret) and ret >= float(tp):
                return "take_profit", pd.Timestamp(m), ret
    return str(orig_reason), end, float(orig_ret)


def summarize(book: pd.DataFrame) -> dict:
    t = book.dropna(subset=["return_pct"]).copy()
    t["TradeDate"] = pd.to_datetime(t["TradeDate"]).dt.normalize()
    t["exit_datetime"] = pd.to_datetime(t["exit_datetime"], errors="coerce")
    path = t.sort_values(["TradeDate", "exit_datetime"])
    by_y = path.groupby(path["TradeDate"].dt.year)["return_pct"].sum()
    return {
        "n": int(len(path)),
        "sum_ret": float(path["return_pct"].sum()),
        "winrate": float((path["return_pct"] > 0).mean()) if len(path) else np.nan,
        "max_dd": max_drawdown_pct(path["return_pct"]),
        "mean_ret": float(path["return_pct"].mean()) if len(path) else np.nan,
        "min_year_ret": float(by_y.min()) if len(by_y) else np.nan,
        "all_years_positive": bool((by_y > 0).all()) if len(by_y) else False,
        "n_tp": int((path["exit_reason"] == "take_profit").sum()),
        **{f"ret_{y}": float(by_y.get(y, 0.0)) for y in range(2022, 2027)},
    }


def main():
    t0 = perf_counter()
    primary = pd.read_csv(BT / "primary_trades_all.csv")
    primary = primary.loc[primary["return_pct"].notna()].copy()
    primary["TradeDate"] = pd.to_datetime(primary["TradeDate"]).dt.normalize()
    primary["entry_datetime"] = pd.to_datetime(primary["entry_datetime"])
    primary["exit_datetime"] = pd.to_datetime(primary["exit_datetime"])
    primary["ExpiryDate"] = pd.to_datetime(primary["ExpiryDate"]).dt.normalize()
    # match notebook M<=0.60 filter
    primary = primary.loc[pd.to_numeric(primary["move_vs_r5"], errors="coerce") <= 0.60].copy()
    print(f"primary taken M<=0.60: {len(primary)}", flush=True)

    re = pd.read_csv(BT / "reentries.csv")
    re["TradeDate"] = pd.to_datetime(re["TradeDate"]).dt.normalize()
    re["signal_dt"] = pd.to_datetime(re["signal_dt"])
    re["exit_datetime"] = pd.to_datetime(re["exit_datetime"])
    re["ExpiryDate"] = pd.to_datetime(re["ExpiryDate"]).dt.normalize()
    print(f"reentries: {len(re)}", flush=True)

    # Preload tapes for all days/strikes
    print("Preloading tapes...", flush=True)
    for _, r in primary.iterrows():
        day_option_tape(r["TradeDate"], [r["pe_strike"], r["ce_strike"]])
    for _, r in re.iterrows():
        day_option_tape(r["TradeDate"], [r["pe_strike"], r["ce_strike"]])
    print(f"cache days={len(_LEG_CACHE)} in {perf_counter()-t0:.1f}s", flush=True)

    # Cache first-leg overlays per TP and second-leg sims per TP
    first_by_tp: dict = {}
    second_by_tp: dict = {}

    for tp in TP_GRID:
        tag = "off" if tp is None else f"{tp:.2f}"
        print(f"Sim first+second TP={tag}...", flush=True)
        frows = []
        for r in primary.itertuples(index=False):
            reason, edt, ret = early_tp_overlay(
                r.entry_datetime,
                r.ExpiryDate,
                r.pe_strike,
                r.ce_strike,
                r.exit_datetime,
                r.return_pct,
                r.exit_reason,
                tp,
            )
            frows.append(
                {
                    "TradeDate": pd.Timestamp(r.TradeDate).normalize(),
                    "exit_datetime": edt,
                    "return_pct": ret,
                    "exit_reason": reason,
                    "leg": "first",
                    "sleeve": "baseline",
                }
            )
        first_by_tp[tp] = pd.DataFrame(frows)

        srows = []
        for r in re.itertuples(index=False):
            reason, edt, ret = sim_second(
                r.signal_dt, r.ExpiryDate, r.pe_strike, r.ce_strike, tp
            )
            srows.append(
                {
                    "TradeDate": pd.Timestamp(r.TradeDate).normalize(),
                    "exit_datetime": edt,
                    "return_pct": ret,
                    "exit_reason": reason,
                    "leg": "second",
                    "sleeve": getattr(r, "sleeve", "reentry"),
                }
            )
        second_by_tp[tp] = pd.DataFrame(srows)

    # baseline sanity (tp off both)
    base_book = pd.concat([first_by_tp[None], second_by_tp[None]], ignore_index=True)
    base = summarize(base_book)
    print(
        f"Baseline rebuild: n={base['n']} sum={base['sum_ret']:+.2f} dd={base['max_dd']:+.2f} "
        f"(saved COMBINED ~+108.26 / -7.03)",
        flush=True,
    )

    rows = []
    for scope in SCOPES:
        for tp in TP_GRID:
            if scope != "second_only" and tp is None:
                # first_only/both with tp off == baseline once; keep for second_only
                pass
            fdf = first_by_tp[None] if scope == "second_only" else first_by_tp[tp]
            sdf = second_by_tp[None] if scope == "first_only" else second_by_tp[tp]
            # when scope=first_only and tp=None, identical to baseline
            book = pd.concat([fdf, sdf], ignore_index=True)
            summ = summarize(book)
            rows.append(
                {
                    "scope": scope,
                    "tp_pct": "off" if tp is None else tp,
                    **summ,
                    "d_sum": summ["sum_ret"] - base["sum_ret"],
                    "d_dd": summ["max_dd"] - base["max_dd"],
                }
            )
            print(
                f"  {scope} tp={tp}: n={summ['n']} sum={summ['sum_ret']:+.2f} "
                f"dd={summ['max_dd']:+.2f} n_tp={summ['n_tp']} d_sum={summ['sum_ret']-base['sum_ret']:+.2f} "
                f"d_dd={summ['max_dd']-base['max_dd']:+.2f}",
                flush=True,
            )

    res = pd.DataFrame(rows)
    res.to_csv(OUT / "explore_tp_grid.csv", index=False)

    # filters: higher sum AND better (or equal) DD
    better = res.loc[(res["d_sum"] > 0.05) & (res["d_dd"] >= -0.05)].sort_values(
        ["d_dd", "d_sum"], ascending=[False, False]
    )
    # DD improved, sum not much worse
    dd_better = res.loc[(res["d_dd"] > 0.05) & (res["d_sum"] >= -2.0)].sort_values(
        ["d_sum", "d_dd"], ascending=[False, False]
    )
    # both improved
    both_up = res.loc[(res["d_sum"] > 0.05) & (res["d_dd"] > 0.05)].sort_values(
        ["d_sum", "d_dd"], ascending=[False, False]
    )
    # Pareto-ish: score = d_sum + 3*d_dd
    res["score"] = res["d_sum"] + 3.0 * res["d_dd"]
    top = res.sort_values("score", ascending=False).head(20)

    def fmt(df: pd.DataFrame) -> str:
        if df is None or df.empty:
            return "_none_"
        cols = [
            "scope",
            "tp_pct",
            "n",
            "n_tp",
            "sum_ret",
            "max_dd",
            "winrate",
            "min_year_ret",
            "d_sum",
            "d_dd",
            "ret_2022",
            "ret_2023",
            "ret_2024",
            "ret_2025",
            "ret_2026",
        ]
        cols = [c for c in cols if c in df.columns]
        return df[cols].round(4).to_csv(index=False)

    md = [
        "# Take-profit explore — rec075 + hs085 hardsl",
        "",
        (
            f"Baseline COMBINED rebuild: n={base['n']} sum={base['sum_ret']:+.2f}% "
            f"max_dd={base['max_dd']:+.2f}% winrate={base['winrate']:.1%} "
            f"minY={base['min_year_ret']:+.2f}%"
        ),
        "",
        "Hard SL stays −0.7/−0.8. TP is capital-return % (same units as `return_pct`).",
        "",
        "- **second_only**: reprice second leg with SL/TP/EOD; first leg unchanged",
        "- **first_only**: early TP overlay on first leg before recorded exit; second unchanged",
        "- **both**: both of the above",
        "",
        "## Both sum ↑ and DD ↑ (improved)",
        "",
        fmt(both_up.head(15)),
        "",
        "## Sum ↑ and DD not worse",
        "",
        fmt(better.head(15)),
        "",
        "## DD ↑ and sum within −2pp",
        "",
        fmt(dd_better.head(15)),
        "",
        "## Top score = Δsum + 3·Δdd",
        "",
        fmt(top),
        "",
        "## Full grid",
        "",
        fmt(res.sort_values(["scope", "tp_pct"])),
        "",
    ]
    (OUT / "explore_tp.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "explore_tp_best.json").write_text(
        json.dumps(
            {
                "baseline": base,
                "both_improved": both_up.head(10).to_dict(orient="records"),
                "sum_up_dd_ok": better.head(10).to_dict(orient="records"),
                "top_score": top.head(10).to_dict(orient="records"),
            },
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved {OUT/'explore_tp_grid.csv'}", flush=True)
    print(f"Saved {OUT/'explore_tp.md'}", flush=True)
    if len(both_up):
        b = both_up.iloc[0]
        print(
            f"BEST both-up: scope={b['scope']} tp={b['tp_pct']} "
            f"sum={b['sum_ret']:+.2f} dd={b['max_dd']:+.2f} "
            f"(d_sum={b['d_sum']:+.2f} d_dd={b['d_dd']:+.2f})",
            flush=True,
        )
    else:
        print("No config improved BOTH sum and DD.", flush=True)
        if len(better):
            b = better.iloc[0]
            print(
                f"Best sum↑ DD-ok: scope={b['scope']} tp={b['tp_pct']} "
                f"sum={b['sum_ret']:+.2f} dd={b['max_dd']:+.2f}",
                flush=True,
            )
    print(f"Done in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
