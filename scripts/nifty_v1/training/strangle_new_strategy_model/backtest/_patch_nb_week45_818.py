"""Patch backtest_strangle_month_adaptive_5m_sl.ipynb to leak-safe week45 81.8 lock."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).resolve().parent / "backtest_strangle_month_adaptive_5m_sl.ipynb"

CELL0 = """# Strangle — leak-safe week45 thr + path + 5m hard SL (−4.0)

Locked stack (no month-map peek / no per-wing thr hack):

| Item | Value |
|------|--------|
| Entry | `p120`, wings **1–4** only, S/R session+roll15, `sr_mins_15 ≤ 5` |
| Entry thr | **leak-safe week lb45d**: `thr=clip(0.72 + 0.55·(raw−0.72), 0.75, 0.90)` |
| Path exit | `p_path < 0.45` |
| Hard SL | **5m** capital return **< −4.0** |
| Reentry | max 2 / day, cooldown 15 min |

**Expected (ALL):** sum_ret ≈ **81.8**, unseen ≈ **21.8**, MDD ≈ **−6.35%**, ppt ≈ **8.61**, n≈**329**, ~**6** SL exits.

> Older month-adaptive map (~92 ALL) is **not** leak-safe (TUNE month fit uses same-calendar-month future). Prefer this week45 lock.
"""

CELL2 = """## Config (locked — leak-safe week45)
"""

CELL3 = """TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0

# Entry thr: leak-safe week lookback 45d (raw fit), then shrink/floor
# thr = clip(THR_BASE + THR_SHRINK_A * (thr_raw_week45 - THR_BASE), THR_FLOOR, THR_HI)
THR_BASE = 0.72
THR_SHRINK_A = 0.55
THR_FLOOR = 0.75
THR_HI = 0.90

THR_PATH = 0.45
SL_5M = -4.0  # hard stop on 5m capital return %
MAX_N, CD_MIN = 2, 15
WINGS_ALLOW = {1, 2, 3, 4}  # skip wing 0 and deep OTM 5+
MAX_SR_MINS_15 = 5.0
PREFER_LOWER_WING = True
BLOCK_SESS_BREAK = True
BLOCK_ROLL15_BREAK = True

UNSEEN_YM = {
    (2022, 2), (2022, 8),
    (2023, 3), (2023, 9),
    (2024, 4), (2024, 10),
    (2025, 5), (2025, 11),
    (2026, 9), (2026, 10), (2026, 11),
}

ENR_DIR = (
    REPO / "data" / "backtests" / "v1" / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
    / "scored_book_trend"
)
OUT_DIR = (
    REPO / "data" / "backtests" / "v1" / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_month_adaptive_5m_sl"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

THR_PARQUET = OUT_DIR / "thr_week45_trend_to80_best.parquet"
THR_RAW_FALLBACK = OUT_DIR / "thr_week_lb45d_shrink_floor075.parquet"
MTM_CACHE = OUT_DIR / "mtm_5m_cache_3model.pkl"

print("thr rule: clip(%.2f + %.2f*(raw-%.2f), floor=%.2f, hi=%.2f)" % (
    THR_BASE, THR_SHRINK_A, THR_BASE, THR_FLOOR, THR_HI
))
print("wings", sorted(WINGS_ALLOW), "| sr_mins<=", MAX_SR_MINS_15)
print("SL_5M", SL_5M, "| thr_path", THR_PATH)
print("ENR", ENR_DIR)
print("OUT", OUT_DIR)
"""

# Keep helpers mostly; replace applied_thr + simulate entry filters + SL via mtm when available
# We'll replace the whole cell 5 with an updated version built from reading prior + patches.

CELL5 = r'''def ppt(ov: dict) -> float:
    n, s = ov["n_trades"], ov["sum_ret"]
    return abs(s) / 100 * CAP / (LOT * n) if n else float("nan")


def ppt_from_sum_n(sum_ret: float, n: int) -> float:
    return abs(float(sum_ret)) / 100.0 * CAP / (LOT * n) if n else float("nan")


def year_sums(tr: pd.DataFrame) -> dict[int, float]:
    if tr is None or tr.empty:
        return {}
    t = tr.copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    return {int(y): float(s) for y, s in t.groupby("year")["ret"].sum().items()}


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def mdd_pct_by_year(tr: pd.DataFrame) -> dict[int, float]:
    """Max drawdown within each calendar year (equity reset at year start)."""
    if tr is None or tr.empty:
        return {}
    out: dict[int, float] = {}
    t = tr.copy()
    t["year"] = t["year"].astype(int) if "year" in t.columns else pd.to_datetime(t["TradeDate"]).dt.year
    for y, g in t.groupby("year", sort=True):
        out[int(y)] = mdd_pct(g)
    return out


def unseen_months_by_year() -> dict[int, list[int]]:
    by_y: dict[int, list[int]] = {}
    for y, m in sorted(UNSEEN_YM):
        by_y.setdefault(int(y), []).append(int(m))
    return by_y


def _n_calendar_days(df: pd.DataFrame) -> float:
    if df is None or df.empty or "TradeDate" not in df.columns:
        return 0.0
    return float(pd.to_datetime(df["TradeDate"]).dt.normalize().nunique())


def trade_rate_stats(
    tr: pd.DataFrame, universe: pd.DataFrame | None = None
) -> dict[str, float]:
    """trade_rate = n_trades / calendar trading days in universe (entries span)."""
    if tr is None or tr.empty:
        return {"n_days": 0.0, "trade_rate": float("nan"), "trades_per_day": float("nan")}
    n = float(len(tr))
    cal = universe if universe is not None and len(universe) else tr
    n_days = _n_calendar_days(cal)
    tpd = n / n_days if n_days else float("nan")
    return {"n_days": n_days, "trade_rate": tpd, "trades_per_day": tpd}


def yearly_table(
    tr: pd.DataFrame, universe: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Per-year stats: sum_ret, ppt, MDD, trade_rate, unseen months."""
    if tr is None or tr.empty:
        return pd.DataFrame()
    base = B.summarize_by_year(tr)
    mdd_y = mdd_pct_by_year(tr)
    unseen_y = unseen_months_by_year()
    cal = universe if universe is not None and len(universe) else tr
    c = cal.copy()
    c["_td"] = pd.to_datetime(c["TradeDate"]).dt.normalize()
    days_by_y = c.groupby(c["_td"].dt.year)["_td"].nunique().to_dict()
    rows = []
    for _, r in base.iterrows():
        y = int(r["year"])
        n = int(r["n_trades"])
        s = float(r["sum_ret"])
        n_days = int(days_by_y.get(y, 0))
        months = unseen_y.get(y, [])
        rows.append(
            {
                "year": y,
                "n_trades": n,
                "n_days": n_days,
                "trade_rate": (n / n_days) if n_days else float("nan"),
                "winrate": float(r["winrate"]),
                "mean_ret": float(r["mean_ret"]),
                "sum_ret": s,
                "ppt": ppt_from_sum_n(s, n),
                "mdd_pct": mdd_y.get(y, float("nan")),
                "unseen_months": ",".join(f"{m:02d}" for m in months) if months else "",
                "n_unseen_months": len(months),
            }
        )
    return pd.DataFrame(rows)


def build_thr_series(entries: pd.DataFrame) -> pd.Series:
    """Leak-safe week45 thr per row (by trade_id)."""
    if THR_PARQUET.exists():
        tdf = pd.read_parquet(THR_PARQUET)
        s = entries["trade_id"].map(tdf.set_index("trade_id")["thr_applied"]).astype(float)
        s.index = entries.index
        print("Loaded thr from", THR_PARQUET.name, "coverage", float(s.notna().mean()))
        return s
    # fallback: raw week45 + shrink/floor formula
    src = THR_RAW_FALLBACK
    tdf = pd.read_parquet(src)
    raw = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)
    thr = np.clip(THR_BASE + THR_SHRINK_A * (raw.to_numpy() - THR_BASE), THR_FLOOR, THR_HI)
    s = pd.Series(thr, index=entries.index, dtype=float)
    print("Built thr from", src.name, "via shrink/floor formula")
    return s


def sl_hit_from_mtm(series, sl_limit, until):
    """Use cached 5m MTM marks: list of (datetime, return_pct)."""
    if sl_limit is None or not series:
        return None
    until = pd.Timestamp(until)
    for ts, ret in series:
        ts = pd.Timestamp(ts)
        if ts > until:
            break
        if np.isfinite(ret) and float(ret) < float(sl_limit):
            return {
                "exit_datetime": ts,
                "return_pct": float(ret),
                "exit_reason": "stop_loss_5m",
            }
    return None


def five_min_sl_scan(entry_dt, expiry, pe_strike, ce_strike, sl_limit, until):
    """Walk 5m option closes; exit when capital return % < sl_limit. (fallback if no MTM cache)"""
    if sl_limit is None:
        return None
    day = pd.Timestamp(entry_dt).normalize()
    entry_dt = pd.Timestamp(entry_dt)
    until = pd.Timestamp(until)
    tape = S1.day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None

    pe["t5"] = pe["Datetime"].dt.floor("5min")
    ce["t5"] = ce["Datetime"].dt.floor("5min")
    pe = pe.drop_duplicates("t5", keep="last").set_index("t5")
    ce = ce.drop_duplicates("t5", keep="last").set_index("t5")
    ent_m = entry_dt.floor("5min")

    if ent_m not in pe.index or ent_m not in ce.index:
        return None

    entry_credit = float(pe.at[ent_m, "Option_Close"]) + float(ce.at[ent_m, "Option_Close"])
    if not np.isfinite(entry_credit):
        return None
    times = pe.index.intersection(ce.index)
    times = times[(times >= ent_m) & (times <= until.floor("5min"))].sort_values()
    for m in times:
        if m == ent_m:
            continue
        ret = S1.capital_return(
            entry_credit,
            float(pe.at[m, "Option_Close"]) + float(ce.at[m, "Option_Close"]),
        )
        if np.isfinite(ret) and ret < float(sl_limit):
            return {
                "exit_datetime": pd.Timestamp(m),
                "return_pct": float(ret),
                "exit_reason": "stop_loss_5m",
            }
    return None


def simulate(
    entries_in: pd.DataFrame,
    pack: dict,
    thr: pd.Series,
    mtm: dict | None = None,
    sl_5m=SL_5M,
    max_n=MAX_N,
    cd=CD_MIN,
) -> pd.DataFrame:
    e = entries_in.copy()
    e = e.loc[e["wing_k"].astype(int).isin(WINGS_ALLOW)].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy(dtype=float) >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        block_sess_break=BLOCK_SESS_BREAK,
        block_roll15_break=BLOCK_ROLL15_BREAK,
        max_sr_mins_15=MAX_SR_MINS_15,
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    if PREFER_LOWER_WING:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "wing_k", "score_use"],
            ascending=[True, True, True, False],
        )
    else:
        e = e.sort_values(
            ["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False]
        )
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(cd))
    trades: list[dict] = []
    n_tot = 0
    for _, gday in e.groupby("TradeDate", sort=True):
        if PREFER_LOWER_WING:
            gday = gday.sort_values(
                ["entry_datetime", "wing_k", "score_use"], ascending=[True, True, False]
            )
        else:
            gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            n_tot += 1
            tid = int(row["trade_id"])
            st = pack.get(tid)
            if st is None:
                path_ex = {
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=180),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            else:
                ex = B._simulate_path_exit_pack(
                    st,
                    thr_path=float(THR_PATH),
                    stop_loss=None,
                    path_eff_exit_max=None,
                    sr_break_exit=False,
                )
                path_ex = {
                    "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                    "return_pct": float(ex["return_pct"]),
                    "exit_reason": str(ex["exit_reason"]),
                }
            if mtm is not None:
                sl_hit = sl_hit_from_mtm(mtm.get(tid, []), sl_5m, path_ex["exit_datetime"])
            else:
                sl_hit = five_min_sl_scan(
                    entry_ts,
                    row["ExpiryDate"],
                    row["pe_strike"],
                    row["ce_strike"],
                    sl_5m,
                    until=path_ex["exit_datetime"],
                )
            if sl_hit is not None and pd.Timestamp(sl_hit["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl_hit["exit_datetime"])
                ret = float(sl_hit["return_pct"])
                reason = "stop_loss_5m"
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "trade_id": tid,
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": entry_ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "entry_i": n_taken,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                    "pe_strike": float(row["pe_strike"]),
                    "ce_strike": float(row["ce_strike"]),
                }
            )
            if n_tot % 50 == 0:
                print(f"  ...trades {n_tot}", flush=True)
            if n_taken >= int(max_n):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def report(name: str, tr: pd.DataFrame, universe: pd.DataFrame | None = None):
    ov = B.summarize_overall(tr)
    ov["ppt"] = ppt(ov)
    trs = trade_rate_stats(tr, universe=universe)
    ov["n_days"] = trs["n_days"]
    ov["trade_rate"] = trs["trade_rate"]
    print(
        f"\n=== {name} === sum_ret={ov['sum_ret']:.2f} ppt={ov['ppt']:.2f} "
        f"n={ov['n_trades']:.0f} days={ov['n_days']:.0f} trade_rate={ov['trade_rate']:.2f}/day "
        f"MDD={mdd_pct(tr):.2f}%"
    )
    ytab = yearly_table(tr, universe=universe)
    if len(ytab):
        display(
            ytab.round(
                {
                    "trade_rate": 2,
                    "winrate": 3,
                    "mean_ret": 4,
                    "sum_ret": 2,
                    "ppt": 2,
                    "mdd_pct": 2,
                }
            )
        )
    else:
        display(ytab)
    if len(tr):
        print("exits:", tr["exit_reason"].value_counts().to_dict())
    return ov
'''

CELL6 = """## Load scored book + week45 thr + simulate
"""

CELL7 = """import pickle

entries = pd.read_parquet(ENR_DIR / "scored_entries_trend.parquet")
steps = pd.read_parquet(ENR_DIR / "scored_path_steps_trend.parquet")
pack = B._build_step_pack(steps)
thr = build_thr_series(entries)

if MTM_CACHE.exists():
    mtm = pickle.loads(MTM_CACHE.read_bytes())
    print("Loaded MTM cache", MTM_CACHE.name, "n=", len(mtm))
else:
    mtm = None
    print("WARNING: no MTM cache — falling back to live 5m tape SL (slow)")

ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
unseen_mask = np.array([k in UNSEEN_YM for k in ym])
tune_mask = ~unseen_mask

print("entries", len(entries), "path steps", len(steps))
print("unseen months", sorted(UNSEEN_YM))
print("thr describe:\\n", thr.describe())

print("\\nRunning ALL...")
tr_all = simulate(entries, pack, thr=thr, mtm=mtm)
print("Running UNSEEN...")
tr_unseen = simulate(entries.loc[unseen_mask], pack, thr=thr.loc[unseen_mask], mtm=mtm)
print("Running TUNE...")
tr_tune = simulate(entries.loc[tune_mask], pack, thr=thr.loc[tune_mask], mtm=mtm)
"""

CELL9 = """ov_all = report("ALL", tr_all, universe=entries)
ov_u = report("UNSEEN", tr_unseen, universe=entries.loc[unseen_mask])
ov_t = report("TUNE", tr_tune, universe=entries.loc[tune_mask])

yearly_all = yearly_table(tr_all, universe=entries)
yearly_unseen = yearly_table(tr_unseen, universe=entries.loc[unseen_mask])

print("\\n--- Yearly ALL (ppt / MDD / trade_rate / unseen months) ---")
display(
    yearly_all.round(
        {"trade_rate": 2, "winrate": 3, "mean_ret": 4, "sum_ret": 2, "ppt": 2, "mdd_pct": 2}
    )
)
print("Unseen months by year:", unseen_months_by_year())
print("--- Yearly UNSEEN ---")
display(
    yearly_unseen.round(
        {"trade_rate": 2, "winrate": 3, "mean_ret": 4, "sum_ret": 2, "ppt": 2, "mdd_pct": 2}
    )
)

print("\\nReference lock: ALL≈81.8 unseen≈21.8 MDD≈-6.35% ppt≈8.61 n≈329 n_sl≈6")
n_sl = int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0
print(
    f"Got: ALL={ov_all['sum_ret']:.2f} unseen={ov_u['sum_ret']:.2f} "
    f"y2026={year_sums(tr_all).get(2026, float('nan')):.2f} "
    f"MDD={mdd_pct(tr_all):.2f}% n_sl={n_sl} "
    f"trade_rate={ov_all.get('trade_rate', float('nan')):.2f}/day ppt={ov_all['ppt']:.2f}"
)
"""

CELL13 = """params = {
    "tag": "b072_a055_w1234_sr5",
    "leak_safe": True,
    "thr_mode": "week_lb45d_shrink_floor",
    "thr_base": THR_BASE,
    "thr_shrink_a": THR_SHRINK_A,
    "thr_floor": THR_FLOOR,
    "thr_hi": THR_HI,
    "thr_rule": "week lb45d raw; thr=clip(0.72+0.55*(raw-0.72), floor=0.75, hi=0.90); flat across wings",
    "wings_allow": sorted(WINGS_ALLOW),
    "max_sr_mins_15": MAX_SR_MINS_15,
    "prefer_lower_wing": PREFER_LOWER_WING,
    "thr_path": THR_PATH,
    "sl_5m": SL_5M,
    "path_stop_loss": None,
    "block_sess_break": BLOCK_SESS_BREAK,
    "block_roll15_break": BLOCK_ROLL15_BREAK,
    "max_n": MAX_N,
    "cd": CD_MIN,
    "unseen_months": [list(x) for x in sorted(UNSEEN_YM)],
    "unseen_months_by_year": {str(k): v for k, v in unseen_months_by_year().items()},
    "all_sum": float(ov_all["sum_ret"]),
    "all_ppt": float(ov_all["ppt"]),
    "all_n_trades": float(ov_all["n_trades"]),
    "all_n_days": float(ov_all.get("n_days", float("nan"))),
    "all_trade_rate": float(ov_all.get("trade_rate", float("nan"))),
    "unseen_sum": float(ov_u["sum_ret"]),
    "unseen_trade_rate": float(ov_u.get("trade_rate", float("nan"))),
    "mdd_all_pct": float(mdd_pct(tr_all)),
    "n_sl_5m": int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0,
    "yearly_all": {str(k): v for k, v in year_sums(tr_all).items()},
    "yearly_unseen": {str(k): v for k, v in year_sums(tr_unseen).items()},
    "yearly_all_detail": yearly_all.to_dict(orient="records"),
    "yearly_unseen_detail": yearly_unseen.to_dict(orient="records"),
    "note": "Leak-safe week45 thr + wings 1-4 + sr_mins<=5 + path 0.45 + 5m SL -4.0 (ALL≈81.8)",
}
(OUT_DIR / "best_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
yearly_all.to_csv(OUT_DIR / "yearly_all.csv", index=False)
yearly_unseen.to_csv(OUT_DIR / "yearly_unseen.csv", index=False)
tr_all.to_csv(OUT_DIR / "trades_all.csv", index=False)
tr_unseen.to_csv(OUT_DIR / "trades_unseen.csv", index=False)
tr_tune.to_csv(OUT_DIR / "trades_tune.csv", index=False)
print("Wrote", OUT_DIR)
display(
    yearly_all.round(
        {"trade_rate": 2, "winrate": 3, "mean_ret": 4, "sum_ret": 2, "ppt": 2, "mdd_pct": 2}
    )
)
display(params)
"""


def set_src(cell, text: str) -> None:
    # notebook source is list of lines ending with \n except possibly last
    if not text.endswith("\n"):
        text = text + "\n"
    lines = text.splitlines(keepends=True)
    cell["source"] = lines
    # clear outputs for code cells so stale month-adaptive numbers don't confuse
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    set_src(nb["cells"][0], CELL0)
    set_src(nb["cells"][2], CELL2)
    set_src(nb["cells"][3], CELL3)
    set_src(nb["cells"][5], CELL5)
    set_src(nb["cells"][6], CELL6)
    set_src(nb["cells"][7], CELL7)
    set_src(nb["cells"][9], CELL9)
    set_src(nb["cells"][13], CELL13)
    NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Patched", NB)


if __name__ == "__main__":
    main()
