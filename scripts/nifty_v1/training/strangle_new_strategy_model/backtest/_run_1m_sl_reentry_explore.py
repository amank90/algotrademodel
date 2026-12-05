"""1-minute hard SL (raw/processed option tape) + reentry after SL on top of ppt-unseen knobs.

Goal: raise ALL sum above ~59.7 without cutting UNSEEN below baseline (~11.4).
"""
from __future__ import annotations

import json
import sys
from datetime import time as dt_time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "training"))

import backtest_strangle_fwd_path_lib as B

REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
NIFTY_DIR = REPO / "data" / "features" / "v1" / "nifty"
RAW_OPTION_DIR = REPO / "data" / "raw_data" / "nifty"

ENRICHED_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
    / "scored_book_trend"
)
BASE_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_ppt_unseen"
)
OUT_DIR = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_1m_sl"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIP_ENTRY = 0.005
SLIP_EXIT = 0.005
SESSION_EOD = dt_time(15, 15)

# baseline knobs from ppt_unseen CHOSEN
BASE = {
    "thr_entry": 0.75,
    "thr_path": 0.55,
    "block_sess_break": True,
    "block_roll15_break": True,
    "path_eff_exit_max": 0.40,
}
BASELINE_UNSEEN = 11.388  # keep unseen >= this (small tolerance)
UNSEEN_FLOOR = BASELINE_UNSEEN - 0.25

PER_YEAR_UNSEEN = {2022: (2, 8), 2023: (3, 9), 2024: (4, 10), 2025: (5, 11)}
FORCE_UNSEEN = [(2026, 9), (2026, 10), (2026, 11)]

_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def ppt_from_ov(ov: dict) -> float:
    n = float(ov.get("n_trades", 0) or 0)
    s = float(ov.get("sum_ret", np.nan))
    if n <= 0 or not np.isfinite(s):
        return float("nan")
    return abs(s) / 100.0 * CAPITAL_BASE / (LOT_SIZE * n)


def option_path(year: int) -> Path:
    return NIFTY_DIR / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def raw_option_path(year: int) -> Path:
    return RAW_OPTION_DIR / f"NIFTY_OPTION_{year}.parquet"


def _load_option_open(day: pd.Timestamp, strike_ints: list[int]) -> pd.DataFrame:
    empty = pd.DataFrame(columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"])
    fp = raw_option_path(int(pd.Timestamp(day).year))
    if not fp.exists() or not strike_ints:
        return empty
    cols = ["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"]
    try:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        raw = pd.read_parquet(
            fp,
            columns=cols,
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
    if raw.empty:
        return empty
    raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
    raw["StrikePrice"] = raw["StrikePrice"].astype("float64")
    raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
    raw["Option_Open"] = pd.to_numeric(raw["Option_Open"], errors="coerce")
    return raw.drop_duplicates(["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last")


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    fp = option_path(int(day.year))
    empty = pd.DataFrame(
        columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Option_Open", "Spot_Close"]
    )
    if not fp.exists():
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need - have)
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
    if len(tape):
        tape["Datetime"] = pd.to_datetime(tape["Datetime"])
        tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
        tape["StrikePrice"] = tape["StrikePrice"].astype("float64")
        tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
        opens = _load_option_open(day, strike_ints)
        if len(opens):
            tape = tape.merge(opens, on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], how="left")
        else:
            tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    _LEG_CACHE[day] = tape
    return tape


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def minute_sl_scan(
    entry_dt,
    expiry,
    pe_strike,
    ce_strike,
    *,
    sl_limit: float | None,
    sl_before: float | None = None,
    sl_after: float | None = None,
    switch_t: dt_time = dt_time(10, 0),
    until: pd.Timestamp | None = None,
) -> dict | None:
    """Walk every 1m bar (Open then Close). Return first SL hit at/before until."""
    if sl_limit is None and sl_before is None and sl_after is None:
        return None
    day = pd.Timestamp(entry_dt).normalize()
    entry_dt = pd.Timestamp(entry_dt)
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
    # entry credit at entry minute close
    ent_m = entry_dt.floor("min")
    if ent_m not in pe.index or ent_m not in ce.index:
        return None
    entry_credit = float(pe.at[ent_m, "Option_Close"]) + float(ce.at[ent_m, "Option_Close"])
    if not np.isfinite(entry_credit):
        return None
    end = until if until is not None else pd.Timestamp.combine(day.date(), SESSION_EOD)
    end = pd.Timestamp(end).floor("min")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= ent_m) & (minutes <= end)].sort_values()
    for m in minutes:
        if sl_limit is not None:
            limit = float(sl_limit)
        else:
            limit = float(sl_before) if pd.Timestamp(m).time() < switch_t else float(sl_after)
            if not np.isfinite(limit):
                continue
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in pe.columns:
                continue
            pe_px = float(pe.at[m, px_col])
            ce_px = float(ce.at[m, px_col])
            if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                continue
            # skip open at exact entry minute (no open-before-entry)
            if px_col == "Option_Open" and pd.Timestamp(m) == ent_m:
                continue
            ret = capital_return(entry_credit, pe_px + ce_px)
            if np.isfinite(ret) and ret < float(limit):
                return {
                    "exit_datetime": pd.Timestamp(m),
                    "return_pct": float(ret),
                    "exit_reason": "stop_loss_1m",
                    "entry_credit": entry_credit,
                    "exit_credit": pe_px + ce_px,
                }
    return None


def path_exit_for_row(row, pack, thr_path: float, path_eff_exit_max: float | None):
    tid = int(row["trade_id"])
    st = pack.get(tid)
    if st is None:
        entry_dt = pd.Timestamp(row["entry_datetime"])
        return {
            "exit_datetime": entry_dt + pd.Timedelta(minutes=120),
            "return_pct": float(row.get("return_120m_pct", np.nan)),
            "exit_reason": "no_path_fallback_120m",
        }
    ex = B._simulate_path_exit_pack(
        st,
        thr_path=float(thr_path),
        stop_loss=None,  # path-step SL disabled; 1m SL used instead
        path_eff_exit_max=path_eff_exit_max,
        sr_break_exit=False,
    )
    return {
        "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
        "return_pct": float(ex["return_pct"]),
        "exit_reason": str(ex["exit_reason"]),
    }


def simulate_with_1m_sl(
    entries: pd.DataFrame,
    pack: dict,
    *,
    thr_entry: float,
    thr_path: float,
    block_sess_break: bool,
    block_roll15_break: bool,
    path_eff_exit_max: float | None,
    sl_limit: float | None,
    sl_before: float | None = None,
    sl_after: float | None = None,
    max_entries_per_day: int = 2,
    reentry_cooldown_min: int = 15,
) -> pd.DataFrame:
    e = entries.loc[(entries["p90"] >= thr_entry) & (entries["p120"] >= thr_entry)].copy()
    e = B._apply_entry_trend_filters(
        e,
        path_eff_1h_max=None,
        move_vs_r5_max=None,
        block_sess_break=block_sess_break,
        block_roll15_break=block_roll15_break,
        max_sr_mins_15=None,
    )
    if e.empty:
        return pd.DataFrame()
    e = e.sort_values(["TradeDate", "entry_datetime", "score"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(reentry_cooldown_min))
    trades = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            path_ex = path_exit_for_row(row, pack, thr_path, path_eff_exit_max)
            path_exit_ts = pd.Timestamp(path_ex["exit_datetime"])
            sl_hit = minute_sl_scan(
                entry_ts,
                row["ExpiryDate"],
                row["pe_strike"],
                row["ce_strike"],
                sl_limit=sl_limit,
                sl_before=sl_before,
                sl_after=sl_after,
                until=path_exit_ts,
            )
            if sl_hit is not None and pd.Timestamp(sl_hit["exit_datetime"]) <= path_exit_ts:
                exit_dt = pd.Timestamp(sl_hit["exit_datetime"])
                ret = float(sl_hit["return_pct"])
                reason = "stop_loss_1m"
            else:
                exit_dt = path_exit_ts
                ret = float(path_ex["return_pct"])
                reason = path_ex["exit_reason"]
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": entry_ts,
                    "entry_hm": entry_ts.strftime("%H:%M"),
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "entry_i": n_taken,
                    "wing_k": int(row["wing_k"]),
                    "pe_strike": float(row["pe_strike"]),
                    "ce_strike": float(row["ce_strike"]),
                    "p90": float(row["p90"]),
                    "p120": float(row["p120"]),
                    "trade_id": int(row["trade_id"]),
                }
            )
            if n_taken >= int(max_entries_per_day):
                break
            if pd.isna(exit_dt):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def summarize(tr: pd.DataFrame) -> dict:
    ov = B.summarize_overall(tr)
    ov["points_per_trade"] = ppt_from_ov(ov)
    if len(tr):
        ov["n_reentry"] = float((tr["entry_i"].astype(int) > 1).sum())
        ov["frac_sl_1m"] = float((tr["exit_reason"] == "stop_loss_1m").mean())
    else:
        ov["n_reentry"] = 0.0
        ov["frac_sl_1m"] = np.nan
    return ov


def main() -> None:
    params = json.loads((BASE_DIR / "best_params_ppt_unseen.json").read_text(encoding="utf-8"))
    print("BASE params", params)

    entries = pd.read_parquet(ENRICHED_DIR / "scored_entries_trend.parquet")
    steps = pd.read_parquet(ENRICHED_DIR / "scored_path_steps_trend.parquet")
    weeks = B.list_common_oot_weeks(
        *B.default_model_dirs(REPO, TRAIN_MONTHS).values()
    )
    years = sorted(pd.to_datetime(weeks["monday"]).dt.year.unique())
    unseen_ym = B.build_unseen_month_set(
        years, per_year_months=PER_YEAR_UNSEEN, force_months=FORCE_UNSEEN
    )
    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    tune_mask = np.array([k not in unseen_ym for k in ym])
    unseen_mask = ~tune_mask

    print("Building packs ...")
    pack = B._build_step_pack(steps)

    # Baseline (no 1m SL) sanity
    print("\n--- baseline no 1m SL ---")
    tr0 = simulate_with_1m_sl(
        entries,
        pack,
        thr_entry=BASE["thr_entry"],
        thr_path=BASE["thr_path"],
        block_sess_break=BASE["block_sess_break"],
        block_roll15_break=BASE["block_roll15_break"],
        path_eff_exit_max=BASE["path_eff_exit_max"],
        sl_limit=None,
        max_entries_per_day=2,
        reentry_cooldown_min=15,
    )
    for name, mask in [("ALL", None), ("UNSEEN", unseen_mask)]:
        e = entries if mask is None else entries.loc[mask]
        # re-sim on subset by filtering trades after? better re-run with subset entries
        tr = simulate_with_1m_sl(
            e,
            pack,
            thr_entry=BASE["thr_entry"],
            thr_path=BASE["thr_path"],
            block_sess_break=BASE["block_sess_break"],
            block_roll15_break=BASE["block_roll15_break"],
            path_eff_exit_max=BASE["path_eff_exit_max"],
            sl_limit=None,
            max_entries_per_day=2,
            reentry_cooldown_min=15,
        )
        print(name, summarize(tr))

    # Start from baseline 59.7 knobs; only try LOOSE 1m SL first (tight SL collapses PnL).
    # Order: no SL → widest → gradually tighter. Reentry variants only after SL chosen.
    sl_cfgs = [
        {"tag": "baseline_no_1m_sl", "sl_limit": None, "sl_before": None, "sl_after": None},
        {"tag": "fixed_-0.80", "sl_limit": -0.80, "sl_before": None, "sl_after": None},
        {"tag": "fixed_-0.70", "sl_limit": -0.70, "sl_before": None, "sl_after": None},
        {"tag": "dual_-0.70_-0.80", "sl_limit": None, "sl_before": -0.70, "sl_after": -0.80},
        {"tag": "fixed_-0.60", "sl_limit": -0.60, "sl_before": None, "sl_after": None},
        {"tag": "fixed_-0.50", "sl_limit": -0.50, "sl_before": None, "sl_after": None},
        {"tag": "dual_-0.50_-0.70", "sl_limit": None, "sl_before": -0.50, "sl_after": -0.70},
    ]
    # Phase A: lock baseline reentry (2/day, 15m cd) while sweeping SL
    reentry_phase_a = [{"max_n": 2, "cd": 15}]
    # Phase B: on SL tags that keep unseen floor, try more reentry after SL
    reentry_phase_b = [
        {"max_n": 2, "cd": 10},
        {"max_n": 2, "cd": 5},
        {"max_n": 3, "cd": 15},
        {"max_n": 3, "cd": 10},
        {"max_n": 3, "cd": 5},
    ]

    def run_one(slc, rc, i, total):
        print(f"\n[{i}/{total}] {slc['tag']} max_n={rc['max_n']} cd={rc['cd']}", flush=True)
        kwargs = dict(
            thr_entry=BASE["thr_entry"],
            thr_path=BASE["thr_path"],
            block_sess_break=BASE["block_sess_break"],
            block_roll15_break=BASE["block_roll15_break"],
            path_eff_exit_max=BASE["path_eff_exit_max"],
            sl_limit=slc["sl_limit"],
            sl_before=slc["sl_before"],
            sl_after=slc["sl_after"],
            max_entries_per_day=rc["max_n"],
            reentry_cooldown_min=rc["cd"],
        )
        tr_all = simulate_with_1m_sl(entries, pack, **kwargs)
        tr_u = simulate_with_1m_sl(entries.loc[unseen_mask], pack, **kwargs)
        oa = summarize(tr_all)
        ou = summarize(tr_u)
        row = {
            "sl_tag": slc["tag"],
            "sl_limit": slc["sl_limit"],
            "sl_before": slc["sl_before"],
            "sl_after": slc["sl_after"],
            "max_entries": rc["max_n"],
            "cooldown_min": rc["cd"],
            "all_n": oa["n_trades"],
            "all_sum": oa["sum_ret"],
            "all_ppt": oa["points_per_trade"],
            "all_sl_frac": oa["frac_sl_1m"],
            "all_n_reentry": oa["n_reentry"],
            "unseen_n": ou["n_trades"],
            "unseen_sum": ou["sum_ret"],
            "unseen_ppt": ou["points_per_trade"],
            "delta_all": float(oa["sum_ret"]) - 59.653,
            "delta_unseen": float(ou["sum_ret"]) - BASELINE_UNSEEN,
            "unseen_ok": float(ou["sum_ret"]) >= UNSEEN_FLOOR if np.isfinite(ou["sum_ret"]) else False,
            "beat_all": float(oa["sum_ret"]) > 59.7 if np.isfinite(oa["sum_ret"]) else False,
        }
        print(
            f"  ALL {oa['sum_ret']:.2f} (d{row['delta_all']:+.2f}) ppt={oa['points_per_trade']:.2f} "
            f"sl%={oa['frac_sl_1m']:.1%} re={oa['n_reentry']:.0f} | "
            f"UNSEEN {ou['sum_ret']:.2f} (d{row['delta_unseen']:+.2f}) ok={row['unseen_ok']}",
            flush=True,
        )
        return row, tr_all, tr_u

    rows = []
    # Phase A: SL sweep at baseline reentry
    total_a = len(sl_cfgs) * len(reentry_phase_a)
    i = 0
    phase_a_ok_sl = []
    for slc in sl_cfgs:
        for rc in reentry_phase_a:
            i += 1
            row, _, _ = run_one(slc, rc, i, total_a)
            rows.append(row)
            if row["unseen_ok"] and row["all_sum"] >= 55.0:
                phase_a_ok_sl.append(slc)

    # Phase B: reentry boost only for SL settings that stayed near baseline quality
    if not phase_a_ok_sl:
        phase_a_ok_sl = [sl_cfgs[0]]  # at least baseline
    # unique by tag
    seen = set()
    phase_b_sl = []
    for s in phase_a_ok_sl:
        if s["tag"] not in seen:
            seen.add(s["tag"])
            phase_b_sl.append(s)
    total_b = len(phase_b_sl) * len(reentry_phase_b)
    print(f"\n=== Phase B reentry expand on {len(phase_b_sl)} SL tags ===", flush=True)
    for slc in phase_b_sl:
        for j, rc in enumerate(reentry_phase_b, 1):
            row, _, _ = run_one(slc, rc, j, total_b)
            rows.append(row)

    grid = pd.DataFrame(rows).sort_values(
        ["unseen_ok", "all_sum", "unseen_sum", "all_ppt"], ascending=[False, False, False, False]
    )
    grid.to_csv(OUT_DIR / "grid_1m_sl_reentry.csv", index=False)
    print("\n===== TOP (unseen floor first) =====")
    print(grid.head(15).to_string(index=False))

    good = grid.loc[grid["unseen_ok"] & grid["beat_all"]].copy()
    if len(good):
        best = good.iloc[0]
        print("\nBEST beat baseline with unseen floor:\n", best.to_string())
    else:
        # best ALL with unseen floor even if not beating 59.7
        good2 = grid.loc[grid["unseen_ok"]].copy()
        best = good2.iloc[0] if len(good2) else grid.iloc[0]
        print("\nBEST under unseen floor (may not beat 59.7):\n", best.to_string())

    # Finalize chosen
    def cfg_from_row(r):
        return {
            **BASE,
            "sl_tag": r["sl_tag"],
            "sl_limit": None if pd.isna(r["sl_limit"]) else float(r["sl_limit"]),
            "sl_before": None if pd.isna(r.get("sl_before", np.nan)) else float(r["sl_before"]),
            "sl_after": None if pd.isna(r.get("sl_after", np.nan)) else float(r["sl_after"]),
            "max_entries_per_day": int(r["max_entries"]),
            "reentry_cooldown_min": int(r["cooldown_min"]),
        }

    chosen = cfg_from_row(best)
    (OUT_DIR / "best_params_1m_sl.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    tr_a = simulate_with_1m_sl(
        entries,
        pack,
        thr_entry=BASE["thr_entry"],
        thr_path=BASE["thr_path"],
        block_sess_break=BASE["block_sess_break"],
        block_roll15_break=BASE["block_roll15_break"],
        path_eff_exit_max=BASE["path_eff_exit_max"],
        sl_limit=chosen["sl_limit"],
        sl_before=chosen["sl_before"],
        sl_after=chosen["sl_after"],
        max_entries_per_day=chosen["max_entries_per_day"],
        reentry_cooldown_min=chosen["reentry_cooldown_min"],
    )
    tr_u = simulate_with_1m_sl(
        entries.loc[unseen_mask],
        pack,
        thr_entry=BASE["thr_entry"],
        thr_path=BASE["thr_path"],
        block_sess_break=BASE["block_sess_break"],
        block_roll15_break=BASE["block_roll15_break"],
        path_eff_exit_max=BASE["path_eff_exit_max"],
        sl_limit=chosen["sl_limit"],
        sl_before=chosen["sl_before"],
        sl_after=chosen["sl_after"],
        max_entries_per_day=chosen["max_entries_per_day"],
        reentry_cooldown_min=chosen["reentry_cooldown_min"],
    )
    tr_a.to_csv(OUT_DIR / "trades_all_1m_sl.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen_1m_sl.csv", index=False)
    print("\n=== FINAL ALL ===", summarize(tr_a))
    print(B.summarize_by_year(tr_a).to_string(index=False))
    print("exits", tr_a["exit_reason"].value_counts().to_dict())
    print("\n=== FINAL UNSEEN ===", summarize(tr_u))
    print(B.summarize_by_year(tr_u).to_string(index=False))
    print("Wrote", OUT_DIR)


if __name__ == "__main__":
    main()
