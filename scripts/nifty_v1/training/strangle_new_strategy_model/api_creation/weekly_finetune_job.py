"""
Weekly fine-tune for the 3-model short-strangle API
(mirrors backtest/backtest_strangle_3model_dyn_wing0_5m_sl.ipynb).

Run after the weekly model train. For the coming OOT Monday M it:
  1) catches up the scored book: every session day in the entry combine that the
     book lacks is scored with its own week's models (wings 0-4, entry y90 + y120);
     per 15m clock the wing with max min(p90, p120) is kept, and path steps are
     scored for the kept rows
  2) entry thr: grid fit on book clocks in [M - 60d, M) → thr_raw →
     clip(0.72 + 0.70·(thr_raw − 0.72), 0.75, 0.90)
  3) wing set: simulate [M - 60d, M) with wings 0-4 and 1-4 (each week's own thr,
     path 0.45, 5m SL −4, max 2/day, cooldown 15m); 0-4 for M if it made more, else 1-4
  4) writes weekly_params.parquet (read by the API ThrStore) and a run json

Every Monday between the last fitted week and M is fitted in order, so a missed
week is filled in. The book is seeded from the backtest outputs on first run.

Usage:
  python weekly_finetune_job.py                      # coming week (asof today)
  python weekly_finetune_job.py --oot-monday 2026-12-28
  python weekly_finetune_job.py --verify-from 2026-01-05   # refit stored weeks, compare, no write
"""
from __future__ import annotations

import argparse
import gc
import json
import pickle
import sys
import threading
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import (
    BT_BOOK_DIR,
    BT_OUT_DIR,
    COMBINE_ENTRY_DIR,
    ENTRY90_MODEL_DIR,
    ENTRY_MODEL_DIR,
    FINETUNE_DIR,
    FINETUNE_MTM_PKL,
    PATH_MODEL_DIR,
    REPO_DIR,
    SCORED_ENTRIES_PARQUET,
    SCORED_PATH_STEPS_PARQUET,
    STRATEGY,
    WEEKLY_PARAMS_PARQUET,
    thr_applied_from_raw,
)

_BT_DIR = (
    REPO_DIR / "algotrademodel" / "scripts" / "nifty_v1" / "training"
    / "strangle_new_strategy_model" / "backtest"
)
if str(_BT_DIR) not in sys.path:
    sys.path.insert(0, str(_BT_DIR))

import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_walkforward_thr import best_thr_on, build_path_exit_cache  # noqa: E402
from _run_3model_explicit_rebuild import KEY_COLS, ContractMTM, _load_entry_trend  # noqa: E402

T = B.T
TRAIN_MONTHS = 6
WINGS_BASE = tuple(int(w) for w in STRATEGY["wings_allow"])
WINGS_DYN = tuple(int(w) for w in STRATEGY["wings_dynamic"])
PICK_WINGS = tuple(int(w) for w in STRATEGY["wing_universe"])
PATH_HORIZONS = tuple(int(h) for h in STRATEGY["path_horizons_min"])
LOOKBACK_DAYS = int(STRATEGY["wing0_lookback_days"])
THR_LOOKBACK_DAYS = int(STRATEGY["thr_lookback_days"])
MODEL_DIRS = {"entry90": ENTRY90_MODEL_DIR, "entry120": ENTRY_MODEL_DIR, "path": PATH_MODEL_DIR}
RUN_DIR = FINETUNE_DIR / "runs"
_COMBINE_PATTERN = "NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet"

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}


def last_run() -> dict[str, Any]:
    return dict(_last_run)


def monday_of(d) -> pd.Timestamp:
    ts = pd.Timestamp(d).normalize()
    return ts - pd.Timedelta(days=int(ts.weekday()))


def coming_oot_monday(asof: str | None = None) -> pd.Timestamp:
    """Monday after the last completed Friday on/before asof (Sun → next day)."""
    d = pd.Timestamp(asof or pd.Timestamp.now(tz="Asia/Kolkata").tz_localize(None)).normalize()
    fri = d - pd.Timedelta(days=(int(d.weekday()) - 4) % 7)
    return fri + pd.Timedelta(days=3)


def _write_atomic(df: pd.DataFrame, fp: Path) -> None:
    fp.parent.mkdir(parents=True, exist_ok=True)
    tmp = fp.with_name(fp.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(fp)


def prepick_by_min_score(entries: pd.DataFrame) -> pd.DataFrame:
    a = entries.loc[entries["wing_k"].astype(int).isin(PICK_WINGS)]
    a = a.sort_values(["entry_datetime", "score_min"], ascending=[True, False])
    return a.drop_duplicates("entry_datetime", keep="first").sort_index().copy()


def _week_has_models(mon: pd.Timestamp) -> bool:
    name = mon.strftime("%Y-%m-%d")
    return all((d / name / "lgbm_binary_pos.pkl").is_file() for d in MODEL_DIRS.values())


# --------------------------------------------------------------------------- book


def seed_book() -> dict[str, Any]:
    """First run: book + params from the backtest outputs (same models / data)."""
    if SCORED_ENTRIES_PARQUET.is_file() and SCORED_PATH_STEPS_PARQUET.is_file() and WEEKLY_PARAMS_PARQUET.is_file():
        return {"seeded": False}
    entries = pd.read_parquet(BT_BOOK_DIR / "scored_entries_all_wings.parquet")
    book = prepick_by_min_score(entries).reset_index(drop=True)
    keep_ids = set(book["trade_id"].astype(int))
    steps = pd.concat(
        [
            pd.read_parquet(BT_BOOK_DIR / "scored_path_steps_w1234.parquet"),
            pd.read_parquet(BT_OUT_DIR / "scored_path_steps_prepick04_w0.parquet"),
        ],
        ignore_index=True,
    )
    steps = steps.loc[steps["trade_id"].astype(int).isin(keep_ids)].drop_duplicates(
        ["trade_id", "step_i"], keep="last"
    )
    thr = pd.read_parquet(BT_OUT_DIR / "thr_prepick_w04.parquet").drop_duplicates("oot_monday")
    flags = pd.read_parquet(BT_OUT_DIR / f"wing0_week_flags_lb{LOOKBACK_DAYS}d.parquet")
    thr["oot_monday"] = pd.to_datetime(thr["oot_monday"]).dt.strftime("%Y-%m-%d")
    flags["oot_monday"] = pd.to_datetime(flags["oot_monday"]).dt.strftime("%Y-%m-%d")
    params = thr[["oot_monday", "thr_raw_week60", "thr_applied"]].merge(
        flags[["oot_monday", "lb_sum_w1234", "lb_sum_w01234", "delta", "allow_w0"]],
        on="oot_monday",
        how="left",
    )
    params["allow_w0"] = params["allow_w0"].fillna(False).astype(bool)
    params["wings_allow"] = np.where(
        params["allow_w0"], ",".join(map(str, WINGS_DYN)), ",".join(map(str, WINGS_BASE))
    )
    params["n_fit_clocks"] = np.nan
    params["source"] = "seed_backtest"
    params["computed_at"] = datetime.now().isoformat(timespec="seconds")
    _write_atomic(book, SCORED_ENTRIES_PARQUET)
    _write_atomic(steps.reset_index(drop=True), SCORED_PATH_STEPS_PARQUET)
    _write_atomic(params.sort_values("oot_monday").reset_index(drop=True), WEEKLY_PARAMS_PARQUET)
    mtm_seed = BT_OUT_DIR / "mtm_5m_by_contract.pkl"
    if mtm_seed.is_file() and not FINETUNE_MTM_PKL.is_file():
        FINETUNE_MTM_PKL.write_bytes(mtm_seed.read_bytes())
    return {
        "seeded": True,
        "book_clocks": int(len(book)),
        "path_steps": int(len(steps)),
        "weeks": int(len(params)),
    }


def _combine_days(since: pd.Timestamp, before: pd.Timestamp) -> set[pd.Timestamp]:
    days: set[pd.Timestamp] = set()
    for y in range(since.year, before.year + 1):
        for q in (1, 2, 3, 4):
            fp = Path(COMBINE_ENTRY_DIR) / _COMBINE_PATTERN.format(y=y, q=q)
            if not fp.is_file():
                continue
            td = pd.to_datetime(pd.read_parquet(fp, columns=["TradeDate"])["TradeDate"]).dt.normalize()
            days.update(d for d in td.unique() if since <= d < before)
    return {pd.Timestamp(d) for d in days}


def score_weeks(mondays: list[pd.Timestamp], tid0: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score wings 0-4 for these OOT weeks; keep max-min(p90,p120) wing per clock."""
    start, end = min(mondays), max(mondays) + pd.Timedelta(days=4)
    cfg90 = T.cfg_entry_90m(REPO_DIR, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.1)
    cfgp = T.cfg_path_hold(REPO_DIR, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.2)
    fwd = T.load_combine_span(cfg90, start, end)
    fwd = T.apply_pos_label(fwd, "y_pos_90m", "return_90m_pct", 0.1)
    fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.15)
    clocks = set(B.default_entry_clocks_15m())
    fwd["Datetime"] = pd.to_datetime(fwd["Datetime"])
    fwd = fwd.loc[
        fwd["Datetime"].dt.strftime("%H:%M").isin(clocks)
        & fwd["wing_k"].astype(int).isin(PICK_WINGS)
        & pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
        & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
    ].drop_duplicates(["Datetime", "wing_k"], keep="first")
    path = T.load_combine_span(cfgp, start, end)
    path = path.loc[pd.to_numeric(path["horizon_min"], errors="coerce").isin(PATH_HORIZONS)].copy()
    path["entry_datetime"] = pd.to_datetime(path["entry_datetime"])
    path["_exp"] = pd.to_datetime(path["ExpiryDate"]).dt.normalize()
    path["pe_strike"] = path["pe_strike"].astype(float)
    path["ce_strike"] = path["ce_strike"].astype(float)
    if "y_pos_exit" not in path.columns:
        path["y_pos_exit"] = 0

    ent_all, st_all = [], []
    tid = int(tid0)
    for mon in mondays:
        fri = mon + pd.Timedelta(days=4)
        tag = mon.strftime("%Y-%m-%d")
        m90, f90, thr90_v, _ = T._load_week_model(MODEL_DIRS["entry90"], mon)
        m120, f120, thr120_v, _ = T._load_week_model(MODEL_DIRS["entry120"], mon)
        mp, fp, thrp_v, _ = T._load_week_model(MODEL_DIRS["path"], mon)
        sub = fwd.loc[(fwd["TradeDate"] >= mon) & (fwd["TradeDate"] <= fri)].copy()
        if sub.empty:
            continue
        cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
        cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        X90, _ = T.xy(sub, f90, "y_pos_90m", cat90)
        X120, _ = T.xy(sub, f120, "y_pos_120m", cat120)
        sub["p90"] = T.predict_proba(m90, X90)
        sub["p120"] = T.predict_proba(m120, X120)
        sub = sub.sort_values(["Datetime", "wing_k"]).reset_index(drop=True)
        sub["trade_id"] = np.arange(tid + 1, tid + 1 + len(sub))
        tid = int(sub["trade_id"].max())
        e = pd.DataFrame(
            {
                "trade_id": sub["trade_id"].astype(int),
                "oot_monday": tag,
                "TradeDate": pd.to_datetime(sub["TradeDate"]).dt.normalize(),
                "entry_datetime": sub["Datetime"],
                "pe_strike": sub["pe_strike"].astype(float),
                "ce_strike": sub["ce_strike"].astype(float),
                "ExpiryDate": pd.to_datetime(sub["ExpiryDate"]).dt.normalize(),
                "wing_k": sub["wing_k"].astype(int),
                "p90": sub["p90"].astype(float),
                "p120": sub["p120"].astype(float),
                "return_120m_pct": pd.to_numeric(sub["return_120m_pct"], errors="coerce"),
                "val_thr90": float(thr90_v),
                "val_thr120": float(thr120_v),
                "val_thr_path": float(thrp_v),
            }
        )
        e["score_min"] = np.minimum(e["p90"], e["p120"])
        e["year"] = e["TradeDate"].dt.year.astype(int)
        e["month"] = e["TradeDate"].dt.month.astype(int)
        e["entry_hm"] = e["entry_datetime"].dt.strftime("%H:%M")
        e = prepick_by_min_score(e)

        pw = path.loc[
            (path["entry_datetime"].dt.normalize() >= mon) & (path["entry_datetime"].dt.normalize() <= fri)
        ]
        keys = e[["trade_id", *KEY_COLS]].rename(columns={"ExpiryDate": "_exp"})
        steps = pw.merge(keys, on=["entry_datetime", "pe_strike", "ce_strike", "_exp"], how="inner")
        if len(steps):
            catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
            Xp, _ = T.xy(steps, fp, "y_pos_exit", catp)
            steps = steps.assign(p_path=T.predict_proba(mp, Xp))
            steps = steps.sort_values(["trade_id", "pred_datetime", "horizon_min"])
            steps["step_i"] = steps.groupby("trade_id").cumcount()
            st_all.append(
                pd.DataFrame(
                    {
                        "trade_id": steps["trade_id"].astype(int),
                        "step_i": steps["step_i"].astype(int),
                        "pred_datetime": pd.to_datetime(steps["pred_datetime"]),
                        "exit_datetime": pd.to_datetime(steps["exit_datetime"]),
                        "horizon_min": steps["horizon_min"].astype(int),
                        "p_path": steps["p_path"].astype(float),
                        "return_to_pred_pct": pd.to_numeric(steps["return_to_pred_pct"], errors="coerce"),
                        "return_to_exit_pct": pd.to_numeric(steps["return_to_exit_pct"], errors="coerce"),
                    }
                )
            )
        ent_all.append(e)
        print(f"  scored {tag}: clocks={len(e)} path_rows={len(steps)}", flush=True)
        del m90, m120, mp
    del fwd, path
    gc.collect()
    ents = pd.concat(ent_all, ignore_index=True) if ent_all else pd.DataFrame()
    sts = pd.concat(st_all, ignore_index=True) if st_all else pd.DataFrame()
    if len(ents):
        trend = _load_entry_trend(sorted(ents["year"].unique()))
        ents = ents.merge(trend, left_on="entry_datetime", right_on="Datetime", how="left").drop(
            columns=["Datetime"]
        )
    return ents, sts


def update_book(book: pd.DataFrame, steps: pd.DataFrame, before: pd.Timestamp) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Score combine days in the last ~5 weeks before `before` that the book lacks."""
    have = set(pd.to_datetime(book["TradeDate"]).dt.normalize())
    since = pd.to_datetime(book["TradeDate"]).max().normalize() - pd.Timedelta(days=35)
    missing = sorted(_combine_days(since, before) - have)
    info: dict[str, Any] = {"missing_days": [str(d.date()) for d in missing], "scored_weeks": [], "no_model_weeks": []}
    if not missing:
        return book, steps, info
    weeks = sorted({monday_of(d) for d in missing})
    ok_weeks = [w for w in weeks if _week_has_models(w)]
    info["no_model_weeks"] = [str(w.date()) for w in weeks if w not in ok_weeks]
    if not ok_weeks:
        return book, steps, info
    tags = {w.strftime("%Y-%m-%d") for w in ok_weeks}
    drop_ids = set(book.loc[book["oot_monday"].astype(str).isin(tags), "trade_id"].astype(int))
    new_e, new_s = score_weeks(ok_weeks, tid0=int(book["trade_id"].max()))
    book = book.loc[~book["trade_id"].astype(int).isin(drop_ids)]
    steps = steps.loc[~steps["trade_id"].astype(int).isin(drop_ids)]
    if len(new_e):
        book = pd.concat([book, new_e.reindex(columns=book.columns)], ignore_index=True)
    if len(new_s):
        steps = pd.concat([steps, new_s.reindex(columns=steps.columns)], ignore_index=True)
    book = book.sort_values("entry_datetime").reset_index(drop=True)
    info["scored_weeks"] = sorted(tags)
    info["n_new_clocks"] = int(len(new_e))
    info["still_missing_days"] = [
        str(d.date()) for d in missing if d not in set(pd.to_datetime(book["TradeDate"]).dt.normalize())
    ]
    return book, steps, info


# --------------------------------------------------------------------------- simulate


def _sl_hit(series, sl_limit: float, until: pd.Timestamp):
    if not series:
        return None
    for ts, ret in series:
        ts = pd.Timestamp(ts)
        if ts > until:
            break
        if np.isfinite(ret) and float(ret) < sl_limit:
            return ts, float(ret)
    return None


def simulate(rows: pd.DataFrame, pack: dict, thr: pd.Series, mtm, wings) -> pd.DataFrame:
    """Same rules as the backtest notebook simulate (one pre-picked row per clock)."""
    e = rows.loc[rows["wing_k"].astype(int).isin(set(wings))]
    if e.empty:
        return pd.DataFrame()
    e = e.loc[e["p120"].to_numpy(dtype=float) >= thr.reindex(e.index).astype(float).to_numpy()]
    e = B._apply_entry_trend_filters(
        e.copy(),
        block_sess_break=bool(STRATEGY["block_sess_break"]),
        block_roll15_break=bool(STRATEGY["block_roll15_break"]),
        max_sr_mins_15=float(STRATEGY["max_sr_mins_15"]),
    )
    if e.empty:
        return pd.DataFrame()
    e = e.sort_values(["TradeDate", "entry_datetime", "wing_k", "p120"], ascending=[True, True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(STRATEGY["reentry_cooldown_min"]))
    max_n = int(STRATEGY["max_entries_per_day"])
    sl = float(STRATEGY["sl_5m"])
    out = []
    for _, gday in e.groupby("TradeDate", sort=True):
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n = 0
        for _, row in gday.iterrows():
            ts = pd.Timestamp(row["entry_datetime"])
            if ts < next_ok:
                continue
            n += 1
            tid = int(row["trade_id"])
            st = pack.get(tid)
            if st is None:
                exit_dt, ret, why = ts + pd.Timedelta(minutes=180), np.nan, "no_path"
            else:
                ex = B._simulate_path_exit_pack(
                    st, thr_path=float(STRATEGY["thr_path"]), stop_loss=None,
                    path_eff_exit_max=None, sr_break_exit=False,
                )
                exit_dt, ret, why = pd.Timestamp(ex["exit_datetime"]), float(ex["return_pct"]), str(ex["exit_reason"])
            hit = _sl_hit(mtm.get(tid, []), sl, exit_dt)
            if hit is not None and hit[0] <= exit_dt:
                exit_dt, ret, why = hit[0], hit[1], "stop_loss_5m"
            out.append(
                {"trade_id": tid, "TradeDate": row["TradeDate"], "entry_datetime": ts, "exit_datetime": exit_dt,
                 "wing_k": int(row["wing_k"]), "return_pct": ret, "exit_reason": why}
            )
            if n >= max_n:
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(out)


def _ret_sum(tr: pd.DataFrame) -> float:
    return float(pd.to_numeric(tr["return_pct"], errors="coerce").sum()) if len(tr) else 0.0


def fit_week(
    mon: pd.Timestamp,
    book: pd.DataFrame,
    pack: dict,
    path_exits: dict,
    thr_by_monday: dict[str, float],
    mtm,
) -> dict[str, Any]:
    fit = book.loc[(book["TradeDate"] >= mon - pd.Timedelta(days=THR_LOOKBACK_DAYS)) & (book["TradeDate"] < mon)]
    thr_raw = float(best_thr_on(fit, path_exits, min_trades=5))
    win = book.loc[(book["TradeDate"] >= mon - pd.Timedelta(days=LOOKBACK_DAYS)) & (book["TradeDate"] < mon)]
    thr_rows = win["oot_monday"].astype(str).map(thr_by_monday).astype(float)
    s14 = _ret_sum(simulate(win, pack, thr_rows, mtm, WINGS_BASE))
    s04 = _ret_sum(simulate(win, pack, thr_rows, mtm, WINGS_DYN))
    allow = bool(len(win) and (s04 - s14) > float(STRATEGY["wing0_min_delta"]))
    return {
        "oot_monday": mon.strftime("%Y-%m-%d"),
        "thr_raw_week60": thr_raw,
        "thr_applied": thr_applied_from_raw(thr_raw),
        "lb_sum_w1234": s14,
        "lb_sum_w01234": s04,
        "delta": s04 - s14,
        "allow_w0": allow,
        "wings_allow": ",".join(map(str, WINGS_DYN if allow else WINGS_BASE)),
        "n_fit_clocks": int(len(fit)),
        "source": "finetune",
        "computed_at": datetime.now().isoformat(timespec="seconds"),
    }


# --------------------------------------------------------------------------- job


def _load_state() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    book = pd.read_parquet(SCORED_ENTRIES_PARQUET)
    steps = pd.read_parquet(SCORED_PATH_STEPS_PARQUET)
    params = pd.read_parquet(WEEKLY_PARAMS_PARQUET)
    cache = pickle.loads(FINETUNE_MTM_PKL.read_bytes()) if FINETUNE_MTM_PKL.is_file() else {}
    book["TradeDate"] = pd.to_datetime(book["TradeDate"]).dt.normalize()
    book["entry_datetime"] = pd.to_datetime(book["entry_datetime"])
    book["oot_monday"] = pd.to_datetime(book["oot_monday"]).dt.strftime("%Y-%m-%d")
    params["oot_monday"] = pd.to_datetime(params["oot_monday"]).dt.strftime("%Y-%m-%d")
    return book, steps, params, cache


def run_finetune(
    *,
    oot_monday: str | None = None,
    asof: str | None = None,
    force: bool = False,
    verify_from: str | None = None,
) -> dict[str, Any]:
    """Fit thr + wing set for the coming OOT Monday (and any unfitted Mondays before it)."""
    global _last_run
    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "error": "finetune already running", "last_run": last_run()}
    started = datetime.now().isoformat(timespec="seconds")
    out: dict[str, Any] = {"ok": False, "started_at": started}
    _last_run = {"status": "running", "started_at": started}
    try:
        target = monday_of(oot_monday) if oot_monday else coming_oot_monday(asof)
        out["target_oot_monday"] = str(target.date())
        out["seed"] = seed_book()
        book, steps, params, cache = _load_state()

        if verify_from:
            mondays = [pd.Timestamp(m) for m in params["oot_monday"] if pd.Timestamp(m) >= pd.Timestamp(verify_from)]
            out["mode"] = "verify"
        else:
            book, steps, book_info = update_book(book, steps, before=target)
            out["book_update"] = book_info
            done = set(params["oot_monday"])
            last = max(pd.Timestamp(m) for m in done) if done else target - pd.Timedelta(days=7)
            mondays = []
            m = last + pd.Timedelta(days=7)
            while m <= target:
                mondays.append(m)
                m += pd.Timedelta(days=7)
            if (force or book_info.get("n_new_clocks")) and target.strftime("%Y-%m-%d") in done:
                mondays.append(target)
            out["mode"] = "fit"
        out["fit_mondays"] = [str(m.date()) for m in mondays]

        pack = B._build_step_pack(steps)
        path_exits = build_path_exit_cache(pack, thr_path=float(STRATEGY["thr_path"]))
        mtm = ContractMTM(book, cache)
        thr_by_monday = dict(zip(params["oot_monday"], params["thr_applied"].astype(float)))
        rows = []
        for mon in mondays:
            r = fit_week(mon, book, pack, path_exits, thr_by_monday, mtm)
            rows.append(r)
            if not verify_from:
                thr_by_monday[r["oot_monday"]] = r["thr_applied"]
            print(
                f"  {r['oot_monday']}: thr_raw={r['thr_raw_week60']:.2f} thr={r['thr_applied']:.4f} "
                f"delta={r['delta']:+.3f} wings={r['wings_allow']}",
                flush=True,
            )

        if verify_from:
            got = pd.DataFrame(rows)
            ref = params.set_index("oot_monday").loc[got["oot_monday"]]
            cmp = pd.DataFrame(
                {
                    "oot_monday": got["oot_monday"].to_numpy(),
                    "thr_stored": ref["thr_applied"].to_numpy(dtype=float),
                    "thr_refit": got["thr_applied"].to_numpy(dtype=float),
                    "allow_w0_stored": ref["allow_w0"].to_numpy(dtype=bool),
                    "allow_w0_refit": got["allow_w0"].to_numpy(dtype=bool),
                }
            )
            out["n_weeks"] = int(len(cmp))
            out["thr_mismatch"] = int((~np.isclose(cmp["thr_stored"], cmp["thr_refit"])).sum())
            out["wing_mismatch"] = int((cmp["allow_w0_stored"] != cmp["allow_w0_refit"]).sum())
            out["mismatches"] = cmp.loc[
                (~np.isclose(cmp["thr_stored"], cmp["thr_refit"]))
                | (cmp["allow_w0_stored"] != cmp["allow_w0_refit"])
            ].to_dict(orient="records")
        else:
            if rows:
                new = pd.DataFrame(rows)
                params = pd.concat(
                    [params.loc[~params["oot_monday"].isin(new["oot_monday"])], new], ignore_index=True
                ).sort_values("oot_monday").reset_index(drop=True)
            _write_atomic(book, SCORED_ENTRIES_PARQUET)
            _write_atomic(steps.reset_index(drop=True), SCORED_PATH_STEPS_PARQUET)
            _write_atomic(params, WEEKLY_PARAMS_PARQUET)
        FINETUNE_MTM_PKL.parent.mkdir(parents=True, exist_ok=True)
        FINETUNE_MTM_PKL.write_bytes(pickle.dumps(cache, protocol=pickle.HIGHEST_PROTOCOL))

        tgt = params.loc[params["oot_monday"] == target.strftime("%Y-%m-%d")]
        if len(tgt):
            r = tgt.iloc[-1]
            out["coming_week"] = {
                "oot_monday": r["oot_monday"],
                "thr_applied": float(r["thr_applied"]),
                "thr_raw_week60": float(r["thr_raw_week60"]),
                "wings_allow": [int(w) for w in str(r["wings_allow"]).split(",")],
                "allow_w0": bool(r["allow_w0"]),
                "lookback_delta": None if pd.isna(r["delta"]) else float(r["delta"]),
                "models_trained": _week_has_models(target),
            }
        out["book_last_day"] = str(pd.to_datetime(book["TradeDate"]).max().date())
        out["ok"] = True
        out["finished_at"] = datetime.now().isoformat(timespec="seconds")
        if not verify_from:
            RUN_DIR.mkdir(parents=True, exist_ok=True)
            stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            fp = RUN_DIR / f"finetune_{target.date()}_{stamp}.json"
            fp.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
            out["run_json"] = str(fp)
        _last_run = {"status": "ok", **out}
        return out
    except Exception as e:
        out["ok"] = False
        out["error"] = f"{type(e).__name__}: {e}"
        out["traceback"] = traceback.format_exc()[-3000:]
        _last_run = {"status": "error", **out}
        return out
    finally:
        _job_lock.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Weekly thr + wing-set fine-tune for the 3-model strangle API")
    ap.add_argument("--oot-monday", default=None, help="Target OOT Monday (default: coming week)")
    ap.add_argument("--asof", default=None, help="As-of date for the coming week (default: today)")
    ap.add_argument("--force", action="store_true", help="Refit the target week even if stored")
    ap.add_argument("--verify-from", default=None, help="Refit stored weeks from this Monday and compare (no write)")
    args = ap.parse_args(argv)
    res = run_finetune(oot_monday=args.oot_monday, asof=args.asof, force=args.force, verify_from=args.verify_from)
    print(json.dumps({k: v for k, v in res.items() if k != "traceback"}, indent=2, default=str))
    if not res.get("ok"):
        print(res.get("traceback", ""), file=sys.stderr)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
