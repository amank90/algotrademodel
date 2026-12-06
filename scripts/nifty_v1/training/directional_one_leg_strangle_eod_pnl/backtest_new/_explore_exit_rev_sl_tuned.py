"""Exit-knob explore on locked tuned AND-gate. No notebook edits.

Stage 1 (fast): freeze baseline trade entries from trade_sheet_all_latest.csv;
re-simulate only the 1m exit path under (rev, min_hold, premium SL). Same
entries/re-entries as the lock — isolates exit policy.

Stage 2: full day-resim (entries+cooldown) for baseline + top few Stage-1 picks.

Selection (fine-tune on seen): seen>0, unseen>0, all seen-years>0; rank by
seen_dd (less negative), then seen+unseen, then all_dd.
"""
from __future__ import annotations

import gc
import itertools
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "backtest"))

import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402

REPO = F.REPO_DIR
BT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
)
OUT = BT / "explore_exit_rev_sl"
OUT.mkdir(parents=True, exist_ok=True)
SHEET = BT / "trade_sheet_all_latest.csv"

THR = {"10m": 0.60, "15m": 0.60, "20m": 0.60, "30m": 0.70}
FORCE_DSP = 0.05
MAX_ENTRIES = 2
COOLDOWN = 15
TP = 6.0
ENABLED = list(F.HORIZONS)


def split_of(td: pd.Timestamp) -> str:
    y, m = int(td.year), int(td.month)
    if y >= 2026:
        return "fwd2026"
    if (y, m) in F.UNSEEN_MONTHS:
        return "unseen"
    return "seen"


def max_dd(rets: pd.Series) -> float:
    if rets is None or len(rets) == 0:
        return float("nan")
    eq = pd.to_numeric(rets, errors="coerce").fillna(0.0).cumsum()
    return float((eq - eq.cummax()).min())


_PATH_CACHE: dict[tuple, list[tuple] | None] = {}


def build_path_series(entry_fill_dt, expiry, strike, side, hold_minutes: int = F.HOLD_MINUTES):
    key = (
        pd.Timestamp(entry_fill_dt).value,
        str(pd.Timestamp(expiry).date()) if pd.notna(expiry) else "",
        float(strike),
        str(side).upper(),
        int(hold_minutes),
    )
    if key in _PATH_CACHE:
        return _PATH_CACHE[key]

    day = pd.Timestamp(entry_fill_dt).normalize()
    tape = F.day_option_tape(day, [float(strike)])
    if tape.empty:
        _PATH_CACHE[key] = None
        return None
    entry_floor = pd.Timestamp(entry_fill_dt).floor("min")
    entry_q = F.fill_quote(day, entry_floor, expiry, strike, side)
    if not np.isfinite(entry_q["debit"]):
        _PATH_CACHE[key] = None
        return None
    entry_debit = float(entry_q["debit"])
    entry_spot = entry_q.get("spot", np.nan)
    if not np.isfinite(entry_spot):
        entry_spot = F._spot_at_minute(tape, entry_floor)
    start = max(entry_floor, pd.Timestamp.combine(day.date(), F.HARD_STOP_START_T))
    end = entry_floor + pd.Timedelta(minutes=int(hold_minutes))
    exp = pd.Timestamp(expiry).normalize()
    side_u = str(side).upper()
    sub = tape.loc[
        (tape["ExpiryDate"] == exp)
        & (tape["CE_PE"] == side_u)
        & np.isclose(tape["StrikePrice"], float(strike))
    ].copy()
    if sub.empty:
        _PATH_CACHE[key] = None
        return None
    sub["minute"] = sub["Datetime"].dt.floor("min")
    sub = sub.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = sub.index[(sub.index >= start) & (sub.index <= end)].sort_values()

    series: list[tuple] = []
    for m in minutes:
        held = int((pd.Timestamp(m) - entry_floor).total_seconds() // 60)
        spot_m = F._spot_at_minute(tape, m)
        if (not np.isfinite(spot_m)) and "Spot_Close" in sub.columns:
            try:
                spot_m = float(sub.at[m, "Spot_Close"])
            except Exception:
                spot_m = float("nan")
        spot_ret = (
            (float(spot_m) / float(entry_spot) - 1.0) * 100.0
            if np.isfinite(entry_spot) and np.isfinite(spot_m) and float(entry_spot) != 0.0
            else float("nan")
        )
        rets = []
        for px_col in ("Option_Open", "Option_Close"):
            if px_col not in sub.columns:
                rets.append(float("nan"))
                continue
            px = float(sub.at[m, px_col])
            rets.append(F.premium_return_pct(entry_debit, px) if np.isfinite(px) else float("nan"))
        # hold fill at end minute close for hold exit
        series.append((pd.Timestamp(m), held, rets[0], rets[1], spot_ret, entry_debit))
    _PATH_CACHE[key] = series
    return series


def apply_exit_on_series(
    series: list[tuple] | None,
    *,
    side: str,
    feat_ret: float,
    entry_fill_dt,
    expiry,
    strike,
    take_profit_pct: float | None,
    rev_spot_pct: float | None,
    stop_loss_pct: float | None,
    rev_min_hold_min: int,
) -> dict:
    side_u = str(side).upper()
    rev_min_hold = int(rev_min_hold_min or 0)
    if series:
        for m, held, ret_o, ret_c, spot_ret, _debit in series:
            for ret in (ret_o, ret_c):
                if not np.isfinite(ret):
                    continue
                reason = None
                if stop_loss_pct is not None and ret <= float(stop_loss_pct):
                    reason = "stop_loss"
                elif take_profit_pct is not None and ret >= float(take_profit_pct):
                    reason = "take_profit"
                elif rev_spot_pct is not None and held >= rev_min_hold and np.isfinite(spot_ret):
                    thr = float(rev_spot_pct)
                    if side_u == "CE" and spot_ret <= -thr:
                        reason = "rev_spot"
                    elif side_u == "PE" and spot_ret >= thr:
                        reason = "rev_spot"
                if reason is None:
                    continue
                return {
                    "return_pct": float(ret),
                    "exit_datetime": pd.Timestamp(m),
                    "exit_reason": reason,
                }
    # hold
    return F.exit_at_hold(
        entry_fill_dt,
        expiry,
        strike,
        side,
        feat_ret,
        hold_minutes=F.HOLD_MINUTES,
        use_tape=True,
    )


def load_baseline_entries() -> pd.DataFrame:
    t = pd.read_csv(SHEET)
    t["TradeDate"] = pd.to_datetime(t["TradeDate"]).dt.normalize()
    t["ExpiryDate"] = pd.to_datetime(t["ExpiryDate"])
    rows = []
    for r in t.itertuples(index=False):
        hh, mm = map(int, str(r.entry_clock).split(":"))
        entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(r.TradeDate).date(), pd.Timestamp(f"1990-01-01 {hh:02d}:{mm:02d}").time())
        rows.append(
            {
                "TradeDate": pd.Timestamp(r.TradeDate).normalize(),
                "year": int(r.year),
                "month": int(r.month),
                "entry_i": int(r.entry_i),
                "entry_clock": str(r.entry_clock),
                "entry_fill_dt": entry_fill_dt,
                "side": str(r.side),
                "wing_k": int(r.wing_k) if pd.notna(r.wing_k) else np.nan,
                "strike": float(r.strike),
                "ExpiryDate": r.ExpiryDate,
                "feat_ret": float(r.feat_15m_ret) if pd.notna(r.feat_15m_ret) else np.nan,
                "split": split_of(pd.Timestamp(r.TradeDate)),
                "base_exit_reason": str(r.exit_reason),
                "base_ret": float(r.exit_return_pct),
            }
        )
    return pd.DataFrame(rows)


def summarize(taken: pd.DataFrame, n_session: int) -> dict:
    ret = pd.to_numeric(taken["exit_return_pct"], errors="coerce") if len(taken) else pd.Series(dtype=float)
    reasons = taken["exit_reason"].value_counts().to_dict() if len(taken) else {}
    return {
        "n": int(len(taken)),
        "trade_rate": float(len(taken) / max(n_session, 1)),
        "sum_ret": float(ret.sum()) if len(taken) else 0.0,
        "max_dd": max_dd(ret) if len(taken) else float("nan"),
        "winrate": float(pd.to_numeric(taken.get("y_booked"), errors="coerce").mean()) if len(taken) else float("nan"),
        "n_rev": int(reasons.get("rev_spot", 0)),
        "n_tp": int(reasons.get("take_profit", 0)),
        "n_sl": int(reasons.get("stop_loss", 0)),
        "n_hold": int(sum(v for k, v in reasons.items() if str(k).startswith("hold"))),
    }


def eval_frozen(entries: pd.DataFrame, paths: list, *, rev, rev_min_hold, sl, session_counts: dict) -> dict:
    out_rows = []
    for e, series in zip(entries.itertuples(index=False), paths):
        ex = apply_exit_on_series(
            series,
            side=e.side,
            feat_ret=e.feat_ret,
            entry_fill_dt=e.entry_fill_dt,
            expiry=e.ExpiryDate,
            strike=e.strike,
            take_profit_pct=TP,
            rev_spot_pct=rev,
            stop_loss_pct=sl,
            rev_min_hold_min=rev_min_hold,
        )
        booked = float(ex["return_pct"]) if np.isfinite(ex.get("return_pct", np.nan)) else np.nan
        out_rows.append(
            {
                "TradeDate": e.TradeDate,
                "year": e.year,
                "month": e.month,
                "split": e.split,
                "exit_return_pct": booked,
                "y_booked": int(booked > F.POS_THRESHOLD) if np.isfinite(booked) else np.nan,
                "exit_reason": ex.get("exit_reason"),
            }
        )
    taken = pd.DataFrame(out_rows)
    parts = {}
    for name in ("all", "seen", "unseen", "fwd2026"):
        sub = taken if name == "all" else taken.loc[taken["split"] == name]
        parts[name] = summarize(sub, session_counts[name])

    seen_year_ok = True
    seen_year_sums = {}
    for y in (2022, 2023, 2024, 2025):
        g = taken.loc[(taken["year"] == y) & (taken["split"] == "seen")]
        s = float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum()) if len(g) else 0.0
        seen_year_sums[y] = s
        if s <= 0:
            seen_year_ok = False

    seen, unseen, fwd, tot = parts["seen"], parts["unseen"], parts["fwd2026"], parts["all"]
    return {
        "mode": "frozen_entries",
        "rev": rev if rev is not None else np.nan,
        "rev_min_hold": int(rev_min_hold),
        "sl": sl if sl is not None else np.nan,
        "tp": TP,
        "seen_year_ok": seen_year_ok,
        "seen_sum": seen["sum_ret"],
        "seen_dd": seen["max_dd"],
        "seen_n": seen["n"],
        "unseen_sum": unseen["sum_ret"],
        "unseen_dd": unseen["max_dd"],
        "unseen_n": unseen["n"],
        "fwd_sum": fwd["sum_ret"],
        "fwd_dd": fwd["max_dd"],
        "fwd_n": fwd["n"],
        "all_sum": tot["sum_ret"],
        "all_dd": tot["max_dd"],
        "all_n": tot["n"],
        "all_wr": tot["winrate"],
        "n_rev": tot["n_rev"],
        "n_tp": tot["n_tp"],
        "n_sl": tot["n_sl"],
        "n_hold": tot["n_hold"],
        "seen_y2022": seen_year_sums[2022],
        "seen_y2023": seen_year_sums[2023],
        "seen_y2024": seen_year_sums[2024],
        "seen_y2025": seen_year_sums[2025],
    }


def simulate_full(day_packs: dict, *, rev, rev_min_hold, sl) -> pd.DataFrame:
    clocks = F.CLOCK_TIMES_1M
    rows = []
    for day, by_time in day_packs.items():
        n_taken = 0
        free_at = None
        for clock_t in clocks:
            if n_taken >= MAX_ENTRIES:
                break
            if free_at is not None:
                fill_probe = pd.Timestamp.combine(pd.Timestamp(day).date(), clock_t)
                if fill_probe < free_at:
                    continue
            sig_t = F.signal_time_for_clock(clock_t)
            if sig_t not in by_time:
                continue
            cand = by_time[sig_t]
            m = np.ones(len(cand), dtype=bool)
            for h in ENABLED:
                m &= cand[f"pred_p_{h}"].to_numpy(dtype=float) >= float(THR[h])
            dsp = pd.to_numeric(cand["d_spot_pct_0916"], errors="coerce").to_numpy(dtype=float)
            side_arr = cand["side"].astype(str).str.upper().to_numpy()
            thr_d = float(FORCE_DSP)
            m &= ((side_arr == "CE") & (dsp >= thr_d)) | ((side_arr == "PE") & (dsp <= -thr_d))
            qual = cand.loc[m]
            if qual.empty:
                continue
            ranks = np.mean([qual[f"pred_p_{h}"].to_numpy(dtype=float) for h in ENABLED], axis=0)
            best_sig = qual.iloc[int(np.nanargmax(ranks))]
            side = str(best_sig["side"])
            wing = int(best_sig["wing_k"])
            best = best_sig
            if clock_t in by_time:
                ent = by_time[clock_t]
                hit = ent.loc[(ent["side"].astype(str) == side) & (ent["wing_k"].astype(int) == wing)]
                if not hit.empty:
                    best = hit.iloc[0]
            entry_fill_dt = pd.Timestamp.combine(pd.Timestamp(day).date(), clock_t)
            if free_at is not None and entry_fill_dt < free_at:
                continue
            feat_ret = float(best[F.EXIT_RETURN_COL]) if pd.notna(best[F.EXIT_RETURN_COL]) else np.nan
            series = build_path_series(entry_fill_dt, best_sig["ExpiryDate"], float(best_sig["strike"]), side)
            ex = apply_exit_on_series(
                series,
                side=side,
                feat_ret=feat_ret,
                entry_fill_dt=entry_fill_dt,
                expiry=best_sig["ExpiryDate"],
                strike=float(best_sig["strike"]),
                take_profit_pct=TP,
                rev_spot_pct=rev,
                stop_loss_pct=sl,
                rev_min_hold_min=rev_min_hold,
            )
            booked = float(ex["return_pct"]) if np.isfinite(ex.get("return_pct", np.nan)) else np.nan
            exit_dt = pd.Timestamp(ex.get("exit_datetime", entry_fill_dt + pd.Timedelta(minutes=F.HOLD_MINUTES)))
            free_at = exit_dt + pd.Timedelta(minutes=COOLDOWN)
            n_taken += 1
            td = pd.Timestamp(day).normalize()
            rows.append(
                {
                    "TradeDate": td,
                    "year": int(td.year),
                    "month": int(td.month),
                    "split": split_of(td),
                    "exit_return_pct": booked,
                    "y_booked": int(booked > F.POS_THRESHOLD) if np.isfinite(booked) else np.nan,
                    "exit_reason": ex.get("exit_reason"),
                }
            )
    return pd.DataFrame(rows)


def eval_full(log: pd.DataFrame, session_counts: dict, *, rev, rev_min_hold, sl) -> dict:
    taken = log
    parts = {}
    for name in ("all", "seen", "unseen", "fwd2026"):
        sub = taken if name == "all" else taken.loc[taken["split"] == name]
        parts[name] = summarize(sub, session_counts[name])
    seen_year_ok = True
    for y in (2022, 2023, 2024, 2025):
        g = taken.loc[(taken["year"] == y) & (taken["split"] == "seen")]
        s = float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum()) if len(g) else 0.0
        if s <= 0:
            seen_year_ok = False
    seen, unseen, fwd, tot = parts["seen"], parts["unseen"], parts["fwd2026"], parts["all"]
    return {
        "mode": "full_resim",
        "rev": rev if rev is not None else np.nan,
        "rev_min_hold": int(rev_min_hold),
        "sl": sl if sl is not None else np.nan,
        "tp": TP,
        "seen_year_ok": seen_year_ok,
        "seen_sum": seen["sum_ret"],
        "seen_dd": seen["max_dd"],
        "seen_n": seen["n"],
        "unseen_sum": unseen["sum_ret"],
        "unseen_dd": unseen["max_dd"],
        "unseen_n": unseen["n"],
        "fwd_sum": fwd["sum_ret"],
        "fwd_dd": fwd["max_dd"],
        "fwd_n": fwd["n"],
        "all_sum": tot["sum_ret"],
        "all_dd": tot["max_dd"],
        "all_n": tot["n"],
        "all_wr": tot["winrate"],
        "n_rev": tot["n_rev"],
        "n_tp": tot["n_tp"],
        "n_sl": tot["n_sl"],
        "n_hold": tot["n_hold"],
    }


def build_grid() -> list[dict]:
    rows = []
    for rev in [0.05, 0.10, 0.15, 0.20, 0.50]:
        rows.append({"family": "widen_rev", "rev": rev, "rev_min_hold": 0, "sl": None})
    for mh, rev in itertools.product([2, 3], [0.05, 0.10, 0.15]):
        rows.append({"family": "min_hold_rev", "rev": rev, "rev_min_hold": mh, "sl": None})
    for sl, rev in itertools.product([-3.0, -4.0], [None, 0.05, 0.10, 0.15]):
        rows.append({"family": "prem_sl", "rev": rev, "rev_min_hold": 0, "sl": sl})
    for sl, mh, rev in itertools.product([-3.0, -4.0], [2, 3], [0.05, 0.10]):
        rows.append({"family": "sl_min_hold", "rev": rev, "rev_min_hold": mh, "sl": sl})
    seen, out = set(), []
    for r in rows:
        key = (r["rev"], r["rev_min_hold"], r["sl"])
        if key in seen:
            continue
        seen.add(key)
        out.append(r)
    return out


def sel_ok(r: dict) -> bool:
    return bool(
        r.get("seen_sum", 0) > 0
        and r.get("unseen_sum", 0) > 0
        and r.get("seen_year_ok", False)
        and r.get("seen_n", 0) >= 25
    )


def _jsonable(d):
    if d is None:
        return None
    out = {}
    for k, v in d.items():
        if isinstance(v, (np.floating, float)):
            out[k] = None if np.isnan(v) else float(v)
        elif isinstance(v, (np.integer, int)):
            out[k] = int(v)
        elif isinstance(v, (np.bool_, bool)):
            out[k] = bool(v)
        else:
            try:
                out[k] = None if pd.isna(v) else v
            except Exception:
                out[k] = str(v)
    return out


def _pprint(r: dict) -> None:
    print(
        f"  [{r.get('mode')}] family={r.get('family')} rev={r.get('rev')} mh={r.get('rev_min_hold')} sl={r.get('sl')}\n"
        f"  seen={r.get('seen_sum'):.1f} dd={r.get('seen_dd'):.1f} n={r.get('seen_n')}\n"
        f"  unseen={r.get('unseen_sum'):.1f} dd={r.get('unseen_dd'):.1f} n={r.get('unseen_n')}\n"
        f"  fwd={r.get('fwd_sum'):.1f} all={r.get('all_sum'):.1f} dd={r.get('all_dd'):.1f} n={r.get('all_n')}\n"
        f"  exits R/T/S/H={r.get('n_rev')}/{r.get('n_tp')}/{r.get('n_sl')}/{r.get('n_hold')}",
        flush=True,
    )


def main() -> None:
    t0 = perf_counter()
    entries = load_baseline_entries()
    session_counts = {
        "all": int(entries["TradeDate"].nunique()),
        "seen": int(entries.loc[entries["split"] == "seen", "TradeDate"].nunique()),
        "unseen": int(entries.loc[entries["split"] == "unseen", "TradeDate"].nunique()),
        "fwd2026": int(entries.loc[entries["split"] == "fwd2026", "TradeDate"].nunique()),
    }
    # use calendar sessions from scored book for trade_rate denom
    scored = pd.read_parquet(F.SCORED_PATH, columns=["TradeDate", "Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[pd.to_datetime(scored["Datetime"]) <= F.BT_END]
    days = pd.Series(sorted(scored["TradeDate"].unique()))
    is_seen, is_unseen, is_fwd = F.split_mask(days)
    session_counts = {
        "all": int(len(days)),
        "seen": int(is_seen.sum()),
        "unseen": int(is_unseen.sum()),
        "fwd2026": int(is_fwd.sum()),
    }
    del scored
    gc.collect()

    print(f"Frozen baseline entries n={len(entries)}", flush=True)
    print("Building path series cache...", flush=True)
    paths = []
    for i, e in enumerate(entries.itertuples(index=False), 1):
        paths.append(build_path_series(e.entry_fill_dt, e.ExpiryDate, e.strike, e.side))
        if i % 50 == 0:
            print(f"  paths {i}/{len(entries)}", flush=True)
    print(f"paths ready cached={sum(1 for p in paths if p)} null={sum(1 for p in paths if not p)}", flush=True)

    # sanity: frozen baseline should ~match sheet
    base_chk = eval_frozen(entries, paths, rev=0.05, rev_min_hold=0, sl=None, session_counts=session_counts)
    print(
        f"Frozen baseline check all={base_chk['all_sum']:.2f} (sheet ~531.5) "
        f"ex R/T/H={base_chk['n_rev']}/{base_chk['n_tp']}/{base_chk['n_hold']}",
        flush=True,
    )

    grid = build_grid()
    print(f"Stage1 grid={len(grid)}", flush=True)
    rows = []
    for i, g in enumerate(grid, 1):
        rec = eval_frozen(
            entries,
            paths,
            rev=g["rev"],
            rev_min_hold=g["rev_min_hold"],
            sl=g["sl"],
            session_counts=session_counts,
        )
        rec["family"] = g["family"]
        rec["sel_ok"] = sel_ok(rec)
        rec["joint_su"] = float(rec["seen_sum"]) + float(rec["unseen_sum"])
        rows.append(rec)
        print(
            f"[S1 {i}/{len(grid)}] {g['family']} rev={g['rev']} mh={g['rev_min_hold']} sl={g['sl']} | "
            f"seen={rec['seen_sum']:.1f} dd={rec['seen_dd']:.1f} | un={rec['unseen_sum']:.1f} dd={rec['unseen_dd']:.1f} | "
            f"fwd={rec['fwd_sum']:.1f} all={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} | "
            f"R/T/S/H={rec['n_rev']}/{rec['n_tp']}/{rec['n_sl']}/{rec['n_hold']} sel={rec['sel_ok']}",
            flush=True,
        )

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "stage1_frozen_grid.csv", index=False)

    base = df.loc[(df["rev"] == 0.05) & (df["rev_min_hold"] == 0) & (df["sl"].isna())].iloc[0].to_dict()
    cand = df.loc[df["sel_ok"]].copy()
    if cand.empty:
        cand = df.loc[(df["seen_sum"] > 0) & (df["unseen_sum"] > 0)].copy()
    cand = cand.sort_values(["seen_dd", "joint_su", "all_dd"], ascending=[False, False, False])
    df["score_bal"] = 0.35 * df["seen_sum"] + 0.35 * df["unseen_sum"] + 0.15 * df["fwd_sum"] + 0.15 * df["seen_dd"]
    bal = df.sort_values("score_bal", ascending=False)

    b_joint = float(base["seen_sum"]) + float(base["unseen_sum"])
    keep = df.loc[
        (df["seen_sum"] > 0)
        & (df["unseen_sum"] > 0)
        & (df["joint_su"] >= 0.90 * b_joint)
        & (df["seen_dd"] >= float(base["seen_dd"]))
    ].sort_values(["seen_dd", "joint_su"], ascending=[False, False])

    cand.head(15).to_csv(OUT / "stage1_top_seen_dd.csv", index=False)
    bal.head(15).to_csv(OUT / "stage1_top_balanced.csv", index=False)
    keep.head(15).to_csv(OUT / "stage1_top_mdd_keep_ret.csv", index=False)

    # Stage 2: full resim for baseline + interesting picks
    picks = []
    for src in (cand.head(3), bal.head(3), keep.head(3)):
        for _, r in src.iterrows():
            key = (r["rev"] if pd.notna(r["rev"]) else None, int(r["rev_min_hold"]), r["sl"] if pd.notna(r["sl"]) else None)
            if key not in [(p["rev"], p["rev_min_hold"], p["sl"]) for p in picks]:
                picks.append({"rev": key[0], "rev_min_hold": key[1], "sl": key[2], "family": r["family"]})
    # always include baseline
    if (0.05, 0, None) not in [(p["rev"], p["rev_min_hold"], p["sl"]) for p in picks]:
        picks.insert(0, {"rev": 0.05, "rev_min_hold": 0, "sl": None, "family": "baseline"})

    print(f"\nStage2 full resim n={len(picks)}", flush=True)
    print("Loading day packs...", flush=True)
    scored = pd.read_parquet(F.SCORED_PATH)
    scored["Datetime"] = pd.to_datetime(scored["Datetime"])
    scored["TradeDate"] = pd.to_datetime(scored["TradeDate"]).dt.normalize()
    scored = scored.loc[scored["Datetime"] <= F.BT_END].copy()
    day_packs = F.build_day_packs(scored)
    del scored
    gc.collect()

    full_rows = []
    for i, p in enumerate(picks, 1):
        t1 = perf_counter()
        log = simulate_full(day_packs, rev=p["rev"], rev_min_hold=p["rev_min_hold"], sl=p["sl"])
        rec = eval_full(log, session_counts, rev=p["rev"], rev_min_hold=p["rev_min_hold"], sl=p["sl"])
        rec["family"] = p["family"]
        rec["sel_ok"] = sel_ok({**rec, "seen_year_ok": True})  # year check below
        # proper seen_year_ok
        sy_ok = True
        for y in (2022, 2023, 2024, 2025):
            g = log.loc[(log["year"] == y) & (log["split"] == "seen")]
            if float(pd.to_numeric(g["exit_return_pct"], errors="coerce").sum()) <= 0:
                sy_ok = False
                break
        rec["seen_year_ok"] = sy_ok
        rec["sel_ok"] = sel_ok(rec)
        rec["joint_su"] = float(rec["seen_sum"]) + float(rec["unseen_sum"])
        full_rows.append(rec)
        print(
            f"[S2 {i}/{len(picks)}] {p['family']} rev={p['rev']} mh={p['rev_min_hold']} sl={p['sl']} | "
            f"seen={rec['seen_sum']:.1f} dd={rec['seen_dd']:.1f} | un={rec['unseen_sum']:.1f} | "
            f"fwd={rec['fwd_sum']:.1f} all={rec['all_sum']:.1f} dd={rec['all_dd']:.1f} n={rec['all_n']} | "
            f"R/T/S/H={rec['n_rev']}/{rec['n_tp']}/{rec['n_sl']}/{rec['n_hold']} ({perf_counter()-t1:.1f}s)",
            flush=True,
        )

    df2 = pd.DataFrame(full_rows)
    df2.to_csv(OUT / "stage2_full_resim.csv", index=False)

    summary = {
        "note": "Stage1=frozen baseline entries; Stage2=full entry+cooldown resim for top picks",
        "stage1_baseline": _jsonable(base),
        "stage1_best_seen_dd": _jsonable(cand.iloc[0].to_dict() if len(cand) else None),
        "stage1_best_balanced": _jsonable(bal.iloc[0].to_dict() if len(bal) else None),
        "stage1_best_mdd_keep90": _jsonable(keep.iloc[0].to_dict() if len(keep) else None),
        "stage2": [_jsonable(r) for r in full_rows],
        "elapsed_sec": round(perf_counter() - t0, 1),
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n===== STAGE1 BASELINE =====", flush=True)
    _pprint({**base, "family": "baseline", "mode": "frozen_entries"})
    print("\n===== STAGE1 BEST seen_dd =====", flush=True)
    if len(cand):
        _pprint(cand.iloc[0].to_dict())
    print("\n===== STAGE2 FULL RESIM =====", flush=True)
    cols = [
        "family",
        "rev",
        "rev_min_hold",
        "sl",
        "seen_sum",
        "seen_dd",
        "unseen_sum",
        "unseen_dd",
        "fwd_sum",
        "all_sum",
        "all_dd",
        "all_n",
        "n_rev",
        "n_tp",
        "n_sl",
        "n_hold",
        "sel_ok",
    ]
    print(df2[cols].to_string(index=False), flush=True)
    print(f"\nWrote {OUT}", flush=True)
    print(f"Done in {perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
