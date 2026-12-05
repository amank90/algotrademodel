"""
Rolling 3-model backtest + stop-loss + thr/SL fine-tune helpers.

Uses week-saved models from:
  strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_{m}m/{YYYY-MM-DD}/
  strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_{m}m/{YYYY-MM-DD}/
  strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_{m}m/{YYYY-MM-DD}/

Stop loss: at each path checkpoint, if return_to_pred_pct <= stop_loss → exit
(realized MTM). Checked before path-probability exit.
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from itertools import product
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

# Import shared train helpers
_TRAIN_DIR = Path(__file__).resolve().parent.parent / "training"
if str(_TRAIN_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAIN_DIR))

import train_strangle_new_strategy_lib as T  # noqa: E402


def find_repo_dir(start: Path | None = None) -> Path:
    return T.find_repo_dir(start)


def default_model_dirs(repo: Path, train_months: int = 6) -> dict[str, Path]:
    base = repo / "data" / "models" / "v1" / "nifty"
    m = int(train_months)
    return {
        "entry90": base / f"strangle_fwd_binary_lean_0945_1315_5m_y90_rolling_{m}m",
        "entry120": base / f"strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_{m}m",
        "path": base / f"strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_{m}m",
    }


def list_common_oot_weeks(*model_dirs: Path) -> pd.DataFrame:
    """Intersection of week folders that have lgbm_binary_pos.pkl."""
    sets = []
    for d in model_dirs:
        weeks = {
            p.name
            for p in d.iterdir()
            if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists()
        }
        sets.append(weeks)
    common = sorted(set.intersection(*sets)) if sets else []
    rows = []
    for tag in common:
        mon = pd.Timestamp(tag)
        rows.append({"monday": mon, "friday": mon + pd.Timedelta(days=4), "oot_monday": tag})
    return pd.DataFrame(rows)


def _load_week(model_dir: Path, monday: pd.Timestamp):
    return T._load_week_model(model_dir, monday)


def build_unseen_month_set(
    years: Iterable[int],
    *,
    per_year_months: dict[int, tuple[int, int]] | None = None,
    force_months: list[tuple[int, int]] | None = None,
) -> set[tuple[int, int]]:
    """
    Unseen (year, month) pairs.

    Default: 2 holdout months for 2022–2025; 2026 holdout is Sep–Nov only (via force_months).
    """
    default = {
        2022: (2, 8),   # Feb, Aug
        2023: (3, 9),   # Mar, Sep
        2024: (4, 10),  # Apr, Oct
        2025: (5, 11),  # May, Nov
        # 2026: no default pair — use force_months Sep–Nov
    }
    per = dict(default)
    if per_year_months:
        per.update({k: v for k, v in per_year_months.items() if v is not None})
    out: set[tuple[int, int]] = set()
    for y in years:
        if y in per and per[y] is not None:
            m1, m2 = per[y]
            out.add((int(y), int(m1)))
            out.add((int(y), int(m2)))
    for ym in force_months if force_months is not None else [(2026, 9), (2026, 10), (2026, 11)]:
        out.add((int(ym[0]), int(ym[1])))
    return out


LOT_SIZE = 65
CAPITAL_BASE = 225_000.0


def points_from_return_pct(return_pct: float | np.ndarray | pd.Series) -> float | np.ndarray | pd.Series:
    """Invert return_pct = points * LOT / CAPITAL * 100 → points."""
    return np.asarray(return_pct, dtype=float) * float(CAPITAL_BASE) / (float(LOT_SIZE) * 100.0)


def points_per_trade(trades: pd.DataFrame) -> float:
    """Mean Nifty premium-points per trade: sum_ret*CAPITAL/(100) / (LOT * n)."""
    if trades is None or trades.empty:
        return float("nan")
    r = pd.to_numeric(trades["return_pct"], errors="coerce")
    n = int(r.notna().sum())
    if n <= 0:
        return float("nan")
    # |sum return_% of capital| / (65 * n) with capital units = return_pct/100 * CAPITAL
    total_abs_capital_units = float(np.abs(r.sum()) / 100.0 * float(CAPITAL_BASE))
    return total_abs_capital_units / (float(LOT_SIZE) * float(n))


def split_weeks_seen_unseen(
    weeks: pd.DataFrame,
    unseen_ym: set[tuple[int, int]],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    w = weeks.copy()
    mon = pd.to_datetime(w["monday"])
    key = list(zip(mon.dt.year.astype(int), mon.dt.month.astype(int)))
    mask = [k in unseen_ym for k in key]
    w["split"] = np.where(mask, "unseen", "tune")
    return w.loc[~np.array(mask)].reset_index(drop=True), w.loc[np.array(mask)].reset_index(drop=True)


def _simulate_path_exit(
    steps: pd.DataFrame,
    *,
    thr_path: float,
    stop_loss: float | None,
) -> dict[str, Any]:
    """Walk path steps: hard SL on return_to_pred_pct, else path-prob exit."""
    if steps is None or (isinstance(steps, pd.DataFrame) and steps.empty):
        return {
            "exit_reason": "no_path",
            "return_pct": np.nan,
            "exit_datetime": pd.NaT,
            "pred_datetime_exit_decision": pd.NaT,
            "horizon_min": -1,
            "p_path_at_exit": np.nan,
            "mtm_at_exit": np.nan,
            "n_path_checks": 0,
        }
    # Fast path: prebuilt numpy pack from _build_step_pack
    if isinstance(steps, dict) and "mtm" in steps:
        return _simulate_path_exit_pack(steps, thr_path=float(thr_path), stop_loss=stop_loss)

    exit_reason = "hold_to_last_path"
    exit_row = steps.iloc[-1]
    n_checks = 0
    for _, st in steps.iterrows():
        n_checks += 1
        mtm = float(pd.to_numeric(st.get("return_to_pred_pct"), errors="coerce"))
        p = float(pd.to_numeric(st.get("_p_path"), errors="coerce"))
        if stop_loss is not None and np.isfinite(mtm) and mtm <= float(stop_loss):
            return {
                "exit_reason": "stop_loss",
                "return_pct": float(mtm),
                "exit_datetime": pd.Timestamp(st["exit_datetime"]) if "exit_datetime" in st else pd.Timestamp(st["pred_datetime"]),
                "pred_datetime_exit_decision": pd.Timestamp(st["pred_datetime"]),
                "horizon_min": int(st.get("horizon_min", -1)),
                "p_path_at_exit": p if np.isfinite(p) else np.nan,
                "mtm_at_exit": float(mtm),
                "n_path_checks": n_checks,
            }
        if np.isfinite(p) and p < float(thr_path):
            return {
                "exit_reason": "path_exit",
                "return_pct": float(pd.to_numeric(st.get("return_to_exit_pct"), errors="coerce")),
                "exit_datetime": pd.Timestamp(st["exit_datetime"]),
                "pred_datetime_exit_decision": pd.Timestamp(st["pred_datetime"]),
                "horizon_min": int(st.get("horizon_min", -1)),
                "p_path_at_exit": p,
                "mtm_at_exit": mtm if np.isfinite(mtm) else np.nan,
                "n_path_checks": n_checks,
            }
        exit_row = st

    mtm_last = float(pd.to_numeric(exit_row.get("return_to_pred_pct"), errors="coerce"))
    return {
        "exit_reason": exit_reason,
        "return_pct": float(pd.to_numeric(exit_row.get("return_to_exit_pct"), errors="coerce")),
        "exit_datetime": pd.Timestamp(exit_row["exit_datetime"]),
        "pred_datetime_exit_decision": pd.Timestamp(exit_row["pred_datetime"]),
        "horizon_min": int(exit_row.get("horizon_min", -1)),
        "p_path_at_exit": float(pd.to_numeric(exit_row.get("_p_path"), errors="coerce")),
        "mtm_at_exit": mtm_last if np.isfinite(mtm_last) else np.nan,
        "n_path_checks": n_checks,
    }


def _build_step_pack(
    steps: pd.DataFrame,
    entries: pd.DataFrame | None = None,
) -> dict[int, dict[str, Any]]:
    """One-time numpy packs per trade_id for fast grid thr/SL walks.

    If ``entries`` has ``entry_datetime``, each pack also stores ``delay`` =
    minutes from entry → pred (used for path_min_delay_min gating).
    """
    if steps is None or steps.empty:
        return {}
    s = steps.sort_values(["trade_id", "step_i"])
    pcol = "_p_path" if "_p_path" in s.columns else "p_path"
    has_pe = "pred_path_eff_1h" in s.columns
    has_brk = "pred_sr_break" in s.columns
    entry_map: dict[int, pd.Timestamp] | None = None
    if entries is not None and "entry_datetime" in entries.columns and "trade_id" in entries.columns:
        entry_map = {
            int(tid): pd.Timestamp(ts)
            for tid, ts in zip(
                entries["trade_id"].astype(int),
                pd.to_datetime(entries["entry_datetime"]),
            )
        }
    out: dict[int, dict[str, Any]] = {}
    for tid, g in s.groupby("trade_id", sort=False):
        mtm = pd.to_numeric(g["return_to_pred_pct"], errors="coerce").to_numpy(dtype=np.float64)
        p = pd.to_numeric(g[pcol], errors="coerce").to_numpy(dtype=np.float64)
        rex = pd.to_numeric(g["return_to_exit_pct"], errors="coerce").to_numpy(dtype=np.float64)
        exit_dt = pd.to_datetime(g["exit_datetime"]).to_numpy()
        pred_dt = pd.to_datetime(g["pred_datetime"]).to_numpy()
        if "horizon_min" in g.columns:
            hor = pd.to_numeric(g["horizon_min"], errors="coerce").fillna(-1).to_numpy(dtype=np.int64)
        else:
            hor = np.full(len(g), -1, dtype=np.int64)
        pack: dict[str, Any] = {
            "mtm": mtm,
            "p": p,
            "rex": rex,
            "exit_dt": exit_dt,
            "pred_dt": pred_dt,
            "hor": hor,
        }
        if has_pe:
            pack["pe1h"] = pd.to_numeric(g["pred_path_eff_1h"], errors="coerce").to_numpy(dtype=np.float64)
        if has_brk:
            pack["brk"] = pd.to_numeric(g["pred_sr_break"], errors="coerce").fillna(0).to_numpy(dtype=np.float64)
        if entry_map is not None and int(tid) in entry_map:
            ent = entry_map[int(tid)]
            delay = ((pd.to_datetime(g["pred_datetime"]) - ent).dt.total_seconds() / 60.0).to_numpy(
                dtype=np.float64
            )
            pack["delay"] = delay
        out[int(tid)] = pack
    return out


def _simulate_path_exit_pack(
    pack: dict[str, Any],
    *,
    thr_path: float,
    stop_loss: float | None,
    path_eff_exit_max: float | None = None,
    sr_break_exit: bool = False,
    path_min_delay_min: float | int | None = None,
) -> dict[str, Any]:
    """Walk path checkpoints; optional ``path_min_delay_min`` skips early preds.

    Example: path_min_delay_min=120 → first path p / S/R decision at entry+2h
    (entry 09:50 → first check 11:50). 5m hard SL overlays stay outside this pack.
    """
    mtm = pack["mtm"]
    p = pack["p"]
    rex = pack["rex"]
    pe1h = pack.get("pe1h")
    brk = pack.get("brk")
    delay = pack.get("delay")
    n = len(mtm)
    if n == 0:
        return {
            "exit_reason": "no_path",
            "return_pct": np.nan,
            "exit_datetime": pd.NaT,
            "pred_datetime_exit_decision": pd.NaT,
            "horizon_min": -1,
            "p_path_at_exit": np.nan,
            "mtm_at_exit": np.nan,
            "n_path_checks": 0,
        }
    sl = None if stop_loss is None else float(stop_loss)
    thr = float(thr_path)
    pe_max = None if path_eff_exit_max is None else float(path_eff_exit_max)
    min_delay = None if path_min_delay_min is None else float(path_min_delay_min)

    start_i = 0
    if min_delay is not None and delay is not None:
        ok = np.flatnonzero(np.asarray(delay, dtype=np.float64) >= min_delay)
        if len(ok) == 0:
            # No check at/after delay — hold through last path step (no p_path exit).
            i = n - 1
            mi = mtm[i]
            return {
                "exit_reason": "hold_to_last_path_no_delay_check",
                "return_pct": float(rex[i]),
                "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
                "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
                "horizon_min": int(pack["hor"][i]),
                "p_path_at_exit": float(p[i]) if np.isfinite(p[i]) else np.nan,
                "mtm_at_exit": float(mi) if np.isfinite(mi) else np.nan,
                "n_path_checks": 0,
            }
        start_i = int(ok[0])

    n_checks = 0
    for i in range(start_i, n):
        mi = mtm[i]
        pi = p[i]
        # Path MTM SL can still fire on gated steps only (after delay).
        if sl is not None and np.isfinite(mi) and mi <= sl:
            return {
                "exit_reason": "stop_loss",
                "return_pct": float(mi),
                "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
                "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
                "horizon_min": int(pack["hor"][i]),
                "p_path_at_exit": float(pi) if np.isfinite(pi) else np.nan,
                "mtm_at_exit": float(mi),
                "n_path_checks": n_checks + 1,
            }
        n_checks += 1
        if sr_break_exit and brk is not None and np.isfinite(brk[i]) and brk[i] > 0:
            return {
                "exit_reason": "sr_break_exit",
                "return_pct": float(rex[i]),
                "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
                "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
                "horizon_min": int(pack["hor"][i]),
                "p_path_at_exit": float(pi) if np.isfinite(pi) else np.nan,
                "mtm_at_exit": float(mi) if np.isfinite(mi) else np.nan,
                "n_path_checks": n_checks,
            }
        if pe_max is not None and pe1h is not None and np.isfinite(pe1h[i]) and pe1h[i] > pe_max:
            return {
                "exit_reason": "trend_path_eff_exit",
                "return_pct": float(rex[i]),
                "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
                "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
                "horizon_min": int(pack["hor"][i]),
                "p_path_at_exit": float(pi) if np.isfinite(pi) else np.nan,
                "mtm_at_exit": float(mi) if np.isfinite(mi) else np.nan,
                "n_path_checks": n_checks,
            }
        if np.isfinite(pi) and pi < thr:
            return {
                "exit_reason": "path_exit",
                "return_pct": float(rex[i]),
                "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
                "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
                "horizon_min": int(pack["hor"][i]),
                "p_path_at_exit": float(pi),
                "mtm_at_exit": float(mi) if np.isfinite(mi) else np.nan,
                "n_path_checks": n_checks,
            }
    i = n - 1
    mi = mtm[i]
    return {
        "exit_reason": "hold_to_last_path",
        "return_pct": float(rex[i]),
        "exit_datetime": pd.Timestamp(pack["exit_dt"][i]),
        "pred_datetime_exit_decision": pd.Timestamp(pack["pred_dt"][i]),
        "horizon_min": int(pack["hor"][i]),
        "p_path_at_exit": float(p[i]) if np.isfinite(p[i]) else np.nan,
        "mtm_at_exit": float(mi) if np.isfinite(mi) else np.nan,
        "n_path_checks": n_checks if n_checks else n,
    }


def backtest_weeks(
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry90_dir: Path,
    entry120_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    thr90: float | None = None,
    thr120: float | None = None,
    thr_path: float | None = None,
    stop_loss: float | None = None,
    path_exit_thr_floor: float = 0.50,
    entry_clocks: tuple[str, ...] | list[str] | None = ("09:45",),
    quiet: bool = False,
) -> pd.DataFrame:
    """
    Rolling weekly backtest (same entry rule as W4 notebook) + optional hard stop.

    thr* = None → Val-chosen from that week's chosen_threshold.json
    stop_loss: e.g. -0.5 → exit when path MTM (return_to_pred_pct) <= -0.5
    """
    trades: list[dict] = []
    for i, (_, w) in enumerate(oot_weeks.iterrows()):
        mon = pd.Timestamp(w["monday"])
        fri = pd.Timestamp(w["friday"])
        tag = mon.strftime("%Y-%m-%d")
        try:
            m90, f90, thr90_v, _ = _load_week(entry90_dir, mon)
            m120, f120, thr120_v, _ = _load_week(entry120_dir, mon)
            mp, fp, thr_p_v, _ = _load_week(path_dir, mon)
        except FileNotFoundError as exc:
            if not quiet:
                print(f"  skip {tag}: missing model ({exc})")
            continue

        t90 = float(thr90_v if thr90 is None else thr90)
        t120 = float(thr120_v if thr120 is None else thr120)
        if thr_path is None:
            tp = max(float(thr_p_v), float(path_exit_thr_floor))
        else:
            tp = float(thr_path)

        fwd = fwd_raw.loc[
            (fwd_raw["TradeDate"] >= mon.normalize()) & (fwd_raw["TradeDate"] <= fri.normalize())
        ].copy()
        if fwd.empty:
            continue
        if entry_clocks is not None:
            allow = {str(t).strip() for t in entry_clocks}
            hm = pd.to_datetime(fwd["Datetime"]).dt.strftime("%H:%M")
            fwd = fwd.loc[hm.isin(allow)].copy()
            if fwd.empty:
                continue

        # labels only needed as non-null masks for xy
        if "y_pos_90m" not in fwd.columns:
            fwd = T.apply_pos_label(fwd, "y_pos_90m", "return_90m_pct", 0.0)
        if "y_pos_120m" not in fwd.columns:
            fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.0)
        ok = (
            pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
            & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
        )
        sub = fwd.loc[ok].copy()
        if sub.empty:
            continue

        cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
        cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        Xs90, _ = T.xy(sub, f90, "y_pos_90m", cat90)
        Xs120, _ = T.xy(sub, f120, "y_pos_120m", cat120)
        sub["_p90"] = T.predict_proba(m90, Xs90)
        sub["_p120"] = T.predict_proba(m120, Xs120)
        sub["_both"] = (sub["_p90"] >= t90) & (sub["_p120"] >= t120)
        sub["_score"] = np.minimum(sub["_p90"], sub["_p120"])

        path = path_raw.loc[
            (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
            & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
        ]

        for day, gday in sub.groupby("TradeDate", sort=True):
            gpass = gday.loc[gday["_both"]]
            if gpass.empty:
                continue
            t0 = gpass["Datetime"].min()
            cand = gpass.loc[gpass["Datetime"] == t0]
            row = cand.sort_values("_score", ascending=False).iloc[0]
            pe, ce = float(row["pe_strike"]), float(row["ce_strike"])
            exp = pd.Timestamp(row["ExpiryDate"]).normalize()
            entry_ts = pd.Timestamp(row["Datetime"])

            steps = path.loc[
                (pd.to_datetime(path["entry_datetime"]) == entry_ts)
                & (path["pe_strike"].astype(float) == pe)
                & (path["ce_strike"].astype(float) == ce)
                & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
            ].sort_values(["pred_datetime", "horizon_min"])

            if steps.empty:
                trades.append(
                    {
                        "oot_monday": tag,
                        "TradeDate": pd.Timestamp(day),
                        "year": int(pd.Timestamp(day).year),
                        "month": int(pd.Timestamp(day).month),
                        "entry_datetime": entry_ts,
                        "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                        "pe_strike": pe,
                        "ce_strike": ce,
                        "ExpiryDate": exp,
                        "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                        "p90": float(row["_p90"]),
                        "p120": float(row["_p120"]),
                        "thr90": t90,
                        "thr120": t120,
                        "thr_path": tp,
                        "stop_loss": stop_loss,
                        "exit_reason": "no_path_fallback_120m",
                        "return_pct": float(row.get("return_120m_pct", np.nan)),
                        "p_path_at_exit": np.nan,
                        "mtm_at_exit": np.nan,
                        "n_path_checks": 0,
                        "horizon_min": 120,
                    }
                )
                continue

            steps = steps.copy()
            if "y_pos_exit" not in steps.columns:
                steps["y_pos_exit"] = 0
            catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
            Xp, _ = T.xy(steps, fp, "y_pos_exit", catp)
            steps["_p_path"] = T.predict_proba(mp, Xp)
            ex = _simulate_path_exit(steps, thr_path=tp, stop_loss=stop_loss)
            trades.append(
                {
                    "oot_monday": tag,
                    "TradeDate": pd.Timestamp(day),
                    "year": int(pd.Timestamp(day).year),
                    "month": int(pd.Timestamp(day).month),
                    "entry_datetime": entry_ts,
                    "exit_datetime": ex["exit_datetime"],
                    "pred_datetime_exit_decision": ex["pred_datetime_exit_decision"],
                    "horizon_min": ex["horizon_min"],
                    "pe_strike": pe,
                    "ce_strike": ce,
                    "ExpiryDate": exp,
                    "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                    "p90": float(row["_p90"]),
                    "p120": float(row["_p120"]),
                    "thr90": t90,
                    "thr120": t120,
                    "thr_path": tp,
                    "stop_loss": stop_loss,
                    "exit_reason": ex["exit_reason"],
                    "return_pct": ex["return_pct"],
                    "p_path_at_exit": ex["p_path_at_exit"],
                    "mtm_at_exit": ex["mtm_at_exit"],
                    "n_path_checks": ex["n_path_checks"],
                }
            )

        if not quiet and ((i + 1) % 10 == 0 or i == 0):
            print(f"  [{i+1}/{len(oot_weeks)}] {tag} trades={len(trades)}")
        del m90, m120, mp, fwd, sub, path
        gc.collect()

    return pd.DataFrame(trades)


def summarize_trades(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["win"] = pd.to_numeric(t["return_pct"], errors="coerce") > 0
    g = t.groupby("oot_monday", sort=True).agg(
        n_trades=("return_pct", "size"),
        winrate=("win", "mean"),
        mean_ret=("return_pct", "mean"),
        median_ret=("return_pct", "median"),
        sum_ret=("return_pct", "sum"),
        path_exits=("exit_reason", lambda s: float((s == "path_exit").mean())),
        stop_exits=("exit_reason", lambda s: float((s == "stop_loss").mean())),
    )
    return g.reset_index()


def summarize_overall(trades: pd.DataFrame) -> dict[str, float]:
    if trades is None or trades.empty:
        return {
            "n_trades": 0.0,
            "winrate": np.nan,
            "mean_ret": np.nan,
            "sum_ret": np.nan,
            "median_ret": np.nan,
            "frac_stop_loss": np.nan,
            "frac_path_exit": np.nan,
        }
    r = pd.to_numeric(trades["return_pct"], errors="coerce")
    return {
        "n_trades": float(len(trades)),
        "winrate": float((r > 0).mean()),
        "mean_ret": float(r.mean()),
        "sum_ret": float(r.sum()),
        "median_ret": float(r.median()),
        "frac_stop_loss": float((trades["exit_reason"] == "stop_loss").mean()),
        "frac_path_exit": float((trades["exit_reason"] == "path_exit").mean()),
    }


def summarize_by_year(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    t["year"] = pd.to_datetime(t["TradeDate"]).dt.year
    t["win"] = pd.to_numeric(t["return_pct"], errors="coerce") > 0
    return (
        t.groupby("year", sort=True)
        .agg(
            n_trades=("return_pct", "size"),
            winrate=("win", "mean"),
            mean_ret=("return_pct", "mean"),
            sum_ret=("return_pct", "sum"),
        )
        .reset_index()
    )


def summarize_by_month(trades: pd.DataFrame) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()
    t = trades.copy()
    td = pd.to_datetime(t["TradeDate"])
    t["year"] = td.dt.year
    t["month"] = td.dt.month
    t["win"] = pd.to_numeric(t["return_pct"], errors="coerce") > 0
    return (
        t.groupby(["year", "month"], sort=True)
        .agg(
            n_trades=("return_pct", "size"),
            winrate=("win", "mean"),
            mean_ret=("return_pct", "mean"),
            sum_ret=("return_pct", "sum"),
        )
        .reset_index()
    )


def objective_score(
    trades: pd.DataFrame,
    *,
    min_trades: int = 40,
    mean_ret_weight: float = 3.0,
    yearly_min_weight: float = 1.0,
) -> dict[str, float]:
    """
    Fine-tune score: total return + emphasis on points/trade + yearly consistency.
    Invalid (too few trades) → -inf.
    """
    ov = summarize_overall(trades)
    if ov["n_trades"] < float(min_trades) or not np.isfinite(ov["sum_ret"]):
        return {**ov, "score": -np.inf, "yearly_mean_sum": np.nan, "yearly_min_sum": np.nan}
    y = summarize_by_year(trades)
    yearly_mean_sum = float(y["sum_ret"].mean()) if len(y) else np.nan
    yearly_min_sum = float(y["sum_ret"].min()) if len(y) else np.nan
    score = (
        float(ov["sum_ret"])
        + float(mean_ret_weight) * float(ov["mean_ret"])
        + float(yearly_min_weight) * (yearly_min_sum if np.isfinite(yearly_min_sum) else 0.0)
    )
    return {
        **ov,
        "yearly_mean_sum": yearly_mean_sum,
        "yearly_min_sum": yearly_min_sum,
        "score": float(score),
    }


def materialize_scored_book(
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry90_dir: Path,
    entry120_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    entry_clocks: tuple[str, ...] | list[str] | None = ("09:45",),
    out_dir: Path | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Score every week once: entry candidates + path steps with p_path.
    Enables fast thr/SL grid without reloading models.
    """
    entry_rows: list[dict] = []
    step_rows: list[dict] = []
    trade_id = 0

    for i, (_, w) in enumerate(oot_weeks.iterrows()):
        mon = pd.Timestamp(w["monday"])
        fri = pd.Timestamp(w["friday"])
        tag = mon.strftime("%Y-%m-%d")
        try:
            m90, f90, thr90_v, _ = _load_week(entry90_dir, mon)
            m120, f120, thr120_v, _ = _load_week(entry120_dir, mon)
            mp, fp, thr_p_v, _ = _load_week(path_dir, mon)
        except FileNotFoundError:
            if not quiet:
                print(f"  skip score {tag}: missing model")
            continue

        fwd = fwd_raw.loc[
            (fwd_raw["TradeDate"] >= mon.normalize()) & (fwd_raw["TradeDate"] <= fri.normalize())
        ].copy()
        if fwd.empty:
            continue
        if entry_clocks is not None:
            allow = {str(t).strip() for t in entry_clocks}
            hm = pd.to_datetime(fwd["Datetime"]).dt.strftime("%H:%M")
            fwd = fwd.loc[hm.isin(allow)].copy()
            if fwd.empty:
                continue
        if "y_pos_90m" not in fwd.columns:
            fwd = T.apply_pos_label(fwd, "y_pos_90m", "return_90m_pct", 0.0)
        if "y_pos_120m" not in fwd.columns:
            fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.0)
        ok = (
            pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
            & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
        )
        sub = fwd.loc[ok].copy()
        if sub.empty:
            continue

        cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
        cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        Xs90, _ = T.xy(sub, f90, "y_pos_90m", cat90)
        Xs120, _ = T.xy(sub, f120, "y_pos_120m", cat120)
        sub["_p90"] = T.predict_proba(m90, Xs90)
        sub["_p120"] = T.predict_proba(m120, Xs120)
        sub["_score"] = np.minimum(sub["_p90"], sub["_p120"])

        path = path_raw.loc[
            (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
            & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
        ]

        for day, gday in sub.groupby("TradeDate", sort=True):
            # One candidate per clock (best wing by score) so thr/reentry can pick later entries
            for entry_ts, gclk in gday.groupby("Datetime", sort=True):
                row = gclk.sort_values("_score", ascending=False).iloc[0]
                pe, ce = float(row["pe_strike"]), float(row["ce_strike"])
                exp = pd.Timestamp(row["ExpiryDate"]).normalize()
                entry_ts = pd.Timestamp(entry_ts)
                trade_id += 1
                tid = trade_id
                entry_rows.append(
                    {
                        "trade_id": tid,
                        "oot_monday": tag,
                        "TradeDate": pd.Timestamp(day),
                        "year": int(pd.Timestamp(day).year),
                        "month": int(pd.Timestamp(day).month),
                        "entry_datetime": entry_ts,
                        "entry_hm": entry_ts.strftime("%H:%M"),
                        "pe_strike": pe,
                        "ce_strike": ce,
                        "ExpiryDate": exp,
                        "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                        "p90": float(row["_p90"]),
                        "p120": float(row["_p120"]),
                        "score": float(row["_score"]),
                        "return_120m_pct": float(row.get("return_120m_pct", np.nan)),
                        "val_thr90": float(thr90_v),
                        "val_thr120": float(thr120_v),
                        "val_thr_path": float(thr_p_v),
                    }
                )

                steps = path.loc[
                    (pd.to_datetime(path["entry_datetime"]) == entry_ts)
                    & (path["pe_strike"].astype(float) == pe)
                    & (path["ce_strike"].astype(float) == ce)
                    & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
                ].sort_values(["pred_datetime", "horizon_min"])
                if steps.empty:
                    continue
                steps = steps.copy()
                if "y_pos_exit" not in steps.columns:
                    steps["y_pos_exit"] = 0
                catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
                Xp, _ = T.xy(steps, fp, "y_pos_exit", catp)
                p_path = T.predict_proba(mp, Xp)
                for j, (_, st) in enumerate(steps.iterrows()):
                    step_rows.append(
                        {
                            "trade_id": tid,
                            "step_i": j,
                            "pred_datetime": pd.Timestamp(st["pred_datetime"]),
                            "exit_datetime": pd.Timestamp(st["exit_datetime"]),
                            "horizon_min": int(st.get("horizon_min", -1)),
                            "p_path": float(p_path[j]),
                            "return_to_pred_pct": float(
                                pd.to_numeric(st.get("return_to_pred_pct"), errors="coerce")
                            ),
                            "return_to_exit_pct": float(
                                pd.to_numeric(st.get("return_to_exit_pct"), errors="coerce")
                            ),
                        }
                    )

        if not quiet and ((i + 1) % 10 == 0 or i == 0):
            print(f"  scored [{i+1}/{len(oot_weeks)}] {tag} entries={len(entry_rows)} steps={len(step_rows)}")
        del m90, m120, mp, fwd, sub, path
        gc.collect()

    entries = pd.DataFrame(entry_rows)
    steps = pd.DataFrame(step_rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        entries.to_parquet(out_dir / "scored_entries.parquet", index=False)
        steps.to_parquet(out_dir / "scored_path_steps.parquet", index=False)
        print("Wrote scored book ->", out_dir)
    return entries, steps


def _trade_dict_from_row(
    row: pd.Series | dict[str, Any],
    *,
    thr90: float,
    thr120: float,
    thr_path: float,
    stop_loss: float | None,
    step_map: dict[int, Any],
    entry_i: int = 1,
    path_eff_exit_max: float | None = None,
    sr_break_exit: bool = False,
) -> dict[str, Any]:
    get = row.get if hasattr(row, "get") else lambda k, d=None: row[k] if k in row.index else d
    tid = int(get("trade_id"))
    st = step_map.get(tid)
    entry_dt = pd.Timestamp(get("entry_datetime"))
    base = {
        "oot_monday": get("oot_monday"),
        "TradeDate": pd.Timestamp(get("TradeDate")),
        "year": int(get("year")),
        "month": int(get("month")),
        "entry_datetime": entry_dt,
        "entry_hm": entry_dt.strftime("%H:%M"),
        "pe_strike": float(get("pe_strike")),
        "ce_strike": float(get("ce_strike")),
        "ExpiryDate": pd.Timestamp(get("ExpiryDate")),
        "wing_k": int(get("wing_k")),
        "p90": float(get("p90")),
        "p120": float(get("p120")),
        "thr90": float(thr90),
        "thr120": float(thr120),
        "thr_path": float(thr_path),
        "stop_loss": stop_loss,
        "entry_i": int(entry_i),
    }
    if st is None or (isinstance(st, pd.DataFrame) and st.empty):
        return {
            **base,
            "exit_datetime": entry_dt + pd.Timedelta(minutes=120),
            "exit_reason": "no_path_fallback_120m",
            "return_pct": float(get("return_120m_pct", np.nan)),
            "p_path_at_exit": np.nan,
            "mtm_at_exit": np.nan,
            "n_path_checks": 0,
            "horizon_min": 120,
            "pred_datetime_exit_decision": pd.NaT,
        }
    if isinstance(st, dict):
        ex = _simulate_path_exit_pack(
            st,
            thr_path=float(thr_path),
            stop_loss=stop_loss,
            path_eff_exit_max=path_eff_exit_max,
            sr_break_exit=sr_break_exit,
        )
    else:
        sim = st.rename(columns={"p_path": "_p_path"}) if "p_path" in st.columns and "_p_path" not in st.columns else st
        ex = _simulate_path_exit(sim, thr_path=float(thr_path), stop_loss=stop_loss)
    return {
        **base,
        "exit_datetime": ex["exit_datetime"],
        "pred_datetime_exit_decision": ex["pred_datetime_exit_decision"],
        "horizon_min": ex["horizon_min"],
        "exit_reason": ex["exit_reason"],
        "return_pct": ex["return_pct"],
        "p_path_at_exit": ex["p_path_at_exit"],
        "mtm_at_exit": ex["mtm_at_exit"],
        "n_path_checks": ex["n_path_checks"],
    }


def _apply_entry_trend_filters(
    e: pd.DataFrame,
    *,
    path_eff_1h_max: float | None = None,
    move_vs_r5_max: float | None = None,
    block_sess_break: bool = False,
    block_roll15_break: bool = False,
    max_sr_mins_15: float | None = None,
    max_sr_mins_30: float | None = None,
) -> pd.DataFrame:
    """Drop entry candidates in trending / S-R-break regimes (sell-strangle hostile)."""
    if e.empty:
        return e
    m = pd.Series(True, index=e.index)
    if path_eff_1h_max is not None and "path_eff_1h" in e.columns:
        pe = pd.to_numeric(e["path_eff_1h"], errors="coerce")
        m &= pe.isna() | (pe <= float(path_eff_1h_max))
    if move_vs_r5_max is not None and "move_vs_r5" in e.columns:
        mv = pd.to_numeric(e["move_vs_r5"], errors="coerce")
        m &= mv.isna() | (mv <= float(move_vs_r5_max))
    if block_sess_break and "broke_sess_high" in e.columns and "broke_sess_low" in e.columns:
        m &= (pd.to_numeric(e["broke_sess_high"], errors="coerce").fillna(0) <= 0) & (
            pd.to_numeric(e["broke_sess_low"], errors="coerce").fillna(0) <= 0
        )
    if block_roll15_break and "broke_roll15_high" in e.columns and "broke_roll15_low" in e.columns:
        m &= (pd.to_numeric(e["broke_roll15_high"], errors="coerce").fillna(0) <= 0) & (
            pd.to_numeric(e["broke_roll15_low"], errors="coerce").fillna(0) <= 0
        )
    if max_sr_mins_15 is not None and "mins_below_support_15" in e.columns:
        below = pd.to_numeric(e["mins_below_support_15"], errors="coerce").fillna(0)
        above = (
            pd.to_numeric(e["mins_above_resist_15"], errors="coerce").fillna(0)
            if "mins_above_resist_15" in e.columns
            else 0
        )
        m &= (below + above) <= float(max_sr_mins_15)
    if max_sr_mins_30 is not None and "mins_below_support_30" in e.columns:
        below30 = pd.to_numeric(e["mins_below_support_30"], errors="coerce").fillna(0)
        above30 = (
            pd.to_numeric(e["mins_above_resist_30"], errors="coerce").fillna(0)
            if "mins_above_resist_30" in e.columns
            else 0
        )
        m &= (below30 + above30) <= float(max_sr_mins_30)
    return e.loc[m]


def simulate_from_scored_book(
    entries: pd.DataFrame,
    steps: pd.DataFrame | dict[int, Any] | None,
    *,
    thr90: float,
    thr120: float,
    thr_path: float,
    stop_loss: float | None = None,
    allow_reentry: bool = False,
    max_entries_per_day: int = 1,
    reentry_cooldown_min: int = 0,
    step_pack: dict[int, Any] | None = None,
    path_eff_1h_max: float | None = None,
    move_vs_r5_max: float | None = None,
    block_sess_break: bool = False,
    block_roll15_break: bool = False,
    max_sr_mins_15: float | None = None,
    path_eff_exit_max: float | None = None,
    sr_break_exit: bool = False,
) -> pd.DataFrame:
    """Apply thr/SL to a pre-scored book.

    Default: first qualifying clock each day.
    With allow_reentry: after exit, take next qualifying clock (same day) up to max_entries_per_day.
    Optional trend/S-R entry filters and early exits when steps are enriched.
    """
    if entries is None or entries.empty:
        return pd.DataFrame()
    e = entries.loc[(entries["p90"] >= float(thr90)) & (entries["p120"] >= float(thr120))]
    if e.empty:
        return pd.DataFrame()
    e = _apply_entry_trend_filters(
        e,
        path_eff_1h_max=path_eff_1h_max,
        move_vs_r5_max=move_vs_r5_max,
        block_sess_break=block_sess_break,
        block_roll15_break=block_roll15_break,
        max_sr_mins_15=max_sr_mins_15,
    )
    if e.empty:
        return pd.DataFrame()

    e = e.sort_values(["TradeDate", "entry_datetime", "score"], ascending=[True, True, False])
    # de-dupe same clock: best score already if materialize did one/clock; keep first
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")

    if step_pack is not None:
        step_map = step_pack
    elif isinstance(steps, dict):
        step_map = steps
    elif steps is not None and not getattr(steps, "empty", True):
        cached = getattr(steps, "attrs", {}).get("_step_pack_cache")
        if isinstance(cached, dict):
            step_map = cached
        else:
            step_map = _build_step_pack(steps)
            try:
                steps.attrs["_step_pack_cache"] = step_map
            except Exception:
                pass
    else:
        step_map = {}

    max_n = int(max_entries_per_day) if allow_reentry else 1
    max_n = max(1, max_n)
    cooldown = pd.Timedelta(minutes=int(reentry_cooldown_min))

    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for row in gday.itertuples(index=False):
            entry_ts = pd.Timestamp(row.entry_datetime)
            if entry_ts < next_ok:
                continue
            n_taken += 1
            tr = _trade_dict_from_row(
                row._asdict() if hasattr(row, "_asdict") else row,
                thr90=thr90,
                thr120=thr120,
                thr_path=thr_path,
                stop_loss=stop_loss,
                step_map=step_map,
                entry_i=n_taken,
                path_eff_exit_max=path_eff_exit_max,
                sr_break_exit=sr_break_exit,
            )
            trades.append(tr)
            if n_taken >= max_n:
                break
            # reentry only after this trade's exit (+ cooldown)
            exit_ts = pd.Timestamp(tr["exit_datetime"])
            if pd.isna(exit_ts):
                break
            next_ok = exit_ts + cooldown
    return pd.DataFrame(trades)


def materialize_scored_book_yearly(
    repo: Path,
    *,
    entry90_dir: Path,
    entry120_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    train_months: int = 6,
    entry_clocks: tuple[str, ...] | list[str] | None = ("09:45",),
    out_dir: Path | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memory-safe scored book: load FWD+PATH one calendar year at a time."""
    years = sorted(pd.to_datetime(oot_weeks["monday"]).dt.year.unique())
    all_e: list[pd.DataFrame] = []
    all_s: list[pd.DataFrame] = []
    tid_offset = 0

    cfg90 = T.cfg_entry_90m(repo, train_months=train_months, nearest_only=True, pos_threshold=0.1)
    cfg_path = T.cfg_path_hold(repo, train_months=train_months, nearest_only=True, pos_threshold=0.2)

    for y in years:
        w_y = oot_weeks.loc[pd.to_datetime(oot_weeks["monday"]).dt.year == int(y)].copy()
        if w_y.empty:
            continue
        start = pd.Timestamp(f"{y}-01-01")
        end = pd.Timestamp(f"{y}-12-31")
        print(f"\n=== score year {y} weeks={len(w_y)} ===")
        fwd = T.load_combine_span(cfg90, start, end)
        fwd = T.apply_pos_label(fwd, "y_pos_90m", "return_90m_pct", 0.1)
        fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.15)
        path = T.load_combine_span(cfg_path, start, end)
        e, s = materialize_scored_book(
            fwd_raw=fwd,
            path_raw=path,
            entry90_dir=entry90_dir,
            entry120_dir=entry120_dir,
            path_dir=path_dir,
            oot_weeks=w_y,
            entry_clocks=entry_clocks,
            out_dir=None,
            quiet=quiet,
        )
        del fwd, path
        gc.collect()
        if len(e):
            e = e.copy()
            e["trade_id"] = e["trade_id"].astype(int) + tid_offset
            if len(s):
                s = s.copy()
                s["trade_id"] = s["trade_id"].astype(int) + tid_offset
            tid_offset = int(e["trade_id"].max())
            all_e.append(e)
            if len(s):
                all_s.append(s)
        print(f"  year {y} done | entries so far {sum(len(x) for x in all_e)}")

    entries = pd.concat(all_e, ignore_index=True) if all_e else pd.DataFrame()
    steps = pd.concat(all_s, ignore_index=True) if all_s else pd.DataFrame()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(entries):
            entries.to_parquet(out_dir / "scored_entries.parquet", index=False)
        if len(steps):
            steps.to_parquet(out_dir / "scored_path_steps.parquet", index=False)
        meta = {
            "n_entries": int(len(entries)),
            "n_steps": int(len(steps)),
            "years": [int(x) for x in years],
        }
        (out_dir / "scored_book_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Wrote scored book ->", out_dir)
    return entries, steps


def default_entry_clocks_15m() -> tuple[str, ...]:
    """09:45–13:15 every 15m (matches fwd combine window)."""
    out = []
    for h in range(9, 14):
        for m in (0, 15, 30, 45):
            if h == 9 and m < 45:
                continue
            if h == 13 and m > 15:
                continue
            out.append(f"{h:02d}:{m:02d}")
    return tuple(out)


def default_entry_clocks_5m() -> tuple[str, ...]:
    """09:45–13:15 every 5m (full lean FWD combine grain)."""
    out = []
    for h in range(9, 14):
        for m in range(0, 60, 5):
            if h == 9 and m < 45:
                continue
            if h == 13 and m > 15:
                continue
            out.append(f"{h:02d}:{m:02d}")
    return tuple(out)


def fine_tune_grid(
    entries: pd.DataFrame,
    steps: pd.DataFrame,
    *,
    tune_mask: pd.Series | np.ndarray | None = None,
    thr_entry_grid: list[float] | None = None,
    thr_path_grid: list[float] | None = None,
    stop_loss_grid: list[float | None] | None = None,
    min_trades: int = 40,
    mean_ret_weight: float = 3.0,
    maximize_sum_ret: bool = False,
    allow_reentry: bool = False,
    max_entries_per_day: int = 1,
    reentry_cooldown_min: int = 0,
    min_yearly_sum: float | None = None,
) -> pd.DataFrame:
    """Grid search thr/SL on tune split of scored book.

    maximize_sum_ret=True → score = sum_ret (optionally require yearly_min_sum >= min_yearly_sum).
    """
    thr_entry_grid = thr_entry_grid or [0.45, 0.50, 0.55, 0.60, 0.65, 0.70]
    thr_path_grid = thr_path_grid or [0.40, 0.45, 0.50, 0.55, 0.60]
    stop_loss_grid = stop_loss_grid if stop_loss_grid is not None else [None, -0.40, -0.50, -0.60, -0.70, -0.80]

    ent = entries
    if tune_mask is not None:
        ent = entries.loc[tune_mask].copy()
    tids = set(ent["trade_id"].astype(int))
    if isinstance(steps, dict):
        pack = {int(k): v for k, v in steps.items() if int(k) in tids}
        st = None
    elif steps is not None and len(steps):
        st = steps.loc[steps["trade_id"].astype(int).isin(tids)]
        pack = _build_step_pack(st)
    else:
        st = steps
        pack = {}

    combos = list(product(thr_entry_grid, thr_path_grid, stop_loss_grid))
    rows = []
    for i, (te, tp, sl) in enumerate(combos, 1):
        trades = simulate_from_scored_book(
            ent,
            st,
            thr90=te,
            thr120=te,
            thr_path=tp,
            stop_loss=sl,
            allow_reentry=allow_reentry,
            max_entries_per_day=max_entries_per_day,
            reentry_cooldown_min=reentry_cooldown_min,
            step_pack=pack,
        )
        sc = objective_score(trades, min_trades=min_trades, mean_ret_weight=mean_ret_weight)
        if maximize_sum_ret:
            score = float(sc["sum_ret"]) if np.isfinite(sc.get("sum_ret", np.nan)) else -np.inf
            if sc["n_trades"] < float(min_trades):
                score = -np.inf
            if min_yearly_sum is not None and np.isfinite(sc.get("yearly_min_sum", np.nan)):
                if float(sc["yearly_min_sum"]) < float(min_yearly_sum):
                    score = -np.inf
            sc["score"] = score
        rows.append(
            {
                "thr_entry": float(te),
                "thr_path": float(tp),
                "stop_loss": np.nan if sl is None else float(sl),
                "allow_reentry": bool(allow_reentry),
                "max_entries_per_day": int(max_entries_per_day if allow_reentry else 1),
                **sc,
            }
        )
        if i == 1 or i % 50 == 0 or i == len(combos):
            print(f"  grid {i}/{len(combos)} best_so_far={max(r['score'] for r in rows):.3f}", flush=True)
    out = pd.DataFrame(rows).sort_values(["score", "sum_ret", "yearly_min_sum"], ascending=False)
    return out.reset_index(drop=True)


ENTRY_TREND_COLS = [
    "path_eff",
    "path_eff_30m",
    "path_eff_1h",
    "move_vs_r5",
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "mins_below_support_15",
    "mins_above_resist_15",
    "mins_below_support_30",
    "mins_above_resist_30",
    "break_up_age_min",
    "break_dn_age_min",
]

PRED_TREND_COLS = [
    "pred__path_eff_1h",
    "pred__move_vs_r5",
    "pred__broke_sess_high",
    "pred__broke_sess_low",
    "pred__broke_roll15_high",
    "pred__broke_roll15_low",
]


def _load_fwd_trend_frames(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    """Prefer FWD-180m lean combine; fall back to classic FWD lean."""
    base = Path(repo) / "data" / "features" / "v1" / "nifty"
    candidates = [
        (
            base / "combine_data_strangle_fwd_180m_0945_1315_lean_5m",
            "NIFTY_COMBINED_STRANGLE_FWD_180M_0945_1315_{y}_Q{q}_5m.parquet",
        ),
        (
            base / "combine_data_strangle_fwd_0945_1315_lean_5m",
            "NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        ),
    ]
    cols = ["Datetime", *ENTRY_TREND_COLS]
    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            df = None
            for root, pat in candidates:
                fp = root / pat.format(y=int(y), q=int(q))
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp, columns=cols)
                except Exception:
                    raw = pd.read_parquet(fp)
                    keep = [c for c in cols if c in raw.columns]
                    df = raw[keep]
                break
            if df is None or df.empty:
                continue
            df = df.drop_duplicates("Datetime", keep="last")
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    return out.drop_duplicates("Datetime", keep="last")


def _load_path_pred_trend_frames(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    """Prefer path 60m-check combine; fall back to hourly path lean."""
    base = Path(repo) / "data" / "features" / "v1" / "nifty"
    candidates = [
        (
            base / "combine_data_strangle_path_60m_check_120m_fwd_0945_1315_lean_5m",
            "NIFTY_COMBINED_STRANGLE_PATH_60M_CHECK_120M_FWD_0945_1315_{y}_Q{q}_5m.parquet",
        ),
        (
            base / "combine_data_strangle_path_hourly_0945_1400_lean_5m",
            "NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{y}_Q{q}_5m.parquet",
        ),
    ]
    use_cols = ["pred_datetime", *PRED_TREND_COLS]
    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            df = None
            for root, pat in candidates:
                fp = root / pat.format(y=int(y), q=int(q))
                if not fp.exists():
                    continue
                try:
                    df = pd.read_parquet(fp, columns=use_cols)
                except Exception:
                    raw = pd.read_parquet(fp)
                    keep = [c for c in use_cols if c in raw.columns]
                    df = raw[keep]
                break
            if df is None or df.empty:
                continue
            df = df.drop_duplicates("pred_datetime", keep="last")
            frames.append(df)
    if not frames:
        return pd.DataFrame()
    out = pd.concat(frames, ignore_index=True)
    out["pred_datetime"] = pd.to_datetime(out["pred_datetime"])
    return out.drop_duplicates("pred_datetime", keep="last")


def enrich_scored_book_with_trend(
    repo: Path,
    entries: pd.DataFrame,
    steps: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Attach path_eff / S-R features to entries (entry bar) and steps (pred bar)."""
    years = sorted(pd.to_datetime(entries["TradeDate"]).dt.year.unique())
    print("Loading fwd trend/S-R features ...", flush=True)
    fwd = _load_fwd_trend_frames(repo, years)
    e = entries.copy()
    e["entry_datetime"] = pd.to_datetime(e["entry_datetime"])
    if len(fwd):
        e = e.merge(fwd, left_on="entry_datetime", right_on="Datetime", how="left")
        if "Datetime" in e.columns:
            e = e.drop(columns=["Datetime"])
        print(
            "  entry path_eff_1h coverage",
            float(e["path_eff_1h"].notna().mean()) if "path_eff_1h" in e.columns else 0.0,
            flush=True,
        )
    print("Loading path pred trend/S-R features ...", flush=True)
    pred = _load_path_pred_trend_frames(repo, years)
    s = steps.copy()
    s["pred_datetime"] = pd.to_datetime(s["pred_datetime"])
    if len(pred):
        s = s.merge(pred, on="pred_datetime", how="left")
        s["pred_path_eff_1h"] = pd.to_numeric(s.get("pred__path_eff_1h"), errors="coerce")
        bh = pd.to_numeric(s.get("pred__broke_sess_high"), errors="coerce").fillna(0)
        bl = pd.to_numeric(s.get("pred__broke_sess_low"), errors="coerce").fillna(0)
        r15h = pd.to_numeric(s.get("pred__broke_roll15_high"), errors="coerce").fillna(0)
        r15l = pd.to_numeric(s.get("pred__broke_roll15_low"), errors="coerce").fillna(0)
        s["pred_sr_break"] = ((bh + bl + r15h + r15l) > 0).astype(np.float64)
        print("  step pred_path_eff_1h coverage", float(s["pred_path_eff_1h"].notna().mean()), flush=True)
        print("  step pred_sr_break rate", float(s["pred_sr_break"].mean()), flush=True)
    return e, s


# ── 2-model (entry 180m + path 60m-check/120m-fwd) scored book ─────────────


def default_model_dirs_2model_180m_path60(repo: Path, train_months: int = 6) -> dict[str, Path]:
    base = Path(repo) / "data" / "models" / "v1" / "nifty"
    m = int(train_months)
    return {
        "entry180": base / f"strangle_fwd_binary_lean_180m_0945_1315_5m_y180_rolling_{m}m",
        "path60": base
        / f"strangle_path_binary_lean_60m_check_120m_fwd_0945_1315_5m_y_exit_rolling_{m}m",
    }


def materialize_scored_book_two(
    *,
    fwd_raw: pd.DataFrame,
    path_raw: pd.DataFrame,
    entry_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    entry_clocks: tuple[str, ...] | list[str] | None = None,
    entry_label_col: str = "y_pos_180m",
    entry_return_col: str = "return_180m_pct",
    out_dir: Path | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Score 180m entry + 60m-check path models once for thr/SL grids."""
    entry_rows: list[dict] = []
    step_rows: list[dict] = []
    trade_id = 0

    for i, (_, w) in enumerate(oot_weeks.iterrows()):
        mon = pd.Timestamp(w["monday"])
        fri = pd.Timestamp(w["friday"])
        tag = mon.strftime("%Y-%m-%d")
        try:
            me, fe, thr_e_v, _ = _load_week(entry_dir, mon)
            mp, fp, thr_p_v, _ = _load_week(path_dir, mon)
        except FileNotFoundError:
            if not quiet:
                print(f"  skip score {tag}: missing model")
            continue

        fwd = fwd_raw.loc[
            (fwd_raw["TradeDate"] >= mon.normalize()) & (fwd_raw["TradeDate"] <= fri.normalize())
        ].copy()
        if fwd.empty:
            continue
        if entry_clocks is not None:
            allow = {str(t).strip() for t in entry_clocks}
            hm = pd.to_datetime(fwd["Datetime"]).dt.strftime("%H:%M")
            fwd = fwd.loc[hm.isin(allow)].copy()
            if fwd.empty:
                continue
        if entry_label_col not in fwd.columns:
            fwd = T.apply_pos_label(fwd, entry_label_col, entry_return_col, 0.0)
        ok = pd.to_numeric(fwd[entry_label_col], errors="coerce").notna()
        sub = fwd.loc[ok].copy()
        if sub.empty:
            continue

        cate = [c for c in fe if c == "day_of_week" or c.endswith("__day_of_week")]
        Xe, _ = T.xy(sub, fe, entry_label_col, cate)
        sub["_p180"] = T.predict_proba(me, Xe)
        sub["_score"] = sub["_p180"]

        path = path_raw.loc[
            (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() >= mon.normalize())
            & (pd.to_datetime(path_raw["entry_datetime"]).dt.normalize() <= fri.normalize())
        ]

        for day, gday in sub.groupby("TradeDate", sort=True):
            for entry_ts, gclk in gday.groupby("Datetime", sort=True):
                row = gclk.sort_values("_score", ascending=False).iloc[0]
                pe, ce = float(row["pe_strike"]), float(row["ce_strike"])
                exp = pd.Timestamp(row["ExpiryDate"]).normalize()
                entry_ts = pd.Timestamp(entry_ts)
                trade_id += 1
                tid = trade_id
                p180 = float(row["_p180"])
                entry_rows.append(
                    {
                        "trade_id": tid,
                        "oot_monday": tag,
                        "TradeDate": pd.Timestamp(day),
                        "year": int(pd.Timestamp(day).year),
                        "month": int(pd.Timestamp(day).month),
                        "entry_datetime": entry_ts,
                        "entry_hm": entry_ts.strftime("%H:%M"),
                        "pe_strike": pe,
                        "ce_strike": ce,
                        "ExpiryDate": exp,
                        "wing_k": int(row["wing_k"]) if "wing_k" in row and pd.notna(row["wing_k"]) else -1,
                        "p180": p180,
                        "p120": p180,  # alias for adaptive helpers that expect p120
                        "score": p180,
                        "return_180m_pct": float(row.get(entry_return_col, np.nan)),
                        "return_120m_pct": float(row.get(entry_return_col, np.nan)),
                        "val_thr180": float(thr_e_v),
                        "val_thr120": float(thr_e_v),
                        "val_thr_path": float(thr_p_v),
                    }
                )

                steps = path.loc[
                    (pd.to_datetime(path["entry_datetime"]) == entry_ts)
                    & (path["pe_strike"].astype(float) == pe)
                    & (path["ce_strike"].astype(float) == ce)
                    & (pd.to_datetime(path["ExpiryDate"]).dt.normalize() == exp)
                ].sort_values(
                    ["pred_datetime", "horizon_min"]
                    if "horizon_min" in path.columns
                    else ["pred_datetime"]
                )
                if steps.empty:
                    continue
                steps = steps.copy()
                if "y_pos_exit" not in steps.columns:
                    steps["y_pos_exit"] = 0
                catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
                Xp, _ = T.xy(steps, fp, "y_pos_exit", catp)
                p_path = T.predict_proba(mp, Xp)
                for j, (_, st) in enumerate(steps.iterrows()):
                    step_rows.append(
                        {
                            "trade_id": tid,
                            "step_i": j,
                            "pred_datetime": pd.Timestamp(st["pred_datetime"]),
                            "exit_datetime": pd.Timestamp(st["exit_datetime"]),
                            "horizon_min": int(st.get("horizon_min", -1))
                            if "horizon_min" in st.index and pd.notna(st.get("horizon_min", np.nan))
                            else -1,
                            "p_path": float(p_path[j]),
                            "return_to_pred_pct": float(
                                pd.to_numeric(st.get("return_to_pred_pct"), errors="coerce")
                            ),
                            "return_to_exit_pct": float(
                                pd.to_numeric(st.get("return_to_exit_pct"), errors="coerce")
                            ),
                        }
                    )

        if not quiet and ((i + 1) % 10 == 0 or i == 0):
            print(
                f"  scored [{i+1}/{len(oot_weeks)}] {tag} entries={len(entry_rows)} steps={len(step_rows)}",
                flush=True,
            )
        del me, mp, fwd, sub, path
        gc.collect()

    entries = pd.DataFrame(entry_rows)
    steps = pd.DataFrame(step_rows)
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        entries.to_parquet(out_dir / "scored_entries.parquet", index=False)
        steps.to_parquet(out_dir / "scored_path_steps.parquet", index=False)
        print("Wrote scored book ->", out_dir)
    return entries, steps


def materialize_scored_book_two_yearly(
    repo: Path,
    *,
    entry_dir: Path,
    path_dir: Path,
    oot_weeks: pd.DataFrame,
    train_months: int = 6,
    entry_clocks: tuple[str, ...] | list[str] | None = None,
    out_dir: Path | None = None,
    quiet: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Memory-safe 2-model scored book: load FWD180 + PATH60 one year at a time."""
    years = sorted(pd.to_datetime(oot_weeks["monday"]).dt.year.unique())
    all_e: list[pd.DataFrame] = []
    all_s: list[pd.DataFrame] = []
    tid_offset = 0

    cfg180 = T.cfg_entry_180m(repo, train_months=train_months, nearest_only=True, pos_threshold=0.1)
    cfg_path = T.cfg_path_60m_check_120m(
        repo, train_months=train_months, nearest_only=True, pos_threshold=0.2
    )

    for y in years:
        w_y = oot_weeks.loc[pd.to_datetime(oot_weeks["monday"]).dt.year == int(y)].copy()
        if w_y.empty:
            continue
        start = pd.Timestamp(f"{y}-01-01")
        end = pd.Timestamp(f"{y}-12-31")
        print(f"\n=== score year {y} weeks={len(w_y)} ===", flush=True)
        fwd = T.load_combine_span(cfg180, start, end)
        fwd = T.apply_pos_label(fwd, "y_pos_180m", "return_180m_pct", 0.1)
        path = T.load_combine_span(cfg_path, start, end)
        e, s = materialize_scored_book_two(
            fwd_raw=fwd,
            path_raw=path,
            entry_dir=entry_dir,
            path_dir=path_dir,
            oot_weeks=w_y,
            entry_clocks=entry_clocks,
            out_dir=None,
            quiet=quiet,
        )
        del fwd, path
        gc.collect()
        if len(e):
            e = e.copy()
            e["trade_id"] = e["trade_id"].astype(int) + tid_offset
            if len(s):
                s = s.copy()
                s["trade_id"] = s["trade_id"].astype(int) + tid_offset
            tid_offset = int(e["trade_id"].max())
            all_e.append(e)
            if len(s):
                all_s.append(s)
        print(f"  year {y} done | entries so far {sum(len(x) for x in all_e)}", flush=True)

    entries = pd.concat(all_e, ignore_index=True) if all_e else pd.DataFrame()
    steps = pd.concat(all_s, ignore_index=True) if all_s else pd.DataFrame()
    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        if len(entries):
            entries.to_parquet(out_dir / "scored_entries.parquet", index=False)
        if len(steps):
            steps.to_parquet(out_dir / "scored_path_steps.parquet", index=False)
        meta = {
            "n_entries": int(len(entries)),
            "n_steps": int(len(steps)),
            "years": [int(x) for x in years],
            "model": "2model_180m_path60m",
        }
        (out_dir / "scored_book_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print("Wrote scored book ->", out_dir)
    return entries, steps


def simulate_from_scored_book_two(
    entries: pd.DataFrame,
    steps: pd.DataFrame | dict[int, Any] | None,
    *,
    thr_entry: float,
    thr_path: float,
    stop_loss: float | None = None,
    allow_reentry: bool = False,
    max_entries_per_day: int = 1,
    reentry_cooldown_min: int = 0,
    step_pack: dict[int, Any] | None = None,
    skip_wing0: bool = False,
    path_eff_1h_max: float | None = None,
    move_vs_r5_max: float | None = None,
    block_sess_break: bool = False,
    block_roll15_break: bool = False,
    max_sr_mins_15: float | None = None,
    path_eff_exit_max: float | None = None,
    sr_break_exit: bool = False,
    thr_entry_by_row: np.ndarray | None = None,
    fallback_horizon_min: int = 180,
) -> pd.DataFrame:
    """Apply thr/SL to a 2-model scored book (p180 entry + path checks)."""
    if entries is None or entries.empty:
        return pd.DataFrame()
    e = entries.copy()
    if skip_wing0 and "wing_k" in e.columns:
        e = e.loc[e["wing_k"].astype(int) != 0].copy()
    pcol = "p180" if "p180" in e.columns else "p120"
    if thr_entry_by_row is not None:
        thr_arr = np.asarray(thr_entry_by_row, dtype=float)
        if len(thr_arr) != len(e):
            raise ValueError("thr_entry_by_row length must match filtered entries")
        e = e.loc[pd.to_numeric(e[pcol], errors="coerce").to_numpy() >= thr_arr].copy()
    else:
        e = e.loc[pd.to_numeric(e[pcol], errors="coerce") >= float(thr_entry)].copy()
    if e.empty:
        return pd.DataFrame()
    e = _apply_entry_trend_filters(
        e,
        path_eff_1h_max=path_eff_1h_max,
        move_vs_r5_max=move_vs_r5_max,
        block_sess_break=block_sess_break,
        block_roll15_break=block_roll15_break,
        max_sr_mins_15=max_sr_mins_15,
    )
    if e.empty:
        return pd.DataFrame()

    e = e.copy()
    e["score_use"] = pd.to_numeric(e[pcol], errors="coerce")
    e = e.sort_values(["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")

    if step_pack is not None:
        step_map = step_pack
    elif isinstance(steps, dict):
        step_map = steps
    elif steps is not None and not getattr(steps, "empty", True):
        cached = getattr(steps, "attrs", {}).get("_step_pack_cache")
        if isinstance(cached, dict):
            step_map = cached
        else:
            step_map = _build_step_pack(steps)
            try:
                steps.attrs["_step_pack_cache"] = step_map
            except Exception:
                pass
    else:
        step_map = {}

    max_n = int(max_entries_per_day) if allow_reentry else 1
    max_n = max(1, max_n)
    cooldown = pd.Timedelta(minutes=int(reentry_cooldown_min))

    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            tid = int(row["trade_id"])
            st = step_map.get(tid)
            base = {
                "oot_monday": row.get("oot_monday"),
                "TradeDate": pd.Timestamp(row["TradeDate"]),
                "year": int(row["year"]),
                "month": int(row["month"]),
                "entry_datetime": entry_ts,
                "entry_hm": entry_ts.strftime("%H:%M"),
                "pe_strike": float(row["pe_strike"]),
                "ce_strike": float(row["ce_strike"]),
                "ExpiryDate": pd.Timestamp(row["ExpiryDate"]),
                "wing_k": int(row["wing_k"]),
                "p180": float(row[pcol]),
                "thr_entry": float(thr_entry),
                "thr_path": float(thr_path),
                "stop_loss": stop_loss,
                "entry_i": int(n_taken),
            }
            if st is None:
                tr = {
                    **base,
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=int(fallback_horizon_min)),
                    "exit_reason": f"no_path_fallback_{fallback_horizon_min}m",
                    "return_pct": float(row.get("return_180m_pct", row.get("return_120m_pct", np.nan))),
                    "p_path_at_exit": np.nan,
                    "mtm_at_exit": np.nan,
                    "n_path_checks": 0,
                    "horizon_min": int(fallback_horizon_min),
                    "pred_datetime_exit_decision": pd.NaT,
                }
            else:
                ex = _simulate_path_exit_pack(
                    st,
                    thr_path=float(thr_path),
                    stop_loss=stop_loss,
                    path_eff_exit_max=path_eff_exit_max,
                    sr_break_exit=sr_break_exit,
                )
                tr = {
                    **base,
                    "exit_datetime": ex["exit_datetime"],
                    "pred_datetime_exit_decision": ex["pred_datetime_exit_decision"],
                    "horizon_min": ex["horizon_min"],
                    "exit_reason": ex["exit_reason"],
                    "return_pct": ex["return_pct"],
                    "p_path_at_exit": ex["p_path_at_exit"],
                    "mtm_at_exit": ex["mtm_at_exit"],
                    "n_path_checks": ex["n_path_checks"],
                }
            trades.append(tr)
            if n_taken >= max_n:
                break
            exit_ts = pd.Timestamp(tr["exit_datetime"])
            if pd.isna(exit_ts):
                break
            next_ok = exit_ts + cooldown
    return pd.DataFrame(trades)
