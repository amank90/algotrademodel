"""
Path-horizon combine: predict 180m / 240m / … → EOD (15:15), not 90/120.

Same lean features as combine_lean_0945_1315_5m_lib, but each training row is a
**path step** for one entry:

  entry_t (e.g. 09:45)
  pred_t  = exit_t - 60m   (e.g. 11:45 when exit=12:45)
  label   = return from entry → exit (e.g. return_180m_pct)
  features = X(entry_t) + X(pred_t) + return realized by pred_t

Example path for entry 09:45:
  predict at 11:45 → exit 12:45 (180m)
  predict at 12:45 → exit 13:45 (240m)  [uses return_180m as path feature]
  …
  predict at 14:15 → exit 15:15 (EOD / last horizon)

Entry window: 09:45 → 14:00 (so last EOD prediction at 14:15 stays after entry).
Rows whose exit was not the scheduled min(entry+h, 15:15) (e.g. missing tape
bars) are dropped, so every check sits at exit − 60m on the strategy schedule.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import combine_lean_0945_1315_5m_lib as base

# Only the checks the strategy/API uses: entry 120m model covers entry→+120m,
# then path checks at entry+120 (→+180m exit), +180, +240, … → EOD.
# Must match api_creation/config.py STRATEGY["path_horizons_min"].
PATH_HORIZONS_MIN = (180, 240, 300, 360)
PRED_LEAD_MIN = 60
POS_THRESHOLD = 0.0

ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(14, 0)  # last entry before 14:15 EOD-pred
FEATURE_END = dt_time(14, 15)  # need features at prediction clocks
SESSION_EOD = dt_time(15, 15)
SIGNAL_INTERVAL_MIN = 5

# Match target_variable strangle_pnl_* slippage / capital (for MTM path state)
LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
SLIPPAGE_ENTRY_PCT = 0.5
SLIPPAGE_EXIT_PCT = 0.5

JOIN_KEYS = list(base.JOIN_KEYS)
CONTRACT_KEYS = list(base.CONTRACT_KEYS)
BASE_FEATURE_COLS = list(base.MODEL_FEATURE_COLS)

# Prefixed model matrix for the path model
ENTRY_FEATURE_COLS = [f"entry__{c}" for c in BASE_FEATURE_COLS]
PRED_FEATURE_COLS = [f"pred__{c}" for c in BASE_FEATURE_COLS]
PATH_META_COLS = [
    "horizon_min",
    "minutes_entry_to_pred",
    "minutes_pred_to_exit",
    "minutes_entry_to_exit",
    "is_eod_horizon",
    "return_to_pred_pct",
    "y_pos_to_pred",
]
LABEL_COLS = [
    "return_to_exit_pct",
    "y_pos_exit",
    "max_adverse_to_exit_pct",
    "exit_datetime",
    "pred_datetime",
    "entry_datetime",
]
MODEL_FEATURE_COLS = ENTRY_FEATURE_COLS + PRED_FEATURE_COLS + PATH_META_COLS

SIGNAL_GROUPS = {
    "entry_features": ENTRY_FEATURE_COLS,
    "pred_features": PRED_FEATURE_COLS,
    "path_state": PATH_META_COLS,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = {}
for c in BASE_FEATURE_COLS:
    info = base.FEATURE_EXPLAINABILITY.get(c, {"group": "levels", "why": c})
    FEATURE_EXPLAINABILITY[f"entry__{c}"] = {
        "group": "entry_features",
        "why": f"At entry bar: {info.get('why', c)}",
    }
    FEATURE_EXPLAINABILITY[f"pred__{c}"] = {
        "group": "pred_features",
        "why": f"At pred bar (exit-1h): {info.get('why', c)}",
    }
FEATURE_EXPLAINABILITY.update(
    {
        "horizon_min": {"group": "path_state", "why": "Target horizon minutes (180/240/…; may clip to EOD)"},
        "minutes_entry_to_pred": {"group": "path_state", "why": "Minutes from entry to prediction clock"},
        "minutes_pred_to_exit": {"group": "path_state", "why": "Minutes from prediction to exit (usually 60)"},
        "minutes_entry_to_exit": {"group": "path_state", "why": "Minutes from entry to labeled exit"},
        "is_eod_horizon": {"group": "path_state", "why": "1 if exit clock is session EOD 15:15"},
        "return_to_pred_pct": {
            "group": "path_state",
            "why": "Capital return already realized from entry → pred clock (path state)",
        },
        "y_pos_to_pred": {"group": "path_state", "why": "1 if return_to_pred_pct > 0"},
    }
)


def find_repo_dir(start: Path | None = None) -> Path:
    return base.find_repo_dir(start)


def out_dir(repo: Path) -> Path:
    d = (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "combine_data_strangle_path_hourly_0945_1400_lean_5m"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return base.target_dir(repo)


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return base.target_path(repo, year, quarter)


def list_years(repo: Path) -> list[int]:
    """Parse YYYY from ..._{year}_Q{q}_5m.parquet (avoid matching 1515 in the stem)."""
    import re

    years: set[int] = set()
    pat = re.compile(r"_(\d{4})_Q([1-4])_5m$")
    for fp in target_dir(repo).glob("NIFTY_TARGET_STRANGLE_PNL_90_120_HOURLY_1515_0930_1430_*_Q*_5m.parquet"):
        m = pat.search(fp.stem)
        if m:
            years.add(int(m.group(1)))
    return sorted(years)


def resolve_start_year_quarter(start_year_quarter: tuple[int, int] | None) -> tuple[int, int]:
    return base.resolve_start_year_quarter(start_year_quarter)


def iter_year_quarters(
    years: list[int], start_year_quarter: tuple[int, int] | None = None
) -> list[tuple[int, int]]:
    return base.iter_year_quarters(years, start_year_quarter)


def _in_entry_window(ts: pd.Timestamp) -> bool:
    t = pd.Timestamp(ts).time()
    if not (ENTRY_START <= t <= ENTRY_END):
        return False
    mins = int(ts.hour) * 60 + int(ts.minute)
    start = ENTRY_START.hour * 60 + ENTRY_START.minute
    return ((mins - start) % SIGNAL_INTERVAL_MIN) == 0


def _in_feature_window(ts: pd.Timestamp) -> bool:
    t = pd.Timestamp(ts).time()
    if not (ENTRY_START <= t <= FEATURE_END):
        return False
    mins = int(ts.hour) * 60 + int(ts.minute)
    start = ENTRY_START.hour * 60 + ENTRY_START.minute
    return ((mins - start) % SIGNAL_INTERVAL_MIN) == 0


def _configure_base_feature_window() -> None:
    """Widen base tape/trend emit so pred clocks through 14:15 are available."""
    base.ENTRY_START = ENTRY_START
    base.ENTRY_END = FEATURE_END
    base.TAPE_END_MIN = FEATURE_END.hour * 60 + FEATURE_END.minute
    base.SIGNAL_INTERVAL_MIN = SIGNAL_INTERVAL_MIN


def load_target_entries(repo: Path, year: int, quarter: int) -> pd.DataFrame | None:
    fp = target_path(repo, year, quarter)
    if not fp.exists():
        print(f"  SKIP missing target {fp.name}")
        return None
    want = JOIN_KEYS + [
        "TradeDate",
        "pe_offset",
        "ce_offset",
        "wing_k",
        "Spot_Close",
        "direct_eod",
        "remaining_to_session_end_min",
    ]
    for h in (90, 120) + PATH_HORIZONS_MIN:
        want += [
            f"return_{h}m_pct",
            f"exit_datetime_{h}m",
            f"hold_minutes_{h}m",
            f"max_adverse_return_pct_{h}m",
        ]
    import pyarrow.parquet as pq

    schema = set(pq.read_schema(fp).names)
    cols = [c for c in want if c in schema]
    df = pd.read_parquet(fp, columns=cols)
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["TradeDate"] = pd.to_datetime(df.get("TradeDate", df["Datetime"].dt.normalize())).dt.normalize()
    df["wing_k"] = df["wing_k"].astype(int)
    df = df.loc[df["Datetime"].map(_in_entry_window)].copy()
    if df.empty:
        print(f"  empty after entry window filter {year} Q{quarter}")
        return None
    print(
        f"  target entries {year} Q{quarter}: {len(df):,} | "
        f"{df['Datetime'].dt.time.min()} -> {df['Datetime'].dt.time.max()}"
    )
    return df


def _horizon_exit_ts(row: pd.Series, h: int) -> pd.Timestamp | pd.NaT:
    col = f"exit_datetime_{h}m"
    if col not in row.index or pd.isna(row[col]):
        return pd.NaT
    return pd.Timestamp(row[col])


def _return_at_horizon(row: pd.Series, h: int) -> float:
    col = f"return_{h}m_pct"
    if col not in row.index:
        return np.nan
    return float(pd.to_numeric(row[col], errors="coerce"))


def _realized_return_to_pred(row: pd.Series, pred_ts: pd.Timestamp) -> float:
    """Best available target return whose exit_datetime == pred_ts (else nearest earlier)."""
    best_h = None
    best_exit = None
    for h in (90, 120) + PATH_HORIZONS_MIN:
        ex = _horizon_exit_ts(row, h)
        if pd.isna(ex):
            continue
        if ex == pred_ts:
            return _return_at_horizon(row, h)
        if ex < pred_ts and (best_exit is None or ex > best_exit):
            best_exit = ex
            best_h = h
    if best_h is None:
        return np.nan
    return _return_at_horizon(row, best_h)


def _leg_px_lookup(tape: pd.DataFrame) -> pd.DataFrame:
    """Datetime × expiry × strike × type → Option_Close for MTM fills."""
    if tape is None or tape.empty:
        return pd.DataFrame()
    out = tape.copy()
    if "Option_Type" not in out.columns and "CE_PE" in out.columns:
        out = out.rename(columns={"CE_PE": "Option_Type"})
    out["Datetime"] = pd.to_datetime(out["Datetime"]).astype("datetime64[ns]")
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out["StrikePrice"] = out["StrikePrice"].astype(float)
    out["Option_Type"] = out["Option_Type"].astype(str).str.upper()
    out["Option_Close"] = pd.to_numeric(out["Option_Close"], errors="coerce")
    keep = ["Datetime", "ExpiryDate", "StrikePrice", "Option_Type", "Option_Close"]
    out = out[keep].dropna(subset=["Option_Close"])
    return out.drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "Option_Type"], keep="last"
    )


def _mtm_return_pct(pe_entry: float, ce_entry: float, pe_mark: float, ce_mark: float) -> float:
    pe0 = float(pe_entry) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)
    ce0 = float(ce_entry) * (1.0 - SLIPPAGE_ENTRY_PCT / 100.0)
    credit = pe0 + ce0
    if not np.isfinite(credit) or credit <= 0:
        return np.nan
    pe_x = float(pe_mark) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)
    ce_x = float(ce_mark) * (1.0 + SLIPPAGE_EXIT_PCT / 100.0)
    points = (pe0 - pe_x) + (ce0 - ce_x)
    return float(points) * float(LOT_SIZE) / float(CAPITAL_BASE) * 100.0


def fill_return_to_pred_from_tape(steps: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """Fill return_to_pred_pct when no shorter horizon exits at/before pred.

    Late entries (EOD-clipped, pred=14:15) often have first labelled exit (90m)
    *after* pred — horizon matching then leaves ~30% nulls. Fill those with the
    same entry→pred MTM formula as the target labels.
    """
    out = steps.copy()
    need = out["return_to_pred_pct"].isna()
    if not bool(need.any()):
        return out
    px = _leg_px_lookup(tape)
    if px.empty:
        print("  warn: cannot MTM-fill return_to_pred (empty tape px)")
        return out

    pe = px.loc[px["Option_Type"] == "PE"].rename(
        columns={"StrikePrice": "pe_strike", "Option_Close": "_pe"}
    )
    ce = px.loc[px["Option_Type"] == "CE"].rename(
        columns={"StrikePrice": "ce_strike", "Option_Close": "_ce"}
    )

    sub = out.loc[need, ["entry_datetime", "pred_datetime", "pe_strike", "ce_strike", "ExpiryDate"]].copy()
    sub["_i"] = sub.index
    sub["ExpiryDate"] = pd.to_datetime(sub["ExpiryDate"]).dt.normalize()
    sub["pe_strike"] = sub["pe_strike"].astype(float)
    sub["ce_strike"] = sub["ce_strike"].astype(float)

    # prices at entry
    e = sub.rename(columns={"entry_datetime": "Datetime"})
    e = e.merge(
        pe[["Datetime", "ExpiryDate", "pe_strike", "_pe"]],
        on=["Datetime", "ExpiryDate", "pe_strike"],
        how="left",
    )
    e = e.merge(
        ce[["Datetime", "ExpiryDate", "ce_strike", "_ce"]],
        on=["Datetime", "ExpiryDate", "ce_strike"],
        how="left",
    )
    e = e.rename(columns={"_pe": "_pe_entry", "_ce": "_ce_entry"}).drop(columns=["Datetime"])

    # prices at pred
    p = sub.rename(columns={"pred_datetime": "Datetime"})
    p = p.merge(
        pe[["Datetime", "ExpiryDate", "pe_strike", "_pe"]],
        on=["Datetime", "ExpiryDate", "pe_strike"],
        how="left",
    )
    p = p.merge(
        ce[["Datetime", "ExpiryDate", "ce_strike", "_ce"]],
        on=["Datetime", "ExpiryDate", "ce_strike"],
        how="left",
    )
    p = p.rename(columns={"_pe": "_pe_pred", "_ce": "_ce_pred"})

    m = e[["_i", "_pe_entry", "_ce_entry"]].merge(p[["_i", "_pe_pred", "_ce_pred"]], on="_i", how="left")
    rets = [
        _mtm_return_pct(pe_e, ce_e, pe_p, ce_p)
        if np.isfinite(pe_e) and np.isfinite(ce_e) and np.isfinite(pe_p) and np.isfinite(ce_p)
        else np.nan
        for pe_e, ce_e, pe_p, ce_p in zip(
            m["_pe_entry"].to_numpy(),
            m["_ce_entry"].to_numpy(),
            m["_pe_pred"].to_numpy(),
            m["_ce_pred"].to_numpy(),
        )
    ]
    filled = pd.Series(rets, index=m["_i"].to_numpy())
    n_before = int(need.sum())
    out.loc[filled.index, "return_to_pred_pct"] = filled
    out["y_pos_to_pred"] = np.where(
        out["return_to_pred_pct"].notna(),
        (out["return_to_pred_pct"] > POS_THRESHOLD).astype(float),
        np.nan,
    )
    n_after = int(out["return_to_pred_pct"].isna().sum())
    print(
        f"  MTM-filled return_to_pred: need={n_before:,} → still_null={n_after:,} "
        f"({100.0 * n_after / max(len(out), 1):.2f}%)"
    )
    return out


def expand_path_steps(entries: pd.DataFrame) -> pd.DataFrame:
    """One row per (entry, path horizon) with pred/exit clocks and labels."""
    rows: list[dict] = []
    eod_min = SESSION_EOD.hour * 60 + SESSION_EOD.minute
    start_mins = ENTRY_START.hour * 60 + ENTRY_START.minute
    for row_map in entries.to_dict(orient="records"):
        entry_ts = pd.Timestamp(row_map["Datetime"])
        for h in PATH_HORIZONS_MIN:
            ret_col = f"return_{h}m_pct"
            if ret_col not in row_map:
                continue
            ret = pd.to_numeric(row_map[ret_col], errors="coerce")
            if not np.isfinite(ret):
                continue
            exit_raw = row_map.get(f"exit_datetime_{h}m")
            if exit_raw is None or pd.isna(exit_raw):
                continue
            exit_ts = pd.Timestamp(exit_raw)
            sched_exit = min(
                entry_ts + pd.Timedelta(minutes=int(h)),
                entry_ts.normalize() + pd.Timedelta(minutes=eod_min),
            )
            if exit_ts != sched_exit:
                continue
            pred_ts = exit_ts - pd.Timedelta(minutes=PRED_LEAD_MIN)
            if pred_ts <= entry_ts:
                continue
            if pred_ts.time() < ENTRY_START or pred_ts.time() > FEATURE_END:
                continue
            pred_mins = pred_ts.hour * 60 + pred_ts.minute
            if (pred_mins - start_mins) % SIGNAL_INTERVAL_MIN:
                continue

            realized = _realized_return_to_pred(pd.Series(row_map), pred_ts)
            exit_m = exit_ts.hour * 60 + exit_ts.minute
            is_eod = float(exit_m == eod_min)
            adv = pd.to_numeric(row_map.get(f"max_adverse_return_pct_{h}m"), errors="coerce")

            rows.append(
                {
                    "Datetime": entry_ts,
                    "TradeDate": pd.Timestamp(row_map["TradeDate"]).normalize(),
                    "pe_strike": float(row_map["pe_strike"]),
                    "ce_strike": float(row_map["ce_strike"]),
                    "ExpiryDate": pd.Timestamp(row_map["ExpiryDate"]).normalize(),
                    "pe_offset": row_map.get("pe_offset"),
                    "ce_offset": row_map.get("ce_offset"),
                    "wing_k": int(row_map["wing_k"]),
                    "Spot_Close": row_map.get("Spot_Close"),
                    "entry_datetime": entry_ts,
                    "pred_datetime": pred_ts,
                    "exit_datetime": exit_ts,
                    "horizon_min": int(h),
                    "minutes_entry_to_pred": float((pred_ts - entry_ts).total_seconds() / 60.0),
                    "minutes_pred_to_exit": float((exit_ts - pred_ts).total_seconds() / 60.0),
                    "minutes_entry_to_exit": float((exit_ts - entry_ts).total_seconds() / 60.0),
                    "is_eod_horizon": is_eod,
                    "return_to_pred_pct": realized,
                    "y_pos_to_pred": float(realized > POS_THRESHOLD) if np.isfinite(realized) else np.nan,
                    "return_to_exit_pct": float(ret),
                    "y_pos_exit": float(ret > POS_THRESHOLD),
                    "max_adverse_to_exit_pct": float(adv) if np.isfinite(adv) else np.nan,
                }
            )
    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    print(
        f"  path steps={len(out):,} | horizons={sorted(out['horizon_min'].unique())} | "
        f"pred clocks {out['pred_datetime'].dt.time.min()} -> {out['pred_datetime'].dt.time.max()}"
    )
    return out


def _skeleton_from_clocks(steps: pd.DataFrame, clock_col: str) -> pd.DataFrame:
    sk = steps[
        ["TradeDate", "pe_strike", "ce_strike", "ExpiryDate", "pe_offset", "ce_offset", "wing_k", "Spot_Close"]
    ].copy()
    sk["Datetime"] = pd.to_datetime(steps[clock_col])
    sk = sk.drop_duplicates(JOIN_KEYS)
    return sk


def attach_features_at_clocks(
    repo: Path,
    skeleton: pd.DataFrame,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    tape: pd.DataFrame,
) -> pd.DataFrame:
    _configure_base_feature_window()
    # reset_index: skeleton may keep non-contiguous step indices; base
    # enrich attaches PE then CE by position (same fix as fwd lean combine).
    out = skeleton.copy().reset_index(drop=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["TradeDate"] = pd.to_datetime(out["TradeDate"]).dt.normalize()
    out["ExpiryDate"] = pd.to_datetime(out["ExpiryDate"]).dt.normalize()
    out = base.keep_nearest_two_expiries(out).reset_index(drop=True)
    out = base.enrich_levels_and_deltas(out, tape, vix)
    out = out.merge(trend, on="Datetime", how="left")
    out["day_of_week"] = out["Datetime"].dt.dayofweek.astype(float)
    out["is_expiry_day"] = (out["TradeDate"] == out["ExpiryDate"]).astype(float)
    eod_min = SESSION_EOD.hour * 60 + SESSION_EOD.minute
    out["minutes_left_session"] = (
        eod_min - (out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute)
    ).astype(float)
    wr = winrate.copy()
    wr["TradeDate"] = pd.to_datetime(wr["TradeDate"]).dt.normalize()
    wr["wing_k"] = wr["wing_k"].astype(int)
    wr["clock"] = wr["clock"].astype(str)
    out["clock"] = out["Datetime"].dt.strftime("%H:%M")
    # winrate table from base is 90/120 based; still useful as prior hit-rate proxy at clock
    out = out.merge(
        wr[
            [
                c
                for c in wr.columns
                if c in ("TradeDate", "wing_k", "clock")
                or c.startswith("wing_winrate_")
            ]
        ],
        on=["TradeDate", "wing_k", "clock"],
        how="left",
    )
    out = out.drop(columns=["clock"])
    keep = JOIN_KEYS + ["TradeDate", "wing_k"] + [c for c in BASE_FEATURE_COLS if c in out.columns]
    keep = list(dict.fromkeys(keep))
    return out[keep].copy()


def _prefix_features(feat: pd.DataFrame, prefix: str) -> pd.DataFrame:
    out = feat[JOIN_KEYS].copy()
    for c in BASE_FEATURE_COLS:
        if c in feat.columns:
            out[f"{prefix}{c}"] = feat[c]
        else:
            out[f"{prefix}{c}"] = np.nan
    return out


def build_winrate_table_path(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    """Prior hit-rate at same HH:MM + wing for 90m / 120m / 180m returns.

    Uses target ``return_{h}m_pct`` when present (same definition as FWD winrate).
    Missing horizons fall back to the mean positivity across available path returns.
    """
    import pyarrow.parquet as pq

    want_rets = [f"return_{h}m_pct" for h in (90, 120, 180) + tuple(PATH_HORIZONS_MIN)]
    frames = []
    for year in years:
        for quarter in (1, 2, 3, 4):
            fp = target_path(repo, year, quarter)
            if not fp.exists():
                continue
            schema = set(pq.read_schema(fp).names)
            cols = ["Datetime", "TradeDate", "wing_k"] + [c for c in want_rets if c in schema]
            df = pd.read_parquet(fp, columns=cols)
            df["Datetime"] = pd.to_datetime(df["Datetime"])
            df = df.loc[df["Datetime"].map(_in_entry_window)].copy()
            frames.append(df)
    if not frames:
        # fall back to base 90/120/180 winrate
        return base.build_winrate_table(repo, years)
    daily = pd.concat(frames, ignore_index=True)
    daily["TradeDate"] = pd.to_datetime(daily.get("TradeDate", daily["Datetime"].dt.normalize())).dt.normalize()
    daily["wing_k"] = daily["wing_k"].astype(int)
    daily["clock"] = daily["Datetime"].dt.strftime("%H:%M")
    rets = [c for c in list(dict.fromkeys(daily.columns)) if c.startswith("return_") and c.endswith("_pct")]

    def _win_series(col: str) -> pd.Series:
        s = daily[col]
        if isinstance(s, pd.DataFrame):
            s = s.iloc[:, 0]
        return (pd.to_numeric(s, errors="coerce") > POS_THRESHOLD).astype(float)

    if rets:
        daily["_win_any"] = pd.concat([_win_series(c) for c in rets], axis=1).mean(axis=1)
    else:
        daily["_win_any"] = np.nan
    for h, col in ((90, "win90"), (120, "win120"), (180, "win180")):
        src = f"return_{h}m_pct"
        if src in daily.columns:
            daily[col] = _win_series(src)
        else:
            daily[col] = daily["_win_any"]
    daily = daily.drop_duplicates(["TradeDate", "wing_k", "clock"], keep="last")
    parts = []
    for _, g in daily.groupby(["wing_k", "clock"], sort=False):
        g = g.sort_values("TradeDate").copy()
        for window in (3, 7):
            g[f"wing_winrate_{window}d_90m"] = (
                g["win90"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
            g[f"wing_winrate_{window}d_120m"] = (
                g["win120"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
            g[f"wing_winrate_{window}d_180m"] = (
                g["win180"].shift(1).rolling(window, min_periods=max(1, window // 2)).mean()
            )
        parts.append(g)
    out = pd.concat(parts, ignore_index=True)
    print(f"Path winrate rows={len(out):,} (90/120/180m)")
    return out[
        [
            "TradeDate",
            "wing_k",
            "clock",
            "wing_winrate_3d_90m",
            "wing_winrate_7d_90m",
            "wing_winrate_3d_120m",
            "wing_winrate_7d_120m",
            "wing_winrate_3d_180m",
            "wing_winrate_7d_180m",
        ]
    ]


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = base.FOCUS_WINGS,
    only_days: Iterable[pd.Timestamp] | None = None,
) -> pd.DataFrame | None:
    entries = load_target_entries(repo, year, quarter)
    if entries is None or entries.empty:
        return None
    if only_days is not None:
        keep_days = {pd.Timestamp(d).normalize() for d in only_days}
        entries = entries.loc[entries["TradeDate"].isin(keep_days)].copy()
        if entries.empty:
            return None
    entries = entries.loc[entries["wing_k"].isin(list(wings))].copy()
    entries = base.keep_nearest_two_expiries(entries)

    steps = expand_path_steps(entries)
    if steps.empty:
        print("  no valid path steps")
        return None

    # Feature clocks = entry ∪ pred
    entry_skel = _skeleton_from_clocks(steps, "entry_datetime")
    pred_skel = _skeleton_from_clocks(steps, "pred_datetime")
    skel = pd.concat([entry_skel, pred_skel], ignore_index=True).drop_duplicates(JOIN_KEYS)

    days = sorted(skel["TradeDate"].unique())
    contracts = skel[CONTRACT_KEYS].drop_duplicates() if set(CONTRACT_KEYS).issubset(skel.columns) else steps[CONTRACT_KEYS].drop_duplicates()
    # ensure TradeDate on contracts
    if "TradeDate" not in contracts.columns:
        contracts = steps[CONTRACT_KEYS].drop_duplicates()

    print(f"  feature skeleton rows={len(skel):,} | loading option tape...")
    _configure_base_feature_window()
    tape = base.load_option_tape_for_contracts(repo, days, contracts)
    # Late EOD-clipped entries: pred=14:15 can sit before any labelled horizon exit
    # (90m). Fill those return_to_pred nulls from tape MTM (same formula as labels).
    steps = fill_return_to_pred_from_tape(steps, tape)
    feat = attach_features_at_clocks(repo, skel, vix=vix, trend=trend, winrate=winrate, tape=tape)

    feat_cols = [c for c in BASE_FEATURE_COLS if c in feat.columns]
    entry_join = feat[JOIN_KEYS + feat_cols].copy()
    entry_join = entry_join.rename(columns={c: f"entry__{c}" for c in feat_cols})

    pred_join = feat[JOIN_KEYS + feat_cols].copy()
    pred_join = pred_join.rename(columns={"Datetime": "pred_datetime"})
    pred_join = pred_join.rename(columns={c: f"pred__{c}" for c in feat_cols})

    out = steps.copy()
    out = out.merge(entry_join, on=JOIN_KEYS, how="left")
    out = out.merge(
        pred_join,
        on=["pred_datetime", "pe_strike", "ce_strike", "ExpiryDate"],
        how="left",
    )

    keep: list[str] = []
    for c in (
        [
            "entry_datetime",
            "pred_datetime",
            "exit_datetime",
            "TradeDate",
            "pe_strike",
            "ce_strike",
            "ExpiryDate",
            "pe_offset",
            "ce_offset",
            "wing_k",
            "Spot_Close",
        ]
        + LABEL_COLS
        + list(MODEL_FEATURE_COLS)
    ):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(["entry_datetime", "horizon_min", "pe_strike", "ce_strike"]).reset_index(drop=True)
    print(
        f"  {year} Q{quarter}: path rows={len(out):,} | "
        f"X={sum(c in out.columns for c in MODEL_FEATURE_COLS)} | "
        f"pos_exit={out['y_pos_exit'].mean():.3f}"
    )
    return out


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = base.FOCUS_WINGS,
    start_year_quarter: tuple[int, int] | None = None,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    start_yq = resolve_start_year_quarter(start_year_quarter)
    quarters = iter_year_quarters(years, start_yq)
    _configure_base_feature_window()

    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Start quarter:", f"{start_yq[0]} Q{start_yq[1]}")
    print("Entry:", ENTRY_START, "->", ENTRY_END, f"every {SIGNAL_INTERVAL_MIN}m")
    print("Feature clocks through:", FEATURE_END)
    print("Path horizons:", PATH_HORIZONS_MIN, "| pred lead:", PRED_LEAD_MIN, "m")
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading VIX...")
    vix = base.load_vix(repo)
    print("Building trend + S/R through feature end...")
    # trend builder uses base.ENTRY_END / TAPE_END_MIN
    trend = base.build_trend_sr(repo)
    wr_years = sorted(set(years) | {start_yq[0] - 1})
    print("Loading path winrate...")
    winrate = build_winrate_table_path(repo, wr_years)

    written = []
    for y, q in quarters:
        print(f"Building {y} Q{q}...")
        df = build_quarter(repo, y, q, vix=vix, trend=trend, winrate=winrate, wings=wings)
        if df is None or df.empty:
            continue
        fp = odir / f"NIFTY_COMBINED_STRANGLE_PATH_HOURLY_0945_1400_{y}_Q{q}_5m.parquet"
        df.to_parquet(fp, index=False)
        written.append(fp)
        print("  wrote", fp.name, "rows", len(df))

    write_catalog(repo)
    print("Wrote", len(written), "quarter files + catalog")
    return odir


def write_catalog(repo: Path) -> Path:
    odir = out_dir(repo)
    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "feature_end": str(FEATURE_END),
        "path_horizons_min": list(PATH_HORIZONS_MIN),
        "pred_lead_min": PRED_LEAD_MIN,
        "labels": {
            "return_to_exit_pct": "capital return entry→exit for horizon",
            "y_pos_exit": f"return_to_exit_pct > {POS_THRESHOLD}",
            "return_to_pred_pct": "path state: return already realized by pred clock",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Excludes 90m/120m as labels (still may use return_120m as path state into 180m pred)",
            "One row = one path prediction step (entry features + pred-1h features + realized path return)",
            "One model can score the whole path; last step targets EOD 15:15 with pred at 14:15",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    return odir / "SIGNAL_GROUPS.json"
