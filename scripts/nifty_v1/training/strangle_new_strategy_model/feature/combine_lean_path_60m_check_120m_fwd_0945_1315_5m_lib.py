"""
Path combine: check every **60m** after entry; label = return over the **next 120m**,
but always measured from **trade entry** (not from the check bar).

  entry_t
  pred_t  = entry_t + 60, 120, 180, …   (hold check clocks)
  exit_t  = min(pred_t + 120m, session EOD 15:15)
  label   = capital return entry_t → exit_t
  path X  = lean(entry) + lean(pred) + return already realized entry→pred

Example entry 09:45:
  check 10:45 → exit 12:45 (180m from entry) → return_180m_pct
  check 11:45 → exit 13:45 (240m from entry) → return_240m_pct
  check 12:45 → exit 14:45 (300m from entry) → return_300m_pct
  check 13:45 → exit 15:15 (EOD clip)        → EOD return from entry

Same lean feature recipe as combine_lean_path_hourly_0945_1400_5m_lib.
"""
from __future__ import annotations

import json
from datetime import time as dt_time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import combine_lean_0945_1315_5m_lib as base
import combine_lean_path_hourly_0945_1400_5m_lib as ph

CHECK_EVERY_MIN = 60
FORWARD_FROM_CHECK_MIN = 120  # look ahead from check; label still vs entry
POS_THRESHOLD = ph.POS_THRESHOLD

# First check at entry+60 → last entry that still has a check ≤ FEATURE_END
ENTRY_START = dt_time(9, 45)
FEATURE_END = dt_time(14, 15)
ENTRY_END = dt_time(13, 15)  # 13:15 + 60m = 14:15 last check
SESSION_EOD = dt_time(15, 15)
SIGNAL_INTERVAL_MIN = 5

# Discrete target horizons used to match entry→exit returns when clocks align
LABEL_HORIZONS_MIN = (90, 120, 180, 240, 300, 360)

LOT_SIZE = ph.LOT_SIZE
CAPITAL_BASE = ph.CAPITAL_BASE
SLIPPAGE_ENTRY_PCT = ph.SLIPPAGE_ENTRY_PCT
SLIPPAGE_EXIT_PCT = ph.SLIPPAGE_EXIT_PCT

JOIN_KEYS = list(ph.JOIN_KEYS)
CONTRACT_KEYS = list(ph.CONTRACT_KEYS)
BASE_FEATURE_COLS = list(ph.BASE_FEATURE_COLS)
ENTRY_FEATURE_COLS = list(ph.ENTRY_FEATURE_COLS)
PRED_FEATURE_COLS = list(ph.PRED_FEATURE_COLS)
PATH_META_COLS = list(ph.PATH_META_COLS) + ["check_offset_min", "forward_from_check_min"]
LABEL_COLS = list(ph.LABEL_COLS)
MODEL_FEATURE_COLS = ENTRY_FEATURE_COLS + PRED_FEATURE_COLS + PATH_META_COLS

SIGNAL_GROUPS = {
    "entry_features": ENTRY_FEATURE_COLS,
    "pred_features": PRED_FEATURE_COLS,
    "path_state": PATH_META_COLS,
}

FEATURE_EXPLAINABILITY: dict[str, dict[str, str]] = dict(ph.FEATURE_EXPLAINABILITY)
FEATURE_EXPLAINABILITY.update(
    {
        "check_offset_min": {
            "group": "path_state",
            "why": "Minutes from entry to this check (60, 120, 180, …)",
        },
        "forward_from_check_min": {
            "group": "path_state",
            "why": "Requested look-ahead from check (120); exit may clip to EOD",
        },
        "minutes_pred_to_exit": {
            "group": "path_state",
            "why": "Minutes from check to labeled exit (≤120; shorter when EOD-clipped)",
        },
        "return_to_exit_pct": {
            "group": "path_state",
            "why": "Capital return from TRADE ENTRY → exit (not from check→exit)",
        },
        "horizon_min": {
            "group": "path_state",
            "why": "Actual minutes entry→exit (equals check_offset + forward, or less if EOD)",
        },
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
        / "combine_data_strangle_path_60m_check_120m_fwd_0945_1315_lean_5m"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return base.target_dir(repo)


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return base.target_path(repo, year, quarter)


def list_years(repo: Path) -> list[int]:
    return ph.list_years(repo)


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


def _configure_base_feature_window() -> None:
    base.ENTRY_START = ENTRY_START
    base.ENTRY_END = FEATURE_END
    base.TAPE_END_MIN = FEATURE_END.hour * 60 + FEATURE_END.minute
    base.SIGNAL_INTERVAL_MIN = SIGNAL_INTERVAL_MIN


def _session_eod_ts(entry_ts: pd.Timestamp) -> pd.Timestamp:
    d0 = pd.Timestamp(entry_ts).normalize()
    return d0 + pd.Timedelta(hours=SESSION_EOD.hour, minutes=SESSION_EOD.minute)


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
    for h in LABEL_HORIZONS_MIN:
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
    return ph._horizon_exit_ts(row, h)


def _return_at_horizon(row: pd.Series, h: int) -> float:
    return ph._return_at_horizon(row, h)


def _match_return_at_exit(row: pd.Series, exit_ts: pd.Timestamp) -> tuple[float, float, int | None]:
    """Match discrete target return whose exit_datetime == exit_ts (vs entry).

    Exact clock match only — otherwise leave NaN for tape MTM fill.
    """
    for h in LABEL_HORIZONS_MIN:
        ex = _horizon_exit_ts(row, h)
        if pd.isna(ex):
            continue
        if pd.Timestamp(ex) == pd.Timestamp(exit_ts):
            ret = _return_at_horizon(row, h)
            adv = pd.to_numeric(row.get(f"max_adverse_return_pct_{h}m"), errors="coerce")
            return (
                float(ret) if np.isfinite(ret) else np.nan,
                float(adv) if np.isfinite(adv) else np.nan,
                int(h),
            )
    return np.nan, np.nan, None


def _realized_return_to_pred(row: pd.Series, pred_ts: pd.Timestamp) -> float:
    return ph._realized_return_to_pred(row, pred_ts)


def fill_return_to_pred_from_tape(steps: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    return ph.fill_return_to_pred_from_tape(steps, tape)


def fill_return_to_exit_from_tape(steps: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """MTM-fill return_to_exit_pct (entry→exit) when discrete horizons miss the clock."""
    out = steps.copy()
    need = out["return_to_exit_pct"].isna()
    if not bool(need.any()):
        return out
    px = ph._leg_px_lookup(tape)
    if px.empty:
        print("  warn: cannot MTM-fill return_to_exit (empty tape px)")
        return out

    pe = px.loc[px["Option_Type"] == "PE"].rename(
        columns={"StrikePrice": "pe_strike", "Option_Close": "_pe"}
    )
    ce = px.loc[px["Option_Type"] == "CE"].rename(
        columns={"StrikePrice": "ce_strike", "Option_Close": "_ce"}
    )
    sub = out.loc[need, ["entry_datetime", "exit_datetime", "pe_strike", "ce_strike", "ExpiryDate"]].copy()
    sub["_i"] = sub.index
    sub["ExpiryDate"] = pd.to_datetime(sub["ExpiryDate"]).dt.normalize()
    sub["pe_strike"] = sub["pe_strike"].astype(float)
    sub["ce_strike"] = sub["ce_strike"].astype(float)

    e = sub.rename(columns={"entry_datetime": "Datetime"})
    e = e.merge(pe[["Datetime", "ExpiryDate", "pe_strike", "_pe"]], on=["Datetime", "ExpiryDate", "pe_strike"], how="left")
    e = e.merge(ce[["Datetime", "ExpiryDate", "ce_strike", "_ce"]], on=["Datetime", "ExpiryDate", "ce_strike"], how="left")
    e = e.rename(columns={"_pe": "_pe_entry", "_ce": "_ce_entry"}).drop(columns=["Datetime"])

    x = sub.rename(columns={"exit_datetime": "Datetime"})
    x = x.merge(pe[["Datetime", "ExpiryDate", "pe_strike", "_pe"]], on=["Datetime", "ExpiryDate", "pe_strike"], how="left")
    x = x.merge(ce[["Datetime", "ExpiryDate", "ce_strike", "_ce"]], on=["Datetime", "ExpiryDate", "ce_strike"], how="left")
    x = x.rename(columns={"_pe": "_pe_exit", "_ce": "_ce_exit"})

    m = e[["_i", "_pe_entry", "_ce_entry"]].merge(x[["_i", "_pe_exit", "_ce_exit"]], on="_i", how="left")
    rets = [
        ph._mtm_return_pct(pe_e, ce_e, pe_x, ce_x)
        if np.isfinite(pe_e) and np.isfinite(ce_e) and np.isfinite(pe_x) and np.isfinite(ce_x)
        else np.nan
        for pe_e, ce_e, pe_x, ce_x in zip(
            m["_pe_entry"].to_numpy(),
            m["_ce_entry"].to_numpy(),
            m["_pe_exit"].to_numpy(),
            m["_ce_exit"].to_numpy(),
        )
    ]
    filled = pd.Series(rets, index=m["_i"].to_numpy())
    n_before = int(need.sum())
    out.loc[filled.index, "return_to_exit_pct"] = filled
    out["y_pos_exit"] = np.where(
        out["return_to_exit_pct"].notna(),
        (out["return_to_exit_pct"] > POS_THRESHOLD).astype(float),
        np.nan,
    )
    n_after = int(out["return_to_exit_pct"].isna().sum())
    print(
        f"  MTM-filled return_to_exit: need={n_before:,} → still_null={n_after:,} "
        f"({100.0 * n_after / max(len(out), 1):.2f}%)"
    )
    return out


def expand_path_steps(entries: pd.DataFrame) -> pd.DataFrame:
    """One row per (entry, check) — checks every 60m; label = entry→(check+120 / EOD)."""
    rows: list[dict] = []
    eod_min = SESSION_EOD.hour * 60 + SESSION_EOD.minute
    start_mins = ENTRY_START.hour * 60 + ENTRY_START.minute
    feat_end_mins = FEATURE_END.hour * 60 + FEATURE_END.minute

    for row_map in entries.to_dict(orient="records"):
        entry_ts = pd.Timestamp(row_map["Datetime"])
        eod_ts = _session_eod_ts(entry_ts)
        offset = CHECK_EVERY_MIN
        while True:
            pred_ts = entry_ts + pd.Timedelta(minutes=offset)
            pred_mins = pred_ts.hour * 60 + pred_ts.minute
            if pred_mins > feat_end_mins or pred_ts.time() > FEATURE_END:
                break
            if pred_ts <= entry_ts:
                break
            if (pred_mins - start_mins) % SIGNAL_INTERVAL_MIN:
                offset += CHECK_EVERY_MIN
                continue

            exit_ts = pred_ts + pd.Timedelta(minutes=FORWARD_FROM_CHECK_MIN)
            if exit_ts > eod_ts:
                exit_ts = eod_ts
            if exit_ts <= pred_ts:
                break

            row_s = pd.Series(row_map)
            ret, adv, matched_h = _match_return_at_exit(row_s, exit_ts)
            realized = _realized_return_to_pred(row_s, pred_ts)
            exit_m = exit_ts.hour * 60 + exit_ts.minute
            is_eod = float(exit_m == eod_min)
            hold = float((exit_ts - entry_ts).total_seconds() / 60.0)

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
                    "check_offset_min": int(offset),
                    "forward_from_check_min": int(FORWARD_FROM_CHECK_MIN),
                    "horizon_min": int(round(hold)) if matched_h is None else int(matched_h),
                    "minutes_entry_to_pred": float(offset),
                    "minutes_pred_to_exit": float((exit_ts - pred_ts).total_seconds() / 60.0),
                    "minutes_entry_to_exit": hold,
                    "is_eod_horizon": is_eod,
                    "return_to_pred_pct": realized,
                    "y_pos_to_pred": float(realized > POS_THRESHOLD) if np.isfinite(realized) else np.nan,
                    "return_to_exit_pct": float(ret) if np.isfinite(ret) else np.nan,
                    "y_pos_exit": float(ret > POS_THRESHOLD) if np.isfinite(ret) else np.nan,
                    "max_adverse_to_exit_pct": float(adv) if np.isfinite(adv) else np.nan,
                }
            )
            offset += CHECK_EVERY_MIN

    if not rows:
        return pd.DataFrame()
    out = pd.DataFrame(rows)
    print(
        f"  path steps={len(out):,} | check offsets={sorted(out['check_offset_min'].unique())} | "
        f"pred {out['pred_datetime'].dt.time.min()} -> {out['pred_datetime'].dt.time.max()}"
    )
    return out


def _skeleton_from_clocks(steps: pd.DataFrame, clock_col: str) -> pd.DataFrame:
    return ph._skeleton_from_clocks(steps, clock_col)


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
    out = ph.attach_features_at_clocks(repo, skeleton, vix=vix, trend=trend, winrate=winrate, tape=tape)
    if "minutes_left_session" in out.columns and "minutes_to_eod" not in out.columns:
        out["minutes_to_eod"] = out["minutes_left_session"]
    return out


def build_winrate_table_path(repo: Path, years: Iterable[int]) -> pd.DataFrame:
    return ph.build_winrate_table_path(repo, years)


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = base.FOCUS_WINGS,
) -> pd.DataFrame | None:
    entries = load_target_entries(repo, year, quarter)
    if entries is None or entries.empty:
        return None
    entries = entries.loc[entries["wing_k"].isin(list(wings))].copy()
    entries = base.keep_nearest_two_expiries(entries)

    steps = expand_path_steps(entries)
    if steps.empty:
        print("  no valid path steps")
        return None

    entry_skel = _skeleton_from_clocks(steps, "entry_datetime")
    pred_skel = _skeleton_from_clocks(steps, "pred_datetime")
    skel = pd.concat([entry_skel, pred_skel], ignore_index=True).drop_duplicates(JOIN_KEYS)

    days = sorted(skel["TradeDate"].unique())
    contracts = (
        skel[CONTRACT_KEYS].drop_duplicates()
        if set(CONTRACT_KEYS).issubset(skel.columns)
        else steps[CONTRACT_KEYS].drop_duplicates()
    )
    if "TradeDate" not in contracts.columns:
        contracts = steps[CONTRACT_KEYS].drop_duplicates()

    print(f"  feature skeleton rows={len(skel):,} | loading option tape...")
    _configure_base_feature_window()
    tape = base.load_option_tape_for_contracts(repo, days, contracts)
    steps = fill_return_to_pred_from_tape(steps, tape)
    steps = fill_return_to_exit_from_tape(steps, tape)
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
            "check_offset_min",
            "forward_from_check_min",
        ]
        + LABEL_COLS
        + list(MODEL_FEATURE_COLS)
    ):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(
        ["entry_datetime", "check_offset_min", "pe_strike", "ce_strike"]
    ).reset_index(drop=True)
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
    print(
        f"Check every {CHECK_EVERY_MIN}m after entry | "
        f"forward look {FORWARD_FROM_CHECK_MIN}m from check | "
        f"label = return ENTRY→exit (exit may clip to {SESSION_EOD})"
    )
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading VIX...")
    vix = base.load_vix(repo)
    print("Building trend + S/R through feature end...")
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
        fp = odir / f"NIFTY_COMBINED_STRANGLE_PATH_60M_CHECK_120M_FWD_0945_1315_{y}_Q{q}_5m.parquet"
        df.to_parquet(fp, index=False)
        written.append(fp)
        print("  wrote", fp.name, "rows", len(df))

    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "feature_end": str(FEATURE_END),
        "check_every_min": CHECK_EVERY_MIN,
        "forward_from_check_min": FORWARD_FROM_CHECK_MIN,
        "labels": {
            "return_to_exit_pct": (
                "capital return from TRADE ENTRY → exit; "
                f"exit = min(check+{FORWARD_FROM_CHECK_MIN}m, EOD 15:15)"
            ),
            "y_pos_exit": f"return_to_exit_pct > {POS_THRESHOLD}",
            "return_to_pred_pct": "path state: return already realized entry→check",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Check clocks every 60m after entry (not exit-60m like the hourly path combine)",
            "Label look-ahead is 120m from the check, but PnL is always vs entry",
            "EOD clip when check+120 would pass 15:15",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print("Wrote", len(written), "quarter files + catalog")
    return odir
