"""
FWD entry combine focused on **180m** (else EOD) labels.

Same lean features as `combine_lean_0945_1315_5m_lib`, but:
  - primary label = return entry → entry+180m
  - if remaining to 15:15 is < 180m, label uses the **EOD (15:15)** return
    (already how `return_180m_pct` is clipped in the target; we also flag it)
  - feature `minutes_to_eod` = minutes from bar clock until 15:15

Writes a separate out dir so the multi-horizon FWD combine is untouched.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

import combine_lean_0945_1315_5m_lib as base

PRIMARY_HORIZON_MIN = 180
EOD_IF_REMAINING_LT_MIN = 180  # under 180m to 15:15 → use EOD return
POS_THRESHOLD = base.POS_THRESHOLD

JOIN_KEYS = list(base.JOIN_KEYS)
CONTRACT_KEYS = list(base.CONTRACT_KEYS)
MODEL_FEATURE_COLS = list(base.MODEL_FEATURE_COLS)
SIGNAL_GROUPS = dict(base.SIGNAL_GROUPS)
FEATURE_EXPLAINABILITY = dict(base.FEATURE_EXPLAINABILITY)
FOCUS_WINGS = base.FOCUS_WINGS
ENTRY_START = base.ENTRY_START
ENTRY_END = base.ENTRY_END
SIGNAL_INTERVAL_MIN = base.SIGNAL_INTERVAL_MIN
SESSION_EOD = base.SESSION_EOD
HORIZONS = base.HORIZONS

LABEL_COLS = [
    "return_180m_pct",
    "y_pos_180m",
    "max_adverse_return_pct_180m",
    "hold_minutes_180m",
    "exit_is_eod_180m",
    "direct_eod",
    "remaining_to_session_end_min",
    # keep shorter horizons for diagnostics / optional heads
    "return_90m_pct",
    "return_120m_pct",
    "y_pos_90m",
    "y_pos_120m",
]


def find_repo_dir(start: Path | None = None) -> Path:
    return base.find_repo_dir(start)


def out_dir(repo: Path) -> Path:
    d = (
        repo
        / "data"
        / "features"
        / "v1"
        / "nifty"
        / "combine_data_strangle_fwd_180m_0945_1315_lean_5m"
    )
    d.mkdir(parents=True, exist_ok=True)
    return d


def target_dir(repo: Path) -> Path:
    return base.target_dir(repo)


def target_path(repo: Path, year: int, quarter: int) -> Path:
    return base.target_path(repo, year, quarter)


def list_years(repo: Path) -> list[int]:
    return base.list_years(repo)


def resolve_start_year_quarter(start_year_quarter: tuple[int, int] | None) -> tuple[int, int]:
    return base.resolve_start_year_quarter(start_year_quarter)


def iter_year_quarters(
    years: list[int], start_year_quarter: tuple[int, int] | None = None
) -> list[tuple[int, int]]:
    return base.iter_year_quarters(years, start_year_quarter)


def _apply_180m_eod_label(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure primary label is 180m, falling back to EOD when remaining < 180m.

    Target already clips `return_180m_pct` exit to 15:15 when entry+180 exceeds
    session end. Here we only flag that case and re-derive y_pos_180m.
    """
    out = df.copy()
    if "return_180m_pct" not in out.columns:
        raise KeyError(
            "Missing return_180m_pct — rebuild "
            "target_variable_nifty_strangle_pnl_60_90_120m_0930_1430_5m first."
        )

    rem = pd.to_numeric(
        out.get("remaining_to_session_end_min", out.get("minutes_to_eod")),
        errors="coerce",
    )
    hold = pd.to_numeric(out.get("hold_minutes_180m"), errors="coerce")
    # True when we cannot fit a full 180m hold → exit is session EOD
    exit_is_eod = (rem < float(EOD_IF_REMAINING_LT_MIN)) | (
        hold.notna() & (hold < float(PRIMARY_HORIZON_MIN) - 1e-6)
    )
    out["exit_is_eod_180m"] = exit_is_eod.astype(float)

    r180 = pd.to_numeric(out["return_180m_pct"], errors="coerce")
    out["y_pos_180m"] = (r180 > POS_THRESHOLD).astype(float)
    out.loc[r180.isna(), "y_pos_180m"] = np.nan
    return out


def build_quarter(
    repo: Path,
    year: int,
    quarter: int,
    *,
    vix: pd.DataFrame,
    trend: pd.DataFrame,
    winrate: pd.DataFrame,
    wings: Iterable[int] = FOCUS_WINGS,
) -> pd.DataFrame | None:
    out = base.build_quarter(repo, year, quarter, vix=vix, trend=trend, winrate=winrate, wings=wings)
    if out is None or out.empty:
        return None
    out = _apply_180m_eod_label(out)
    if "minutes_to_eod" not in out.columns and "minutes_left_session" in out.columns:
        out["minutes_to_eod"] = out["minutes_left_session"]

    keep: list[str] = []
    for c in JOIN_KEYS + ["TradeDate", "pe_offset", "ce_offset", "Spot_Close"] + LABEL_COLS + list(
        MODEL_FEATURE_COLS
    ):
        if c in out.columns and c not in keep:
            keep.append(c)
    out = out[keep].sort_values(JOIN_KEYS).reset_index(drop=True)

    eod_share = float(out["exit_is_eod_180m"].mean()) if "exit_is_eod_180m" in out.columns else float("nan")
    print(
        f"  180m label: pos={out['y_pos_180m'].mean():.3f} | "
        f"exit_is_eod_180m={eod_share:.3f} | "
        f"minutes_to_eod in X={'minutes_to_eod' in out.columns}"
    )
    return out


def run_all(
    repo: Path | None = None,
    *,
    years: list[int] | None = None,
    wings: Iterable[int] = FOCUS_WINGS,
    start_year_quarter: tuple[int, int] | None = None,
) -> Path:
    repo = repo or find_repo_dir()
    odir = out_dir(repo)
    years = years or list_years(repo)
    start_yq = resolve_start_year_quarter(start_year_quarter)
    quarters = iter_year_quarters(years, start_yq)

    print("Repo:", repo)
    print("Out:", odir)
    print("Years:", years)
    print("Start quarter:", f"{start_yq[0]} Q{start_yq[1]}")
    print("Window:", ENTRY_START, "->", ENTRY_END, f"every {SIGNAL_INTERVAL_MIN}m")
    print(
        f"Primary label: return_{PRIMARY_HORIZON_MIN}m_pct "
        f"(EOD if remaining < {EOD_IF_REMAINING_LT_MIN}m to {SESSION_EOD})"
    )
    print("Feature minutes_to_eod: minutes until 15:15")
    print("Model features:", len(MODEL_FEATURE_COLS))

    print("Loading VIX...")
    vix = base.load_vix(repo)
    print("Building trend + S/R...")
    trend = base.build_trend_sr(repo)
    wr_years = sorted(set(years) | {start_yq[0] - 1})
    print("Loading wing winrate...")
    winrate = base.build_winrate_table(repo, wr_years)

    written = []
    for y, q in quarters:
        print(f"Building {y} Q{q}...")
        df = build_quarter(repo, y, q, vix=vix, trend=trend, winrate=winrate, wings=wings)
        if df is None or df.empty:
            continue
        fp = odir / f"NIFTY_COMBINED_STRANGLE_FWD_180M_0945_1315_{y}_Q{q}_5m.parquet"
        df.to_parquet(fp, index=False)
        written.append(fp)
        print("  wrote", fp.name, "rows", len(df))

    catalog = {
        "entry_window": {
            "start": str(ENTRY_START),
            "end": str(ENTRY_END),
            "interval_min": SIGNAL_INTERVAL_MIN,
        },
        "primary_horizon_min": PRIMARY_HORIZON_MIN,
        "eod_if_remaining_lt_min": EOD_IF_REMAINING_LT_MIN,
        "session_eod": str(SESSION_EOD),
        "labels": {
            "return_180m_pct": (
                f"entry→entry+{PRIMARY_HORIZON_MIN}m, else EOD 15:15 when "
                f"remaining < {EOD_IF_REMAINING_LT_MIN}m"
            ),
            "y_pos_180m": f"return_180m_pct > {POS_THRESHOLD}",
            "exit_is_eod_180m": "1 if label exit is session EOD (could not fit full 180m)",
            "target_dir": str(target_dir(repo)),
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Sibling of combine_lean_0945_1315_5m_lib with 180m/EOD primary label",
            "minutes_to_eod = minutes from bar clock until 15:15",
            "Does not overwrite combine_data_strangle_fwd_0945_1315_lean_5m",
        ],
    }
    (odir / "SIGNAL_GROUPS.json").write_text(json.dumps(catalog, indent=2), encoding="utf-8")
    pd.DataFrame(
        [{"feature": f, **FEATURE_EXPLAINABILITY.get(f, {})} for f in MODEL_FEATURE_COLS]
    ).to_csv(odir / "FEATURE_CATALOG.csv", index=False)
    print("Wrote", len(written), "quarter files + catalog")
    return odir
