"""Rebuild 2026 Q3+Q4 first-entry + recovery lean combines after pair features extend."""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
ROOT = (
    REPO
    / "algotrademodel"
    / "scripts"
    / "nifty_v1"
    / "training"
    / "strangle_eod_pnl_maxloss_recovery"
)
sys.path.insert(0, str(ROOT / "feature_new"))
sys.path.insert(0, str(ROOT / "feature_recovery"))

from combine_lean_0945_1015_15m_lib import (  # noqa: E402
    FOCUS_WINGS,
    build_quarter as build_first,
    build_winrate_table,
    load_spot_vix,
    load_wing_daily_eod,
    out_dir as first_out_dir,
)
import combine_lean_1000_1400_lib as reclib  # noqa: E402

# Training + primary book use 2m recovery emit (COMBINE_INTERVAL_MIN=2 / RECOVERY_INTERVAL_MIN=2).
reclib.MONITOR_STEP_MIN = 2


def main() -> None:
    print("Loading spot+VIX + wing winrate…", flush=True)
    spot_vix = load_spot_vix(REPO)
    daily = load_wing_daily_eod(REPO, [2025, 2026])
    winrate = build_winrate_table(daily, windows=(3, 7))

    odir = first_out_dir(REPO)
    print(f"\n==== first 0945-1015 -> {odir}", flush=True)
    for q in (3, 4):
        print(f"Building 2026 Q{q}...", flush=True)
        df = build_first(REPO, 2026, q, spot_vix=spot_vix, winrate=winrate, wings=FOCUS_WINGS)
        if df is None or df.empty:
            print(f"  SKIP empty 2026 Q{q}")
            continue
        fp = odir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2026_Q{q}_1m.parquet"
        df.to_parquet(fp, index=False)
        print(
            f"  wrote {fp.name} rows={len(df):,} | "
            f"{df['Datetime'].min()} -> {df['Datetime'].max()}",
            flush=True,
        )

    odir = reclib.out_dir(REPO)
    print(
        f"\n==== recovery 1000-1400 (MONITOR_STEP_MIN={reclib.MONITOR_STEP_MIN}) -> {odir}",
        flush=True,
    )
    for q in (3, 4):
        print(f"Building 2026 Q{q}...", flush=True)
        df = reclib.build_quarter(
            REPO, 2026, q, spot_vix=spot_vix, winrate=winrate, wings=reclib.FOCUS_WINGS
        )
        if df is None or df.empty:
            print(f"  SKIP empty 2026 Q{q}")
            continue
        fp = (
            odir
            / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_2026_Q{q}_{int(reclib.MONITOR_STEP_MIN)}m.parquet"
        )
        df.to_parquet(fp, index=False)
        print(
            f"  wrote {fp.name} rows={len(df):,} | "
            f"{df['Datetime'].min()} -> {df['Datetime'].max()}",
            flush=True,
        )

    print("\nDone.", flush=True)


if __name__ == "__main__":
    main()
