"""Part B - combine features from target + raw (VIX required)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402

sys.path.insert(0, str(C.FEATURES_DIR))
import combine_one_leg_0945_1400_next_nearest_lib as one_leg  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--refresh",
        action="store_true",
        help="COMBINE_SKIP_EXISTING=False (rebuild FEATURE_YEARS)",
    )
    args = ap.parse_args(argv)

    skip = bool(C.COMBINE_SKIP_EXISTING) and not bool(args.refresh)
    print("=== run_02_combine ===", flush=True)
    print("Years", C.FEATURE_YEARS, "skip_existing", skip, flush=True)

    vix = one_leg.load_vix(C.REPO_DIR)
    print(
        f"VIX rows={len(vix):,} {vix['Datetime'].min()} -> {vix['Datetime'].max()}",
        flush=True,
    )
    # Require VIX coverage through strategy window
    if vix["Datetime"].max() < C.STRATEGY_START:
        raise RuntimeError(
            f"VIX ends {vix['Datetime'].max()} before STRATEGY_START {C.STRATEGY_START}; "
            "fetch India VIX first"
        )

    out = one_leg.run_all(
        C.REPO_DIR,
        years=list(C.FEATURE_YEARS),
        skip_existing=skip,
    )
    print("Combine out:", out, flush=True)

    # Spot-check VIX nulls on 2026 Q2 (Jun/Jul)
    q2 = out / "NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_2026_Q2_1m.parquet"
    if q2.exists():
        import pandas as pd

        df = pd.read_parquet(q2, columns=["Datetime", "vix_close"], engine="pyarrow")
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        junjul = df.loc[
            (df["Datetime"] >= "2026-06-01") & (df["Datetime"] <= "2026-07-31"), "vix_close"
        ]
        print(
            f"combine VIX Jun-Jul: n={len(junjul):,} null%={float(junjul.isna().mean())*100:.2f}",
            flush=True,
        )
    print("=== run_02_combine done ===", flush=True)


if __name__ == "__main__":
    main()
