"""CLI: compute early-window Table A/B for Feb 2026 (or custom weeks).

Example:
  .venv\\Scripts\\python.exe -m exploration.compute_feb2026
from the exploration folder, or run this file directly.
"""
from __future__ import annotations

from datetime import time as dt_time
from pathlib import Path

from early_window_mtm import (
    compute_early_vs_eod,
    early_vs_eod_sign_stats,
    feb2026_weeks,
    find_repo_dir,
    pivot_pnl,
)

WING_KS = [4, 5, 6, 8, 10]


def main() -> None:
    repo = find_repo_dir()
    out_dir = (
        repo
        / "data"
        / "models"
        / "v1"
        / "nifty"
        / "exploration_early_window_vs_eod"
        / "feb2026"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    df = compute_early_vs_eod(
        repo=repo,
        weeks=feb2026_weeks(),
        wing_ks=WING_KS,
        decision_time=dt_time(9, 45),
        early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
        include_prior_eod=True,
    )
    df.to_csv(out_dir / "feb2026_early_window_vs_eod.csv", index=False)

    print("=== Table B: eod_return_pct (short @09:45) ===")
    print(pivot_pnl(df, "eod_return_pct", WING_KS).round(3).to_string())

    for col, title in [
        ("pnl_prior_eod_to_decision", "prior EOD -> 09:45"),
        ("pnl_0916_to_decision", "09:16 -> 09:45"),
        ("pnl_0930_to_decision", "09:30 -> 09:45"),
        ("pnl_0940_to_decision", "09:40 -> 09:45"),
    ]:
        print(f"\n=== Table A: {title} ===")
        print(pivot_pnl(df, col, WING_KS).round(3).to_string())
        st = early_vs_eod_sign_stats(df, col)
        print("sign stats (early_neg -> eod_neg):")
        print(st.round(3).to_string(index=False))
        st.to_csv(out_dir / f"stats_{col}.csv", index=False)

    print("\nSaved under", out_dir)


if __name__ == "__main__":
    main()
