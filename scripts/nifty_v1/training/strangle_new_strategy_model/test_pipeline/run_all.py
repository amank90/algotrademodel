"""Single entry: raw -> target -> combine -> train (60d+Jun/Jul) -> parity -> thr-tune -> balanced BT."""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


STEPS = [
    ("01_target", "run_01_target.py"),
    ("02_combine", "run_02_combine.py"),
    ("03_train", "run_03_rolling_train.py"),
    ("04_parity", "run_04_parity_check.py"),
    ("04b_models", "run_04b_compare_models.py"),
    ("05_thr_tune", "run_05_thr_tune_60d.py"),
    ("06_backtest", "run_06_backtest_balanced.py"),
]


def run_step(script: str, extra: list[str], env: dict) -> None:
    cmd = [sys.executable, "-u", str(HERE / script), *extra]
    print("\n##########", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, cwd=str(HERE), env=env)
    if r.returncode != 0:
        raise SystemExit(r.returncode)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--from-step",
        default="01_target",
        choices=[s[0] for s in STEPS],
        help="Start from this step",
    )
    ap.add_argument(
        "--only",
        nargs="*",
        choices=[s[0] for s in STEPS],
        help="Run only these steps (default: all from --from-step)",
    )
    ap.add_argument(
        "--variant",
        choices=["aligned", "noalign"],
        default=None,
        help="aligned=MAIN overlay+label rebuild; noalign=scratch join keep ~637 diffs",
    )
    ap.add_argument("--force-target", action="store_true")
    ap.add_argument("--refresh-combine", action="store_true")
    ap.add_argument("--no-align", action="store_true")
    ap.add_argument("--restart-train", action="store_true")
    ap.add_argument("--rebuild-cache", action="store_true")
    ap.add_argument("--fill-mismatches", action="store_true",
                    help="On parity fail, overlay MAIN cache for mismatched keys")
    ap.add_argument("--use-tuned-thr", action="store_true",
                    help="Backtest with thr-tune best_grid instead of BALANCED")
    args = ap.parse_args(argv)

    env = os.environ.copy()
    if args.variant:
        env["TEST_PIPELINE_VARIANT"] = args.variant
    variant = env.get("TEST_PIPELINE_VARIANT", "aligned")
    print(f"TEST_PIPELINE_VARIANT={variant}", flush=True)

    # noalign implies scratch cache + no MAIN overlay + full retrain
    if variant == "noalign":
        args.no_align = True
        args.rebuild_cache = True
        args.restart_train = True

    start_idx = [s[0] for s in STEPS].index(args.from_step)
    selected = set(args.only) if args.only else None

    for i, (name, script) in enumerate(STEPS):
        if i < start_idx:
            continue
        if selected is not None and name not in selected:
            continue
        extra: list[str] = []
        if name == "01_target" and args.force_target:
            extra.append("--force")
        if name == "02_combine" and args.refresh_combine:
            extra.append("--refresh")
        if name == "03_train":
            if args.no_align:
                extra.append("--no-align")
            if args.restart_train:
                extra.append("--restart")
            if args.rebuild_cache:
                extra.append("--rebuild-cache")
        if name == "04_parity" and args.fill_mismatches:
            extra.append("--fill-mismatches")
        if name == "06_backtest" and args.use_tuned_thr:
            extra.append("--use-tuned-thr")
        run_step(script, extra, env)

    print("\n=== run_all finished ===", flush=True)


if __name__ == "__main__":
    main()

