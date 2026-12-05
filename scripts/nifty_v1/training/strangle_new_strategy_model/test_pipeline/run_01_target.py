"""Part A - rebuild buy-next target from raw processed options (shared target dir)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
from nb_exec import exec_cells  # noqa: E402


# Shared calendar + Part A (config, helpers, run)
CELLS = [2, 4, 6, 8]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--force", action="store_true", help="FORCE_REBUILD target quarters")
    args = ap.parse_args(argv)

    force = bool(args.force or C.FORCE_REBUILD_TARGET)
    print("=== run_01_target ===", flush=True)
    print("YEARS", C.TARGET_YEARS, "FORCE_REBUILD", force, flush=True)

    # Cell 2 sets OOT calendar; we override after/inject before Part A uses YEARS.
    # Part A cell 4 defines YEARS/FORCE_REBUILD — patch those literals.
    years_lit = "[" + ", ".join(str(y) for y in C.TARGET_YEARS) + "]"
    reps = [
        ('YEARS: list[int] | None = [2026]', f"YEARS: list[int] | None = {years_lit}"),
        ("FORCE_REBUILD = False", f"FORCE_REBUILD = {force}"),
        ("FORCE_REBUILD = True", f"FORCE_REBUILD = {force}"),
    ]
    exec_cells(CELLS, replacements=reps)
    print("Target dir:", C.TARGET_DIR, flush=True)
    print("=== run_01_target done ===", flush=True)


if __name__ == "__main__":
    main()
