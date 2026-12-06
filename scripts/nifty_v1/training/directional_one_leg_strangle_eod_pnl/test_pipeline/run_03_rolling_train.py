"""Part C - rolling weekly train for Apr-Jul 2026 (60d pre-June + Jun/Jul).

Reuses jun/jul pipeline Part C cells with:
  - OOT_FIRST_MONDAY = 2026-04-06 (60d before first June week)
  - MODEL_GROUP = test_pipeline_* (isolated from existing jun_jul2026)
  - ALIGN_TO_MAIN_CACHE overlay for duplicate/mismatch rows vs MAIN cache
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402
from nb_exec import exec_cells  # noqa: E402

# Shared calendar (defines REPO_DIR/NIFTY_DIR) + Part C cells
CELLS = [2, 14, 16, 18, 20, 22, 24]


def build_replacements(
    *,
    align: bool,
    skip_existing: bool,
    restart: bool,
    rebuild_cache: bool,
) -> list[tuple[str, str]]:
    old_group = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
    old_cache = "_cache_joined_buy_next_0945_1400_jun_jul2026_f32"
    new_cache = C.JOINED_CACHE_NAME.replace(".parquet", "")
    return [
        # model group + cache filenames
        (old_group, C.MODEL_GROUP),
        (old_cache, new_cache),
        # calendar (cell 14 redefines these)
        # cell 2 shared calendar
        (
            'OOT_FIRST_MONDAY = pd.Timestamp("2026-06-01")  # first Mon week of June 2026',
            f'OOT_FIRST_MONDAY = pd.Timestamp("{C.OOT_FIRST_MONDAY.date()}")  # 60d pre-June + Jun/Jul',
        ),
        # cell 14 Part C config (redefines calendar)
        (
            'OOT_FIRST_MONDAY = pd.Timestamp("2026-06-01")  # test: first Mon week of June 2026',
            f'OOT_FIRST_MONDAY = pd.Timestamp("{C.OOT_FIRST_MONDAY.date()}")  # 60d pre-June + Jun/Jul',
        ),
        (
            'DATA_THROUGH = pd.Timestamp("2026-07-31")  # include last week of July (Mon 2026-07-27)',
            f'DATA_THROUGH = pd.Timestamp("{C.DATA_THROUGH.date()}")',
        ),
        (
            'DATA_THROUGH = pd.Timestamp("2026-07-31")  # cap through last week of July 2026',
            f'DATA_THROUGH = pd.Timestamp("{C.DATA_THROUGH.date()}")',
        ),
        (
            'LOAD_START = pd.Timestamp("2025-11-01")  # covers 6m before 2026-06-01 with buffer',
            f'LOAD_START = pd.Timestamp("{C.LOAD_START.date()}")  # covers 6m before {C.OOT_FIRST_MONDAY.date()}',
        ),
        # knobs
        ("ALIGN_TO_MAIN_CACHE = True", f"ALIGN_TO_MAIN_CACHE = {bool(align)}"),
        ("ALIGN_TO_MAIN_CACHE = False", f"ALIGN_TO_MAIN_CACHE = {bool(align)}"),
        ("SKIP_EXISTING = True", f"SKIP_EXISTING = {bool(skip_existing)}"),
        ("SKIP_EXISTING = False", f"SKIP_EXISTING = {bool(skip_existing)}"),
        ("RESTART_FROM_BEGINNING = False", f"RESTART_FROM_BEGINNING = {bool(restart)}"),
        ("RESTART_FROM_BEGINNING = True", f"RESTART_FROM_BEGINNING = {bool(restart)}"),
        ("REBUILD_JOINED_CACHE = False", f"REBUILD_JOINED_CACHE = {bool(rebuild_cache)}"),
        ("REBUILD_JOINED_CACHE = True", f"REBUILD_JOINED_CACHE = {bool(rebuild_cache)}"),
        # Safety: if notebook align lacks label rebuild, inject after align call.
        (
            "raw = align_joined_to_main_cache(raw)",
            "raw = align_joined_to_main_cache(raw)\n"
            "for h in HORIZON_SPECS:\n"
            "    thr = float(POS_THRESHOLD_BY_HORIZON[h['key']])\n"
            "    h['pos_threshold'] = thr\n"
            "    ret = raw[h['target_return']]\n"
            "    raw[h['label_col']] = np.where(ret.notna().to_numpy(), (ret.to_numpy() > thr).astype(np.float32), np.float32(np.nan))\n"
            "print('post-align: rebuilt y_pos_* from overlaid returns')",
        ),
    ]


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--no-align", action="store_true", help="Disable MAIN cache overlay")
    ap.add_argument("--restart", action="store_true", help="Retrain all weeks (ignore existing)")
    ap.add_argument("--rebuild-cache", action="store_true", help="Force rebuild joined cache")
    args = ap.parse_args(argv)

    align = bool(C.ALIGN_TO_MAIN_CACHE) and not bool(args.no_align)
    skip = bool(C.SKIP_EXISTING_MODELS) and not bool(args.restart or C.RESTART_FROM_BEGINNING)
    restart = bool(args.restart or C.RESTART_FROM_BEGINNING)
    rebuild = bool(args.rebuild_cache or C.REBUILD_JOINED_CACHE)

    print("=== run_03_rolling_train ===", flush=True)
    print("MODEL_GROUP", C.MODEL_GROUP, flush=True)
    print(
        f"OOT {C.OOT_FIRST_MONDAY.date()} -> {C.DATA_THROUGH.date()} | "
        f"LOAD_START={C.LOAD_START.date()} | ALIGN={align} | SKIP={skip}",
        flush=True,
    )
    print("Expected Mondays:", [d.date() for d in C.expected_oot_mondays()], flush=True)
    C.MODEL_DIR.mkdir(parents=True, exist_ok=True)

    reps = build_replacements(
        align=align, skip_existing=skip, restart=restart, rebuild_cache=rebuild
    )
    exec_cells(CELLS, replacements=reps)
    print("Models under:", C.MODEL_DIR, flush=True)
    print("=== run_03_rolling_train done ===", flush=True)


if __name__ == "__main__":
    main()
