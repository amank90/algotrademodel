"""Replace differing feature rows in jun_jul joined cache with original (main) values, then retrain.

1) Backup jun_jul cache
2) Overlay FEATURE_COLS from main rolling joined cache onto matching keys
3) Delete jun_jul week model dirs so Part C retrains
4) Run Part C with RESTART_FROM_BEGINNING
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

MAIN_DIR = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
)
TEST_DIR = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)
MAIN_CACHE = MAIN_DIR / "_cache_joined_buy_next_0945_1400_f32.parquet"
TEST_CACHE = TEST_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"
BACKUP = TEST_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.before_old_overlay.parquet"

KEY = ["Datetime", "side", "wing_k"]
LOAD_START = pd.Timestamp("2025-11-01")
DATA_THROUGH = pd.Timestamp("2026-07-31")


def feature_cols() -> list[str]:
    return pd.read_csv(TEST_DIR / "2026-06-01" / "10m" / "features.csv")["feature"].astype(
        str
    ).tolist()


def overlay() -> dict:
    feats = feature_cols()
    value_cols = [c for c in feats if c not in KEY]
    print("features to overlay:", len(value_cols))

    if not TEST_CACHE.exists():
        raise FileNotFoundError(TEST_CACHE)
    if not MAIN_CACHE.exists():
        raise FileNotFoundError(MAIN_CACHE)

    if not BACKUP.exists():
        print("Backing up", TEST_CACHE.name, "->", BACKUP.name)
        shutil.copy2(TEST_CACHE, BACKUP)
    else:
        print("Backup already exists:", BACKUP.name)

    # Read test cache fully (jun_jul span is ~200MB)
    print("Reading jun_jul cache...")
    test = pq.read_table(str(TEST_CACHE)).to_pandas()
    test["Datetime"] = pd.to_datetime(test["Datetime"])
    test["side"] = test["side"].astype(str)
    test["wing_k"] = pd.to_numeric(test["wing_k"], errors="coerce")
    print("jun_jul rows", len(test))

    # Read main only for overlapping datetimes
    t0, t1 = test["Datetime"].min(), test["Datetime"].max()
    print(f"Reading main cache overlap {t0} -> {t1} ...")
    names = set(pq.ParquetFile(str(MAIN_CACHE)).schema_arrow.names)
    want = list(dict.fromkeys([c for c in [*KEY, *value_cols] if c in names]))
    main = pq.read_table(
        str(MAIN_CACHE),
        columns=want,
        filters=[
            ("Datetime", ">=", pd.Timestamp(t0)),
            ("Datetime", "<=", pd.Timestamp(t1)),
        ],
    ).to_pandas()
    if main.columns.duplicated().any():
        main = main.loc[:, ~main.columns.duplicated()].copy()
    main["Datetime"] = pd.to_datetime(main["Datetime"])
    main["side"] = main["side"].astype(str)
    main["wing_k"] = pd.to_numeric(main["wing_k"], errors="coerce")
    print("main overlap rows", len(main))

    # Dedup main on KEY keep last (consistent)
    main = main.drop_duplicates(KEY, keep="last")

    before = test[KEY + value_cols].merge(main, on=KEY, how="left", suffixes=("", "_old"))
    # count diffs where old present
    n_matched = before["side"].notna().sum()  # always true; use an old col
    # better: merge indicator
    chk = test[KEY].merge(main[KEY].assign(_has=1), on=KEY, how="left")
    n_with_old = int(chk["_has"].fillna(0).sum())
    print("jun_jul rows with matching main key:", n_with_old)

    # Compute which rows differ before overlay
    m = test.merge(main, on=KEY, how="inner", suffixes=("_t", "_m"))
    bad = np.zeros(len(m), dtype=bool)
    for c in value_cols:
        if f"{c}_t" not in m.columns or f"{c}_m" not in m.columns:
            continue
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        bad |= ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
    n_diff = int(bad.sum())
    print(f"rows differing before overlay: {n_diff:,} / {len(m):,}")

    # Overlay: set index on KEY for both
    test2 = test.copy()
    test2 = test2.set_index(KEY, drop=False)
    main2 = main.set_index(KEY, drop=False)
    common = test2.index.intersection(main2.index)
    print("overlaying feature cols on", len(common), "keys")
    for c in value_cols:
        if c not in test2.columns or c not in main2.columns:
            continue
        test2.loc[common, c] = main2.loc[common, c].to_numpy()
    test2 = test2.reset_index(drop=True)

    # verify
    m2 = test2.merge(main, on=KEY, how="inner", suffixes=("_t", "_m"))
    bad2 = np.zeros(len(m2), dtype=bool)
    for c in value_cols:
        vt = pd.to_numeric(m2[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(m2[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        bad2 |= ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
    print(f"rows differing AFTER overlay: {int(bad2.sum()):,} / {len(m2):,}")

    # Write float32-ish parquet like original
    out_path = TEST_CACHE
    # cast float64 feature cols to float32 where possible
    for c in value_cols:
        if c in test2.columns and pd.api.types.is_float_dtype(test2[c]):
            test2[c] = test2[c].astype("float32")
    table = pa.Table.from_pandas(test2, preserve_index=False)
    tmp = TEST_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.overlay_tmp.parquet"
    pq.write_table(table, str(tmp), compression="zstd")
    tmp.replace(out_path)
    print("Wrote patched cache:", out_path)
    return {"n_diff_before": n_diff, "n_diff_after": int(bad2.sum()), "n_overlay_keys": len(common)}


def wipe_week_models() -> int:
    n = 0
    for p in TEST_DIR.iterdir():
        if p.is_dir() and p.name[:4].isdigit() and p.name[4] == "-":
            shutil.rmtree(p)
            n += 1
            print("removed", p.name)
    # master aggregates
    for name in (
        "rolling_index.csv",
        "val_threshold_sweep_all.csv",
        "oot_threshold_sweep_all.csv",
        "val_thr_for_target_winrate.csv",
        "top20_features_all.csv",
        "run_meta.json",
    ):
        fp = TEST_DIR / name
        if fp.exists():
            fp.unlink()
            print("removed", name)
    return n


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def run_part_c_retrain() -> None:
    nb_path = Path(__file__).resolve().parent / (
        "pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
    )
    data = json.loads(nb_path.read_text(encoding="utf-8"))
    cell_idxs = [2, 14, 16, 18, 20, 22, 24]

    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    os.chdir(REPO)
    g: dict = {
        "__name__": "__main__",
        "__file__": str(nb_path),
        # Force no rebuild of joined cache (keep overlay) and full retrain
        "REBUILD_JOINED_CACHE": False,
        "SKIP_EXISTING": False,
        "RESTART_FROM_BEGINNING": True,
    }

    for idx in cell_idxs:
        cell = data["cells"][idx]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        # Override knobs in config cell
        if "SKIP_EXISTING" in src and "MODEL_GROUP" in src:
            src = src.replace("SKIP_EXISTING = True", "SKIP_EXISTING = False")
            src = src.replace(
                "RESTART_FROM_BEGINNING = False", "RESTART_FROM_BEGINNING = True"
            )
            src = src.replace(
                "RESTART_FROM_BEGINNING = True", "RESTART_FROM_BEGINNING = True"
            )
        if "REBUILD_JOINED_CACHE" in src:
            src = src.replace(
                "REBUILD_JOINED_CACHE = True", "REBUILD_JOINED_CACHE = False"
            )
            src = src.replace(
                "REBUILD_JOINED_CACHE = False", "REBUILD_JOINED_CACHE = False"
            )
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        if idx != 2:
            lines = [
                ln
                for ln in src.splitlines(True)
                if not ln.startswith("from __future__")
            ]
            src = "".join(lines)
        code = compile(src, f"{nb_path.name}:cell{idx}", "exec")
        exec(code, g, g)
        # re-assert after config cell
        g["REBUILD_JOINED_CACHE"] = False
        g["SKIP_EXISTING"] = False
        g["RESTART_FROM_BEGINNING"] = True
        if "SKIP_SAVED" in g:
            g["SKIP_SAVED"] = False

    print("\nPart C retrain finished.")


def main() -> None:
    meta = overlay()
    print("overlay meta", meta)
    n = wipe_week_models()
    print("wiped week dirs", n)
    run_part_c_retrain()


if __name__ == "__main__":
    main()
