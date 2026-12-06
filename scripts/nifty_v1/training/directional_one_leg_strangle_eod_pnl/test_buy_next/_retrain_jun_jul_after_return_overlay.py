"""Wipe jun_jul week models and retrain Part C on patched cache (features+returns overlaid).

Keeps REBUILD_JOINED_CACHE=False so the patched parquet is not rebuilt.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

TEST_DIR = (
    REPO
    / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)
NB_PATH = (
    Path(__file__).resolve().parent
    / "pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
)


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def wipe_week_models() -> int:
    n = 0
    for p in TEST_DIR.iterdir():
        if p.is_dir() and p.name[:4].isdigit() and p.name[4] == "-":
            shutil.rmtree(p)
            n += 1
            print("removed", p.name)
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


def main() -> None:
    assert (TEST_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet").exists()
    n = wipe_week_models()
    print("wiped week dirs", n)

    data = json.loads(NB_PATH.read_text(encoding="utf-8"))
    # Part C related cells (same as prior overlay retrain script)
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
        "__file__": str(NB_PATH),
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
        if "SKIP_EXISTING" in src and "MODEL_GROUP" in src:
            src = src.replace("SKIP_EXISTING = True", "SKIP_EXISTING = False")
            src = src.replace(
                "RESTART_FROM_BEGINNING = False", "RESTART_FROM_BEGINNING = True"
            )
        if "REBUILD_JOINED_CACHE" in src:
            src = src.replace("REBUILD_JOINED_CACHE = True", "REBUILD_JOINED_CACHE = False")
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        if idx != 2:
            src = "".join(
                ln for ln in src.splitlines(True) if not ln.startswith("from __future__")
            )
        code = compile(src, f"{NB_PATH.name}:cell{idx}", "exec")
        exec(code, g, g)
        g["REBUILD_JOINED_CACHE"] = False
        g["SKIP_EXISTING"] = False
        g["RESTART_FROM_BEGINNING"] = True
        if "SKIP_SAVED" in g:
            g["SKIP_SAVED"] = False

    # quick compare hashes for all jun-jul weeks
    import hashlib
    import pickle

    MAIN = (
        REPO
        / "data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
    )
    weeks = sorted(
        p.name
        for p in TEST_DIR.iterdir()
        if p.is_dir() and p.name.startswith("2026-0") and "2026-06" <= p.name <= "2026-07-31"
    )
    hs = ["10m", "15m", "20m", "30m"]
    n_eq = 0
    n = 0
    for w in weeks:
        for h in hs:
            a = MAIN / w / h / "lgbm_binary_pos.pkl"
            b = TEST_DIR / w / h / "lgbm_binary_pos.pkl"
            if not (a.exists() and b.exists()):
                print("missing", w, h)
                continue
            n += 1
            oa = pickle.loads(a.read_bytes())["model"]
            ob = pickle.loads(b.read_bytes())["model"]
            eq = oa.model_to_string() == ob.model_to_string()
            n_eq += int(eq)
            print(w, h, "model_eq", eq)
    print(f"\nmodel_to_string match {n_eq}/{n}")
    print("Part C retrain + compare finished.")


if __name__ == "__main__":
    main()
