"""Run original rolling notebook path for ONE June week into a new folder; compare to saved original.

Does NOT overwrite the original MODEL_GROUP.
"""
from __future__ import annotations

import hashlib
import json
import os
import pickle
import shutil
import sys
import types
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

NB = (
    REPO
    / "algotrademodel/scripts/nifty_v1/training/directional_one_leg_strangle_eod_pnl"
    / "training_buy_next"
    / "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb"
)
OLD_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
NEW_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_replicate_check_20260601"
WEEK = "2026-06-01"
HS = ["10m", "15m", "20m", "30m"]
CACHE_NAME = "_cache_joined_buy_next_0945_1400_f32.parquet"


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def ensure_cache(new_dir: Path) -> None:
    new_dir.mkdir(parents=True, exist_ok=True)
    src = REPO / "data/models/v1/nifty" / OLD_GROUP / CACHE_NAME
    dst = new_dir / CACHE_NAME
    if dst.exists():
        print("cache present", dst)
        return
    print(f"copy cache {src.stat().st_size/1e9:.2f} GB -> {NEW_GROUP}/")
    shutil.copy2(src, dst)


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main() -> None:
    new_dir = REPO / "data/models/v1/nifty" / NEW_GROUP
    # wipe prior check run so we truly retrain
    if new_dir.exists():
        for p in new_dir.iterdir():
            if p.name == CACHE_NAME:
                continue
            if p.is_dir():
                shutil.rmtree(p)
            else:
                p.unlink()
    ensure_cache(new_dir)

    data = json.loads(NB.read_text(encoding="utf-8"))
    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    os.chdir(REPO)
    g: dict = {"__name__": "__main__", "__file__": str(NB)}

    # code cells: 1 imports, 3 config, 5 load, 7 weeks?, 9 helpers, 11 train loop, 13 aggregate
    # Inspect quickly
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        # Patch config cell
        if "MODEL_GROUP =" in src and "LGBM_PARAMS" in src:
            src = src.replace(
                f'MODEL_GROUP = "{OLD_GROUP}"',
                f'MODEL_GROUP = "{NEW_GROUP}"',
            )
            src = src.replace(
                'OOT_FIRST_MONDAY = pd.Timestamp("2022-01-03")',
                f'OOT_FIRST_MONDAY = pd.Timestamp("{WEEK}")',
            )
            # DATA_THROUGH may vary; force through that Friday
            if "DATA_THROUGH =" in src:
                lines = []
                for ln in src.splitlines(True):
                    if ln.startswith("DATA_THROUGH ="):
                        lines.append('DATA_THROUGH = pd.Timestamp("2026-06-05")\n')
                    else:
                        lines.append(ln)
                src = "".join(lines)
            src = src.replace("SKIP_EXISTING = True", "SKIP_EXISTING = False")
            src = src.replace(
                "RESTART_FROM_BEGINNING = False", "RESTART_FROM_BEGINNING = True"
            )
            src = src.replace("MAX_WEEKS = None", "MAX_WEEKS = 1")
            # only 10m for speed? user said any week - do all 4 to be thorough but slower
            # keep all horizons
        if idx != 1:
            src = "".join(
                ln for ln in src.splitlines(True) if not ln.startswith("from __future__")
            )
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        code = compile(src, f"{NB.name}:cell{idx}", "exec")
        exec(code, g, g)
        if "MODEL_GROUP" in g:
            assert g["MODEL_GROUP"] == NEW_GROUP, g["MODEL_GROUP"]
            g["SKIP_EXISTING"] = False
            g["RESTART_FROM_BEGINNING"] = True
            g["SKIP_SAVED"] = False
            g["MAX_WEEKS"] = 1

    print("\n=== COMPARE vs original ===")
    old = REPO / "data/models/v1/nifty" / OLD_GROUP
    for h in HS:
        a = old / WEEK / h / "lgbm_binary_pos.pkl"
        b = new_dir / WEEK / h / "lgbm_binary_pos.pkl"
        print(f"\n{WEEK}/{h}")
        print("  exists", a.exists(), b.exists())
        if not (a.exists() and b.exists()):
            continue
        print("  size", a.stat().st_size, b.stat().st_size, "eq", a.stat().st_size == b.stat().st_size)
        print("  sha_eq", sha(a) == sha(b))
        oa = pickle.loads(a.read_bytes())
        ob = pickle.loads(b.read_bytes())
        ma, mb = oa["model"], ob["model"]
        print("  trees", ma.num_trees(), mb.num_trees())
        print("  model_to_string_eq", ma.model_to_string() == mb.model_to_string())
        print("  scale_pos_weight", oa.get("scale_pos_weight"), ob.get("scale_pos_weight"))
        # OOT pred compare if summary exists
        sa = json.loads((a.parent / "summary.json").read_text())
        sb = json.loads((b.parent / "summary.json").read_text())
        keys = ["n_fit_rows", "n_val_rows", "n_oot_rows", "best_iteration", "chosen_thr", "oot_mean_ret_at_chosen"]
        for k in keys:
            print(f"  {k}: orig={sa.get(k)} new={sb.get(k)} eq={sa.get(k)==sb.get(k)}")

    print("\nNB-style one-week replicate done. Models in", new_dir)


if __name__ == "__main__":
    main()
