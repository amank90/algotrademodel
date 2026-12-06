"""Run the deterministic rolling train notebook (writes to *_rolling_deterministic)."""
from __future__ import annotations

import json
import os
import shutil
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
NB_PATH = HERE / (
    "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot_deterministic.ipynb"
)

REPO = HERE
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

OLD_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
NEW_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_deterministic"
CACHE_NAME = "_cache_joined_buy_next_0945_1400_f32.parquet"


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def ensure_cache() -> None:
    old = REPO / "data" / "models" / "v1" / "nifty" / OLD_GROUP / CACHE_NAME
    new_dir = REPO / "data" / "models" / "v1" / "nifty" / NEW_GROUP
    new_dir.mkdir(parents=True, exist_ok=True)
    new = new_dir / CACHE_NAME
    if new.exists():
        print("cache already present:", new)
        return
    if not old.exists():
        print("WARNING: no source cache at", old, "- notebook will rebuild")
        return
    print(f"copying cache {old.name} ({old.stat().st_size / 1e9:.2f} GB) -> {new_dir.name}/ ...")
    shutil.copy2(old, new)
    print("cache copy done")


def main() -> None:
    ensure_cache()
    data = json.loads(NB_PATH.read_text(encoding="utf-8"))

    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    os.chdir(REPO)
    g: dict = {"__name__": "__main__", "__file__": str(NB_PATH)}

    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        if idx != 1:
            # drop future imports after first code cell
            lines = [
                ln
                for ln in src.splitlines(True)
                if not ln.startswith("from __future__")
            ]
            src = "".join(lines)
        code = compile(src, f"{NB_PATH.name}:cell{idx}", "exec")
        exec(code, g, g)
        # safety: never point at the original group
        if "MODEL_GROUP" in g:
            assert g["MODEL_GROUP"] == NEW_GROUP, g["MODEL_GROUP"]
            assert NEW_GROUP in str(g.get("MODEL_DIR", ""))

    print("\nDeterministic rolling train finished.")
    print("Models ->", REPO / "data" / "models" / "v1" / "nifty" / NEW_GROUP)


if __name__ == "__main__":
    main()
