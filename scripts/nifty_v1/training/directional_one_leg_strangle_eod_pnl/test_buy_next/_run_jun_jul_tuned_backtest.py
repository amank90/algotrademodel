"""Execute the Jun–Jul 2026 tuned AND-gate backtest notebook (all code cells)."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def main() -> None:
    nb_path = Path(__file__).resolve().parent / (
        "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_"
        "jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
    )
    data = json.loads(nb_path.read_text(encoding="utf-8"))

    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    repo = nb_path
    while repo.parent != repo:
        if (repo / "data" / "features").is_dir() and (repo / "algotrademodel").is_dir():
            break
        repo = repo.parent
    else:
        raise FileNotFoundError("workspace root not found")

    os.chdir(repo)
    print("CWD:", Path.cwd())
    print("Notebook:", nb_path.name)

    g: dict = {"__name__": "__main__", "__file__": str(nb_path)}
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        if idx != 1:  # first code cell keeps from __future__
            # Actually cell 1 is imports with future; strip future from later cells.
            lines = [
                ln
                for ln in src.splitlines(True)
                if not ln.startswith("from __future__")
            ]
            src = "".join(lines)
        code = compile(src, f"{nb_path.name}:cell{idx}", "exec")
        exec(code, g, g)

    print("\nJun–Jul tuned backtest finished.")
    out = g.get("OUT_DIR")
    if out is not None:
        print("OUT_DIR:", out)


if __name__ == "__main__":
    main()
