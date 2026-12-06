"""Run Part C of pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.

Rebuilds joined cache if stale/short of DATA_THROUGH, then trains missing
OOT week x horizon models (SKIP_EXISTING=True).
"""
from __future__ import annotations

import json
import sys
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
        "pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026.ipynb"
    )
    data = json.loads(nb_path.read_text(encoding="utf-8"))

    # Shared calendar + Part C cells (skip Part A/B).
    cell_idxs = [2, 14, 16, 18, 20, 22, 24]
    g: dict = {
        "__name__": "__main__",
        "__file__": str(nb_path),
    }

    # Notebook uses IPython.display; provide a no-op for script runs.
    import types

    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    # Ensure find_repo_dir walks from workspace, not CWD quirks.
    repo = nb_path
    while repo.parent != repo:
        if (repo / "data" / "features").is_dir() and (repo / "algotrademodel").is_dir():
            break
        repo = repo.parent
    else:
        raise FileNotFoundError("workspace root not found from notebook path")

    import os

    os.chdir(repo)
    print("CWD:", Path.cwd())
    print("Executing Part C cells:", cell_idxs)

    for idx in cell_idxs:
        cell = data["cells"][idx]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====")
        # from __future__ only valid at top of a module; strip from later cells.
        if idx != 2:
            lines = [
                ln
                for ln in src.splitlines(True)
                if not ln.startswith("from __future__")
            ]
            src = "".join(lines)
        code = compile(src, f"{nb_path.name}:cell{idx}", "exec")
        exec(code, g, g)

    print("\nPart C runner finished.")


if __name__ == "__main__":
    main()
