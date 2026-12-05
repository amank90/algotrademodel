"""Execute selected cells from the jun/jul pipeline notebook with overrides."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

from config import JUN_JUL_PIPELINE_NB, REPO_DIR


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def install_ipython_stubs() -> None:
    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod


def load_nb(path: Path | None = None) -> dict:
    p = path or JUN_JUL_PIPELINE_NB
    return json.loads(p.read_text(encoding="utf-8"))


def cell_source(nb: dict, idx: int) -> str:
    return "".join(nb["cells"][idx].get("source", []))


def patch_source(src: str, replacements: list[tuple[str, str]]) -> str:
    out = src
    for a, b in replacements:
        out = out.replace(a, b)
    return out


def strip_future(src: str) -> str:
    lines = [ln for ln in src.splitlines(True) if not ln.startswith("from __future__")]
    return "".join(lines)


def exec_cells(
    cell_idxs: list[int],
    *,
    replacements: list[tuple[str, str]] | None = None,
    inject: dict | None = None,
    g: dict | None = None,
    nb_path: Path | None = None,
) -> dict:
    """Exec notebook code cells into a shared globals dict; return globals."""
    install_ipython_stubs()
    nb_path = nb_path or JUN_JUL_PIPELINE_NB
    nb = load_nb(nb_path)
    os.chdir(REPO_DIR)
    print("CWD:", Path.cwd())
    print("Notebook:", nb_path.name)
    print("Cells:", cell_idxs)

    ns = g if g is not None else {"__name__": "__main__", "__file__": str(nb_path)}
    if inject:
        ns.update(inject)

    reps = list(replacements or [])
    first = True
    for idx in cell_idxs:
        cell = nb["cells"][idx]
        if cell.get("cell_type") != "code":
            continue
        src = cell_source(nb, idx)
        src = patch_source(src, reps)
        if not first:
            src = strip_future(src)
        first = False
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        code = compile(src, f"{nb_path.name}:cell{idx}", "exec")
        exec(code, ns, ns)
    return ns
