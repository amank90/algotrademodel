"""
Run the rolling strangle training notebook in-process (no Jupyter kernel).

Executes the code cells of a (patched) copy of
`training/train_strangle_fwd_path_3model_lean_5m_rolling_oot.ipynb` in one
namespace, the same way a kernel would, with cwd = repo root.

The entry-90m training cell runs only with --include-90m (train_models_backlog
always passes it, so the backlog trains all three models).

Before any training cell runs, CFG90 / CFG120 / CFGPATH model dirs are checked
against --expect-entry90-dir / --expect-entry-dir / --expect-path-dir so a stale
notebook cannot write into other model trees.

Usage:
  python notebook_train_runner.py --notebook patched.ipynb --cwd /repo --include-90m \
      --expect-entry90-dir ... --expect-entry-dir ... --expect-path-dir ...

Exit codes: 0 ok, 1 cell failed / misconfigured.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
import types
from pathlib import Path

# (role, marker) — first marker found in a cell's source decides its role.
_CELL_ROLES: list[tuple[str, str]] = [
    ("train_90m", "run_rolling_oot(CFG90"),
    ("train_120m", "run_rolling_oot(CFG120"),
    ("train_path", "run_rolling_oot(CFGPATH"),
    ("backtest", "RUN_ROLLING_BACKTEST:"),
    ("load_entry", "load_combine_span(CFG90"),
    ("config", "OOT_FIRST_MONDAY ="),
    ("setup", "import train_strangle_new_strategy_lib"),
]
_REQUIRED_ROLES = ("setup", "config", "load_entry", "train_120m", "train_path")


def cell_role(src: str) -> str:
    for role, marker in _CELL_ROLES:
        if marker in src:
            return role
    return "other"


def load_code_cells(nb_path: Path) -> list[tuple[int, str, str]]:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells: list[tuple[int, str, str]] = []
    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = cell.get("source", "")
        src = "".join(src) if isinstance(src, list) else str(src)
        if not src.strip():
            continue
        cells.append((i, cell_role(src), src))
    return cells


def _strip_magics(src: str) -> str:
    out = []
    for line in src.splitlines():
        if line.lstrip().startswith(("%", "!")):
            print(f"  [runner] skipping IPython magic: {line.strip()}", flush=True)
            continue
        out.append(line)
    return "\n".join(out) + "\n"


def _ensure_display_module() -> None:
    try:
        import IPython.display  # noqa: F401
    except Exception:
        ipy = types.ModuleType("IPython")
        disp = types.ModuleType("IPython.display")

        def display(*objs, **_kw):
            for obj in objs:
                print(obj)

        disp.display = display
        ipy.display = disp
        sys.modules["IPython"] = ipy
        sys.modules["IPython.display"] = disp


def _check_model_dirs(
    ns: dict,
    expect_entry90: Path | None,
    expect_entry: Path | None,
    expect_path: Path | None,
) -> None:
    for name, want in (("CFG90", expect_entry90), ("CFG120", expect_entry), ("CFGPATH", expect_path)):
        if want is None:
            continue
        cfg = ns.get(name)
        if cfg is None:
            raise RuntimeError(f"notebook config did not define {name}")
        got = Path(cfg.model_dir).resolve()
        if got != Path(want).resolve():
            raise RuntimeError(f"{name}.model_dir={got} != expected {Path(want).resolve()}")


def run_notebook_cells(
    nb_path: Path,
    *,
    cwd: Path,
    include_90m: bool = False,
    expect_entry90_dir: Path | None = None,
    expect_entry_dir: Path | None = None,
    expect_path_dir: Path | None = None,
) -> dict:
    cells = load_code_cells(nb_path)
    roles = {role for _, role, _ in cells}
    missing = [r for r in _REQUIRED_ROLES if r not in roles]
    if missing:
        raise RuntimeError(f"notebook is missing expected cells: {missing}")

    os.chdir(cwd)
    _ensure_display_module()
    ns: dict = {"__name__": "__main__", "__file__": str(nb_path)}
    ran: list[dict] = []
    for idx, role, src in cells:
        if role == "train_90m" and not include_90m:
            print(f"[runner] cell {idx} ({role}) skipped — pass --include-90m to train it", flush=True)
            ran.append({"cell": idx, "role": role, "skipped": True})
            continue
        if role.startswith("train_"):
            _check_model_dirs(ns, expect_entry90_dir, expect_entry_dir, expect_path_dir)
        print(f"[runner] cell {idx} ({role}) start", flush=True)
        t0 = time.time()
        code = compile(_strip_magics(src), f"<{nb_path.name} cell {idx}:{role}>", "exec")
        exec(code, ns)  # noqa: S102 — trusted repo notebook
        sec = round(time.time() - t0, 1)
        print(f"[runner] cell {idx} ({role}) done in {sec}s", flush=True)
        ran.append({"cell": idx, "role": role, "seconds": sec})
    return {"ok": True, "cells": ran}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Execute strangle rolling-train notebook cells in-process")
    ap.add_argument("--notebook", type=Path, required=True)
    ap.add_argument("--cwd", type=Path, required=True, help="Working dir (repo root)")
    ap.add_argument("--include-90m", action="store_true", help="Also train the entry y90 model")
    ap.add_argument("--expect-entry90-dir", type=Path, default=None)
    ap.add_argument("--expect-entry-dir", type=Path, default=None)
    ap.add_argument("--expect-path-dir", type=Path, default=None)
    ap.add_argument("--result-json", type=Path, default=None)
    args = ap.parse_args(argv)

    try:
        res = run_notebook_cells(
            args.notebook,
            cwd=args.cwd,
            include_90m=bool(args.include_90m),
            expect_entry90_dir=args.expect_entry90_dir,
            expect_entry_dir=args.expect_entry_dir,
            expect_path_dir=args.expect_path_dir,
        )
        code = 0
    except Exception as e:
        traceback.print_exc()
        res = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        code = 1
    if args.result_json:
        args.result_json.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print("[runner] result:", json.dumps(res, default=str), flush=True)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
