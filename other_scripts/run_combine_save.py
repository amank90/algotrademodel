"""Execute process_nifty_option_data.ipynb code cells and save parquet output."""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path


def _configure_stdio() -> None:
    """Avoid UnicodeEncodeError on Windows when printing arrows, etc."""
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")


def main() -> None:
    _configure_stdio()
    root = Path(__file__).resolve().parents[1]
    os.chdir(root / "scripts" / "nifty_v1")

    notebook_path = Path.cwd() / "process_nifty_option_data.ipynb"
    print(f"Running {notebook_path.name} from {root}", flush=True)
    t0 = time.time()

    nb = json.loads(notebook_path.read_text(encoding="utf-8"))
    globals_dict: dict = {"__name__": "__main__", "__file__": str(notebook_path)}

    for i, cell in enumerate(nb.get("cells", [])):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        print(f"\n--- cell {i} ---", flush=True)
        try:
            exec(compile(src, f"{notebook_path.name}:cell_{i}", "exec"), globals_dict)
        except Exception:
            traceback.print_exc()
            sys.exit(1)

    elapsed = time.time() - t0
    print(f"\nDone in {elapsed / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
