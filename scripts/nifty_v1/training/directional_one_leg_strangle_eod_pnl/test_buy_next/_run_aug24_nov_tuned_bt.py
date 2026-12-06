"""Build+run tuned AND-gate BT (dsp0.05 TP6 rev0.05 max2 cd15) on aug24→nov2026 test models."""
from __future__ import annotations

import json
import os
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / (
    "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_"
    "jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)
DST = HERE / (
    "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_"
    "aug24_nov2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)

OLD_MODEL = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
NEW_MODEL = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026"
OLD_OUT = (
    "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
    "_tuned_dsp005_tp6_rev005_max2_cd15"
)
NEW_OUT = (
    "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026"
    "_tuned_dsp005_tp6_rev005_max2_cd15"
)


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def build_nb() -> Path:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        text = "".join(cell.get("source", []))
        text2 = text
        text2 = text2.replace(OLD_MODEL, NEW_MODEL)
        text2 = text2.replace(OLD_OUT, NEW_OUT)
        text2 = text2.replace('BT_START = pd.Timestamp("2026-06-01")', 'BT_START = pd.Timestamp("2026-08-24")')
        text2 = text2.replace('BT_END = pd.Timestamp("2026-07-31")', 'BT_END = pd.Timestamp("2026-11-07")')
        text2 = text2.replace("jun_jul2026", "aug24_nov2026")
        text2 = text2.replace("Jun→Jul2026", "Aug24→Nov2026")
        text2 = text2.replace("Jun–Jul 2026", "Aug24→Nov 2026")
        text2 = text2.replace("June → July 2026", "Aug 24 → Nov 2026")
        text2 = text2.replace("test Jun→Jul2026", "test Aug24→Nov2026")
        text2 = text2.replace("REBUILD_SCORE_CACHE = False", "REBUILD_SCORE_CACHE = True")
        if text2 != text:
            if not text2.endswith("\n"):
                text2 += "\n"
            cell["source"] = text2.splitlines(keepends=True)
    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", DST)
    return DST


def run_nb(nb_path: Path) -> dict:
    repo = nb_path
    while repo.parent != repo:
        if (repo / "algotrademodel").is_dir() and (repo / "data" / "models").is_dir():
            break
        repo = repo.parent
    os.chdir(repo)

    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod

    data = json.loads(nb_path.read_text(encoding="utf-8"))
    g: dict = {"__name__": "__main__", "__file__": str(nb_path)}
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if idx != 1:
            src = "".join(
                ln for ln in src.splitlines(True) if not ln.startswith("from __future__")
            )
        print(f"\n===== exec cell {idx} ({len(src)} chars) =====", flush=True)
        exec(compile(src, f"{nb_path.name}:cell{idx}", "exec"), g, g)
    return g


def main() -> None:
    nb = build_nb()
    g = run_nb(nb)
    out = g.get("OUT_DIR")
    print("\nDONE OUT_DIR", out)
    # print key summary if present
    for name in ("summary", "baseline_summary", "overall"):
        if name in g:
            print(name, g[name])


if __name__ == "__main__":
    main()
