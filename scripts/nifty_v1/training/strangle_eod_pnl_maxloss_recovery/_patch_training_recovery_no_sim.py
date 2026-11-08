"""Patch training_recovery notebooks:
- keep POS_THRESHOLD = 0.2 (label: eod_return_pct > 0.2), like feb2026_w1
- drop OOT entry / backtest simulation cells (lag-1 + 2-bar) at the end
- trim checklist mentions of those sims
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "training_recovery"


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def is_entry_sim_cell(cell: dict) -> bool:
    t = src_text(cell)
    markers = (
        "OOT entry simulation",
        "ENTRY_PROB_THR_BASE",
        "ENTRY_PROB_THR_2BAR",
        "entry_lag1",
        "2-bar confirmation",
        "2-bar same-wing",
        "lag-1 decision",
    )
    # Keep config cells that only mention POS_THRESHOLD; drop sim body/header
    if cell.get("cell_type") == "markdown" and "OOT entry simulation" in t:
        return True
    if cell.get("cell_type") == "code" and (
        "ENTRY_PROB_THR_BASE_2BAR" in t
        or ("ENTRY_PROB_THR_BASE" in t and "clock_times" in t)
        or ("ENTRY_PROB_THR" in t and "entry_log" in t)
        or ("entry_path" in t and "lag1" in t)
    ):
        return True
    return False


def patch_checklist(text: str) -> str:
    # Drop bullet lines about entry / 2-bar sims
    lines = text.splitlines(keepends=True)
    out = []
    skip_pat = re.compile(
        r"(entry sim|2-bar|lag-1|lag1|ENTRY_PROB|backtest simulation|OOT entries)",
        re.I,
    )
    for ln in lines:
        if skip_pat.search(ln) and (ln.lstrip().startswith(("-", "*", "6.", "5.", "7.")) or "entry sim" in ln.lower()):
            continue
        out.append(ln)
    text2 = "".join(out)
    # Ensure POS_THRESHOLD note present
    if "POS_THRESHOLD" not in text2 and "Summary" in text2:
        text2 = text2.rstrip() + (
            "\n\n- Label uses **`POS_THRESHOLD = 0.2`** (`y_pos=1` if `eod_return_pct > 0.2`).\n"
            "- No OOT entry/backtest simulation cells in this notebook "
            "(signal quality + threshold sweep + explainability only).\n"
        )
    return text2


def patch_intro(text: str) -> str:
    # Clarify label threshold like feb w1
    if "POS_THRESHOLD" not in text and "| Label |" in text:
        text = re.sub(
            r"\| Label \|.*?\|",
            "| Label | `y = 1` if `eod_return_pct > POS_THRESHOLD` (**0.2**), else `0` |",
            text,
            count=1,
        )
    text = text.replace(
        "Outputs under",
        "Binary label threshold: **`eod_return_pct > 0.2`**. No OOT entry/backtest simulation.\n\nOutputs under",
    )
    # Avoid duplicating if run twice
    while text.count("No OOT entry/backtest simulation.") > 1:
        text = text.replace(
            "Binary label threshold: **`eod_return_pct > 0.2`**. No OOT entry/backtest simulation.\n\n",
            "",
            1,
        )
    return text


def patch_config(text: str) -> str:
    # Force POS_THRESHOLD = 0.2
    text = re.sub(
        r"POS_THRESHOLD\s*=\s*[0-9.]+",
        "POS_THRESHOLD = 0.2",
        text,
    )
    # Remove entry-sim knobs from config (feb-w1 style still has ENTRY in some; recovery shouldn't)
    lines = text.splitlines(keepends=True)
    out = []
    for ln in lines:
        if any(
            k in ln
            for k in (
                "ENTRY_PROB_THR_BASE",
                "USE_VAL_CHOSEN_THR_FOR_ENTRY",
                "ALLOW_ENTRY_THR_P70_FALLBACK",
                "Entry thr base (OOT sim)",
                "OOT lag-1 entry simulation knob",
            )
        ):
            continue
        # soften comments that only exist for entry sim
        if "entry sim uses ENTRY_PROB" in ln:
            ln = "# Default hard cut; use threshold sweep cell to pick trade vs winrate operating point\n"
        out.append(ln)
    return "".join(out)


def patch_nb(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    new_cells = []
    removed = 0
    for cell in nb["cells"]:
        if is_entry_sim_cell(cell):
            removed += 1
            continue
        t = src_text(cell)
        if cell.get("cell_type") == "markdown" and t.lstrip().startswith("# Strangle"):
            set_src(cell, patch_intro(t))
        elif cell.get("cell_type") == "code" and "POS_THRESHOLD" in t and "COMBINE_DIR" in t:
            set_src(cell, patch_config(t))
        elif cell.get("cell_type") == "markdown" and (
            "Summary checklist" in t or t.lstrip().startswith("## Summary")
        ):
            set_src(cell, patch_checklist(t))
        # also scrub trailing empty markdown that only mentions sims
        new_cells.append(cell)

    # Drop trailing empty markdown cells
    while new_cells and new_cells[-1].get("cell_type") == "markdown" and not src_text(new_cells[-1]).strip():
        new_cells.pop()

    nb["cells"] = new_cells
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None

    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"{path.name}: removed {removed} sim cells, now {len(new_cells)} cells")


def main() -> None:
    files = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_*_oot.ipynb"))
    assert len(files) == 12, len(files)
    for fp in files:
        patch_nb(fp)

    # sanity
    for fp in files:
        t = fp.read_text(encoding="utf-8")
        assert "POS_THRESHOLD = 0.2" in t, fp.name
        assert "OOT entry simulation" not in t, fp.name
        assert "ENTRY_PROB_THR_BASE_2BAR" not in t, fp.name
        assert "entry_lag1" not in t, fp.name
    print("OK: all 12 notebooks cleaned")


if __name__ == "__main__":
    main()
