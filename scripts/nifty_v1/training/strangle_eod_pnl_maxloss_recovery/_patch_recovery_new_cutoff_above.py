"""Ensure recovery_new OOT exit cuts when pred_p_pos >= EXIT_PROB_THR (immediate, no lag)."""
from __future__ import annotations

import json
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_text(text: str) -> str:
    if "EXIT_PROB_THR" not in text and "recovery_exit_log" not in text:
        # markdown cells describing stop rule
        text = text.replace(
            "3. **Stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
            "(high P(eod < 0.1); optional lag-1).",
            "3. **Cut / stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
            "(high P(eod < 0.1)). Same-bar decision (no lag).",
        )
        text = text.replace(
            "after 10:00 stop if `pred_p_pos >= EXIT_PROB_THR` (high P(bad))",
            "after 10:00 **cut trade** if `pred_p_pos >= EXIT_PROB_THR` (high P(bad))",
        )
        return text

    # force above-threshold cutoff
    text = text.replace("if signal_p < EXIT_PROB_THR:", "if signal_p >= EXIT_PROB_THR:")
    # immediate cutoff on the bar where P(bad) crosses thr
    text = text.replace("EXIT_USE_LAG1 = True", "EXIT_USE_LAG1 = False")
    text = text.replace(
        "EXIT_USE_LAG1 = True  # decide at bar t using pred from previous 5m bar",
        "EXIT_USE_LAG1 = False  # cut on same bar when pred_p_pos >= thr",
    )
    if "Cut trade when" not in text and "EXIT_PROB_THR = float" in text:
        text = text.replace(
            'print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")',
            'print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")\n'
            'print(f"OOT rule: CUT trade when pred_p_pos >= {EXIT_PROB_THR:.3f}")',
        )
    # markdown inside code display strings
    text = text.replace(
        "high P(eod < 0.1); optional lag-1)",
        "high P(eod < 0.1); same-bar cut)",
    )
    return text


def main() -> None:
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12, len(nbs)
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        changed = False
        for c in nb["cells"]:
            t = src_text(c)
            nt = patch_text(t)
            if nt != t:
                set_src(c, nt)
                changed = True
        if changed:
            p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        blob = "\n".join(src_text(c) for c in nb["cells"])
        assert "signal_p >= EXIT_PROB_THR" in blob, p.name
        assert "signal_p < EXIT_PROB_THR" not in blob, p.name
        assert "EXIT_USE_LAG1 = False" in blob, p.name
        print("OK", p.name)


if __name__ == "__main__":
    main()
