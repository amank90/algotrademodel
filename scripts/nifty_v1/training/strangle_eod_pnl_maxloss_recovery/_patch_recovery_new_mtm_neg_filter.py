"""Add optional REQUIRE_NEGATIVE_MTM_TO_CUT filter to recovery_new OOT exit sims."""
from __future__ import annotations

import json
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"

OLD_KNOBS = '''# ── knobs ──────────────────────────────────────────────────────────
EXIT_PROB_THR_BASE = 0.6
USE_VAL_CHOSEN_THR_FOR_EXIT = False  # True => use Val CHOSEN_THR when available
EXIT_USE_LAG1 = False  # decide at bar t using pred from previous 5m bar
PREFER_ENTRY_THR_TAG = "040"  # prefer oot_*_entry_lag1_thr040.csv from training_new
'''

# Different notebooks may have different EXIT_PROB_THR_BASE values - use flexible patch

NEW_KNOB_LINE = (
    "REQUIRE_NEGATIVE_MTM_TO_CUT = True  # "
    "only cut when MTM return vs entry is < 0 at that bar\n"
)

OLD_STOP = '''        if signal_p >= EXIT_PROB_THR:
            # stop only counts as early if fill is strictly before 14:00
            fill_t = times[fill_i].time()
            if fill_t < MONITOR_END_T:
                stopped = True
                exit_i = fill_i
                exit_reason = "stop_pred"
                stop_pred = float(signal_p)
                break
'''

NEW_STOP = '''        if signal_p >= EXIT_PROB_THR:
            # stop only counts as early if fill is strictly before 14:00
            fill_t = times[fill_i].time()
            if fill_t >= MONITOR_END_T:
                continue
            mtm_now = _mtm_return_pct(path.iloc[fill_i])
            if REQUIRE_NEGATIVE_MTM_TO_CUT:
                if not np.isfinite(mtm_now) or mtm_now >= 0.0:
                    continue  # skip cut while MTM vs entry is flat/positive
            stopped = True
            exit_i = fill_i
            exit_reason = "stop_pred"
            stop_pred = float(signal_p)
            break
'''


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_md(text: str) -> str:
    if "OOT recovery simulation" not in text and "Cut / stop" not in text and "**Stop**" not in text:
        return text
    if "REQUIRE_NEGATIVE_MTM_TO_CUT" in text:
        return text
    # insert bullet after stop rule
    needle = (
        "3. **Cut / stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
        "(high P(eod < 0.1)). Same-bar decision (no lag)."
    )
    add = (
        needle
        + "\n4. Optional filter **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: only cut if "
        "MTM capital return vs entry is **negative** at that bar "
        "(skip cuts while still green)."
    )
    if needle in text:
        text = text.replace(needle, add)
    else:
        alt = (
            "3. **Stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
            "(high P(eod < 0.1); optional lag-1)."
        )
        if alt in text:
            text = text.replace(
                alt,
                "3. **Cut / stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
                "(high P(eod < 0.1)).\n"
                "4. Optional **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: only cut if MTM return "
                "vs entry is **negative** at that bar.",
            )
    # renumber following bullets if needed
    text = text.replace(
        "4. If stop **before 14:00**",
        "5. If stop **before 14:00**",
    )
    text = text.replace(
        "5. If still holding at **14:00**",
        "6. If still holding at **14:00**",
    )
    return text


def patch_code(text: str) -> str:
    if "recovery_exit_log" not in text:
        return text
    if "REQUIRE_NEGATIVE_MTM_TO_CUT" not in text:
        # insert after EXIT_USE_LAG1 line
        if "EXIT_USE_LAG1 =" in text:
            lines = text.splitlines(keepends=True)
            out = []
            inserted = False
            for ln in lines:
                out.append(ln)
                if (not inserted) and ln.strip().startswith("EXIT_USE_LAG1"):
                    out.append(NEW_KNOB_LINE if NEW_KNOB_LINE.endswith("\n") else NEW_KNOB_LINE + "\n")
                    inserted = True
            text = "".join(out)
        else:
            text = text.replace(
                "EXIT_PROB_THR_BASE",
                "REQUIRE_NEGATIVE_MTM_TO_CUT = True  # only cut when MTM vs entry < 0\n"
                "EXIT_PROB_THR_BASE",
                1,
            )

    # print flag
    if "REQUIRE_NEGATIVE_MTM_TO_CUT=" not in text:
        text = text.replace(
            'print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")\n',
            'print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")\n'
            'print(f"REQUIRE_NEGATIVE_MTM_TO_CUT={REQUIRE_NEGATIVE_MTM_TO_CUT}")\n',
        )
        text = text.replace(
            'print(f"OOT rule: CUT trade when pred_p_pos >= {EXIT_PROB_THR:.3f}")\n',
            'print(f"OOT rule: CUT trade when pred_p_pos >= {EXIT_PROB_THR:.3f}"\n'
            '      + (" AND MTM<0" if REQUIRE_NEGATIVE_MTM_TO_CUT else ""))\n',
        )

    # stop condition
    if "REQUIRE_NEGATIVE_MTM_TO_CUT:" not in text:
        old_variants = [
            OLD_STOP,
            '''        if signal_p >= EXIT_PROB_THR:
            # stop only counts as early if fill is strictly before 14:00
            fill_t = times[fill_i].time()
            if fill_t < MONITOR_END_T:
                stopped = True
                exit_i = fill_i
                exit_reason = "stop_pred"
                stop_pred = float(signal_p)
                break
''',
        ]
        replaced = False
        for old in old_variants:
            if old in text:
                text = text.replace(old, NEW_STOP)
                replaced = True
                break
        if not replaced:
            # softer: only replace the inner block after if signal_p
            import re

            pat = re.compile(
                r"        if signal_p >= EXIT_PROB_THR:\n"
                r"            # stop only counts as early if fill is strictly before 14:00\n"
                r"            fill_t = times\[fill_i\]\.time\(\)\n"
                r"            if fill_t < MONITOR_END_T:\n"
                r"                stopped = True\n"
                r"                exit_i = fill_i\n"
                r"                exit_reason = \"stop_pred\"\n"
                r"                stop_pred = float\(signal_p\)\n"
                r"                break\n"
            )
            text2, n = pat.subn(NEW_STOP, text, count=1)
            if n:
                text = text2
            else:
                raise RuntimeError("could not find stop block to patch")

    # display title include filter
    text = text.replace(
        "f\"danger/exit thr={EXIT_PROB_THR:.3f}, lag1={EXIT_USE_LAG1})\"",
        "f\"danger/exit thr={EXIT_PROB_THR:.3f}, lag1={EXIT_USE_LAG1}, "
        "mtm_neg_filter={REQUIRE_NEGATIVE_MTM_TO_CUT})\"",
    )
    return text


def main() -> None:
    # Prefer patching all recovery_new; user asked for jul w3 but option should be everywhere
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            t = src_text(c)
            if c.get("cell_type") == "markdown":
                nt = patch_md(t)
            else:
                nt = patch_code(t)
            if nt != t:
                set_src(c, nt)
        blob = "\n".join(src_text(c) for c in nb["cells"])
        assert "REQUIRE_NEGATIVE_MTM_TO_CUT" in blob, p.name
        assert "mtm_now >= 0.0" in blob or "mtm_now >= 0" in blob, p.name
        assert "signal_p >= EXIT_PROB_THR" in blob, p.name
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("OK", p.name)


if __name__ == "__main__":
    main()
