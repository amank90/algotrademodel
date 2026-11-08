"""Time-varying OOT exit thr: >=0.85 until 10:30, then >=0.6. All recovery_new."""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"

OLD_KNOBS_RE = re.compile(
    r"EXIT_PROB_THR_BASE = [^\n]+\n"
    r"USE_VAL_CHOSEN_THR_FOR_EXIT = [^\n]+\n"
    r"EXIT_USE_LAG1 = [^\n]+\n"
)

NEW_KNOBS = """EXIT_PROB_THR_EARLY = 0.85  # cut if pred >= this while bar time <= 10:30
EXIT_PROB_THR_LATE = 0.60   # cut if pred >= this after 10:30
EXIT_THR_SWITCH_T = dt_time(10, 30)
USE_VAL_CHOSEN_THR_FOR_EXIT = False  # ignored when using early/late schedule
EXIT_USE_LAG1 = False  # cut on same bar when pred_p_pos >= thr
"""

# Replace old single-thr resolution block
OLD_THR_BLOCK_RE = re.compile(
    r"EXIT_PROB_THR = float\(EXIT_PROB_THR_BASE\)\n"
    r"if USE_VAL_CHOSEN_THR_FOR_EXIT and \"CHOSEN_THR\" in globals\(\):\n"
    r"    EXIT_PROB_THR = float\(CHOSEN_THR\)\n"
    r"    print\(f\"Exit thr from Val CHOSEN_THR=\{EXIT_PROB_THR:.3f\}\"\)\n"
    r"else:\n"
    r"    print\(f\"Exit thr from EXIT_PROB_THR_BASE=\{EXIT_PROB_THR:.3f\}\"\)\n"
    r"print\(f\"EXIT_USE_LAG1=\{EXIT_USE_LAG1\}\"\)\n"
    r"print\(f\"REQUIRE_NEGATIVE_MTM_TO_CUT=\{REQUIRE_NEGATIVE_MTM_TO_CUT\}\"\)\n"
    r"print\(f\"OOT rule: CUT trade when pred_p_pos >= \{EXIT_PROB_THR:.3f\}\"\n"
    r"      \+ \(\" AND MTM<0\" if REQUIRE_NEGATIVE_MTM_TO_CUT else \"\"\)\)\n"
)

NEW_THR_BLOCK = """def exit_thr_for_bar(bar_t: dt_time) -> float:
    \"\"\"Higher bar early (<=10:30), looser after.\"\"\"
    return float(EXIT_PROB_THR_EARLY if bar_t <= EXIT_THR_SWITCH_T else EXIT_PROB_THR_LATE)


print(
    f"Exit thr schedule: <={EXIT_THR_SWITCH_T.strftime('%H:%M')} -> {EXIT_PROB_THR_EARLY:.2f}; "
    f"after -> {EXIT_PROB_THR_LATE:.2f}"
)
print(f"EXIT_USE_LAG1={EXIT_USE_LAG1}")
print(f"REQUIRE_NEGATIVE_MTM_TO_CUT={REQUIRE_NEGATIVE_MTM_TO_CUT}")
print(
    "OOT rule: CUT when pred_p_pos >= schedule thr"
    + (" AND MTM<0" if REQUIRE_NEGATIVE_MTM_TO_CUT else "")
)
"""

OLD_STOP = """        if signal_p >= EXIT_PROB_THR:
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
"""

NEW_STOP = """        fill_t = times[fill_i].time()
        thr_i = exit_thr_for_bar(fill_t)
        if signal_p >= thr_i:
            # stop only counts as early if fill is strictly before 14:00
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
"""


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_code(text: str) -> str:
    if "recovery_exit_log" not in text:
        return text

    # knobs: replace EXIT_PROB_THR_BASE block
    if "EXIT_PROB_THR_EARLY" not in text:
        # flexible: replace lines starting with EXIT_PROB_THR_BASE through EXIT_USE_LAG1
        text2, n = OLD_KNOBS_RE.subn(NEW_KNOBS, text, count=1)
        if n:
            text = text2
        else:
            # try if REQUIRE line sits between
            text = re.sub(
                r"EXIT_PROB_THR_BASE = [^\n]+\n(?:REQUIRE_NEGATIVE_MTM_TO_CUT = [^\n]+\n)?"
                r"USE_VAL_CHOSEN_THR_FOR_EXIT = [^\n]+\n"
                r"EXIT_USE_LAG1 = [^\n]+\n",
                NEW_KNOBS
                + "REQUIRE_NEGATIVE_MTM_TO_CUT = bool(globals().get(\"REQUIRE_NEGATIVE_MTM_TO_CUT\", True))  "
                "# from config: train filter + OOT cut gate\n",
                text,
                count=1,
            )
            # if REQUIRE was already after EXIT_USE, we may have duplicated — clean later

    # If we inserted NEW_KNOBS but left old REQUIRE before PREFER — normalize
    # Remove duplicate REQUIRE lines keeping one after EXIT_USE
    if text.count("REQUIRE_NEGATIVE_MTM_TO_CUT = bool(globals()") > 1:
        first = True
        lines = []
        for ln in text.splitlines(keepends=True):
            if "REQUIRE_NEGATIVE_MTM_TO_CUT = bool(globals()" in ln:
                if first:
                    lines.append(ln)
                    first = False
                continue
            lines.append(ln)
        text = "".join(lines)

    # Ensure REQUIRE exists after knobs if missing
    if "REQUIRE_NEGATIVE_MTM_TO_CUT" not in text.split("PREFER_ENTRY_THR_TAG")[0]:
        text = text.replace(
            "EXIT_USE_LAG1 = False  # cut on same bar when pred_p_pos >= thr\n",
            "EXIT_USE_LAG1 = False  # cut on same bar when pred_p_pos >= thr\n"
            "REQUIRE_NEGATIVE_MTM_TO_CUT = bool(globals().get(\"REQUIRE_NEGATIVE_MTM_TO_CUT\", True))  "
            "# from config: train filter + OOT cut gate\n",
        )

    # thr print / helper
    if "exit_thr_for_bar" not in text:
        text2, n = OLD_THR_BLOCK_RE.subn(NEW_THR_BLOCK, text, count=1)
        if n:
            text = text2
        else:
            # softer fallbacks for variants
            text = re.sub(
                r"EXIT_PROB_THR = float\(EXIT_PROB_THR_BASE\).*?"
                r"print\(f\"OOT rule: CUT trade when pred_p_pos >= \{EXIT_PROB_THR:.3f\}\".*?\n",
                NEW_THR_BLOCK,
                text,
                count=1,
                flags=re.S,
            )

    # stop loop
    if "thr_i = exit_thr_for_bar" not in text:
        if OLD_STOP in text:
            text = text.replace(OLD_STOP, NEW_STOP)
        else:
            text = re.sub(
                r"        if signal_p >= EXIT_PROB_THR:\n"
                r"            # stop only counts as early if fill is strictly before 14:00\n"
                r"            fill_t = times\[fill_i\]\.time\(\)\n"
                r"            if fill_t >= MONITOR_END_T:\n"
                r"                continue\n"
                r"            mtm_now = _mtm_return_pct\(path\.iloc\[fill_i\]\)\n"
                r"            if REQUIRE_NEGATIVE_MTM_TO_CUT:\n"
                r"                if not np\.isfinite\(mtm_now\) or mtm_now >= 0\.0:\n"
                r"                    continue  # skip cut while MTM vs entry is flat/positive\n"
                r"            stopped = True\n"
                r"            exit_i = fill_i\n"
                r"            exit_reason = \"stop_pred\"\n"
                r"            stop_pred = float\(signal_p\)\n"
                r"            break\n",
                NEW_STOP,
                text,
                count=1,
            )

    # display title
    text = re.sub(
        r'f"danger/exit thr=\{EXIT_PROB_THR:.3f\}, lag1=\{EXIT_USE_LAG1\}, '
        r'mtm_neg_filter=\{REQUIRE_NEGATIVE_MTM_TO_CUT\}\)"',
        'f"danger/exit early(<={EXIT_THR_SWITCH_T.strftime(\'%H:%M\')})={EXIT_PROB_THR_EARLY:.2f}, '
        'late={EXIT_PROB_THR_LATE:.2f}, lag1={EXIT_USE_LAG1}, '
        'mtm_neg_filter={REQUIRE_NEGATIVE_MTM_TO_CUT})"',
        text,
    )
    # csv name
    text = text.replace(
        'f"oot_recovery_exit_from_entry_lag1_thr{int(round(EXIT_PROB_THR * 100)):03d}.csv"',
        'f"oot_recovery_exit_from_entry_lag1_thrE{int(round(EXIT_PROB_THR_EARLY * 100)):03d}'
        '_L{int(round(EXIT_PROB_THR_LATE * 100)):03d}.csv"',
    )
    return text


def patch_md(text: str) -> str:
    if "Cut / stop" not in text and "pred_p_pos >=" not in text:
        return text
    text = text.replace(
        "3. **Cut / stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
        "(high P(eod < 0.1)). Same-bar decision (no lag).",
        "3. **Cut / stop** on first bar where `pred_p_pos >= thr(t)`: "
        "**0.85** if time ≤ **10:30**, else **0.60**. Same-bar decision.",
    )
    text = text.replace(
        "3. **Cut / stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
        "(high P(eod < 0.1)).",
        "3. **Cut / stop** when `pred_p_pos >= thr(t)`: **0.85** ≤10:30, else **0.60**.",
    )
    return text


def main() -> None:
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            t = src_text(c)
            nt = patch_md(t) if c.get("cell_type") == "markdown" else patch_code(t)
            if nt != t:
                set_src(c, nt)
        blob = "\n".join(src_text(c) for c in nb["cells"])
        if "EXIT_PROB_THR_EARLY" not in blob or "exit_thr_for_bar" not in blob:
            raise AssertionError(f"{p.name}: schedule not applied")
        if "thr_i = exit_thr_for_bar" not in blob:
            raise AssertionError(f"{p.name}: stop loop not patched")
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("OK", p.name)


if __name__ == "__main__":
    main()
