"""
Create recovery_new/ notebooks from training_recovery templates.

Same 12 OOT weeks / features / join, but label is a *bad-outcome* head:
  y = 1 if eod_return_pct < 0.1 else 0

Exit sim stops when pred_p_pos >= EXIT_PROB_THR (high P(bad)), not when low.
Model group suffix: recovery_neg01_ so artifacts do not collide with training_recovery.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "training_recovery"
DST_DIR = ROOT / "recovery_new"

OOT_TAGS = [
    "feb2026_w1_oot",
    "feb2026_w2_oot",
    "feb2026_w3_oot",
    "feb2026_w4_oot",
    "mar2026_w1_oot",
    "mar2026_w2_oot",
    "mar2026_w3_oot",
    "mar2026_w4_oot",
    "jul2024_w1_oot",
    "jul2024_w2_oot",
    "jul2024_w3_oot",
    "jul2024_w4_oot",
]

SRC_PREFIX = "train_strangle_eod_binary_lean_1000_1400_recovery_"
DST_PREFIX = "train_strangle_eod_binary_lean_1000_1400_recovery_neg01_"
OLD_MODEL = "strangle_eod_binary_lean_1000_1400_recovery_"
NEW_MODEL = "strangle_eod_binary_lean_1000_1400_recovery_neg01_"

NEG_THRESHOLD = 0.1


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def clear_outputs(nb: dict) -> None:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def patch_label_config(text: str) -> str:
    # POS_THRESHOLD -> NEG_THRESHOLD semantics
    text = re.sub(
        r"POS_THRESHOLD\s*=\s*[0-9.]+\s*#.*",
        f"NEG_THRESHOLD = {NEG_THRESHOLD}  # eod_return_pct < this => y_pos=1 (bad / weak EOD)",
        text,
        count=1,
    )
    if "NEG_THRESHOLD" not in text and "POS_THRESHOLD" in text:
        text = re.sub(
            r"POS_THRESHOLD\s*=\s*[0-9.]+",
            f"NEG_THRESHOLD = {NEG_THRESHOLD}",
            text,
            count=1,
        )
    text = text.replace("POS_THRESHOLD", "NEG_THRESHOLD")

    # label assignment: < instead of >
    text = re.sub(
        r"df\[LABEL_COL\]\s*=\s*\(pd\.to_numeric\(df\[TARGET_RETURN\],\s*errors=\"coerce\"\)\s*>\s*NEG_THRESHOLD\)\.astype\(int\)",
        'df[LABEL_COL] = (pd.to_numeric(df[TARGET_RETURN], errors="coerce") < NEG_THRESHOLD).astype(int)',
        text,
    )
    text = re.sub(
        r"df\[LABEL_COL\]\s*=\s*\(pd\.to_numeric\(df\[TARGET_RETURN\],\s*errors=\"coerce\"\)\s*>\s*POS_THRESHOLD\)\.astype\(int\)",
        'df[LABEL_COL] = (pd.to_numeric(df[TARGET_RETURN], errors="coerce") < NEG_THRESHOLD).astype(int)',
        text,
    )

    text = text.replace(
        'print(f"Label: {TARGET_RETURN} > {NEG_THRESHOLD} -> {LABEL_COL}=1")',
        'print(f"Label: {TARGET_RETURN} < {NEG_THRESHOLD} -> {LABEL_COL}=1 (bad/weak EOD)")',
    )
    text = text.replace(
        'print(f"Label: {TARGET_RETURN} > {POS_THRESHOLD} -> {LABEL_COL}=1")',
        'print(f"Label: {TARGET_RETURN} < {NEG_THRESHOLD} -> {LABEL_COL}=1 (bad/weak EOD)")',
    )
    return text


def patch_markdown(text: str) -> str:
    text = re.sub(
        r"\| Label \|.*?\|",
        f"| Label | `y = 1` if `eod_return_pct < {NEG_THRESHOLD}` (**bad/weak EOD**), else `0` |",
        text,
        count=1,
    )
    text = text.replace(
        f"Binary label threshold: **`eod_return_pct > 0.2`**. OOT recovery exit sim uses paired `training_new` lag-1 entries.",
        f"Binary label: **`y=1` if `eod_return_pct < {NEG_THRESHOLD}`** (predict weak/negative EOD). "
        "OOT exit sim stops when **P(bad) is high**.",
    )
    text = text.replace(
        "Binary label threshold: **`eod_return_pct > 0.2`**. No OOT entry/backtest simulation.",
        f"Binary label: **`y=1` if `eod_return_pct < {NEG_THRESHOLD}`** (predict weak/negative EOD).",
    )
    # title hint
    text = text.replace(
        "lean recovery binary classifier (10:00–14:00)",
        "lean recovery **neg01** binary classifier (10:00–14:00)",
    )
    text = text.replace(
        "**Goal:** capture a **trade / skip signal** first (no max-loss head, no recovery, no backtest yet).",
        "**Goal:** midday **exit / danger** signal — `P(eod_return < 0.1)` on entry-locked strikes.",
    )
    # checklist / notes
    text = re.sub(
        r"- Label uses \*\*`POS_THRESHOLD = 0\.2`\*\*.*\n",
        f"- Label uses **`NEG_THRESHOLD = {NEG_THRESHOLD}`** "
        f"(`y_pos=1` if `eod_return_pct < {NEG_THRESHOLD}`).\n",
        text,
    )
    text = text.replace(
        "after 10:00 stop if `pred_p_pos < EXIT_PROB_THR`",
        "after 10:00 stop if `pred_p_pos >= EXIT_PROB_THR` (high P(bad))",
    )
    text = text.replace(
        "3. **Stop** on the first bar where `pred_p_pos < EXIT_PROB_THR` (optional lag-1).",
        "3. **Stop** on the first bar where `pred_p_pos >= EXIT_PROB_THR` "
        "(high P(eod < 0.1); optional lag-1).",
    )
    text = text.replace(
        "P(eod_return>0.1)",
        "P(eod_return<0.1)",
    )
    text = text.replace(
        "P(eod_return>0.2)",
        "P(eod_return<0.1)",
    )
    return text


def patch_exit_sim(text: str) -> str:
    if "recovery_exit_log" not in text and "EXIT_PROB_THR" not in text:
        return text

    # paired entry model mapping: recovery_neg01 -> 0945_1015_15m
    text = text.replace(
        'return recovery_group.replace("1000_1400_recovery", "0945_1015_15m")',
        'return recovery_group.replace("1000_1400_recovery_neg01", "0945_1015_15m")',
    )
    # also handle if only recovery was in string from older copy
    if "1000_1400_recovery_neg01" not in text and '_entry_model_group' in text:
        text = text.replace(
            'return recovery_group.replace("1000_1400_recovery", "0945_1015_15m")',
            'return recovery_group.replace("1000_1400_recovery_neg01", "0945_1015_15m")',
        )

    # stop when HIGH prob of bad
    text = text.replace(
        "if signal_p < EXIT_PROB_THR:",
        "if signal_p >= EXIT_PROB_THR:",
    )
    # default exit thr: for danger head, 0.5 is natural
    text = re.sub(
        r"EXIT_PROB_THR_BASE\s*=\s*[0-9.]+",
        "EXIT_PROB_THR_BASE = 0.5",
        text,
        count=1,
    )

    # markdown in same code cell strings
    text = text.replace(
        "exit thr=",
        "danger/exit thr=",
    )
    return text


def patch_meta_save(text: str) -> str:
    text = text.replace('"pos_threshold": NEG_THRESHOLD', '"neg_threshold": NEG_THRESHOLD')
    text = text.replace('"pos_threshold": POS_THRESHOLD', '"neg_threshold": NEG_THRESHOLD')
    text = text.replace(
        "lgbm_binary_pos.pkl",
        "lgbm_binary_neg01.pkl",
    )
    # explainability title remnants
    text = text.replace("Binary P(eod_return>0.1)", "Binary P(eod_return<0.1)")
    text = text.replace("Binary P(eod_return>0.2)", "Binary P(eod_return<0.1)")
    return text


def patch_notebook(nb: dict, oot_tag: str) -> None:
    clear_outputs(nb)
    model_group = NEW_MODEL + oot_tag

    for cell in nb["cells"]:
        text = src_text(cell)

        # model group rename (avoid colliding with training_recovery)
        text = text.replace(OLD_MODEL + oot_tag, model_group)
        text = re.sub(
            r'MODEL_GROUP\s*=\s*"strangle_eod_binary_lean_1000_1400_recovery_[^"]+"',
            f'MODEL_GROUP = "{model_group}"',
            text,
        )
        # global leftover old model string without neg01
        if NEW_MODEL not in text and OLD_MODEL in text and "MODEL_GROUP" in text:
            text = text.replace(OLD_MODEL, NEW_MODEL)

        if cell.get("cell_type") == "markdown":
            text = patch_markdown(text)
        else:
            text = patch_label_config(text)
            text = patch_exit_sim(text)
            text = patch_meta_save(text)
            # threshold-sweep comment
            text = text.replace(
                "share of trades with y_pos=1",
                "share of predicted-bad bars with y_pos=1 (eod<0.1)",
            )

        set_src(cell, text)


def main() -> None:
    if not SRC_DIR.is_dir():
        raise SystemExit(f"missing {SRC_DIR}")
    DST_DIR.mkdir(parents=True, exist_ok=True)

    written: list[str] = []
    for tag in OOT_TAGS:
        src = SRC_DIR / f"{SRC_PREFIX}{tag}.ipynb"
        dst = DST_DIR / f"{DST_PREFIX}{tag}.ipynb"
        if not src.exists():
            raise SystemExit(f"missing source {src.name}")
        nb = json.loads(src.read_text(encoding="utf-8"))
        patch_notebook(nb, tag)
        dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dst.name)
        print("wrote", dst.name)

    # verify label + model group + exit direction
    bad = []
    for name in written:
        nb = json.loads((DST_DIR / name).read_text(encoding="utf-8"))
        blob = "\n".join(src_text(c) for c in nb["cells"])
        if "NEG_THRESHOLD = 0.1" not in blob:
            bad.append((name, "missing NEG_THRESHOLD"))
        if "< NEG_THRESHOLD" not in blob and '< NEG_THRESHOLD' not in blob:
            bad.append((name, "missing < NEG_THRESHOLD label"))
        if "recovery_neg01_" not in blob:
            bad.append((name, "missing neg01 model group"))
        if "signal_p >= EXIT_PROB_THR" not in blob:
            bad.append((name, "exit sim not flipped to high-P stop"))
        if "POS_THRESHOLD" in blob:
            bad.append((name, "leftover POS_THRESHOLD"))
    if bad:
        print("VERIFY ISSUES:")
        for b in bad:
            print(" ", b)
        raise SystemExit(1)

    (DST_DIR / "README.md").write_text(
        "\n".join(
            [
                "# recovery_new",
                "",
                "Same lean recovery features / OOT weeks as `training_recovery/`, but a **bad-outcome** label:",
                "",
                f"- **Label:** `y_pos = 1` if `eod_return_pct < {NEG_THRESHOLD}`, else `0`",
                "- **Features:** `combine_data_strangle_eod_explainable_1000_1400_lean_recovery` (`*_5m`)",
                "- **Target file:** `target_variable_strangle_pnl_eod_maxloss` (`*_1m`)",
                "- **Models:** `strangle_eod_binary_lean_1000_1400_recovery_neg01_<week>_oot`",
                "- **Exit sim:** stop when `pred_p_pos >= EXIT_PROB_THR` (high P(bad)); "
                "still uses paired `training_new` lag-1 entry CSVs",
                "",
                "12 notebooks: Feb/Mar 2026 W1–W4, Jul 2024 W1–W4.",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("wrote README.md")
    print(f"Done: {len(written)} notebooks -> {DST_DIR}")


if __name__ == "__main__":
    main()
