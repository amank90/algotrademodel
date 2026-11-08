"""Remove minutes_to_eod + monotone from feb2026_w3 neg01 notebook only."""
from __future__ import annotations

import json
import re
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_feb2026_w3_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


CFG_BLOCK = re.compile(
    r"\nSESSION_EOD_HM = \(15, 15\).*?"
    r"LGBM_PARAMS\[\"monotone_constraints\"\] = MONOTONE_CONSTRAINTS\n",
    re.S,
)

PRINT_BLOCK = re.compile(
    r"print\(\n"
    r"    f\"Features: \{len\(FEATURE_COLS\)\} \(incl\. \{MINUTES_TO_EOD_COL\} \"\n"
    r"    f\"vs EOD \{SESSION_EOD_HM\[0\]:02d\}:\{SESSION_EOD_HM\[1\]:02d\}\)\"\n"
    r"\)\n"
    r"print\(\n"
    r"    f\"Monotone: \{MINUTES_TO_EOD_COL\}=-1 \"\n"
    r"    f\"\(more minutes left => lower P\(loss / y=1\)\)\"\n"
    r"\)\n"
)

LOAD_BLOCK = re.compile(
    r"\n# Minutes left until session EOD \(15:15\) — model feature\n"
    r"def add_minutes_to_eod\(df: pd\.DataFrame\) -> pd\.DataFrame:\n"
    r".*?"
    r"raw = add_minutes_to_eod\(raw\)\n"
    r"print\(\n"
    r"    f\"\{MINUTES_TO_EOD_COL\}: min=\{raw\[MINUTES_TO_EOD_COL\]\.min\(\):\.0f\} \"\n"
    r"    f\"max=\{raw\[MINUTES_TO_EOD_COL\]\.max\(\):\.0f\} \"\n"
    r"    f\"\(EOD \{SESSION_EOD_HM\[0\]:02d\}:\{SESSION_EOD_HM\[1\]:02d\}\)\"\n"
    r"\)\n",
    re.S,
)

for c in nb["cells"]:
    t = src_text(c)
    nt = t
    if "MINUTES_TO_EOD_COL" in t or "MONOTONE_CONSTRAINTS" in t or "add_minutes_to_eod" in t:
        nt = CFG_BLOCK.sub("\n", nt)
        nt = PRINT_BLOCK.sub('print(f"Features: {len(FEATURE_COLS)}")\n', nt)
        nt = LOAD_BLOCK.sub("\n", nt)
        # cleanup leftover monotone_constraints key if any
        nt = re.sub(
            r"\s*LGBM_PARAMS\.pop\(\"monotone_constraints\".*?\n",
            "\n",
            nt,
        )
        if "monotone_constraints" in nt:
            nt = nt.replace(
                'LGBM_PARAMS["monotone_constraints"] = MONOTONE_CONSTRAINTS\n',
                "",
            )
        if nt != t:
            set_src(c, nt)

blob = "\n".join(src_text(c) for c in nb["cells"])
for bad in (
    "MINUTES_TO_EOD_COL",
    "MONOTONE_CONSTRAINTS",
    "minutes_to_eod",
    "add_minutes_to_eod",
    "SESSION_EOD_HM",
    "monotone_constraints",
):
    if bad in blob:
        raise SystemExit(f"still present: {bad}")

p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("OK", p.name)
