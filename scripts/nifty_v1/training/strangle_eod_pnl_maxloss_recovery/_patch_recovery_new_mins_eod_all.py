"""
Apply to all recovery_new notebooks:
  1) minutes_to_eod feature + monotone -1 (more mins => lower P(loss))
  2) ensure dual exit thr schedule (0.85 <=10:30, 0.60 after)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"

FEAT_BLOCK = '''
SESSION_EOD_HM = (15, 15)  # capital-label EOD 15:15
MINUTES_TO_EOD_COL = "minutes_to_eod"
if MINUTES_TO_EOD_COL not in FEATURE_COLS:
    FEATURE_COLS = list(FEATURE_COLS) + [MINUTES_TO_EOD_COL]
# More minutes left => lower P(loss)=P(y=1) => monotone decreasing (-1)
MONOTONE_CONSTRAINTS = [-1 if c == MINUTES_TO_EOD_COL else 0 for c in FEATURE_COLS]
LGBM_PARAMS["monotone_constraints"] = MONOTONE_CONSTRAINTS
'''

LOAD_ADD = '''
# Minutes left until session EOD (15:15) — model feature
def add_minutes_to_eod(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bar_mins = out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute
    eod_mins = int(SESSION_EOD_HM[0]) * 60 + int(SESSION_EOD_HM[1])
    out[MINUTES_TO_EOD_COL] = (eod_mins - bar_mins).astype(float)
    return out


raw = add_minutes_to_eod(raw)
print(
    f"{MINUTES_TO_EOD_COL}: min={raw[MINUTES_TO_EOD_COL].min():.0f} "
    f"max={raw[MINUTES_TO_EOD_COL].max():.0f} "
    f"(EOD {SESSION_EOD_HM[0]:02d}:{SESSION_EOD_HM[1]:02d})"
)
'''


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_config(text: str) -> str:
    if "MODEL_GROUP" not in text or "FEATURE_COLS" not in text:
        return text
    if "MINUTES_TO_EOD_COL" in text and "MONOTONE_CONSTRAINTS" in text:
        # ensure print lines exist
        if "Monotone:" not in text:
            text = text.replace(
                'print(f"Features: {len(FEATURE_COLS)}")\n',
                'print(\n'
                '    f"Features: {len(FEATURE_COLS)} (incl. {MINUTES_TO_EOD_COL} "\n'
                '    f"vs EOD {SESSION_EOD_HM[0]:02d}:{SESSION_EOD_HM[1]:02d})"\n'
                ')\n'
                'print(\n'
                '    f"Monotone: {MINUTES_TO_EOD_COL}=-1 "\n'
                '    f"(more minutes left => lower P(loss / y=1))"\n'
                ')\n',
            )
        return text

    # Insert after FEATURE_COLS assignment, before CAT_FEATURES
    pat = re.compile(
        r"(FEATURE_COLS = list\(\n"
        r"    dict\.fromkeys\(\[c for c in catalog\[\"model_feature_cols\"\] if c != \"is_nearest_expiry\"\]\)\n"
        r"\)\n)"
        r"(CAT_FEATURES = )"
    )
    m = pat.search(text)
    if m:
        text = pat.sub(m.group(1) + FEAT_BLOCK + m.group(2), text, count=1)
    else:
        # alternate: FEATURE_COLS already may have minutes without monotone
        if "MINUTES_TO_EOD_COL" in text and "MONOTONE_CONSTRAINTS" not in text:
            text = text.replace(
                "if MINUTES_TO_EOD_COL not in FEATURE_COLS:\n"
                "    FEATURE_COLS = list(FEATURE_COLS) + [MINUTES_TO_EOD_COL]\n",
                "if MINUTES_TO_EOD_COL not in FEATURE_COLS:\n"
                "    FEATURE_COLS = list(FEATURE_COLS) + [MINUTES_TO_EOD_COL]\n"
                "# More minutes left => lower P(loss)=P(y=1) => monotone decreasing (-1)\n"
                "MONOTONE_CONSTRAINTS = [-1 if c == MINUTES_TO_EOD_COL else 0 for c in FEATURE_COLS]\n"
                'LGBM_PARAMS["monotone_constraints"] = MONOTONE_CONSTRAINTS\n',
            )
        else:
            raise RuntimeError("FEATURE_COLS block not found")

    # Upgrade Features print if still plain
    if 'print(f"Features: {len(FEATURE_COLS)}")\n' in text:
        text = text.replace(
            'print(f"Features: {len(FEATURE_COLS)}")\n',
            'print(\n'
            '    f"Features: {len(FEATURE_COLS)} (incl. {MINUTES_TO_EOD_COL} "\n'
            '    f"vs EOD {SESSION_EOD_HM[0]:02d}:{SESSION_EOD_HM[1]:02d})"\n'
            ')\n'
            'print(\n'
            '    f"Monotone: {MINUTES_TO_EOD_COL}=-1 "\n'
            '    f"(more minutes left => lower P(loss / y=1))"\n'
            ')\n',
        )
    elif "Monotone:" not in text and "MINUTES_TO_EOD_COL" in text:
        # already has fancy Features print from partial edit
        if "incl. {MINUTES_TO_EOD_COL}" in text and "Monotone:" not in text:
            # insert after Features print block — find CATEGORICAL print
            text = text.replace(
                'print(f"Categorical: {CAT_FEATURES}")\n',
                'print(\n'
                '    f"Monotone: {MINUTES_TO_EOD_COL}=-1 "\n'
                '    f"(more minutes left => lower P(loss / y=1))"\n'
                ')\n'
                'print(f"Categorical: {CAT_FEATURES}")\n',
            )
    return text


def patch_load(text: str) -> str:
    if "add_mtm_return_pct" not in text:
        return text
    if "add_minutes_to_eod" in text:
        return text
    # Insert after add_mtm_return_pct(raw), before raw_mtm_all
    needle = "raw = add_mtm_return_pct(raw)\n"
    if needle not in text:
        raise RuntimeError("add_mtm_return_pct call not found")
    if "raw_mtm_all = raw.copy()" in text:
        text = text.replace(
            needle + "raw_mtm_all = raw.copy()",
            needle + LOAD_ADD + "raw_mtm_all = raw.copy()",
            1,
        )
    else:
        text = text.replace(needle, needle + LOAD_ADD, 1)
    return text


def main() -> None:
    # reuse exit schedule patch
    from _patch_exit_thr_schedule import patch_code as patch_exit, patch_md as patch_exit_md

    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            t = src_text(c)
            if c.get("cell_type") == "markdown":
                nt = patch_exit_md(t)
            else:
                nt = t
                try:
                    nt = patch_config(nt)
                except RuntimeError:
                    if "MODEL_GROUP" in nt and "FEATURE_COLS" in nt:
                        raise
                if "add_mtm_return_pct" in nt or "load_joined" in nt:
                    try:
                        nt = patch_load(nt)
                    except RuntimeError:
                        if "raw = load_joined" in nt:
                            raise
                if "recovery_exit_log" in nt:
                    nt = patch_exit(nt)
            if nt != t:
                set_src(c, nt)

        blob = "\n".join(src_text(c) for c in nb["cells"])
        missing = []
        for k in (
            "MINUTES_TO_EOD_COL",
            "MONOTONE_CONSTRAINTS",
            "add_minutes_to_eod",
            "EXIT_PROB_THR_EARLY",
            "exit_thr_for_bar",
            "thr_i = exit_thr_for_bar",
        ):
            if k not in blob:
                missing.append(k)
        if missing:
            raise AssertionError(f"{p.name}: missing {missing}")
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("OK", p.name)


if __name__ == "__main__":
    main()
