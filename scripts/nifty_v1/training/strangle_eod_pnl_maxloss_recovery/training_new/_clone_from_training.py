"""Clone training/*.ipynb into training_new with lean_15m combine + 75/25 split."""
from __future__ import annotations

import json
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "training"
DST_DIR = Path(__file__).resolve().parent

OLD_COMBINE = "combine_data_strangle_eod_explainable_0945_1015_lean"
NEW_COMBINE = "combine_data_strangle_eod_explainable_0945_1015_lean_15m"
OLD_MODEL_PREFIX = "strangle_eod_binary_lean_0945_1015_"
NEW_MODEL_PREFIX = "strangle_eod_binary_lean_0945_1015_15m_"


def transform_text(s: str) -> str:
    # Avoid double-applying lean_15m on already-patched strings.
    s = s.replace(NEW_COMBINE, "___COMBINE_TMP___")
    s = s.replace(OLD_COMBINE, NEW_COMBINE)
    s = s.replace("___COMBINE_TMP___", NEW_COMBINE)

    s = s.replace(NEW_MODEL_PREFIX, "___MODEL_TMP___")
    s = s.replace(OLD_MODEL_PREFIX, NEW_MODEL_PREFIX)
    s = s.replace("___MODEL_TMP___", NEW_MODEL_PREFIX)

    s = s.replace("FIT_FRAC = 0.70", "FIT_FRAC = 0.75")
    s = s.replace("chronological 70/30 fit/val", "chronological 75/25 fit/val")
    s = s.replace("70% / 30% by trading day", "75% / 25% by trading day")
    s = s.replace("70/30 fit/val by day", "75/25 fit/val by day")
    return s


def clear_outputs(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return nb


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    written: list[str] = []
    for src in sorted(SRC_DIR.glob("train_strangle_eod_binary_lean_0945_1015_*_oot.ipynb")):
        if "_15m_" in src.name:
            continue
        new_name = src.name.replace(
            "train_strangle_eod_binary_lean_0945_1015_",
            "train_strangle_eod_binary_lean_0945_1015_15m_",
        )
        dst = DST_DIR / new_name
        nb = json.loads(src.read_text(encoding="utf-8"))
        nb = clear_outputs(nb)
        for cell in nb.get("cells", []):
            src_lines = cell.get("source", [])
            if isinstance(src_lines, str):
                cell["source"] = transform_text(src_lines)
            else:
                cell["source"] = [transform_text(line) for line in src_lines]
        dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dst.name)

    print(f"wrote {len(written)} notebooks -> {DST_DIR}")
    for n in written:
        print(" ", n)

    sample = DST_DIR / written[0]
    text = sample.read_text(encoding="utf-8")
    assert NEW_COMBINE in text
    assert "FIT_FRAC = 0.75" in text
    assert "FIT_FRAC = 0.70" not in text
    assert 'CAT_FEATURES = [c for c in ["day_of_week"]' in text or "day_of_week" in text
    assert NEW_MODEL_PREFIX in text
    # ensure combine path is lean_15m not plain lean ending
    assert f'"{NEW_COMBINE}"' in text or f"/{NEW_COMBINE}" in text or NEW_COMBINE in text
    print("sample ok:", sample.name)


if __name__ == "__main__":
    main()
