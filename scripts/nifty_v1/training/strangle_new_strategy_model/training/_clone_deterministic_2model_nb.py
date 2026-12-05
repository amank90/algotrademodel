"""Clone 2-model lean 5m rolling OOT notebook -> deterministic variant."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "train_strangle_fwd180m_path60m_2model_lean_5m_rolling_oot.ipynb"
DST = HERE / "train_strangle_fwd180m_path60m_2model_lean_5m_rolling_oot_deterministic.ipynb"

OLD_ENTRY = 'f"strangle_fwd_binary_lean_180m_0945_1315_5m_y180_rolling_{TRAIN_MONTHS}m"'
NEW_ENTRY = (
    'f"strangle_fwd_binary_lean_180m_0945_1315_5m_y180_rolling_{TRAIN_MONTHS}m_deterministic"'
)
OLD_PATH = (
    'f"strangle_path_binary_lean_60m_check_120m_fwd_0945_1315_5m_y_exit_rolling_{TRAIN_MONTHS}m"'
)
NEW_PATH = (
    'f"strangle_path_binary_lean_60m_check_120m_fwd_0945_1315_5m_y_exit_rolling_'
    '{TRAIN_MONTHS}m_deterministic"'
)
OLD_BT = 'f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m"'
NEW_BT = 'f"strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m_deterministic"'

OLD_LGBM = "LGBM_PARAMS = dict(T.BROAD_PROB_LGBM_PARAMS)\n"
NEW_LGBM = """LGBM_PARAMS = dict(T.BROAD_PROB_LGBM_PARAMS)
LGBM_PARAMS["n_jobs"] = -1
LGBM_PARAMS["deterministic"] = True
LGBM_PARAMS["force_row_wise"] = True
"""


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    n_patched = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        text = "".join(cell.get("source", []))
        text2 = text
        text2 = text2.replace(OLD_ENTRY, NEW_ENTRY)
        text2 = text2.replace(OLD_PATH, NEW_PATH)
        text2 = text2.replace(OLD_BT, NEW_BT)
        if OLD_LGBM in text2:
            text2 = text2.replace(OLD_LGBM, NEW_LGBM, 1)
            # surface new flags in the config print
            text2 = text2.replace(
                '"feature_fraction", "feature_fraction_bynode", "extra_trees", "max_bin",\n',
                '"feature_fraction", "feature_fraction_bynode", "extra_trees", "max_bin",\n'
                '        "n_jobs", "deterministic", "force_row_wise",\n',
                1,
            )
        if text2.startswith("# Strangle — 2 models rolling OOT"):
            if "Deterministic train variant" not in text2:
                note = (
                    "\n\n**Deterministic train variant** — same recipe as "
                    "`train_strangle_fwd180m_path60m_2model_lean_5m_rolling_oot`, but LightGBM "
                    "uses `n_jobs=-1`, `deterministic=True`, `force_row_wise=True`. "
                    "Models write to `…_rolling_{TRAIN_MONTHS}m_deterministic` groups; "
                    "optional backtest writes to "
                    "`strangle_fwd180m_path60m_2model_rolling_{TRAIN_MONTHS}m_deterministic` "
                    "(does **not** overwrite the original folders).\n"
                )
                lines = text2.splitlines(keepends=True)
                text2 = lines[0] + note + "".join(lines[1:])
            text2 = text2.replace(
                "# Strangle — 2 models rolling OOT (180m entry + 60m-check path)\n",
                "# Strangle — 2 models rolling OOT (180m entry + 60m-check path) · "
                "**deterministic**\n",
                1,
            )
        if text2 != text:
            if not text2.endswith("\n"):
                text2 += "\n"
            cell["source"] = text2.splitlines(keepends=True)
            n_patched += 1

    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert NEW_ENTRY in joined
    assert NEW_PATH in joined
    assert NEW_BT in joined
    assert 'LGBM_PARAMS["deterministic"] = True' in joined
    assert 'LGBM_PARAMS["force_row_wise"] = True' in joined
    assert 'LGBM_PARAMS["n_jobs"] = -1' in joined
    # original non-deterministic model_group f-strings must be gone
    assert OLD_ENTRY not in joined
    assert OLD_PATH not in joined
    assert OLD_BT not in joined
    print("wrote", DST)
    print("cells_patched", n_patched)


if __name__ == "__main__":
    main()
