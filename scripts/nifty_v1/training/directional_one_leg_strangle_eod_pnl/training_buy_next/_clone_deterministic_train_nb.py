"""Clone rolling_oot train notebook -> deterministic variant with new MODEL_GROUP."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb"
DST = HERE / (
    "train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot_deterministic.ipynb"
)

OLD_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
NEW_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_deterministic"

OLD_LGBM_TAIL = """    "seed": RANDOM_SEED,
    "n_jobs": -1,
}"""

NEW_LGBM_TAIL = """    "seed": RANDOM_SEED,
    "n_jobs": -1,
    "deterministic": True,
    "force_row_wise": True,
}"""


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    n_patched = 0
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
        text = "".join(cell.get("source", []))
        text2 = text.replace(OLD_GROUP, NEW_GROUP)
        if OLD_LGBM_TAIL in text2:
            text2 = text2.replace(OLD_LGBM_TAIL, NEW_LGBM_TAIL, 1)
        if text2.startswith(
            "# One-leg **BUY next-nearest** — rolling weekly binary (09:45–14:00) · horizons "
        ):
            text2 = text2.replace(
                "# One-leg **BUY next-nearest** — rolling weekly binary (09:45–14:00) · horizons ",
                "# One-leg **BUY next-nearest** — rolling weekly binary (09:45–14:00) · "
                "**deterministic** · horizons ",
                1,
            )
            if "Deterministic train variant" not in text2:
                note = (
                    "\n\n**Deterministic train variant** — same recipe as "
                    "`train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot`, "
                    "but LightGBM uses `deterministic=True`, `force_row_wise=True`, and "
                    "`n_jobs=-1`. Models write to "
                    f"`{NEW_GROUP}` (does **not** overwrite the original rolling group).\n"
                )
                lines = text2.splitlines(keepends=True)
                text2 = lines[0] + note + "".join(lines[1:])
        if text2 != text:
            if not text2.endswith("\n"):
                text2 += "\n"
            cell["source"] = text2.splitlines(keepends=True)
            n_patched += 1

    DST.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert f'MODEL_GROUP = "{NEW_GROUP}"' in joined
    assert f'MODEL_GROUP = "{OLD_GROUP}"' not in joined
    assert '"deterministic": True' in joined
    assert '"force_row_wise": True' in joined
    assert '"n_jobs": -1' in joined
    print("wrote", DST)
    print("cells_patched", n_patched)
    idx = joined.find("LGBM_PARAMS")
    print(joined[idx : idx + 420])


if __name__ == "__main__":
    main()
