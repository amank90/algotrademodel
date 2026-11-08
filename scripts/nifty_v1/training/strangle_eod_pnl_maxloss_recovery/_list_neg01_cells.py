import json
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_jul2024_w3_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    head = src[:80].replace("\n", " ")
    if any(
        k in src
        for k in (
            "NEG_THRESHOLD",
            "def load_joined",
            "fit_df =",
            "LABEL_COL",
            "REQUIRE_NEGATIVE",
        )
    ):
        Path(f"_cell_{i}.txt").write_text(src, encoding="utf-8")
        print(i, c["cell_type"], len(src), head[:70])
