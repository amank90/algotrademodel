import json
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_jul2024_w2_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "def train_binary" in src or ("LGBM_PARAMS" in src and "learning_rate" in src):
        Path(f"_tr_{i}.txt").write_text(src, encoding="utf-8")
        print(i, c["cell_type"], len(src))
