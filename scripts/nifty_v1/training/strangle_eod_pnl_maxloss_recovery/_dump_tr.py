import json
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_jul2024_w2_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
out = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if i in (3, 9) or "def train_binary" in src:
        out.append(f"===== CELL {i} =====\n{src}\n")
Path("_tr_dump.txt").write_text("\n".join(out), encoding="utf-8")
print("wrote", len(out))
