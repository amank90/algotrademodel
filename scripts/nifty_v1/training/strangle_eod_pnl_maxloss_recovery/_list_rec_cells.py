import json
from pathlib import Path

p = Path(
    "training_recovery/train_strangle_eod_binary_lean_1000_1400_recovery_feb2026_w1_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
lines = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))[:100].replace("\n", " ")
    lines.append(f"{i:02d} {c.get('cell_type'):8s} {src}")
Path("_rec_cells.txt").write_text("\n".join(lines), encoding="utf-8")
print(len(nb["cells"]), "cells")

# also peek target formula
t = Path("_tgt_return_formula.txt")
if t.exists():
    print(t.read_text(encoding="utf-8")[:2500])
