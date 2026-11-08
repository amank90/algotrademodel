import json
from pathlib import Path

p = Path(
    "training_recovery/train_strangle_eod_binary_lean_1000_1400_recovery_feb2026_w1_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "scored_oot1" in src:
        Path("_scored_snip.txt").write_text(f"cell {i}\n{src}", encoding="utf-8")
        print("found cell", i, "len", len(src))
        break
