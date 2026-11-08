import json
from pathlib import Path

p = Path(
    "training_new/train_strangle_eod_binary_lean_0945_1015_15m_feb2026_w1_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
want = ("def load_joined", "def recency_weights", "def train_binary", "def threshold_sweep", "def pick_threshold")
out = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if any(k in src for k in want):
        out.append(f"\n\n########## CELL {i} ##########\n{src}")
Path("_rolling_src_dump.txt").write_text("".join(out), encoding="utf-8")
print("cells", len(out), "chars", sum(len(x) for x in out))
