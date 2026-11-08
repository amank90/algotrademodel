import json
from pathlib import Path

p = Path(
    r"training_new/train_strangle_eod_binary_lean_0945_1015_15m_feb2026_w1_oot.ipynb"
)
out = Path("_inspect_sim_cells_out.txt")
nb = json.loads(p.read_text(encoding="utf-8"))
chunks = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if any(
        k in src.lower()
        for k in ("simulat", "lag-1", "entry sim", "oot entry", "confirm")
    ):
        chunks.append(f"=== cell {i} ({c['cell_type']}) len={len(src)} ===\n")
        chunks.append(src)
        chunks.append("\n---END---\n\n")
out.write_text("".join(chunks), encoding="utf-8")
print(f"wrote {out} ({len(chunks)} chunks)")
