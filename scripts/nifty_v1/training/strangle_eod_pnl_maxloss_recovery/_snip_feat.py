import json
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_jul2024_w2_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "FEATURE_COLS" in src and "MODEL_GROUP" in src:
        Path("_feat_cfg.txt").write_text(src, encoding="utf-8")
        print("config", i, len(src))
    if "raw = load_joined" in src or "add_mtm_return_pct" in src:
        Path("_feat_load.txt").write_text(src, encoding="utf-8")
        print("load", i, len(src))
