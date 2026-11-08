import json
from pathlib import Path

DST = Path("recovery_new")
need = [
    "train/score only bars with MTM",
    "add_mtm_return_pct",
    "raw_mtm_all",
    'raw["mtm_return_pct"] < 0.0',
    "hold_all_green",
    "signal_p >= EXIT_PROB_THR",
    "require_negative_mtm_to_cut",
]
lines = []
for p in sorted(DST.glob("*.ipynb")):
    nb = json.loads(p.read_text(encoding="utf-8"))
    blob = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    miss = [k for k in need if k not in blob]
    lines.append(f"{p.name}\t{'OK' if not miss else 'MISS: ' + ' | '.join(miss)}")
Path("_verify_recovery_new.txt").write_text("\n".join(lines), encoding="utf-8")
print("\n".join(lines))
