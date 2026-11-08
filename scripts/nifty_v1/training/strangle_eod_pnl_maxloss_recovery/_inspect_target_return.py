import json
from pathlib import Path

p = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1\target_variable\target_variable_nifty_strangle_pnl_eod_maxloss_1m.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
out = []
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if any(
        k in src
        for k in (
            "return_pct_from_points",
            "CAPITAL_BASE",
            "LOT_SIZE",
            "premium_points",
            "def simulate",
            "points_t",
        )
    ):
        out.append(f"=== cell {i} ({c['cell_type']}) ===\n{src}\n\n")
Path("_tgt_return_formula.txt").write_text("".join(out), encoding="utf-8")
print("cells", len(out))
