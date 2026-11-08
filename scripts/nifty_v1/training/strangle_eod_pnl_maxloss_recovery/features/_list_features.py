import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import combine_lean_0945_1015_lib as lean

print("TOTAL", len(lean.MODEL_FEATURE_COLS))
print()
for g, cols in lean.SIGNAL_GROUPS.items():
    print(f"## {g} ({len(cols)})")
    for c in cols:
        meta = lean.FEATURE_EXPLAINABILITY.get(c, {})
        print(f"- {c}: {meta.get('why', '')}")
    print()
