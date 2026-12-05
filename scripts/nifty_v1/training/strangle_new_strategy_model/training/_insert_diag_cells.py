import json
from pathlib import Path

MD = """## Diagnostics — top features + probability distribution

LightGBM probabilities often sit **low** when the positive class is rare (`return > 0.1/0.15/0.2`) and the model is regularized. Check:
- top gain features
- Val vs OOT `pred_p_pos` mean / median / % below 0.3 / % ≥ 0.5 / % ≥ Val-chosen thr
"""

CODE = """T = importlib.reload(T)

import matplotlib.pyplot as plt

DIAG = {}
for name, pack in (
    ("entry_90m", PACK90),
    ("entry_120m", PACK120),
    ("path_hold", PACKPATH),
):
    DIAG[name] = T.diagnose_pack(name, pack, top_n=20)
    display(DIAG[name]["top"])

# Probability histograms (Val + OOT)
fig, axes = plt.subplots(3, 2, figsize=(11, 9), sharex=True)
bins = [i / 20 for i in range(21)]
for r, (name, pack) in enumerate(
    (("entry_90m", PACK90), ("entry_120m", PACK120), ("path_hold", PACKPATH))
):
    thr = float(pack["thr"])
    for c, (split, key) in enumerate((("Val", "scored_val"), ("OOT", "scored_oot"))):
        ax = axes[r][c]
        p = pack[key][T.PRED_COL].astype(float)
        ax.hist(p, bins=bins, color="#2c7fb8", alpha=0.85, edgecolor="white")
        ax.axvline(thr, color="crimson", ls="--", lw=1.2, label=f"thr={thr:.2f}")
        ax.axvline(float(p.median()), color="black", ls=":", lw=1, label=f"med={p.median():.2f}")
        ax.set_title(f"{name} · {split}")
        ax.set_xlim(0, 1)
        if r == 2:
            ax.set_xlabel("pred_p_pos")
        if c == 0:
            ax.set_ylabel("count")
        ax.legend(fontsize=8, loc="upper right")
fig.suptitle("Predicted P(pos) — often skewed low when positives are hard (thr on return)", y=1.01)
fig.tight_layout()
plt.show()

prob_tbl = pd.concat([DIAG[k]["prob_stats"] for k in DIAG], ignore_index=True)
display(prob_tbl)
"""


def insert(path: Path) -> None:
    nb = json.loads(path.read_text(encoding="utf-8"))
    # idempotent: skip if diagnostics already present
    for c in nb["cells"]:
        if "diagnose_pack" in "".join(c.get("source", [])):
            print("skip (already has diagnostics):", path.name)
            return

    md_cell = {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in MD.split("\n")]}
    code_cell = {
        "cell_type": "code",
        "metadata": {},
        "outputs": [],
        "execution_count": None,
        "source": [ln + "\n" for ln in CODE.split("\n")],
    }
    # insert before Backtest section (markdown containing 'Backtest on Aug')
    idx = None
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] == "markdown" and "Backtest on Aug" in "".join(c["source"]):
            idx = i
            break
    if idx is None:
        raise RuntimeError(f"Backtest section not found in {path}")
    nb["cells"][idx:idx] = [md_cell, code_cell]
    path.write_text(json.dumps(nb, indent=1), encoding="utf-8")
    print("inserted at", idx, "->", path.name, "cells", len(nb["cells"]))


base = Path(__file__).resolve().parent
for name in (
    "train_strangle_fwd_path_3model_lean_5m_aug2023_w2_oot.ipynb",
    "train_strangle_fwd_path_3model_lean_5m_aug2023_w3_oot.ipynb",
):
    insert(base / name)
