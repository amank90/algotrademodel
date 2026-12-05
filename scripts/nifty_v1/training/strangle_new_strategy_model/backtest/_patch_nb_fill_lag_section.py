"""Append +1m fill-lag section to month-adaptive notebook."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name("backtest_strangle_month_adaptive_5m_sl.ipynb")


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))
    while (
        nb["cells"]
        and nb["cells"][-1]["cell_type"] == "code"
        and not "".join(nb["cells"][-1].get("source", [])).strip()
    ):
        nb["cells"].pop()

    md = {
        "cell_type": "markdown",
        "id": "fill_lag_md",
        "metadata": {},
        "source": [
            "## Optional: +1m fill lag stress test\n",
            "\n",
            "Decisions frozen from no-lag lock (same n / same 6 SL exits).\n",
            "Only fills/returns change:\n",
            "- entry T → sell at **T+1m**\n",
            "- path/hold exit T → buyback at **T+1m**\n",
            "- SL exit T → buyback at **T** (no lag)\n",
            "\n",
            "Script: `_run_month_adaptive_1m_fill_lag.py` → `OUT_DIR/fill_lag_1m/`.\n",
        ],
    }
    code = {
        "cell_type": "code",
        "id": "fill_lag_run",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "import importlib\n",
            "import _run_month_adaptive_1m_fill_lag as LAG\n",
            "\n",
            "LAG = importlib.reload(LAG)\n",
            "lag_dir = OUT_DIR / \"fill_lag_1m\"\n",
            "lag_json = lag_dir / \"best_params_fill_lag_1m.json\"\n",
            "if not lag_json.exists():\n",
            "    print(\"Running +1m fill-lag sim (tape fills; ~2-3 min)...\")\n",
            "    LAG.main()\n",
            "lag = json.loads(lag_json.read_text(encoding=\"utf-8\"))\n",
            "base_all = float(ov_all[\"sum_ret\"]) if \"ov_all\" in dir() else 82.34\n",
            "print(\"No-lag ALL (locked):\", round(base_all, 2))\n",
            "print(\n",
            "    f\"+1m lag ALL={lag['all_sum']:.2f} ppt={lag['all_ppt']:.2f} n={lag['all_n']} \"\n",
            "    f\"MDD={lag['all_mdd']:.2f}% | UNSEEN={lag['unseen_sum']:.2f} n={lag['unseen_n']}\"\n",
            ")\n",
            "print(f\"delta ALL vs no-lag: {lag['all_sum'] - base_all:+.2f}\")\n",
            "print(\"exits:\", lag.get(\"exits\"))\n",
            "print(\"yearly:\", lag.get(\"yearly_all\"))\n",
            "print(\"artifacts:\", lag_dir)\n",
        ],
    }
    nb["cells"].extend([md, code])
    NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("patched", NB, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
