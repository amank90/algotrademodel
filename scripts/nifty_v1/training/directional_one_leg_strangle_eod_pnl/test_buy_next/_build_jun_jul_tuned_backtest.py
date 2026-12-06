"""Clone tuned AND-gate backtest for Jun–Jul 2026 OOT models from jun_jul pipeline."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKTEST_NEW = ROOT.parent / "backtest_new"

SRC = (
    BACKTEST_NEW
    / "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)
DST = (
    ROOT
    / "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)
OUT_STEM = (
    "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
    "_tuned_dsp005_tp6_rev005_max2_cd15"
)
MODEL_GROUP = (
    "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)

TITLE = f"""# Backtest — **Tuned** AND-gate buy-next · **test Jun→Jul 2026**

Same locked tuned book as
`backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15`,
scored on models from `pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026`.

| Item | Value |
|------|-------|
| Gate | AND (`pred_p_h ≥ thr_h` on **lag-1** signal bar) |
| thr | **10m/15m/20m = 0.60** · **30m = 0.70** |
| Dir head | **`force_dsp0916_0.05`** |
| Exits | **TP +6%** · **rev_spot 0.05%** · **no SL** |
| Re-entry | **max 2 / day** · **cooldown 15m** after exit |
| Session | 09:46–14:00 fill clocks · next-nearest CE/PE |
| Models | `{MODEL_GROUP}` |
| Window | **2026-06-01 → 2026-07-31** |

Outputs under `data/backtests/v1/nifty/{OUT_STEM}/`.

Use `_compare_jun_jul_tuned_vs_baseline.py` to match vs the same weeks of the 2022–2026 tuned run.
"""

SECTION = (
    "## Baseline backtest (tuned · test Jun→Jul2026 · thr 0.60s · "
    "force_dsp0.05 · TP+6 · rev0.05 · max2/day · cd15m)\n"
)


def clear_outputs(nb: dict) -> dict:
    out = deepcopy(nb)
    for cell in out.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return out


def set_cell_source(cell: dict, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    cell["source"] = text.splitlines(keepends=True)


def replace_line_prefix(src: str, prefix: str, new_line: str) -> str:
    lines = src.splitlines(True)
    for i, ln in enumerate(lines):
        if ln.startswith(prefix):
            lines[i] = new_line if new_line.endswith("\n") else new_line + "\n"
            return "".join(lines)
    raise KeyError(f"prefix not found: {prefix!r}")


def patch_config(src: str) -> str:
    src = src.replace(
        'MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"',
        f'MODEL_GROUP = "{MODEL_GROUP}"',
    )
    src = src.replace(
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15",
        OUT_STEM,
    )
    src = replace_line_prefix(src, "BT_START = ", 'BT_START = pd.Timestamp("2026-06-01")')
    src = replace_line_prefix(src, "BT_END = ", 'BT_END = pd.Timestamp("2026-07-31")')
    if "RUN_YEARS = " in src:
        src = replace_line_prefix(src, "RUN_YEARS = ", "RUN_YEARS = [2026]")
    if "REBUILD_SCORE_CACHE = " in src:
        src = replace_line_prefix(src, "REBUILD_SCORE_CACHE = ", "REBUILD_SCORE_CACHE = True")
    return src


def patch_score_cell(src: str) -> str:
    # Do not reuse C′ / full-book score cache — must score with jun_jul models.
    src = src.replace(
        'SCORE_CACHE = OUT_DIR / "scored_preds_10_15_20_30m_2022_2026.parquet"',
        'SCORE_CACHE = OUT_DIR / "scored_preds_10_15_20_30m_jun_jul2026.parquet"',
    )
    if "CPRIME_SCORE_CACHE" in src:
        src = src.replace(
            "if (not SCORE_CACHE.exists()) and CPRIME_SCORE_CACHE.exists():\n"
            "    SCORE_CACHE = CPRIME_SCORE_CACHE  # reuse C′ scores (same models)\n",
            "if False and (not SCORE_CACHE.exists()) and CPRIME_SCORE_CACHE.exists():\n"
            "    SCORE_CACHE = CPRIME_SCORE_CACHE  # disabled: jun/jul models differ\n",
        )
    return src


def main() -> None:
    nb = clear_outputs(json.loads(SRC.read_text(encoding="utf-8")))
    set_cell_source(nb["cells"][0], TITLE.format(OUT_STEM=OUT_STEM))

    # Find config cell (MODEL_GROUP)
    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if 'MODEL_GROUP = "' in src and "BT_START" in src:
            set_cell_source(cell, patch_config(src))
            print("patched config cell", i)
            break
    else:
        raise RuntimeError("config cell not found")

    for i, cell in enumerate(nb["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if "SCORE_CACHE" in src and "score_rolling" in src:
            set_cell_source(cell, patch_score_cell(src))
            print("patched score cell", i)
            break
    else:
        raise RuntimeError("score cell not found")

    for cell in nb["cells"]:
        if cell.get("cell_type") == "markdown":
            s = "".join(cell.get("source", []))
            if s.startswith("## Baseline backtest"):
                set_cell_source(cell, SECTION)
                break

    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", DST)


if __name__ == "__main__":
    main()
