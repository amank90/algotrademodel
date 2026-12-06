"""Clone C′ / h3070 AND-gate backtests into test_buy_next for Aug24→Nov2026 OOT models."""
from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BACKTEST = ROOT.parent / "backtest"

SPECS = [
    {
        "src": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30.ipynb",
        "dst": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_cprime_reentry_max2_cd30.ipynb",
        "md": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_cprime_reentry_max2_cd30.md",
        "out_stem": "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30",
        "title": (
            "# Backtest — Config **C′ re-entry** · buy-next AND-gate · **test Aug24→Nov2026**\n"
            "\n"
            "Same locked C′ book as the 2022–2026 notebook, scored on models from "
            "`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`.\n"
            "\n"
            "| Rule | Value |\n"
            "|---|---|\n"
            "| Models | `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026` |\n"
            "| Window | **2026-08-24 → 2026-11-07** (OOT weeks Aug 24 … Nov 2) |\n"
            "| Gate | AND (`pred_p_h ≥ thr_h` on **lag-1** signal bar) |\n"
            "| Thr | `10m:0.60 · 15m:0.60 · 20m:0.60 · 30m:0.70` |\n"
            "| Dir | `force_dsp0916_0.10` |\n"
            "| Exit | hold 15m · TP **+8%** · rev_spot **0.10%** · SL **off** |\n"
            "| Re-entry | **max 2/day** · **30m cooldown** · after **any** exit |\n"
            "\n"
            "Outputs under "
            "`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_cprime_reentry_max2_cd30/`.\n"
        ),
        "section": "## Baseline backtest (C′ re-entry · test Aug24→Nov2026 · thr 0.60s · force_dsp0.10 · TP+8 · rev0.10 · max2/day · cd30m)\n",
        "md_body": """# Buy-next AND-gate — Config C′ re-entry max2 / cd30 (test Aug24→Nov2026)

Notebook: `{dst}`

## Purpose

Backtest the locked **C′** strategy on rolling models from
`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`
for OOT weeks **2026-08-24 → 2026-11-02**.

## Locked strategy

| Knob | Value |
|------|-------|
| Models | `…_rolling_test_aug24_nov2026` |
| Window | 2026-08-24 → 2026-11-07 |
| Thr | `10m:0.60 · 15m:0.60 · 20m:0.60 · 30m:0.70` |
| Dir head | `force_dsp0916_0.10` |
| Rank | `mean_enabled` |
| Hold | 15m |
| Take profit | **+8%** |
| Spot reverse | **0.10%** |
| Stop loss | **off** |
| Re-entry | **max 2/day**, **30m cooldown**, after **any** exit |

Outputs under `data/backtests/v1/nifty/{out_stem}/`.
""",
        "replacements": {},
    },
    {
        "src": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_h3070_force_dsp_reentry_max3_nottp.ipynb",
        "dst": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp.ipynb",
        "md": "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp.md",
        "out_stem": "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp",
        "title": (
            "# Backtest — **h3_070 re-entry (not after TP)** · buy-next AND-gate · **test Aug24→Nov2026**\n"
            "\n"
            "Same locked h3_070 book as the 2022–2026 notebook, scored on models from "
            "`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`.\n"
            "\n"
            "| Rule | Value |\n"
            "|---|---|\n"
            "| Models | `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026` |\n"
            "| Window | **2026-08-24 → 2026-11-07** (OOT weeks Aug 24 … Nov 2) |\n"
            "| Gate | AND (`pred_p_h ≥ thr_h` on **lag-1** signal bar) |\n"
            "| Thr | `10m:0.70 · 15m:0.70 · 30m:0.75` (**skip 20m**) |\n"
            "| Dir | `force_dsp0916_0.10` |\n"
            "| Exit | hold 15m · SL **−8%** · TP **+5%** · rev_spot **0.10%** |\n"
            "| Re-entry | **max 3/day** · **cd 0** · only if last exit **≠ TP** |\n"
            "\n"
            "Outputs under "
            "`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026_h3070_force_dsp_reentry_max3_nottp/`.\n"
        ),
        "section": "## Baseline backtest (h3_070 · test Aug24→Nov2026 · force_dsp0.10 · SL−8 · TP+5 · rev0.10 · max3/day · cd0 · not after TP)\n",
        "md_body": """# Buy-next AND-gate — h3_070 re-entry max3 / not after TP (test Aug24→Nov2026)

Notebook: `{dst}`

## Purpose

Backtest the locked **h3_070** strategy on rolling models from
`pipeline_buy_next_nearest_target_combine_rolling_aug24_nov2026`
for OOT weeks **2026-08-24 → 2026-11-02**.

## Locked strategy

| Knob | Value |
|------|-------|
| Models | `…_rolling_test_aug24_nov2026` |
| Window | 2026-08-24 → 2026-11-07 |
| Thr | `10m:0.70 · 15m:0.70 · 30m:0.75` (**skip 20m**) |
| Dir head | `force_dsp0916_0.10` |
| Hold | 15m |
| Stop loss | **−8%** |
| Take profit | **+5%** |
| Spot reverse | **0.10%** |
| Re-entry | **max 3/day**, **cd 0**, **only if last ≠ TP** |

Outputs under `data/backtests/v1/nifty/{out_stem}/`.
""",
        "replacements": {},
    },
]


def clear_outputs(nb: dict) -> dict:
    out = deepcopy(nb)
    for cell in out.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return out


def replace_line_prefix(src: str, prefix: str, new_line: str) -> str:
    lines = src.splitlines(True)
    found = False
    for i, ln in enumerate(lines):
        if ln.startswith(prefix):
            nl = new_line if new_line.endswith("\n") else new_line + "\n"
            lines[i] = nl
            found = True
            break
    if not found:
        raise KeyError(f"prefix not found: {prefix!r}")
    return "".join(lines)


def patch_config(src: str, out_stem: str) -> str:
    src = src.replace(
        'MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"',
        'MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026"',
    )
    # OUT_DIR folder name
    old_outs = [
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_cprime_reentry_max2_cd30",
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_h3070_force_dsp_reentry_max3_nottp",
    ]
    for old in old_outs:
        if old in src:
            src = src.replace(old, out_stem)
    src = replace_line_prefix(src, "BT_START = ", 'BT_START = pd.Timestamp("2026-08-24")')
    src = replace_line_prefix(src, "BT_END = ", 'BT_END = pd.Timestamp("2026-11-07")')
    src = replace_line_prefix(src, "RUN_YEARS = ", "RUN_YEARS = [2026]")
    return src


def patch_score_cell(src: str) -> str:
    src = src.replace(
        'SCORE_CACHE = OUT_DIR / "scored_preds_10_15_20_30m_2022_2026.parquet"',
        'SCORE_CACHE = OUT_DIR / "scored_preds_10_15_20_30m_aug24_nov2026.parquet"',
    )
    return src


def set_cell_source(cell: dict, text: str) -> None:
    # Keep notebook JSON as list-of-lines ending with \n (except maybe last)
    if not text.endswith("\n"):
        text += "\n"
    cell["source"] = [line + "\n" for line in text.split("\n")[:-1]]
    # restore exact trailing content: join of lines with newlines is fine
    # Rebuild as notebook-friendly line list
    lines = text.splitlines(keepends=True)
    cell["source"] = lines


def build_one(spec: dict) -> Path:
    src_path = BACKTEST / spec["src"]
    nb = clear_outputs(json.loads(src_path.read_text(encoding="utf-8")))

    # title
    set_cell_source(nb["cells"][0], spec["title"])

    # config
    cfg = "".join(nb["cells"][3]["source"])
    cfg = patch_config(cfg, spec["out_stem"])
    set_cell_source(nb["cells"][3], cfg)

    # score cell
    score = "".join(nb["cells"][9]["source"])
    score = patch_score_cell(score)
    set_cell_source(nb["cells"][9], score)

    # baseline section header
    for cell in nb["cells"]:
        if cell.get("cell_type") == "markdown":
            s = "".join(cell.get("source", []))
            if s.startswith("## Baseline backtest"):
                set_cell_source(cell, spec["section"])
                break

    dst = ROOT / spec["dst"]
    dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    md = ROOT / spec["md"]
    md.write_text(
        spec["md_body"].format(dst=spec["dst"], out_stem=spec["out_stem"]),
        encoding="utf-8",
    )
    return dst


def main() -> None:
    for spec in SPECS:
        path = build_one(spec)
        print("wrote", path.name)


if __name__ == "__main__":
    main()
