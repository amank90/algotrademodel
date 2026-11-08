"""Clone morning lean Aug2023 W1 OOT notebook into training_second_entry for 10:30-13:30 + strangle_pnl."""
from __future__ import annotations

import json
from pathlib import Path

SRC = (
    Path(__file__).resolve().parent.parent
    / "training_new"
    / "train_strangle_eod_binary_lean_0945_1015_15m_aug2023_w1_oot.ipynb"
)
DST_DIR = Path(__file__).resolve().parent
DST = DST_DIR / "train_strangle_eod_binary_lean_1030_1330_15m_aug2023_w1_oot.ipynb"

REPLACEMENTS: list[tuple[str, str]] = [
    # paths / names
    (
        "combine_data_strangle_eod_explainable_0945_1015_lean_15m",
        "combine_data_strangle_eod_explainable_1030_1330_lean_15m",
    ),
    (
        "target_variable_strangle_pnl_eod_maxloss",
        "target_variable_strangle_pnl",
    ),
    (
        "strangle_eod_binary_lean_0945_1015_15m_aug2023_w1_oot",
        "strangle_eod_binary_lean_1030_1330_15m_aug2023_w1_oot",
    ),
    (
        'TARGET_RETURN = "eod_return_pct"',
        'TARGET_RETURN = "profit_pct"',
    ),
    (
        "POS_THRESHOLD = 0.2  # eod_return_pct > this => positive label",
        "POS_THRESHOLD = 0.0  # profit_pct > this => positive label (premium % PnL)",
    ),
    (
        'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
        'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
    ),
    # window / copy
    ("09:45–10:15", "10:30–13:30"),
    ("09:45-10:15", "10:30-13:30"),
    ("09:45 → 10:15", "10:30 → 13:30"),
    ("bars 09:45–10:15", "bars 10:30–13:30"),
    ("(09:45–10:15)", "(10:30–13:30)"),
    (
        "`eod_return_pct` from `target_variable_strangle_pnl_eod_maxloss`",
        "`profit_pct` from `target_variable_strangle_pnl`",
    ),
    (
        "`y = 1` if `eod_return_pct > POS_THRESHOLD`, else `0`",
        "`y = 1` if `profit_pct > POS_THRESHOLD`, else `0`",
    ),
    # entry sim clocks (lag-1): feature bar t fills at t+1
    ('ENTRY_CLOCK_START = dt_time(9, 46)', 'ENTRY_CLOCK_START = dt_time(10, 31)'),
    ('ENTRY_CLOCK_END = dt_time(10, 16)  # uses signal from 10:15', 'ENTRY_CLOCK_END = dt_time(13, 1)  # uses signal from 13:00'),
    ("features window ends 10:15 ⇒ last signal bar is 10:15 for a 10:16 entry", "features window ends 13:30 ⇒ last signal bar is 13:30 for a 13:31 entry"),
    ("enter at **09:47** only if wing clears thr at **09:45** and **09:46**", "enter at **10:32** only if wing clears thr at **10:30** and **10:31**"),
    ("ENTRY_CLOCK_START_2BAR = dt_time(9, 47)  # earliest clock that has signals 09:45 + 09:46", "ENTRY_CLOCK_START_2BAR = dt_time(10, 32)  # earliest clock that has signals 10:30 + 10:31"),
    ("09:46", "10:31"),
    ("09:45", "10:30"),
    ("10:15", "13:00"),
    ("10:16", "13:01"),
    ("Binary P(eod_return>0.1)", "Binary P(profit_pct>0)"),
    ("eod_return_pct", "profit_pct"),
    ("eod_return", "profit_pct"),
]


INTRO_MD = """# Strangle second-entry — lean binary classifier (10:30–13:30) · Aug 2023 W1 OOT

Fork of `training_new/train_strangle_eod_binary_lean_0945_1015_15m_aug2023_w1_oot.ipynb` for the **afternoon** lean combine + premium-PnL target.

| Item | Choice |
|------|--------|
| Features | `combine_data_strangle_eod_explainable_1030_1330_lean_15m` |
| Target | `profit_pct` from `target_variable_strangle_pnl` |
| Label | `y = 1` if `profit_pct > POS_THRESHOLD` (default 0), else `0` |
| Universe | **nearest expiry only** · wings 0–10 · bars 10:30–13:30 |
| Train | months ending **2023-08-04** (prior week in train), fit/val by day |
| Primary OOT | **Aug W1** 2023-08-07 → 2023-08-11 (`oot_aug2023_w1`) |
| Secondary OOT | 2023-08-14 → 2023-08-18 (following week) |
| Model | LightGBM `objective=binary` · AUC early-stop |
| Sample weights | Recency decay, **floor 0.35** |

### Calendar naming (important)

| Name | Dates | In train? |
|------|-------|-----------|
| Prior week (before OOT) | 2023-07-31 → 2023-08-04 | **Yes — inside training** |
| `oot_aug2023_w1` (primary) | 2023-08-07 → 2023-08-11 | **No — held out** |
| Following week OOT | 2023-08-14 → 2023-08-18 | **No — held out** |

Outputs under `data/models/v1/nifty/strangle_eod_binary_lean_1030_1330_15m_aug2023_w1_oot/{run_tag}/`.

**Note:** `target_variable_strangle_pnl` currently covers ~09:40–12:59 and years 2023+. Join is inner on `(Datetime, pe_strike, ce_strike, ExpiryDate)`. Rebuild the 10:30–13:30 combine if feature files stop early (e.g. at 10:59).
"""


def transform_text(s: str) -> str:
    for old, new in REPLACEMENTS:
        s = s.replace(old, new)
    return s


def clear_outputs(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None
    return nb


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    nb = clear_outputs(nb)

    # replace intro markdown
    if nb["cells"] and nb["cells"][0].get("cell_type") == "markdown":
        nb["cells"][0]["source"] = [ln + "\n" for ln in INTRO_MD.strip("\n").split("\n")]

    for cell in nb.get("cells", []):
        src_lines = cell.get("source", [])
        if isinstance(src_lines, str):
            cell["source"] = transform_text(src_lines)
        else:
            cell["source"] = [transform_text(line) for line in src_lines]

    DST.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    text = DST.read_text(encoding="utf-8")
    assert "combine_data_strangle_eod_explainable_1030_1330_lean_15m" in text
    assert "target_variable_strangle_pnl" in text
    assert "target_variable_strangle_pnl_eod_maxloss" not in text
    nb2 = json.loads(text)
    joined = "".join(
        "".join(c.get("source", [])) if isinstance(c.get("source"), list) else c.get("source", "")
        for c in nb2["cells"]
    )
    assert 'TARGET_RETURN = "profit_pct"' in joined
    assert "NIFTY_TARGET_STRANGLE_{year}_Q{quarter}" in joined
    assert "strangle_eod_binary_lean_1030_1330_15m_aug2023_w1_oot" in joined
    assert "eod_return" not in joined
    assert "target_variable_strangle_pnl_eod_maxloss" not in joined
    print("wrote", DST)
    print("chars", len(text))


if __name__ == "__main__":
    main()
