"""
Create training_recovery/ notebooks from training_new templates.

12 OOT weeks, same as training_new, but:
  - Features: combine_data_strangle_eod_explainable_1000_1400_lean_recovery (*_5m)
  - Target:   target_variable_strangle_pnl_eod_maxloss (*_1m)
  - Join on entry_datetime + strikes + expiry (target Datetime = entry time)
"""
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC_DIR = ROOT / "training_new"
DST_DIR = ROOT / "training_recovery"

# (src_stem_suffix, dst_stem_suffix) — shared oot tag after lean_..._
OOT_TAGS = [
    "feb2026_w1_oot",
    "feb2026_w2_oot",
    "feb2026_w3_oot",
    "feb2026_w4_oot",
    "mar2026_w1_oot",
    "mar2026_w2_oot",
    "mar2026_w3_oot",
    "mar2026_w4_oot",
    "jul2024_w1_oot",
    "jul2024_w2_oot",
    "jul2024_w3_oot",
    "jul2024_w4_oot",
]

SRC_PREFIX = "train_strangle_eod_binary_lean_0945_1015_15m_"
DST_PREFIX = "train_strangle_eod_binary_lean_1000_1400_recovery_"
OLD_MODEL = "strangle_eod_binary_lean_0945_1015_15m_"
NEW_MODEL = "strangle_eod_binary_lean_1000_1400_recovery_"

OLD_COMBINE = "combine_data_strangle_eod_explainable_0945_1015_lean_15m"
NEW_COMBINE = "combine_data_strangle_eod_explainable_1000_1400_lean_recovery"

OLD_TITLE_WIN = "09:45–10:15"
NEW_TITLE_WIN = "10:00–14:00 recovery"


def clear_outputs(nb: dict) -> None:
    for cell in nb.get("cells", []):
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def src_join(cell_src: str) -> str:
    return "".join(cell_src) if isinstance(cell_src, list) else cell_src


def set_src(cell: dict, text: str) -> None:
    cell["source"] = [ln + "\n" for ln in text.split("\n")]
    # keep final newline style consistent with ipynb (last line often has \n)
    if cell["source"] and not text.endswith("\n"):
        # split drops trailing empty; restore single trailing newline on last piece
        pass
    # Prefer exact line list with newlines
    lines = text.splitlines(keepends=True)
    if not lines:
        cell["source"] = []
        return
    if not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_notebook(nb: dict, oot_tag: str) -> None:
    clear_outputs(nb)
    model_group = NEW_MODEL + oot_tag

    for cell in nb["cells"]:
        text = src_join(cell.get("source", []))

        # Global renames
        text = text.replace(OLD_COMBINE, NEW_COMBINE)
        text = text.replace(OLD_MODEL, NEW_MODEL)
        text = text.replace(
            "lean binary classifier (09:45–10:15)",
            "lean recovery binary classifier (10:00–14:00)",
        )
        text = text.replace(
            "lean binary classifier (09:45-10:15)",
            "lean recovery binary classifier (10:00-14:00)",
        )
        text = text.replace("`combine_data_strangle_eod_explainable_0945_1015_lean_15m`", f"`{NEW_COMBINE}`")
        text = text.replace(
            "| Features | `combine_data_strangle_eod_explainable_0945_1015_lean_15m` |",
            f"| Features | `{NEW_COMBINE}` (*_5m*, entry-locked strikes) |",
        )
        # Target labeling in markdown
        if "target_variable_strangle_pnl_eod_maxloss" in text and "| Label |" in text:
            text = re.sub(
                r"\| Label \|.*?\|",
                "| Label | `eod_return_pct > 0` from `target_variable_strangle_pnl_eod_maxloss` (*_1m*), joined on **entry** |",
                text,
                count=1,
            )

        # Config paths / intervals / join
        if "COMBINE_DIR = NIFTY_DIR" in text:
            text = text.replace(
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss"',
                'TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss"  # *_1m files',
            )
            text = text.replace(
                "SAVE_INTERVAL_MIN = 1\nJOIN_KEYS = [\"Datetime\", \"pe_strike\", \"ce_strike\", \"ExpiryDate\"]",
                "COMBINE_INTERVAL_MIN = 5  # recovery lean emit\n"
                "TARGET_INTERVAL_MIN = 1   # EOD maxloss target\n"
                "# Feature row id (recovery bar). Target joins on entry_datetime (= target Datetime).\n"
                "JOIN_KEYS = [\"Datetime\", \"entry_datetime\", \"pe_strike\", \"ce_strike\", \"ExpiryDate\"]\n"
                "TARGET_JOIN_KEYS = [\"entry_datetime\", \"pe_strike\", \"ce_strike\", \"ExpiryDate\"]",
            )
            # Some notebooks may have slightly different spacing
            if "COMBINE_INTERVAL_MIN" not in text and "SAVE_INTERVAL_MIN = 1" in text:
                text = text.replace(
                    "SAVE_INTERVAL_MIN = 1",
                    "COMBINE_INTERVAL_MIN = 5  # recovery lean emit\n"
                    "TARGET_INTERVAL_MIN = 1   # EOD maxloss target",
                )
            if 'JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]' in text and "TARGET_JOIN_KEYS" not in text:
                text = text.replace(
                    'JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]',
                    'JOIN_KEYS = ["Datetime", "entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"]\n'
                    'TARGET_JOIN_KEYS = ["entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"]',
                )
            text = text.replace(
                f'MODEL_GROUP = "{OLD_MODEL}{oot_tag}"',
                f'MODEL_GROUP = "{model_group}"',
            )
            # After global replace MODEL_GROUP may already be new
            if f'MODEL_GROUP = "{model_group}"' not in text:
                text = re.sub(
                    r'MODEL_GROUP = "strangle_eod_binary_lean_[^"]+"',
                    f'MODEL_GROUP = "{model_group}"',
                    text,
                )

        # Load helpers
        if "def combine_path" in text and "def load_joined" in text:
            text = text.replace(
                'return COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
                'return COMBINE_DIR / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{COMBINE_INTERVAL_MIN}m.parquet"',
            )
            text = text.replace(
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"',
                'return TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{TARGET_INTERVAL_MIN}m.parquet"',
            )
            # Replace merge block inside load_joined
            old_merge = (
                "        keep_t = JOIN_KEYS + [TARGET_RETURN]\n"
                "        tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep=\"last\")\n"
                "        if TARGET_RETURN in feat.columns:\n"
                "            feat = feat.drop(columns=[TARGET_RETURN])\n"
                "        m = feat.merge(tgt, on=JOIN_KEYS, how=\"inner\")\n"
            )
            new_merge = (
                "        # Target Datetime is the trade entry time; recovery features carry entry_datetime.\n"
                "        tgt = tgt.rename(columns={\"Datetime\": \"entry_datetime\"})\n"
                "        keep_t = TARGET_JOIN_KEYS + [TARGET_RETURN]\n"
                "        tgt = tgt[keep_t].drop_duplicates(TARGET_JOIN_KEYS, keep=\"last\")\n"
                "        if TARGET_RETURN in feat.columns:\n"
                "            feat = feat.drop(columns=[TARGET_RETURN])\n"
                "        if \"entry_datetime\" not in feat.columns:\n"
                "            raise KeyError(\"recovery combine missing entry_datetime - rebuild lean recovery features\")\n"
                "        feat[\"entry_datetime\"] = pd.to_datetime(feat[\"entry_datetime\"])\n"
                "        m = feat.merge(tgt, on=TARGET_JOIN_KEYS, how=\"inner\")\n"
            )
            if old_merge in text:
                text = text.replace(old_merge, new_merge)
            else:
                # softer fallback
                text = text.replace(
                    "m = feat.merge(tgt, on=JOIN_KEYS, how=\"inner\")",
                    "tgt = tgt.rename(columns={\"Datetime\": \"entry_datetime\"})\n"
                    "        keep_t = TARGET_JOIN_KEYS + [TARGET_RETURN]\n"
                    "        tgt = tgt[[c for c in keep_t if c in tgt.columns]].drop_duplicates(TARGET_JOIN_KEYS, keep=\"last\")\n"
                    "        feat[\"entry_datetime\"] = pd.to_datetime(feat[\"entry_datetime\"])\n"
                    "        m = feat.merge(tgt, on=TARGET_JOIN_KEYS, how=\"inner\")",
                )

        # keep_score should retain entry_datetime (already in JOIN_KEYS after patch)
        if "keep_score = JOIN_KEYS +" in text and "entry_datetime" not in text.split("keep_score = JOIN_KEYS +")[1][:200]:
            pass  # JOIN_KEYS already includes entry_datetime

        # Notes / goals mentioning 09:45 entry window for features
        text = text.replace(
            "Default trade entry can stay 09:45",
            "Recovery monitor is 10:00–14:00 on entry-locked strikes",
        )
        text = text.replace(
            "this file supports early recovery / size scoring through 10:15",
            "label is still full-day EOD return for the entry trade",
        )

        set_src(cell, text)


def main() -> None:
    if not SRC_DIR.is_dir():
        raise SystemExit(f"missing {SRC_DIR}")
    DST_DIR.mkdir(parents=True, exist_ok=True)

    written = []
    for tag in OOT_TAGS:
        src = SRC_DIR / f"{SRC_PREFIX}{tag}.ipynb"
        dst = DST_DIR / f"{DST_PREFIX}{tag}.ipynb"
        if not src.exists():
            raise SystemExit(f"missing source {src.name}")
        nb = json.loads(src.read_text(encoding="utf-8"))
        patch_notebook(nb, tag)
        dst.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        written.append(dst.name)
        print("wrote", dst.name)

    # tiny README
    readme = DST_DIR / "README.md"
    readme.write_text(
        "\n".join(
            [
                "# training_recovery",
                "",
                "LightGBM binary trainers for the **10:00–14:00 lean recovery** feature set.",
                "",
                "- Features: `data/features/v1/nifty/combine_data_strangle_eod_explainable_1000_1400_lean_recovery/` (`*_5m.parquet`)",
                "- Target: `data/features/v1/nifty/target_variable_strangle_pnl_eod_maxloss/` (`*_1m.parquet`)",
                "- Join: `entry_datetime` + `pe_strike` + `ce_strike` + `ExpiryDate` (target `Datetime` = entry time)",
                "- Label: `eod_return_pct > 0`",
                "",
                "Same 12 OOT weeks as `training_new/` (Feb/Mar 2026 W1–W4, Jul 2024 W1–W4).",
                "",
            ]
        ),
        encoding="utf-8",
    )
    print("wrote README.md")
    print(f"Done: {len(written)} notebooks -> {DST_DIR}")


if __name__ == "__main__":
    main()
