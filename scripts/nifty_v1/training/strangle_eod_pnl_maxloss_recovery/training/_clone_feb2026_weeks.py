"""Clone W2 binary OOT notebook into Feb 2026 W1 / W3 / W4 variants."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

SRC = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1"
    r"\training\strangle_eod_pnl_maxloss_recovery\training"
    r"\train_strangle_eod_binary_lean_0945_1015_feb2026_w2_oot.ipynb"
)
OUT_DIR = SRC.parent

WEEKS = {
    1: {
        "oot_mon": "2026-02-02",
        "oot_fri": "2026-02-06",
        "follow_mon": "2026-02-09",
        "follow_fri": "2026-02-13",
        "prior_mon": "2026-01-26",
        "prior_fri": "2026-01-30",
    },
    3: {
        "oot_mon": "2026-02-16",
        "oot_fri": "2026-02-20",
        "follow_mon": "2026-02-23",
        "follow_fri": "2026-02-27",
        "prior_mon": "2026-02-09",
        "prior_fri": "2026-02-13",
    },
    4: {
        "oot_mon": "2026-02-23",
        "oot_fri": "2026-02-27",
        "follow_mon": "2026-03-02",
        "follow_fri": "2026-03-06",
        "prior_mon": "2026-02-16",
        "prior_fri": "2026-02-20",
    },
}


def set_source(cell: dict, text: str) -> None:
    lines = text.split("\n")
    if lines and lines[-1] == "":
        cell["source"] = [ln + "\n" for ln in lines[:-1]]
    else:
        cell["source"] = [ln + "\n" for ln in lines[:-1]] + [lines[-1] + "\n"]


def strip_outputs(nb: dict) -> dict:
    nb = deepcopy(nb)
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
        c.pop("id", None)
    return nb


def rename_week_tokens(text: str, week: int) -> str:
    """Rename w2 identifiers to w{week}; do not touch calendar dates here."""
    reps = [
        ("strangle_eod_binary_lean_0945_1015_feb2026_w2_oot", f"strangle_eod_binary_lean_0945_1015_feb2026_w{week}_oot"),
        ("feb2026_w2_oot", f"feb2026_w{week}_oot"),
        ("Feb 2026 W2 OOT", f"Feb 2026 W{week} OOT"),
        ("Feb W2", f"Feb W{week}"),
        ("oot_feb_w2", f"oot_feb_w{week}"),
        ("OOT_FEB_W2", f"OOT_FEB_W{week}"),
        ("lift_oot_feb_w2", f"lift_oot_feb_w{week}"),
        ("threshold_sweep_oot_feb_w2", f"threshold_sweep_oot_feb_w{week}"),
        ("oot_feb_w2_entry_lag1_thr040", f"oot_feb_w{week}_entry_lag1_thr040"),
    ]
    for a, b in reps:
        text = text.replace(a, b)
    return text


def patch_intro(text: str, week: int, cal: dict) -> str:
    text = rename_week_tokens(text, week)
    text = re.sub(
        r"\| Train \|[^\n]+\n",
        f"| Train | 3 months ending **{cal['prior_fri']}** (prior week in train), chronological 70/30 fit/val by day |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| Primary OOT \|[^\n]+\n",
        f"| Primary OOT | **Feb W{week}** {cal['oot_mon']} → {cal['oot_fri']} (`oot_feb_w{week}`) |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| Secondary OOT \|[^\n]+\n",
        f"| Secondary OOT | {cal['follow_mon']} → {cal['follow_fri']} (following week) |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| Prior week \(before OOT\) \|[^\n]+\n",
        f"| Prior week (before OOT) | {cal['prior_mon']} → {cal['prior_fri']} | **Yes — inside training** |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| `oot_feb_w\d+` \(primary\) \|[^\n]+\n",
        f"| `oot_feb_w{week}` (primary) | {cal['oot_mon']} → {cal['oot_fri']} | **No — held out** |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| Following week OOT \|[^\n]+\n",
        f"| Following week OOT | {cal['follow_mon']} → {cal['follow_fri']} | **No — held out** |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"For evaluating \*\*week \d+\*\*[^\n]+\n",
        f"For evaluating **week {week}**, the prior week is **training**, not OOT.\n",
        text,
        count=1,
    )
    return text


def patch_config(text: str, week: int, cal: dict) -> str:
    text = rename_week_tokens(text, week)
    # Force date assignments
    text = re.sub(
        rf'OOT_FEB_W{week}_MON = pd\.Timestamp\("[^"]+"\)',
        f'OOT_FEB_W{week}_MON = pd.Timestamp("{cal["oot_mon"]}")',
        text,
    )
    text = re.sub(
        rf'OOT_FEB_W{week}_FRI = pd\.Timestamp\("[^"]+"\)',
        f'OOT_FEB_W{week}_FRI = pd.Timestamp("{cal["oot_fri"]}")',
        text,
    )
    text = re.sub(
        r'OOT_FOLLOW_MON = pd\.Timestamp\("[^"]+"\)[^\n]*',
        f'OOT_FOLLOW_MON = pd.Timestamp("{cal["follow_mon"]}")  # week after primary OOT',
        text,
    )
    text = re.sub(
        r'OOT_FOLLOW_FRI = pd\.Timestamp\("[^"]+"\)',
        f'OOT_FOLLOW_FRI = pd.Timestamp("{cal["follow_fri"]}")',
        text,
    )
    # TRAIN_END comment
    text = re.sub(
        rf"TRAIN_END = OOT_FEB_W{week}_MON - pd\.Timedelta\(days=3\)[^\n]*",
        f'TRAIN_END = OOT_FEB_W{week}_MON - pd.Timedelta(days=3)  # {cal["prior_fri"]} (prior week IN train)',
        text,
    )
    return text


def patch_summary(text: str, week: int, cal: dict) -> str:
    text = rename_week_tokens(text, week)
    text = re.sub(
        r"1\. \*\*`oot_feb_w\d+`\*\* = [^\n]+\n",
        f"1. **`oot_feb_w{week}`** = {cal['oot_mon']}→{cal['oot_fri']} only. "
        f"Prior week (→{cal['prior_fri']}) is **in train**, not OOT.\n",
        text,
        count=1,
    )
    return text


def main() -> None:
    base = strip_outputs(json.loads(SRC.read_text(encoding="utf-8")))

    for week, cal in WEEKS.items():
        nb = deepcopy(base)
        for i, c in enumerate(nb["cells"]):
            src = "".join(c.get("source", []))
            if i == 0:
                src = patch_intro(src, week, cal)
            elif i == 3:
                src = patch_config(src, week, cal)
            elif "## Summary checklist" in src:
                src = patch_summary(src, week, cal)
            else:
                src = rename_week_tokens(src, week)
            set_source(c, src)

        # Sanity on config
        cfg = "".join(nb["cells"][3]["source"])
        for key in ("oot_mon", "oot_fri", "follow_mon", "follow_fri"):
            if cal[key] not in cfg:
                raise SystemExit(f"W{week} config missing {cal[key]}")
        if f"OOT_FEB_W{week}_MON" not in cfg:
            raise SystemExit(f"W{week} missing OOT_FEB_W{week}_MON")

        out = OUT_DIR / f"train_strangle_eod_binary_lean_0945_1015_feb2026_w{week}_oot.ipynb"
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out.name)
        print(
            f"  OOT {cal['oot_mon']}->{cal['oot_fri']} | "
            f"follow {cal['follow_mon']}->{cal['follow_fri']} | "
            f"train_end {cal['prior_fri']}"
        )


if __name__ == "__main__":
    main()
