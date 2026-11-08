"""Clone buy-strangle Aug2023 W1 OOT notebook into Aug W2–W4 and Feb2026 W1–W4."""
from __future__ import annotations

import json
import re
from copy import deepcopy
from pathlib import Path

SRC = Path(__file__).resolve().parent / (
    "train_buy_strangle_binary_lean_0945_1200_15m_aug2023_w1_oot.ipynb"
)
OUT_DIR = SRC.parent

# Primary OOT Mon–Fri, following week Mon–Fri, prior Fri (= TRAIN_END)
WEEKS: list[dict] = [
    {
        "tag": "aug2023_w2",
        "label_short": "Aug 2023 W2",
        "label_md": "Aug W2",
        "month_token": "aug2023",
        "week": 2,
        "oot_mon": "2023-08-14",
        "oot_fri": "2023-08-18",
        "follow_mon": "2023-08-21",
        "follow_fri": "2023-08-25",
        "prior_fri": "2023-08-11",
        "prior_mon": "2023-08-07",
        "var_prefix": "OOT_AUG_W2",
    },
    {
        "tag": "aug2023_w3",
        "label_short": "Aug 2023 W3",
        "label_md": "Aug W3",
        "month_token": "aug2023",
        "week": 3,
        "oot_mon": "2023-08-21",
        "oot_fri": "2023-08-25",
        "follow_mon": "2023-08-28",
        "follow_fri": "2023-09-01",
        "prior_fri": "2023-08-18",
        "prior_mon": "2023-08-14",
        "var_prefix": "OOT_AUG_W3",
    },
    {
        "tag": "aug2023_w4",
        "label_short": "Aug 2023 W4",
        "label_md": "Aug W4",
        "month_token": "aug2023",
        "week": 4,
        "oot_mon": "2023-08-28",
        "oot_fri": "2023-09-01",
        "follow_mon": "2023-09-04",
        "follow_fri": "2023-09-08",
        "prior_fri": "2023-08-25",
        "prior_mon": "2023-08-21",
        "var_prefix": "OOT_AUG_W4",
    },
    {
        "tag": "feb2026_w1",
        "label_short": "Feb 2026 W1",
        "label_md": "Feb W1",
        "month_token": "feb2026",
        "week": 1,
        "oot_mon": "2026-02-02",
        "oot_fri": "2026-02-06",
        "follow_mon": "2026-02-09",
        "follow_fri": "2026-02-13",
        "prior_fri": "2026-01-30",
        "prior_mon": "2026-01-26",
        "var_prefix": "OOT_FEB_W1",
    },
    {
        "tag": "feb2026_w2",
        "label_short": "Feb 2026 W2",
        "label_md": "Feb W2",
        "month_token": "feb2026",
        "week": 2,
        "oot_mon": "2026-02-09",
        "oot_fri": "2026-02-13",
        "follow_mon": "2026-02-16",
        "follow_fri": "2026-02-20",
        "prior_fri": "2026-02-06",
        "prior_mon": "2026-02-02",
        "var_prefix": "OOT_FEB_W2",
    },
    {
        "tag": "feb2026_w3",
        "label_short": "Feb 2026 W3",
        "label_md": "Feb W3",
        "month_token": "feb2026",
        "week": 3,
        "oot_mon": "2026-02-16",
        "oot_fri": "2026-02-20",
        "follow_mon": "2026-02-23",
        "follow_fri": "2026-02-27",
        "prior_fri": "2026-02-13",
        "prior_mon": "2026-02-09",
        "var_prefix": "OOT_FEB_W3",
    },
    {
        "tag": "feb2026_w4",
        "label_short": "Feb 2026 W4",
        "label_md": "Feb W4",
        "month_token": "feb2026",
        "week": 4,
        "oot_mon": "2026-02-23",
        "oot_fri": "2026-02-27",
        "follow_mon": "2026-03-02",
        "follow_fri": "2026-03-06",
        "prior_fri": "2026-02-20",
        "prior_mon": "2026-02-16",
        "var_prefix": "OOT_FEB_W4",
    },
]


def set_source(cell: dict, text: str) -> None:
    lines = text.split("\n")
    if not lines:
        cell["source"] = []
        return
    if lines[-1] == "":
        cell["source"] = [ln + "\n" for ln in lines[:-1]]
    else:
        cell["source"] = [ln + "\n" for ln in lines[:-1]] + [lines[-1]]
        if not cell["source"][-1].endswith("\n"):
            cell["source"][-1] += "\n"


def strip_outputs(nb: dict) -> dict:
    nb = deepcopy(nb)
    for c in nb["cells"]:
        if c.get("cell_type") == "code":
            c["outputs"] = []
            c["execution_count"] = None
        c.pop("id", None)
    return nb


def model_group(tag: str) -> str:
    return f"buy_strangle_binary_lean_0945_1200_15m_{tag}_oot"


def oot_csv_stem(cal: dict) -> str:
    # e.g. oot_aug2023_w2 / oot_feb2026_w1
    return f"oot_{cal['tag']}"


def patch_intro(text: str, cal: dict) -> str:
    mg = model_group(cal["tag"])
    stem = oot_csv_stem(cal)
    text = text.replace(
        "# Buy strangle — lean binary classifiers (09:45–12:00) · Aug 2023 W1 OOT",
        f"# Buy strangle — lean binary classifiers (09:45–12:00) · {cal['label_short']} OOT",
    )
    text = text.replace("aug2023_w1_oot", f"{cal['tag']}_oot")
    text = text.replace("Aug 2023 W1", cal["label_short"])
    text = text.replace("Aug W1", cal["label_md"])
    text = text.replace("oot_aug2023_w1", stem)

    # Rebuild split tables if present
    text = re.sub(
        r"\| Train \|[^\n]+\n",
        f"| Train | `TRAIN_START` → `TRAIN_END` ({cal['prior_fri']}) | Yes |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| OOT [^\|]+ \|[^\n]+\n",
        f"| OOT {cal['label_md']} | {cal['oot_mon']} → {cal['oot_fri']} | **Held out** |\n",
        text,
        count=1,
    )
    text = re.sub(
        r"\| OOT following week \|[^\n]+\n",
        f"| OOT following week | {cal['follow_mon']} → {cal['follow_fri']} | **Held out** |\n",
        text,
        count=1,
    )
    # 2h note
    text = text.replace("OOT Aug W1 has", f"OOT {cal['label_md']} has")
    text = text.replace("that week’s 2h max", "that week’s 2h max")
    _ = mg  # silence; group set via replace above
    return text


def patch_config(text: str, cal: dict) -> str:
    mg = model_group(cal["tag"])
    vp = cal["var_prefix"]  # e.g. OOT_AUG_W2 or OOT_FEB_W1

    text = text.replace(
        'MODEL_GROUP = "buy_strangle_binary_lean_0945_1200_15m_aug2023_w1_oot"',
        f'MODEL_GROUP = "{mg}"',
    )
    text = text.replace("aug2023_w1_oot", f"{cal['tag']}_oot")

    # Replace date block wholesale (W1 uses OOT_AUG_W1_*)
    old_block = """OOT_AUG_W1_MON = pd.Timestamp("2023-08-07")
OOT_AUG_W1_FRI = pd.Timestamp("2023-08-11")
OOT_FOLLOW_MON = pd.Timestamp("2023-08-14")
OOT_FOLLOW_FRI = pd.Timestamp("2023-08-18")
OOT_W1_MON, OOT_W1_FRI = OOT_AUG_W1_MON, OOT_AUG_W1_FRI
OOT_W2_MON, OOT_W2_FRI = OOT_FOLLOW_MON, OOT_FOLLOW_FRI
TRAIN_END = OOT_AUG_W1_MON - pd.Timedelta(days=3)  # 2023-08-04
TRAIN_START = TRAIN_END - pd.DateOffset(months=6)
"""
    new_block = f"""# Primary OOT = {cal['label_short']}. Prior week (ending TRAIN_END) stays in TRAIN.
{vp}_MON = pd.Timestamp("{cal['oot_mon']}")
{vp}_FRI = pd.Timestamp("{cal['oot_fri']}")
OOT_FOLLOW_MON = pd.Timestamp("{cal['follow_mon']}")  # week after primary OOT
OOT_FOLLOW_FRI = pd.Timestamp("{cal['follow_fri']}")
OOT_W1_MON, OOT_W1_FRI = {vp}_MON, {vp}_FRI  # primary OOT aliases
OOT_W2_MON, OOT_W2_FRI = OOT_FOLLOW_MON, OOT_FOLLOW_FRI  # following week
TRAIN_END = {vp}_MON - pd.Timedelta(days=3)  # {cal['prior_fri']} (prior week IN train)
TRAIN_START = TRAIN_END - pd.DateOffset(months=6)
"""
    if old_block not in text:
        raise SystemExit(f"{cal['tag']}: date block not found in config")
    text = text.replace(old_block, new_block, 1)

    # Comment about Aug W1 in POS_THRESHOLD
    text = text.replace(
        "OOT Aug W1 often has 0 rows > 0.2 → AUC NaN (single class)",
        f"OOT {cal['label_md']} may have 0 rows > 0.2 → AUC NaN (single class)",
    )

    # Print lines
    text = text.replace(
        'print(f"OOT W1: {OOT_W1_MON.date()} -> {OOT_W1_FRI.date()} | W2: {OOT_W2_MON.date()} -> {OOT_W2_FRI.date()}")\n',
        f'print(f"OOT {cal["label_md"]} (primary): {{{vp}_MON.date()}} -> {{{vp}_FRI.date()}}")\n'
        'print(f"OOT following week: {OOT_FOLLOW_MON.date()} -> {OOT_FOLLOW_FRI.date()}")\n'
        'print("Note: week ending TRAIN_END is IN train, not OOT")\n',
    )
    return text


def patch_generic(text: str, cal: dict) -> str:
    stem = oot_csv_stem(cal)
    text = text.replace("aug2023_w1_oot", f"{cal['tag']}_oot")
    text = text.replace("Aug 2023 W1", cal["label_short"])
    text = text.replace("Aug W1", cal["label_md"])
    text = text.replace("oot_aug2023_w1", stem)
    # meta keys
    text = text.replace('"oot_aug2023_w1"', f'"{stem}"')
    text = text.replace("oot_aug2023_w1:", f"{stem}:")
    return text


def patch_splits_markdown(text: str, cal: dict) -> str:
    text = patch_generic(text, cal)
    if "Within `TRAIN_START`" in text:
        # leave structure; dates come from config
        pass
    return text


def main() -> None:
    if not SRC.exists():
        raise SystemExit(f"missing source: {SRC}")
    base = strip_outputs(json.loads(SRC.read_text(encoding="utf-8")))

    for cal in WEEKS:
        nb = deepcopy(base)
        for i, c in enumerate(nb["cells"]):
            src = "".join(c.get("source", []))
            if i == 0:
                src = patch_intro(src, cal)
            elif "MODEL_GROUP" in src and "OOT_AUG_W1_MON" in src:
                src = patch_config(src, cal)
            else:
                src = patch_generic(src, cal)
            set_source(c, src)

        cfg = "".join(nb["cells"][3]["source"])
        for key in ("oot_mon", "oot_fri", "follow_mon", "follow_fri"):
            if cal[key] not in cfg:
                raise SystemExit(f"{cal['tag']}: config missing {cal[key]}")
        mg = model_group(cal["tag"])
        if mg not in cfg:
            raise SystemExit(f"{cal['tag']}: MODEL_GROUP missing {mg}")
        if cal["var_prefix"] + "_MON" not in cfg:
            raise SystemExit(f"{cal['tag']}: missing {cal['var_prefix']}_MON")

        out = OUT_DIR / f"train_buy_strangle_binary_lean_0945_1200_15m_{cal['tag']}_oot.ipynb"
        out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
        print("wrote", out.name)
        print(
            f"  OOT {cal['oot_mon']}->{cal['oot_fri']} | "
            f"follow {cal['follow_mon']}->{cal['follow_fri']} | "
            f"train_end {cal['prior_fri']}"
        )


if __name__ == "__main__":
    main()
