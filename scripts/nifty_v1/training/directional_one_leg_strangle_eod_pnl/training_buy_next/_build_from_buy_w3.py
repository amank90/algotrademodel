"""Build next-nearest buy OOT trainers (W1-W4) from training_buy W* notebooks.

Adapts combine/target paths to 09:45-14:00 next-nearest, keeps multi-horizon
binary train + AND-gate backtest layout.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BUY = ROOT.parent / "training_buy"
OUT_DIR = ROOT
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Calendar weeks (same as buy series)
WEEK_META = {
    1: {
        "mon": "2023-08-07",
        "fri": "2023-08-11",
        "follow_mon": "2023-08-14",
        "follow_fri": "2023-08-18",
        "train_end_note": "2023-08-04",
    },
    2: {
        "mon": "2023-08-14",
        "fri": "2023-08-18",
        "follow_mon": "2023-08-21",
        "follow_fri": "2023-08-25",
        "train_end_note": "2023-08-11",
    },
    3: {
        "mon": "2023-08-21",
        "fri": "2023-08-25",
        "follow_mon": "2023-08-28",
        "follow_fri": "2023-09-01",
        "train_end_note": "2023-08-18",
    },
    4: {
        "mon": "2023-08-28",
        "fri": "2023-09-01",
        "follow_mon": "2023-09-04",
        "follow_fri": "2023-09-08",
        "train_end_note": "2023-08-25",
    },
}


def to_lines(text: str) -> list[str]:
    if text.endswith("\n"):
        return [ln + "\n" for ln in text.split("\n")[:-1]]
    parts = text.split("\n")
    return [ln + "\n" for ln in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


def adapt_source(src: str, week: int) -> str:
    meta = WEEK_META[week]
    # Paths / stems
    src = src.replace(
        "combine_data_one_leg_directional_eod_0945_1200",
        "combine_data_one_leg_directional_eod_0945_1400_next_nearest",
    )
    src = src.replace(
        "target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400",
        "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400",
    )
    src = src.replace(
        "NIFTY_COMBINED_ONE_LEG_EOD_",
        "NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_",
    )
    src = src.replace(
        "NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400_",
        "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_",
    )
    src = src.replace(
        "one_leg_buy_binary_0945_1200_",
        "one_leg_buy_next_nearest_binary_0945_1400_",
    )
    src = src.replace(
        "one_leg_buy_binary_0945_1200_andgate",
        "one_leg_buy_next_nearest_binary_0945_1400_andgate",
    )
    # time window
    src = src.replace("dt_time(12, 0)", "dt_time(14, 0)")
    src = src.replace("09:45–12:00", "09:45–14:00")
    src = src.replace("09:45-12:00", "09:45-14:00")
    src = src.replace("09:45 → 12:00", "09:45 → 14:00")
    src = src.replace("09:45 -> 12:00", "09:45 -> 14:00")
    src = src.replace("bars 09:45–12:00", "bars 09:45–14:00")
    src = src.replace("bars 09:45-12:00", "bars 09:45-14:00")

    # nearest -> next-nearest filter
    src = src.replace(
        'df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()',
        'if "is_next_nearest_expiry" in df.columns:\n'
        '        df = df.loc[df["is_next_nearest_expiry"].fillna(0).astype(int) == 1].copy()\n'
        "    else:\n"
        '        df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 0].copy()',
    )
    # Prefer next-nearest when both flags exist; simplify: always filter is_next_nearest if present
    # Fix the awkward dual filter — rewrite a cleaner block via unique string:
    # Actually the replace above might break indentation for multi-line. Check later.

    src = src.replace("NEAREST_ONLY = True", "NEXT_NEAREST_ONLY = True\nNEAREST_ONLY = False  # kept for prints; filter uses next-nearest")
    src = src.replace("nearest expiry", "next-nearest expiry")
    src = src.replace("Nearest only", "Next-nearest only")
    src = src.replace("Nearest expiry", "Next-nearest expiry")

    # titles / tags
    for w in (1, 2, 3, 4):
        src = src.replace(f"aug2023_w{w}_oot", f"next_nearest_aug2023_w{w}_oot")
        src = src.replace(f"Aug 2023 W{w}", f"Aug 2023 W{w} next-nearest")
        src = src.replace(f"OOT_AUG_W{w}_", f"OOT_AUG_W{w}_")  # noop keep

    # Fix model group if double-replaced
    src = src.replace(
        "one_leg_buy_next_nearest_binary_0945_1400_next_nearest_",
        "one_leg_buy_next_nearest_binary_0945_1400_",
    )

    # Week-specific dates: notebooks are already per-week; if cloning from w3 only,
    # remap w3 dates to target week.
    if week != 3:
        # Replace W3 date constants with target week
        src = src.replace('pd.Timestamp("2023-08-21")', f'pd.Timestamp("{meta["mon"]}")')
        src = src.replace('pd.Timestamp("2023-08-25")', f'pd.Timestamp("{meta["fri"]}")')
        src = src.replace('pd.Timestamp("2023-08-28")', f'pd.Timestamp("{meta["follow_mon"]}")')
        src = src.replace('pd.Timestamp("2023-09-01")', f'pd.Timestamp("{meta["follow_fri"]}")')
        src = src.replace("2023-08-21", meta["mon"])
        src = src.replace("2023-08-25", meta["fri"])
        src = src.replace("2023-08-28", meta["follow_mon"])
        src = src.replace("2023-09-01", meta["follow_fri"])
        src = src.replace("2023-08-18", meta["train_end_note"])
        src = src.replace("OOT_AUG_W3_", f"OOT_AUG_W{week}_")
        src = src.replace("Aug W3", f"Aug W{week}")
        src = src.replace("aug W3", f"aug W{week}")
        src = src.replace("W3 OOT", f"W{week} OOT")
        src = src.replace("calendar Aug W3", f"calendar Aug W{week}")
        # oot tag strings
        src = src.replace("oot_aug2023_w3", f"oot_aug2023_w{week}")
        src = re.sub(r"\baug2023_w3\b", f"aug2023_w{week}", src)

    # Markdown clarity
    src = src.replace(
        "Same trainer layout as `train_one_leg_eod_binary_0945_1200_aug2023_w",
        "Same trainer layout as buy one-leg binary, adapted for **next-nearest** combine `0945_1400`; base `train_one_leg_buy_binary_0945_1200_..._aug2023_w",
    )

    return src


def fix_nearest_filter(src: str) -> str:
    """Replace NEAREST filter blocks with next-nearest."""
    old = '''    if NEAREST_ONLY:
        if "is_nearest_expiry" not in df.columns:
            raise KeyError("is_nearest_expiry missing from combine")
        n0 = len(df)
        df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()
        print(f"  nearest filter: {n0:,} -> {len(df):,}")'''
    new = '''    if NEXT_NEAREST_ONLY:
        n0 = len(df)
        if "is_next_nearest_expiry" in df.columns:
            df = df.loc[df["is_next_nearest_expiry"].fillna(0).astype(int) == 1].copy()
        elif "is_nearest_expiry" in df.columns:
            # fallback: keep non-nearest rows
            df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 0].copy()
        else:
            raise KeyError("is_next_nearest_expiry / is_nearest_expiry missing from combine")
        print(f"  next-nearest filter: {n0:,} -> {len(df):,}")'''
    if old in src:
        src = src.replace(old, new)
    # also handle variants that already got partially replaced
    old2 = '''    if NEAREST_ONLY:
        if "is_nearest_expiry" not in df.columns:
            raise KeyError("is_nearest_expiry missing from combine")
        n0 = len(df)
        if "is_next_nearest_expiry" in df.columns:
        df = df.loc[df["is_next_nearest_expiry"].fillna(0).astype(int) == 1].copy()
    else:
        df = df.loc[df["is_nearest_expiry"].fillna(0).astype(int) == 0].copy()
        print(f"  nearest filter: {n0:,} -> {len(df):,}")'''
    if old2 in src:
        src = src.replace(old2, new)
    return src


def clear_outputs(nb: dict) -> None:
    for cell in nb["cells"]:
        if cell.get("cell_type") == "code":
            cell["outputs"] = []
            cell["execution_count"] = None


def build_week(week: int, src_week: int = 3) -> Path:
    src_path = BUY / f"train_one_leg_buy_binary_0945_1200_10_15_20_30m_aug2023_w{src_week}_oot.ipynb"
    # Prefer matching week source if present
    alt = BUY / f"train_one_leg_buy_binary_0945_1200_10_15_20_30m_aug2023_w{week}_oot.ipynb"
    if alt.exists():
        src_path = alt
        src_week = week

    nb = json.loads(src_path.read_text(encoding="utf-8"))
    clear_outputs(nb)
    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        # If using matching week source, don't remap dates from w3
        if src_week == week:
            adapted = adapt_source(src, week=3)  # path/time renames only; dates already correct
            # undo accidental w3 date remaps: adapt_source with week=3 doesn't remap dates
            # but still renames OOT tags via next_nearest
            # Fix: adapt_source(week=3) still does next_nearest path changes; week!=3 remaps dates.
            # When src_week==week, call with week=src_week but skip date remap.
            pass
        adapted = adapt_source_for(src, week=week, remap_dates=(src_week != week))
        adapted = fix_nearest_filter(adapted)
        cell["source"] = to_lines(adapted)

    out_name = (
        f"train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w{week}_oot.ipynb"
    )
    out = OUT_DIR / out_name
    # sanity
    full = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "combine_data_one_leg_directional_eod_0945_1400_next_nearest" in full
    assert "next_nearest" in full.lower()
    assert "dt_time(14, 0)" in full
    assert f"aug2023_w{week}" in full or f"Aug 2023 W{week}" in full
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return out


def adapt_source_for(src: str, week: int, *, remap_dates: bool) -> str:
    meta = WEEK_META[week]
    src = src.replace(
        "combine_data_one_leg_directional_eod_0945_1200",
        "combine_data_one_leg_directional_eod_0945_1400_next_nearest",
    )
    src = src.replace(
        "target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400",
        "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400",
    )
    src = src.replace(
        "NIFTY_COMBINED_ONE_LEG_EOD_",
        "NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_",
    )
    src = src.replace(
        "NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400_",
        "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_",
    )
    # model dirs — do before generic 0945_1200 replace to avoid mangling
    src = re.sub(
        r"one_leg_buy_binary_0945_1200_([0-9a-z]+)_aug2023_w(\d)_oot",
        r"one_leg_buy_next_nearest_binary_0945_1400_\1_aug2023_w\2_oot",
        src,
    )
    src = src.replace(
        "one_leg_buy_binary_0945_1200_andgate",
        "one_leg_buy_next_nearest_binary_0945_1400_andgate",
    )
    src = src.replace(
        "one_leg_buy_binary_0945_1200_",
        "one_leg_buy_next_nearest_binary_0945_1400_",
    )

    src = src.replace("dt_time(12, 0)", "dt_time(14, 0)")
    for a, b in [
        ("09:45–12:00", "09:45–14:00"),
        ("09:45-12:00", "09:45-14:00"),
        ("09:45 → 12:00", "09:45 → 14:00"),
        ("09:45 -> 12:00", "09:45 -> 14:00"),
        ("bars 09:45–12:00", "bars 09:45–14:00"),
        ("bars 09:45-12:00", "bars 09:45-14:00"),
        ("(09:45–12:00)", "(09:45–14:00)"),
        ("(09:45-12:00)", "(09:45-14:00)"),
    ]:
        src = src.replace(a, b)

    src = src.replace(
        "NEAREST_ONLY = True",
        "NEXT_NEAREST_ONLY = True\nNEAREST_ONLY = False  # filter uses next-nearest",
    )
    src = src.replace('print(f"Nearest only: {NEAREST_ONLY}")', 'print(f"Next-nearest only: {NEXT_NEAREST_ONLY}")')
    src = src.replace("nearest expiry", "next-nearest expiry")
    src = src.replace("Nearest only", "Next-nearest only")
    # Drop constant expiry flags from model features (combine book is next-nearest-only).
    src = src.replace(
        'dict.fromkeys([c for c in catalog["model_feature_cols"] if c != "is_nearest_expiry"])',
        'dict.fromkeys([c for c in catalog["model_feature_cols"] '
        'if c not in ("is_nearest_expiry", "is_next_nearest_expiry")])',
    )
    src = src.replace(
        '"nearest_only": NEAREST_ONLY,',
        '"next_nearest_only": NEXT_NEAREST_ONLY,',
    )
    src = src.replace(
        "ENTRY_CLOCK_END = dt_time(14, 0)  # uses 11:59 signal",
        "ENTRY_CLOCK_END = dt_time(14, 0)  # uses 13:59 signal",
    )

    # Rename week token in model paths / titles that still say wN from source
    # Source already has correct week if remap_dates False
    src = src.replace(
        f"train_one_leg_buy_binary_0945_1200_10_15_20_30m_aug2023_w{week}_oot",
        f"train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w{week}_oot",
    )

    # Title: inject next-nearest
    src = src.replace(
        f"# One-leg **BUY** — binary classifier (09:45–14:00) · Aug 2023 W{week} OOT",
        f"# One-leg **BUY next-nearest** — binary classifier (09:45–14:00) · Aug 2023 W{week} OOT",
    )
    src = src.replace(
        f"# One-leg **BUY** — binary classifier (09:45–12:00) · Aug 2023 W{week} OOT",
        f"# One-leg **BUY next-nearest** — binary classifier (09:45–14:00) · Aug 2023 W{week} OOT",
    )

    if remap_dates:
        # Only used if cloning from a different week notebook
        pass

    # Features note in markdown
    if "combine_data_one_leg_directional_eod_0945_1400_next_nearest" in src and "Features |" in src:
        src = src.replace(
            "| Features | `combine_data_one_leg_directional_eod_0945_1400_next_nearest` |",
            "| Features | `combine_data_one_leg_directional_eod_0945_1400_next_nearest` (next-nearest) |",
        )

    return src


# Rebuild clean adapt without the messy first adapt_source
def build_week_clean(week: int) -> Path:
    src_path = BUY / f"train_one_leg_buy_binary_0945_1200_10_15_20_30m_aug2023_w{week}_oot.ipynb"
    if not src_path.exists():
        src_path = BUY / "train_one_leg_buy_binary_0945_1200_10_15_20_30m_aug2023_w3_oot.ipynb"
        remap = True
        base_week = 3
    else:
        remap = False
        base_week = week

    nb = json.loads(src_path.read_text(encoding="utf-8"))
    clear_outputs(nb)

    for cell in nb["cells"]:
        src = "".join(cell.get("source", []))
        adapted = adapt_source_for(src, week=week, remap_dates=False)
        if remap and base_week != week:
            # date remap from W3 constants
            meta = WEEK_META[week]
            w3 = WEEK_META[3]
            # replace longer dates first
            for old, new in [
                (w3["follow_fri"], meta["follow_fri"]),
                (w3["follow_mon"], meta["follow_mon"]),
                (w3["fri"], meta["fri"]),
                (w3["mon"], meta["mon"]),
                (w3["train_end_note"], meta["train_end_note"]),
            ]:
                adapted = adapted.replace(old, new)
            adapted = adapted.replace("OOT_AUG_W3_", f"OOT_AUG_W{week}_")
            adapted = adapted.replace("Aug W3", f"Aug W{week}")
            adapted = adapted.replace("calendar Aug W3", f"calendar Aug W{week}")
            adapted = adapted.replace("oot_aug2023_w3", f"oot_aug2023_w{week}")
            adapted = re.sub(r"aug2023_w3", f"aug2023_w{week}", adapted)
            adapted = adapted.replace(f"W3 OOT", f"W{week} OOT")
        adapted = fix_nearest_filter(adapted)
        # fix print Nearest if NEXT_NEAREST set
        if "NEXT_NEAREST_ONLY" in adapted and "Nearest only:" in adapted:
            adapted = adapted.replace(
                'print(f"Nearest only: {NEAREST_ONLY}")',
                'print(f"Next-nearest only: {NEXT_NEAREST_ONLY}")',
            )
        cell["source"] = to_lines(adapted)

    out = OUT_DIR / (
        f"train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_aug2023_w{week}_oot.ipynb"
    )
    full = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "0945_1400_next_nearest" in full
    assert "dt_time(14, 0)" in full
    assert "NEXT_NEAREST_ONLY" in full
    # compile code cells
    for i, c in enumerate(nb["cells"]):
        if c["cell_type"] != "code":
            continue
        compile("".join(c["source"]), f"w{week}_cell_{i}", "exec")
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote", out.name)
    return out


if __name__ == "__main__":
    for w in (1, 2, 3, 4):
        build_week_clean(w)
    print("done ->", OUT_DIR)
