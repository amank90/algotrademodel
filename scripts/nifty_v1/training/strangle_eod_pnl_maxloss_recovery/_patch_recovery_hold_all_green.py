"""
Fix recovery_new OOT exit: all-green paths (no MTM<0 bars after train filter)
should return eod_return_pct as hold_all_green, not no_recovery_path.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"

KEEP_ALL = '''raw = add_mtm_return_pct(raw)
raw_mtm_all = raw.copy()  # full path incl. green bars (for OOT exit lookup)
n_before = len(raw)
'''

OLD_KEEP = '''raw = add_mtm_return_pct(raw)
n_before = len(raw)
'''

OLD_EMPTY = '''    if path.empty:
        rows.append(
            {
                **base,
                "entry_datetime": entry_dt.strftime("%Y-%m-%d %H:%M"),
                "exit_clock": None,
                "exit_reason": "no_recovery_path",
                "stop_pred_p_pos": np.nan,
                "return_pct": np.nan,
                "held_to_eod": False,
                "n_monitor_bars": 0,
            }
        )
        continue
'''

NEW_EMPTY = '''    if path.empty:
        # scored_oot1 may be empty when REQUIRE_NEGATIVE_MTM_TO_CUT dropped all
        # green bars. If the full path exists and never went underwater, hold EOD.
        full = None
        if "raw_mtm_all" in globals():
            full = raw_mtm_all.loc[
                (pd.to_datetime(raw_mtm_all["TradeDate"]).dt.normalize() == day)
                & (pd.to_datetime(raw_mtm_all["entry_datetime"]) == entry_dt)
                & (raw_mtm_all["pe_strike"] == pe)
                & (raw_mtm_all["ce_strike"] == ce)
                & (pd.to_datetime(raw_mtm_all["ExpiryDate"]).dt.normalize() == exp)
            ].sort_values("Datetime")
            if full.empty:
                full = raw_mtm_all.loc[
                    (pd.to_datetime(raw_mtm_all["TradeDate"]).dt.normalize() == day)
                    & (pd.to_datetime(raw_mtm_all["entry_datetime"]) == entry_dt)
                    & (raw_mtm_all["wing_k"] == wing)
                ].sort_values("Datetime")
                if not full.empty:
                    full = full.loc[full["ExpiryDate"] == full["ExpiryDate"].min()].copy()
        if full is not None and not full.empty:
            eod_ret = float(pd.to_numeric(full[TARGET_RETURN], errors="coerce").iloc[0])
            mtm_min = float(pd.to_numeric(full["mtm_return_pct"], errors="coerce").min())
            # never underwater (or only flat/green) -> report EOD, usually positive
            rows.append(
                {
                    **base,
                    "entry_datetime": entry_dt.strftime("%Y-%m-%d %H:%M"),
                    "exit_clock": "EOD",
                    "exit_reason": "hold_all_green",
                    "stop_pred_p_pos": np.nan,
                    "return_pct": eod_ret,
                    "held_to_eod": True,
                    "n_monitor_bars": int(len(full)),
                    "path_wing_k": int(full["wing_k"].iloc[0]),
                    "path_eod_return_pct": eod_ret,
                    "mtm_min": mtm_min,
                }
            )
            continue
        rows.append(
            {
                **base,
                "entry_datetime": entry_dt.strftime("%Y-%m-%d %H:%M"),
                "exit_clock": None,
                "exit_reason": "no_recovery_path",
                "stop_pred_p_pos": np.nan,
                "return_pct": np.nan,
                "held_to_eod": False,
                "n_monitor_bars": 0,
            }
        )
        continue
'''


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_load(text: str) -> str:
    if "add_mtm_return_pct" not in text:
        return text
    if "raw_mtm_all" in text:
        return text
    if OLD_KEEP in text:
        return text.replace(OLD_KEEP, KEEP_ALL)
    # softer
    text = text.replace(
        "raw = add_mtm_return_pct(raw)\nn_before = len(raw)",
        "raw = add_mtm_return_pct(raw)\n"
        "raw_mtm_all = raw.copy()  # full path incl. green bars (for OOT exit lookup)\n"
        "n_before = len(raw)",
    )
    return text


def patch_exit(text: str) -> str:
    if "recovery_exit_log" not in text:
        return text
    if "hold_all_green" in text:
        return text
    if OLD_EMPTY in text:
        text = text.replace(OLD_EMPTY, NEW_EMPTY)
    else:
        # regex fallback
        pat = re.compile(
            r"    if path\.empty:\n"
            r"        rows\.append\(\n"
            r"            \{\n"
            r"                \*\*base,\n"
            r'                "entry_datetime": entry_dt\.strftime\("%Y-%m-%d %H:%M"\),\n'
            r'                "exit_clock": None,\n'
            r'                "exit_reason": "no_recovery_path",\n'
            r'                "stop_pred_p_pos": np\.nan,\n'
            r'                "return_pct": np\.nan,\n'
            r'                "held_to_eod": False,\n'
            r'                "n_monitor_bars": 0,\n'
            r"            \}\n"
            r"        \)\n"
            r"        continue\n",
        )
        text2, n = pat.subn(NEW_EMPTY, text, count=1)
        if not n:
            raise RuntimeError("could not patch no_recovery_path block")
        text = text2

    # summary counts include hold_all_green as held
    text = text.replace(
        'held = taken.loc[taken["exit_reason"] == "hold_to_eod"]',
        'held = taken.loc[taken["exit_reason"].isin(["hold_to_eod", "hold_all_green"])]',
    )
    return text


def patch_md(text: str) -> str:
    if "OOT recovery" not in text and "hold_all_green" not in text and "no_recovery" not in text:
        if "Cut / stop" in text or "REQUIRE_NEGATIVE_MTM" in text:
            if "hold_all_green" not in text:
                text = text.replace(
                    "6. If still holding at **14:00** → report that trade's **`eod_return_pct`** (hold to EOD).",
                    "6. If still holding at **14:00** → report that trade's **`eod_return_pct`** (hold to EOD).\n"
                    "7. If the path never went MTM-negative (all green; absent from filtered `scored_oot1`) "
                    "→ **`hold_all_green`** with **`eod_return_pct`** (not `no_recovery_path`).",
                )
        return text
    return text


def main() -> None:
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            t = src_text(c)
            if c.get("cell_type") == "markdown":
                nt = patch_md(t)
            else:
                nt = patch_load(t)
                nt = patch_exit(nt)
            if nt != t:
                set_src(c, nt)
        blob = "\n".join(src_text(c) for c in nb["cells"])
        if "raw_mtm_all" not in blob:
            raise AssertionError(f"{p.name}: missing raw_mtm_all")
        if "hold_all_green" not in blob:
            raise AssertionError(f"{p.name}: missing hold_all_green")
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("OK", p.name)


if __name__ == "__main__":
    main()
