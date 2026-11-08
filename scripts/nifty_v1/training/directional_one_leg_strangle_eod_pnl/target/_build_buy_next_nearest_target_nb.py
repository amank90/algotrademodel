"""Clone buy one-leg target notebook for next-to-nearest expiry only."""
from __future__ import annotations

import json
from pathlib import Path

SRC = Path(__file__).resolve().parent / (
    "target_variable_nifty_directional_buy_one_leg_0945_1400_1m.ipynb"
)
OUT = Path(__file__).resolve().parent / (
    "target_variable_nifty_directional_buy_one_leg_next_nearest_0945_1400_1m.ipynb"
)

REPLACEMENTS = [
    (
        "# Nifty — directional **BUY** one-leg (PE / CE separate) · premium return % · **09:45→14:00**\n\n"
        "Long **one** option at a time (either PE or CE), nearest expiry, wings **0–10**.",
        "# Nifty — directional **BUY** one-leg (PE / CE separate) · premium return % · **09:45→14:00** · **next-nearest expiry**\n\n"
        "Long **one** option at a time (either PE or CE), **next-to-nearest** expiry "
        "(2nd upcoming expiry; skip days with only one listed expiry), wings **0–10**.\n\n"
        "Same logic as `target_variable_nifty_directional_buy_one_leg_0945_1400_1m`, "
        "except `simulate_day` selects the **second** available `ExpiryDate` ≥ TradeDate "
        "instead of the nearest.",
    ),
    (
        "`data/features/v1/nifty/target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400/`  \n"
        "`NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400_{year}_Q{q}_1m.parquet`",
        "`data/features/v1/nifty/target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400/`  \n"
        "`NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400_{year}_Q{q}_1m.parquet`",
    ),
    (
        'OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400"',
        'OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400"',
    ),
    (
        'FILE_STEM = "NIFTY_TARGET_DIR_BUY_ONE_LEG_10_15_20_30M_0945_1400"',
        'FILE_STEM = "NIFTY_TARGET_DIR_BUY_ONE_LEG_NEXT_NEAREST_10_15_20_30M_0945_1400"',
    ),
    (
        'f"BUY one-leg | entry {ENTRY_START.strftime(\'%H:%M\')}-{ENTRY_END.strftime(\'%H:%M\')} | "\n'
        '    f"exits={[h[1] for h in HORIZONS]} | wings {WING_MIN}-{WING_MAX} | "\n'
        '    f"return=points/entry_premium*100 | leak={SLIPPAGE_ENTRY_PCT}%/{SLIPPAGE_EXIT_PCT}%"',
        'f"BUY one-leg NEXT-NEAREST | entry {ENTRY_START.strftime(\'%H:%M\')}-{ENTRY_END.strftime(\'%H:%M\')} | "\n'
        '    f"exits={[h[1] for h in HORIZONS]} | wings {WING_MIN}-{WING_MAX} | "\n'
        '    f"return=points/entry_premium*100 | leak={SLIPPAGE_ENTRY_PCT}%/{SLIPPAGE_EXIT_PCT}%"',
    ),
    (
        "## Helpers — nearest expiry, PE & CE wings, horizon marks",
        "## Helpers — next-nearest expiry, PE & CE wings, horizon marks",
    ),
    (
        '''def simulate_day(day: pd.Timestamp, day_opt: pd.DataFrame) -> list[dict]:
    """One row per (side=PE|CE, wing) at each entry minute — nearest expiry only."""
    if day_opt.empty:
        return []
    day = pd.Timestamp(day).normalize()
    opt = day_opt.loc[day_opt["ExpiryDate"] >= day]
    if opt.empty:
        return []
    nearest = opt["ExpiryDate"].min()
    sub = opt.loc[opt["ExpiryDate"] == nearest]
    if sub.empty:
        return []''',
        '''def simulate_day(day: pd.Timestamp, day_opt: pd.DataFrame) -> list[dict]:
    """One row per (side=PE|CE, wing) at each entry minute — next-to-nearest expiry only."""
    if day_opt.empty:
        return []
    day = pd.Timestamp(day).normalize()
    opt = day_opt.loc[day_opt["ExpiryDate"] >= day]
    if opt.empty:
        return []
    expiries = sorted(pd.to_datetime(opt["ExpiryDate"]).dt.normalize().unique())
    if len(expiries) < 2:
        return []  # no next-nearest listed
    next_nearest = pd.Timestamp(expiries[1])
    sub = opt.loc[opt["ExpiryDate"] == next_nearest]
    if sub.empty:
        return []''',
    ),
    (
        "day, \"PE\", pe_m, pe_s, pe_v, entry_min, atm - wing_k * step, wing_k, nearest, spot_px, atm, step",
        "day, \"PE\", pe_m, pe_s, pe_v, entry_min, atm - wing_k * step, wing_k, next_nearest, spot_px, atm, step",
    ),
    (
        "day, \"CE\", ce_m, ce_s, ce_v, entry_min, atm + wing_k * step, wing_k, nearest, spot_px, atm, step",
        "day, \"CE\", ce_m, ce_s, ce_v, entry_min, atm + wing_k * step, wing_k, next_nearest, spot_px, atm, step",
    ),
]


def to_lines(text: str) -> list[str]:
    if text.endswith("\n"):
        return [ln + "\n" for ln in text.split("\n")[:-1]]
    parts = text.split("\n")
    return [ln + "\n" for ln in parts[:-1]] + ([parts[-1]] if parts[-1] else [])


nb = json.loads(SRC.read_text(encoding="utf-8"))
changed = 0
for cell in nb["cells"]:
    src = "".join(cell.get("source", []))
    new = src
    for old, repl in REPLACEMENTS:
        if old in new:
            new = new.replace(old, repl)
            changed += 1
    if new != src:
        cell["source"] = to_lines(new)
    # clear outputs / execution
    if cell.get("cell_type") == "code":
        cell["outputs"] = []
        cell["execution_count"] = None

need = [
    "next_nearest",
    "NEXT_NEAREST",
    "next-to-nearest",
    "len(expiries) < 2",
]
full = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
for n in need:
    if n not in full:
        raise SystemExit(f"missing after patch: {n}")
if "nearest expiry only" in full.lower() and "next-to-nearest expiry only" not in full:
    raise SystemExit("still says nearest-only somewhere unexpected")
if 'OUT_DIR = NIFTY_DIR / "target_variable_directional_buy_one_leg_10_15_20_30m_0945_1400"' in full:
    raise SystemExit("OUT_DIR still points at nearest target dir")

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
print("wrote", OUT.name, "replacements=", changed)
