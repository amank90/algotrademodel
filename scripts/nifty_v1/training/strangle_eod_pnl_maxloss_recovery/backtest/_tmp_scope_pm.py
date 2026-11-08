import json
from pathlib import Path

ROOT = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1\training\strangle_eod_pnl_maxloss_recovery\backtest"
)
pm = json.loads((ROOT / "backtest_entry_0945_exit_recovery_rolling_trend_er_m_pm_exit.ipynb").read_text(encoding="utf-8"))
re_ = json.loads((ROOT / "backtest_reentry_1030_1330_rec075_hs085_m060_hardsl.ipynb").read_text(encoding="utf-8"))

print("=== pm_exit cells ===")
for i, c in enumerate(pm["cells"]):
    s = "".join(c["source"])
    head = (s.splitlines()[0] if s.strip() else "")[:100]
    keys = []
    for k in (
        "def run_week",
        "def first_entry",
        "def recovery_exit",
        "def trend_exit_scan",
        "def hard_stop_scan",
        "def load_bundle",
        "trades_all",
        "ENTRY_MODEL",
        "for monday",
        "oot",
    ):
        if k in s:
            keys.append(k)
    print(f"{i:02d} {c['cell_type'][:4]} {head.encode('ascii','replace').decode()} | {keys}")

print("\n=== re cells ===")
for i, c in enumerate(re_["cells"]):
    s = "".join(c["source"])
    head = (s.splitlines()[0] if s.strip() else "")[:100]
    print(f"{i:02d} {c['cell_type'][:4]} {head.encode('ascii','replace').decode()}")

print("PRIMARY load?", "PRIMARY_TRADES_PATH" in "".join("".join(c["source"]) for c in re_["cells"]))
