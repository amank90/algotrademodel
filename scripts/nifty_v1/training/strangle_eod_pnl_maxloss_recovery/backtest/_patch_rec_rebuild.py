"""Wire rec075 notebook to build its own primary book (no other backtest CSV)."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1\training\strangle_eod_pnl_maxloss_recovery\backtest\backtest_reentry_1030_1330_rec075_hs085_m060_hardsl.ipynb"
)
PRIMARY = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\data\backtests\v1\nifty\strangle_reentry_1030_1330_rec075_hs085_m060_hardsl\primary_trades_all.csv"
)


def set_src(cell, text: str) -> None:
    lines = text.split("\n")
    if text.endswith("\n"):
        cell["source"] = [ln + "\n" for ln in lines[:-1]]
    else:
        cell["source"] = [ln + "\n" for ln in lines[:-1]] + ([lines[-1]] if lines[-1] else [])


d = json.loads(NB.read_text(encoding="utf-8"))

# --- markdown cell 0 ---
md0 = "".join(d["cells"][0]["source"])
md0 = md0.replace(
    "**Self-contained:** all first-leg (pm_exit) and second-leg parameters are defined in this notebook's Config. Primary trades live under this notebook's `OUT_DIR` (`primary_trades_all.csv`). No parameters or trade files are read from another backtest notebook at runtime.",
    "**Self-contained:** all first-leg and second-leg parameters are defined in this notebook's Config. "
    "The first-leg book is **built by this notebook** (via `build_primary_book_for_reentry.py` + Config) into "
    "`OUT_DIR/primary_trades_all.csv`. It does **not** read any other backtest notebook's output.",
)
set_src(d["cells"][0], md0)

# --- config: add REBUILD_PRIMARY ---
cfg = "".join(d["cells"][3]["source"])
if "REBUILD_PRIMARY" not in cfg:
    cfg = cfg.replace(
        "PRIMARY_TRADES_PATH = OUT_DIR / \"primary_trades_all.csv\"\n",
        "PRIMARY_TRADES_PATH = OUT_DIR / \"primary_trades_all.csv\"\n"
        "# True = regenerate first-leg trades from models/tape using Config below (slow).\n"
        "# False = reuse OUT_DIR/primary_trades_all.csv if present (still this notebook's file only).\n"
        "REBUILD_PRIMARY = True\n",
    )
    set_src(d["cells"][3], cfg)
    print("config REBUILD_PRIMARY added")
else:
    # force True for independence rebuild
    import re

    cfg2 = re.sub(r"REBUILD_PRIMARY\s*=\s*(True|False)", "REBUILD_PRIMARY = True", cfg)
    set_src(d["cells"][3], cfg2)
    print("config REBUILD_PRIMARY forced True")

# --- load cell ---
load_i = None
for i, c in enumerate(d["cells"]):
    if "PRIMARY_TRADES_PATH.exists()" in "".join(c["source"]) and "taken_all" in "".join(c["source"]):
        load_i = i
        break
if load_i is None:
    raise SystemExit("load cell not found")

load = r'''# Build or load THIS notebook's primary book (never reads another backtest OUT_DIR).
import sys
from types import SimpleNamespace

_BACKTEST_DIR = Path.cwd()
if not (_BACKTEST_DIR / "build_primary_book_for_reentry.py").exists():
    _BACKTEST_DIR = Path(r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1\training\strangle_eod_pnl_maxloss_recovery\backtest")
if str(_BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKTEST_DIR))

from build_primary_book_for_reentry import build_and_save_primary

_need_build = bool(REBUILD_PRIMARY) or (not PRIMARY_TRADES_PATH.exists())
if _need_build:
    print(
        f"Building primary book with this notebook Config "
        f"(TREND_M_SKIP={TREND_M_SKIP}, EXIT_TREND_CONFIRM={EXIT_TREND_CONFIRM}) -> {PRIMARY_TRADES_PATH}"
    )
    _cfg = SimpleNamespace(
        REPO_DIR=REPO_DIR,
        NIFTY_DIR=NIFTY_DIR,
        RAW_OPTION_DIR=RAW_OPTION_DIR,
        ENTRY_COMBINE=ENTRY_COMBINE,
        RECOVERY_COMBINE=RECOVERY_COMBINE,
        PRIMARY_TARGET_DIR=PRIMARY_TARGET_DIR,
        ENTRY_MODEL_DIR=ENTRY_MODEL_DIR,
        RECOVERY_MODEL_DIR=RECOVERY_MODEL_DIR,
        OUT_DIR=OUT_DIR,
        ENTRY_PROB_THR=ENTRY_PROB_THR,
        ENTRY_CLOCK_START=ENTRY_CLOCK_START,
        ENTRY_CLOCK_END=ENTRY_CLOCK_END,
        EXIT_PROB_THR=EXIT_PROB_THR,
        EXIT_USE_LAG1=EXIT_USE_LAG1,
        EXIT_CONFIRM_BARS=EXIT_CONFIRM_BARS,
        PRIMARY_HARD_STOP_SWITCH_T=PRIMARY_HARD_STOP_SWITCH_T,
        PRIMARY_STOP_LOSS_BEFORE=PRIMARY_STOP_LOSS_BEFORE,
        PRIMARY_STOP_LOSS_AFTER=PRIMARY_STOP_LOSS_AFTER,
        HARD_STOP_START_T=HARD_STOP_START_T,
        PRICE_LAG_MIN=PRICE_LAG_MIN,
        RUN_YEARS=RUN_YEARS,
        LOOKUP_LEG_PRICES=LOOKUP_LEG_PRICES,
        NEAREST_ONLY=NEAREST_ONLY,
        ENTRY_INTERVAL_MIN=ENTRY_INTERVAL_MIN,
        RECOVERY_INTERVAL_MIN=RECOVERY_INTERVAL_MIN,
        TARGET_INTERVAL_MIN=TARGET_INTERVAL_MIN,
        LOT_SIZE=LOT_SIZE,
        CAPITAL_BASE=CAPITAL_BASE,
        SLIP_ENTRY=SLIP_ENTRY,
        SLIP_EXIT=SLIP_EXIT,
        MONITOR_START_T=MONITOR_START_T,
        MONITOR_END_T=MONITOR_END_T,
        SESSION_EOD_T=SESSION_EOD_T,
        TREND_ER_MIN=TREND_ER_MIN,
        TREND_M_MIN=TREND_M_MIN,
        TREND_M_SKIP=TREND_M_SKIP,
        EXIT_TREND_ER_MIN=EXIT_TREND_ER_MIN,
        EXIT_TREND_M_MIN=EXIT_TREND_M_MIN,
        EXIT_TREND_CONFIRM=EXIT_TREND_CONFIRM,
        EXIT_TREND_START_T=EXIT_TREND_START_T,
        PRED_COL=PRED_COL,
    )
    base_tr = build_and_save_primary(_cfg, PRIMARY_TRADES_PATH, quiet=False)
else:
    print("Loading primary book:", PRIMARY_TRADES_PATH)
    base_tr = pd.read_csv(PRIMARY_TRADES_PATH)

taken_all = base_tr[base_tr["return_pct"].notna()].copy()
taken_all["TradeDate"] = pd.to_datetime(taken_all["TradeDate"]).dt.normalize()
taken_all["exit_dt"] = pd.to_datetime(taken_all["exit_datetime"])
taken_all["exit_t"] = taken_all["exit_dt"].dt.time
taken_all["oot_monday"] = taken_all["oot_monday"].astype(str)
taken_all["ExpiryDate"] = pd.to_datetime(taken_all["ExpiryDate"]).dt.normalize()
taken_all["wing_k"] = pd.to_numeric(taken_all["wing_k"], errors="coerce")
taken_all["move_vs_r5"] = pd.to_numeric(taken_all["move_vs_r5"], errors="coerce")
taken_all["path_eff"] = pd.to_numeric(taken_all.get("path_eff"), errors="coerce")
taken_all["year"] = taken_all["TradeDate"].dt.year
taken_all["pe_strike"] = pd.to_numeric(taken_all["pe_strike"], errors="coerce")
taken_all["ce_strike"] = pd.to_numeric(taken_all["ce_strike"], errors="coerce")
taken_all["entry_thr"] = pd.to_numeric(taken_all.get("entry_thr"), errors="coerce")
taken_all["exit_thr"] = pd.to_numeric(taken_all.get("exit_thr"), errors="coerce")

# Enforce that the primary book matches parameters defined in THIS notebook.
if "entry_thr" in taken_all.columns and taken_all["entry_thr"].notna().any():
    bad_e = taken_all.loc[
        taken_all["entry_thr"].notna()
        & (taken_all["entry_thr"] - ENTRY_PROB_THR).abs() > 1e-9
    ]
    if len(bad_e):
        raise ValueError(
            f"primary entry_thr != ENTRY_PROB_THR={ENTRY_PROB_THR} "
            f"({len(bad_e)} rows). Refusing mismatched thresholds."
        )
if "exit_thr" in taken_all.columns and taken_all["exit_thr"].notna().any():
    bad_x = taken_all.loc[
        taken_all["exit_thr"].notna()
        & (taken_all["exit_thr"] - EXIT_PROB_THR).abs() > 1e-9
    ]
    if len(bad_x):
        raise ValueError(
            f"primary exit_thr != EXIT_PROB_THR={EXIT_PROB_THR} "
            f"({len(bad_x)} rows). Refusing mismatched thresholds."
        )

print(
    f"Primary params OK: ENTRY_PROB_THR={ENTRY_PROB_THR} EXIT_PROB_THR={EXIT_PROB_THR} | "
    f"TREND_ER_MIN={TREND_ER_MIN} TREND_M_MIN={TREND_M_MIN} TREND_M_SKIP={TREND_M_SKIP} | "
    f"1st SL {PRIMARY_STOP_LOSS_BEFORE}/{PRIMARY_STOP_LOSS_AFTER}"
)
if EXIT_TREND_ER_MIN is not None and EXIT_TREND_M_MIN is not None:
    print(
        f"EXIT_TREND: from {EXIT_TREND_START_T.strftime('%H:%M')} "
        f"ER>={float(EXIT_TREND_ER_MIN):.2f} M>={float(EXIT_TREND_M_MIN):.2f} "
        f"confirm={int(EXIT_TREND_CONFIRM)}m"
    )

# Re-apply first-leg exit cascade (recovery/EOD vs hard stop vs afternoon trend).
taken_all = apply_first_leg_exit_cascade(taken_all)
taken_all["exit_dt"] = pd.to_datetime(taken_all["exit_datetime"])
taken_all["exit_t"] = taken_all["exit_dt"].dt.time

# Optional extra sleeve filter (usually redundant when TREND_M_SKIP == MOVE_VS_R5_MAX).
taken = taken_all.loc[taken_all["move_vs_r5"] <= MOVE_VS_R5_MAX].copy()
print(
    f"Primary filter move_vs_r5<={MOVE_VS_R5_MAX}: "
    f"{len(taken)} / {len(taken_all)} trades kept"
)

base = summarize_returns(taken["return_pct"])
base_years = {int(y): float(g["return_pct"].sum()) for y, g in taken.groupby("year")}
display(Markdown(f"### Baseline (first leg only, M≤{MOVE_VS_R5_MAX})"))
display(
    pd.DataFrame(
        [{"book": f"baseline_m{int(MOVE_VS_R5_MAX*100):03d}", **base, "ret_2026": base_years.get(2026)}]
    )
)
print(taken["exit_reason"].value_counts().to_string())

elig_reasons = REC_EXIT_REASONS | HS_EXIT_REASONS
elig = taken[
    taken["exit_reason"].isin(elig_reasons)
    & (
        taken["exit_dt"]
        < pd.to_datetime(taken["TradeDate"]) + pd.Timedelta(hours=13, minutes=30)
    )
].copy()
elig_rec = elig[elig["exit_reason"].isin(REC_EXIT_REASONS)].copy()
elig_hs = elig[elig["exit_reason"].isin(HS_EXIT_REASONS)].copy()
print(
    f"\nEligible for scoring: {len(elig)} "
    f"(REC={len(elig_rec)}, HS={len(elig_hs)})"
)
'''
set_src(d["cells"][load_i], load)
print(f"load cell {load_i} wired to builder")

# rename load markdown
for i, c in enumerate(d["cells"]):
    s = "".join(c["source"])
    if c["cell_type"] == "markdown" and "Load primary" in s:
        set_src(
            c,
            "## Build / load primary trade book (this notebook only)\n\n"
            "Uses `REBUILD_PRIMARY` + `build_primary_book_for_reentry.py`. "
            "Output: `OUT_DIR/primary_trades_all.csv`. No other backtest CSV is read.\n",
        )
        print("load md updated", i)

NB.write_text(json.dumps(d, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print("saved", NB)

# Move seeded copy aside so the notebook must rebuild its own primary book
if PRIMARY.exists():
    bak = PRIMARY.with_suffix(".csv.seeded_from_other_bt_DO_NOT_USE")
    PRIMARY.replace(bak)
    print("moved seeded primary aside ->", bak)
