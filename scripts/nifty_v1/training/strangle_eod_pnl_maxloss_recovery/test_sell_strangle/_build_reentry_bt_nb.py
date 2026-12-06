"""Clone rec075_hs085_m060_hardsl into test_sell_strangle for Aug24–Nov2026 test models."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
BACKTEST = HERE.parent / "backtest"
SRC = BACKTEST / "backtest_reentry_1030_1330_rec075_hs085_m060_hardsl.ipynb"
DST = HERE / "backtest_reentry_1030_1330_rec075_hs085_m060_hardsl_aug24_nov2026.ipynb"

MODEL_SUFFIX = "_test_aug24_nov2026"
OUT_NAME = "strangle_reentry_1030_1330_rec075_hs085_m060_hardsl_aug24_nov2026"
BT_START = "2026-08-24"
BT_END = "2026-11-07"  # inclusive through first week of Nov 2026


def _src_join(cell: dict) -> str:
    return "".join(cell.get("source", []))


def _set_source(cell: dict, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    # One notebook source entry per line (including blank lines).
    cell["source"] = [ln + "\n" for ln in text.splitlines()]


def clear_outputs(nb: dict) -> None:
    for c in nb["cells"]:
        c["outputs"] = []
        if c.get("cell_type") == "code":
            c["execution_count"] = None
        md = c.get("metadata") or {}
        md.pop("execution", None)
        c["metadata"] = md


def patch_title(cell: dict) -> None:
    text = f"""# Re-entry backtest — REC thr=0.75 + HS thr=0.85 HARD_SL (M≤0.60) — Aug24→Nov2026 test

**Window:** OOT weeks from **{BT_START}** through first week of Nov 2026 (`BT_END={BT_END}`).

**Models / features:** outputs from `pipeline_sell_strangle_target_combine_rolling_aug24_nov2026`
(`*_rolling{MODEL_SUFFIX}` model groups + `target_variable_strangle_pnl_eod_maxloss_0945_1400`).

**Self-contained:** all first-leg and second-leg parameters are defined in this notebook's Config. The first-leg book is **built by this notebook** (via `build_primary_book_for_reentry.py` + Config) into `OUT_DIR/primary_trades_all.csv`. It does **not** read any other backtest notebook's output.

Same strategy rules as `backtest/backtest_reentry_1030_1330_rec075_hs085_m060_hardsl.ipynb`.

### Primary (first-leg) parameters — defined here
| Parameter | Value |
|---|---|
| `ENTRY_PROB_THR` / clocks | 0.50 / 09:46–10:16 |
| `EXIT_PROB_THR` / `EXIT_CONFIRM_BARS` | 0.20 / 2 |
| `TREND_ER_MIN` / `TREND_M_MIN` / `TREND_M_SKIP` | 0.40 / 0.50 / 0.60 |
| Hard stop (first leg) | −0.7 before 10:00, −0.8 after |
| `EXIT_TREND_START_T` / confirm | 13:00 / 3 minutes |
| `EXIT_TREND_ER_MIN` / `EXIT_TREND_M_MIN` | 0.10 / 1.00 |
| `MOVE_VS_R5_MAX` (book filter) | 0.60 |

### Second-leg parameters — defined here
| Sleeve | First-leg exit | Wing / policy | Pred thr | Delay | Second-leg exit |
|---|---|---|---|---|---|
| **REC** | `stop_pred` | same_wing · first_hit | ≥ 0.75 | exit+1m | Hard stop (−0.7/−0.8) else 15:15 |
| **HS** | `stop_loss` | same_wing · first_hit | ≥ 0.85 | exit+1m | Hard stop (−0.7/−0.8) else 15:15 |

| Shared | Value |
|---|---|
| Signal window | 10:30–13:30 (after first-leg exit) |
| Model | `1030_1330` lean rolling binary `{MODEL_SUFFIX}` |
| Bookkeeping | **Additive** — each re-entry is a new trade |
"""
    _set_source(cell, text)


def patch_config(cell: dict) -> None:
    text = f'''def find_repo_dir(start: Path) -> Path:
    p = start.resolve()
    for cand in [p, *p.parents]:
        if (cand / "data" / "features").is_dir() and (cand / "algotrademodel").is_dir():
            return cand
    raise FileNotFoundError("repo root not found from " + str(start))


REPO_DIR = find_repo_dir(Path.cwd())
NIFTY_DIR = REPO_DIR / "data" / "features" / "v1" / "nifty"
RAW_OPTION_DIR = REPO_DIR / "data" / "raw_data" / "nifty"
EOD_CLOCK = dt_time(15, 15)
SLIP_ENTRY = 0.5 / 100.0
SLIP_EXIT = 0.5 / 100.0

# This notebook owns its OUT_DIR and primary trade book (no live dependency on another notebook).
OUT_DIR = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "{OUT_NAME}"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)
PRIMARY_TRADES_PATH = OUT_DIR / "primary_trades_all.csv"
# True = regenerate first-leg trades from models/tape using Config below (slow).
# False = reuse OUT_DIR/primary_trades_all.csv if present (still this notebook's file only).
REBUILD_PRIMARY = True  # first run for this test window

# OOT / report window (pipeline_sell_strangle … aug24_nov2026)
BT_START = pd.Timestamp("{BT_START}")
BT_END = pd.Timestamp("{BT_END}")  # inclusive calendar day

# Paths used when the primary book was built (documented here; not read at runtime).
ENTRY_COMBINE = NIFTY_DIR / "combine_data_strangle_eod_explainable_0945_1015_lean_15m"
RECOVERY_COMBINE = NIFTY_DIR / "combine_data_strangle_eod_explainable_1000_1400_lean_recovery"
PRIMARY_TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
ENTRY_MODEL_DIR = (
    REPO_DIR
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "strangle_eod_binary_lean_0945_1015_15m_rolling{MODEL_SUFFIX}"
)
RECOVERY_MODEL_DIR = (
    REPO_DIR
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "strangle_eod_binary_lean_1000_1400_recovery_rolling{MODEL_SUFFIX}"
)

# Second-entry scoring paths (this notebook).
COMBINE_DIR = NIFTY_DIR / "combine_data_strangle_eod_explainable_1030_1330_lean_15m"
TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
MODEL_DIR = (
    REPO_DIR
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "strangle_eod_binary_lean_1030_1330_15m_rolling{MODEL_SUFFIX}"
)

LOT_SIZE = 65
CAPITAL_BASE = 225_000.0
PT_MULT = CAPITAL_BASE / (LOT_SIZE * 100.0)
PRED_COL = "pred_p_pos"
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]

# ---------------------------------------------------------------------------
# Primary (first-leg) parameters — same as pm_exit; defined HERE
# ---------------------------------------------------------------------------
ENTRY_PROB_THR = 0.50
ENTRY_CLOCK_START = "09:46"
ENTRY_CLOCK_END = "10:16"
EXIT_PROB_THR = 0.20
EXIT_USE_LAG1 = True
EXIT_CONFIRM_BARS = 2
RECOVERY_INTERVAL_MIN = 2
ENTRY_INTERVAL_MIN = 1
TARGET_INTERVAL_MIN = 1
MONITOR_START_T = dt_time(10, 45)
MONITOR_END_T = dt_time(14, 45)
SESSION_EOD_T = dt_time(15, 15)
PRICE_LAG_MIN = 1
HARD_STOP_START_T = dt_time(9, 45)
LOOKUP_LEG_PRICES = True
NEAREST_ONLY = True
RUN_YEARS = [2026]

TREND_ER_MIN = 0.40
TREND_M_MIN = 0.50
TREND_M_SKIP = 0.60

PRIMARY_HARD_STOP_SWITCH_T = dt_time(10, 0)
PRIMARY_STOP_LOSS_BEFORE = -0.7
PRIMARY_STOP_LOSS_AFTER = -0.8

EXIT_TREND_ER_MIN = 0.10
EXIT_TREND_M_MIN = 1.00
EXIT_TREND_CONFIRM = 3
EXIT_TREND_START_T = dt_time(13, 0)

MOVE_VS_R5_MAX = 0.60  # sleeve filter on primary book (entry-time M)

# ---------------------------------------------------------------------------
# Second-leg (re-entry) parameters — defined HERE
# ---------------------------------------------------------------------------
REENTRY_START = dt_time(10, 30)
REENTRY_END = dt_time(13, 30)  # inclusive
MODE = "same_wing"
POLICY = "first_hit"

REC_EXIT_REASONS = {{"stop_pred"}}
REC_PROB_THR = 0.75
REC_DELAY_MIN = 1

HS_EXIT_REASONS = {{"stop_loss"}}
HS_PROB_THR = 0.85
HS_DELAY_MIN = 1

HARD_STOP_SWITCH_T = dt_time(10, 0)
STOP_LOSS_BEFORE = -0.7
STOP_LOSS_AFTER = -0.8

catalog = json.loads((COMBINE_DIR / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys([c for c in catalog["model_feature_cols"] if c != "is_nearest_expiry"])
)


def _model_week_count(d: Path) -> int:
    if not d.is_dir():
        return 0
    return sum(1 for p in d.iterdir() if p.is_dir() and (p / "lgbm_binary_pos.pkl").exists())


print("Primary trades:", PRIMARY_TRADES_PATH)
print("Combine:", COMBINE_DIR)
print("Model:", MODEL_DIR)
print("Out:", OUT_DIR)
print(f"BT window: {{BT_START.date()}} -> {{BT_END.date()}} (inclusive)")
print(
    f"Models on disk | entry={{_model_week_count(ENTRY_MODEL_DIR)}} "
    f"recovery={{_model_week_count(RECOVERY_MODEL_DIR)}} "
    f"second={{_model_week_count(MODEL_DIR)}}"
)
print(
    f"Primary: entry>={{ENTRY_PROB_THR}} clock {{ENTRY_CLOCK_START}}-{{ENTRY_CLOCK_END}} "
    f"recovery_exit<{{EXIT_PROB_THR}} confirm={{EXIT_CONFIRM_BARS}} "
    f"ER/M skip {{TREND_ER_MIN}}/{{TREND_M_MIN}} M_skip={{TREND_M_SKIP}} "
    f"M_filter<={{MOVE_VS_R5_MAX}} "
    f"1st_SL {{PRIMARY_STOP_LOSS_BEFORE}}/{{PRIMARY_STOP_LOSS_AFTER}}"
)
if EXIT_TREND_ER_MIN is None or EXIT_TREND_M_MIN is None:
    print("Afternoon trend exit off")
else:
    print(
        f"Afternoon exit from {{EXIT_TREND_START_T.strftime('%H:%M')}} "
        f"when ER>={{float(EXIT_TREND_ER_MIN):.2f}} and M>={{float(EXIT_TREND_M_MIN):.2f}} "
        f"for {{int(EXIT_TREND_CONFIRM)}} minutes"
    )
print(
    f"Reentry: window {{REENTRY_START}}-{{REENTRY_END}} | {{MODE}}/{{POLICY}} | "
    f"REC thr>={{REC_PROB_THR}} on {{REC_EXIT_REASONS}} | "
    f"HS thr>={{HS_PROB_THR}} on {{HS_EXIT_REASONS}} | "
    f"2nd_SL {{STOP_LOSS_BEFORE}}/{{STOP_LOSS_AFTER}}"
)
'''
    _set_source(cell, text)


def patch_primary_cell(cell: dict) -> None:
    text = f'''# Build or load THIS notebook's primary book (never reads another backtest OUT_DIR).
import sys
from types import SimpleNamespace

_BACKTEST_DIR = Path.cwd()
if not (_BACKTEST_DIR / "build_primary_book_for_reentry.py").exists():
    _BACKTEST_DIR = (
        REPO_DIR
        / "algotrademodel"
        / "scripts"
        / "nifty_v1"
        / "training"
        / "strangle_eod_pnl_maxloss_recovery"
        / "backtest"
    )
if str(_BACKTEST_DIR) not in sys.path:
    sys.path.insert(0, str(_BACKTEST_DIR))

from build_primary_book_for_reentry import build_and_save_primary

_need_build = bool(REBUILD_PRIMARY) or (not PRIMARY_TRADES_PATH.exists())
if _need_build:
    print(
        f"Building primary book with this notebook Config "
        f"(TREND_M_SKIP={{TREND_M_SKIP}}, EXIT_TREND_CONFIRM={{EXIT_TREND_CONFIRM}}) -> {{PRIMARY_TRADES_PATH}}"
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

# Restrict to pipeline OOT window (24 Aug week → first week Nov 2026).
_n0 = len(taken_all)
taken_all = taken_all.loc[
    (taken_all["TradeDate"] >= BT_START) & (taken_all["TradeDate"] <= BT_END)
].copy()
print(
    f"BT window filter TradeDate {{BT_START.date()}}..{{BT_END.date()}}: "
    f"{{len(taken_all)}} / {{_n0}} trades kept"
)

# Enforce that the primary book matches parameters defined in THIS notebook.
if "entry_thr" in taken_all.columns and taken_all["entry_thr"].notna().any():
    bad_e = taken_all.loc[
        taken_all["entry_thr"].notna()
        & (taken_all["entry_thr"] - ENTRY_PROB_THR).abs() > 1e-9
    ]
    if len(bad_e):
        raise ValueError(
            f"primary entry_thr != ENTRY_PROB_THR={{ENTRY_PROB_THR}} "
            f"({{len(bad_e)}} rows). Refusing mismatched thresholds."
        )
if "exit_thr" in taken_all.columns and taken_all["exit_thr"].notna().any():
    bad_x = taken_all.loc[
        taken_all["exit_thr"].notna()
        & (taken_all["exit_thr"] - EXIT_PROB_THR).abs() > 1e-9
    ]
    if len(bad_x):
        raise ValueError(
            f"primary exit_thr != EXIT_PROB_THR={{EXIT_PROB_THR}} "
            f"({{len(bad_x)}} rows). Refusing mismatched thresholds."
        )

print(
    f"Primary params OK: ENTRY_PROB_THR={{ENTRY_PROB_THR}} EXIT_PROB_THR={{EXIT_PROB_THR}} | "
    f"TREND_ER_MIN={{TREND_ER_MIN}} TREND_M_MIN={{TREND_M_MIN}} TREND_M_SKIP={{TREND_M_SKIP}} | "
    f"1st SL {{PRIMARY_STOP_LOSS_BEFORE}}/{{PRIMARY_STOP_LOSS_AFTER}}"
)
if EXIT_TREND_ER_MIN is not None and EXIT_TREND_M_MIN is not None:
    print(
        f"EXIT_TREND: from {{EXIT_TREND_START_T.strftime('%H:%M')}} "
        f"ER>={{float(EXIT_TREND_ER_MIN):.2f}} M>={{float(EXIT_TREND_M_MIN):.2f}} "
        f"confirm={{int(EXIT_TREND_CONFIRM)}}m"
    )

# Re-apply first-leg exit cascade (recovery/EOD vs hard stop vs afternoon trend).
taken_all = apply_first_leg_exit_cascade(taken_all)
taken_all["exit_dt"] = pd.to_datetime(taken_all["exit_datetime"])
taken_all["exit_t"] = taken_all["exit_dt"].dt.time

# Optional extra sleeve filter (usually redundant when TREND_M_SKIP == MOVE_VS_R5_MAX).
taken = taken_all.loc[taken_all["move_vs_r5"] <= MOVE_VS_R5_MAX].copy()
print(
    f"Primary filter move_vs_r5<={{MOVE_VS_R5_MAX}}: "
    f"{{len(taken)}} / {{len(taken_all)}} trades kept"
)

base = summarize_returns(taken["return_pct"])
base_years = {{int(y): float(g["return_pct"].sum()) for y, g in taken.groupby("year")}}
display(Markdown(f"### Baseline (first leg only, M≤{{MOVE_VS_R5_MAX}})"))
display(
    pd.DataFrame(
        [{{"book": f"baseline_m{{int(MOVE_VS_R5_MAX*100):03d}}", **base, "ret_2026": base_years.get(2026)}}]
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
    f"\\nEligible for scoring: {{len(elig)}} "
    f"(REC={{len(elig_rec)}}, HS={{len(elig_hs)}})"
)
'''
    _set_source(cell, text)


def main() -> None:
    nb = json.loads(SRC.read_text(encoding="utf-8"))
    clear_outputs(nb)

    # Title
    patch_title(nb["cells"][0])

    # Config
    for i, c in enumerate(nb["cells"]):
        s = _src_join(c)
        if "OUT_DIR" in s and "ENTRY_MODEL_DIR" in s and "REC_PROB_THR" in s:
            patch_config(c)
            print(f"patched config cell {i}")
        if "build_and_save_primary" in s:
            patch_primary_cell(c)
            print(f"patched primary cell {i}")

    # Meta: stamp BT window into save config if present
    for i, c in enumerate(nb["cells"]):
        s = _src_join(c)
        if '"model": str(MODEL_DIR)' in s and "config.json" in s:
            if '"bt_start"' not in s:
                s = s.replace(
                    '"model": str(MODEL_DIR),',
                    '"model": str(MODEL_DIR),\n'
                    '    "bt_start": str(BT_START.date()),\n'
                    '    "bt_end": str(BT_END.date()),\n'
                    '    "entry_model": str(ENTRY_MODEL_DIR),\n'
                    '    "recovery_model": str(RECOVERY_MODEL_DIR),',
                )
                _set_source(c, s)
                print(f"patched meta cell {i}")

    DST.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {DST}")


if __name__ == "__main__":
    main()
