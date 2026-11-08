"""Create explore_early_window_vs_eod_sign_stress_months.ipynb from feb notebook pattern."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "explore_early_window_vs_eod_sign_stress_months.ipynb"


def md(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": [ln + "\n" for ln in lines]}


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in lines],
    }


cells = [
    md(
        """
# Explore: early-window signals vs EOD sign — stress months

Same analysis as `explore_early_window_vs_eod_sign_feb2026.ipynb`, extended to months with highly negative EOD:

| Month | Why included |
|-------|----------------|
| **2024-01** | Concentrated late-Jan drawdowns |
| **2024-04** | User-requested stress month |
| **2024-06** | Election week (very negative) |
| **2025-05** | Worst week in sample (mid-May) |
| **2026-02** | High fraction of negative EOD days |
| **2026-03** | Soft / broadly negative month |

## Setup

1. At **09:45**, pick balanced wing (`wing_k` in {2,4,5,6,8,10}) → freeze PE / CE / expiry.
2. **Table A / B** — early MTM → 09:45 and EOD from short @09:45.
3. **Signals** — India VIX, PE/CE IV, greeks (delta/gamma/vega), spot over prior-EOD / 09:16 / 09:30 / 09:40 → 09:45.
4. **Rule screens** — precision/recall of early flags → EOD neg, by wing.

Slip / lot / capital: 0.5%/leg, lot 65, capital 225k.
"""
    ),
    code(
        """
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

import pandas as pd
from IPython.display import Markdown, display

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_rows", 200)

HERE = Path.cwd().resolve()
EXPLORATION_DIR = HERE if HERE.name == "exploration" else HERE / "exploration"
if not (EXPLORATION_DIR / "early_window_mtm.py").exists():
    candidates = [
        HERE / "algotrademodel" / "scripts" / "nifty_v1" / "training" / "strangle_eod_pnl_maxloss_recovery" / "exploration",
        HERE / "exploration",
        HERE.parent / "exploration",
    ]
    for c in candidates:
        if (c / "early_window_mtm.py").exists():
            EXPLORATION_DIR = c
            break

sys.path.insert(0, str(EXPLORATION_DIR))
from early_window_mtm import (
    compute_early_vs_eod,
    early_vs_eod_sign_stats,
    filter_eod_negative_days,
    find_repo_dir,
    pivot_pnl,
    stress_months_weeks,
)
from early_window_signals import (
    batch_signal_lifts,
    compute_early_signals,
)

REPO = find_repo_dir()
OUT_DIR = (
    REPO
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "exploration_early_window_vs_eod"
    / "stress_months"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

WEEKS = stress_months_weeks()
MONTHS = sorted({k.rsplit("_W", 1)[0] for k in WEEKS})
print("Repo:", REPO)
print("Months:", MONTHS)
print("Week keys:", list(WEEKS))
print("n_days:", sum(len(v) for v in WEEKS.values()))
print("Out:", OUT_DIR)
"""
    ),
    md("## Compute all stress months"),
    code(
        """
WING_KS = [2, 4, 5, 6, 8, 10]
df = compute_early_vs_eod(
    repo=REPO,
    weeks=WEEKS,
    wing_ks=WING_KS,
    decision_time=dt_time(9, 45),
    early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
    include_prior_eod=True,
)
df["month"] = df["week"].astype(str).str.rsplit("_W", n=1).str[0]
csv_path = OUT_DIR / "stress_months_early_window_vs_eod.csv"
df.to_csv(csv_path, index=False)
print(f"rows={len(df):,} days={df['day'].nunique()} months={sorted(df['month'].unique())} wings={sorted(df['wing_k'].unique())}")
print("saved", csv_path)
display(df.head(3))
"""
    ),
    md("## Monthly EOD summary (wing5)"),
    code(
        """
w5 = df.loc[df["wing_k"] == 5].copy()
monthly = (
    w5.groupby("month")
    .agg(
        n_days=("eod_return_pct", "count"),
        mean_eod=("eod_return_pct", "mean"),
        median_eod=("eod_return_pct", "median"),
        sum_eod=("eod_return_pct", "sum"),
        frac_neg=("eod_return_pct", lambda s: float((s < 0).mean())),
        worst_day=("eod_return_pct", "min"),
    )
    .sort_values("mean_eod")
)
display(Markdown("### Wing5 monthly EOD"))
display(monthly.round(3))
monthly.to_csv(OUT_DIR / "stress_months_wing5_monthly_eod.csv")
"""
    ),
    md("## Table B — EOD return % (short @09:45 → 15:15)"),
    code(
        """
table_b = pivot_pnl(df, "eod_return_pct", WING_KS)
display(Markdown("### Table B — `eod_return_pct` (all stress days)"))
display(table_b.round(3))

neg_days_w5 = (
    df.loc[(df["wing_k"] == 5) & (df["eod_return_pct"] < 0), ["month", "week", "day", "eod_return_pct"]]
    .sort_values(["month", "week", "day"])
)
display(Markdown("### Days with **negative EOD** on wing5"))
display(neg_days_w5.round(3))
"""
    ),
    md(
        """
## Table A — early MTM → 09:45

Each cell = capital return % if shorted at that earlier time and marked at 09:45 (same frozen wing).
"""
    ),
    code(
        """
A_COLS = [
    ("pnl_prior_eod_to_decision", "prior EOD (15:15) -> 09:45"),
    ("pnl_0916_to_decision", "09:16 -> 09:45"),
    ("pnl_0930_to_decision", "09:30 -> 09:45"),
    ("pnl_0940_to_decision", "09:40 -> 09:45"),
]
for col, title in A_COLS:
    if col not in df.columns:
        print("missing", col)
        continue
    display(Markdown(f"### Table A — {title}"))
    display(pivot_pnl(df, col, WING_KS).round(3))
"""
    ),
    md("## Focus: EOD-negative days only (wing5 filter)"),
    code(
        """
neg = filter_eod_negative_days(df, wing_k=5)
display(Markdown(f"### Filtered days (wing5 EOD < 0): n_rows={len(neg):,} n_days={neg['day'].nunique()}"))
display(Markdown("### Table B on EOD-neg days"))
display(pivot_pnl(neg, "eod_return_pct", WING_KS).round(3))
for col, title in A_COLS:
    if col not in neg.columns:
        continue
    display(Markdown(f"### Table A on EOD-neg days — {title}"))
    display(pivot_pnl(neg, col, WING_KS).round(3))
"""
    ),
    md("## Does early red predict EOD red?"),
    code(
        """
stats_frames = []
for col, title in A_COLS:
    if col not in df.columns:
        continue
    st = early_vs_eod_sign_stats(df, col)
    st.insert(0, "early_window", title)
    stats_frames.append(st)
    display(Markdown(f"### {title}"))
    display(st.round(3))
sign_stats = pd.concat(stats_frames, ignore_index=True)
sign_stats.to_csv(OUT_DIR / "stress_months_early_vs_eod_sign_stats.csv", index=False)
"""
    ),
    md("## Per-month early vs EOD sign (wing5)"),
    code(
        """
rows = []
for month, g in df.loc[df["wing_k"] == 5].groupby("month"):
    for col, title in A_COLS:
        if col not in g.columns:
            continue
        s = g.dropna(subset=[col, "eod_return_pct"])
        early_neg = s[col] < 0
        eod_neg = s["eod_return_pct"] < 0
        tp = int((early_neg & eod_neg).sum()); fp = int((early_neg & ~eod_neg).sum())
        fn = int((~early_neg & eod_neg).sum()); tn = int((~early_neg & ~eod_neg).sum())
        rows.append({
            "month": month,
            "early_window": title,
            "n": len(s),
            "n_eod_neg": int(eod_neg.sum()),
            "precision": tp / max(1, tp + fp),
            "recall": tp / max(1, tp + fn),
            "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        })
by_month_sign = pd.DataFrame(rows)
display(by_month_sign.round(3))
by_month_sign.to_csv(OUT_DIR / "stress_months_wing5_sign_by_month.csv", index=False)
"""
    ),
    md("## Wing5 side-by-side (all windows + EOD)"),
    code(
        """
w5_cols = [
    "month", "week", "day", "pe_strike", "ce_strike", "prior_trade_date",
    "pnl_prior_eod_to_decision", "pnl_0916_to_decision", "pnl_0930_to_decision",
    "pnl_0940_to_decision", "eod_return_pct",
]
w5_view = df.loc[df["wing_k"] == 5, [c for c in w5_cols if c in df.columns]].sort_values(["month", "week", "day"])
display(w5_view.round(3))
w5_view.to_csv(OUT_DIR / "stress_months_wing5_side_by_side.csv", index=False)
"""
    ),
    md(
        """
## VIX / IV / Greeks / Spot — same early windows → 09:45

Deltas on the **same frozen wing** as Table A. Positive `d_vix` / `d_pair_iv` = fear rising into 09:45.
"""
    ),
    code(
        """
sig = compute_early_signals(
    repo=REPO,
    weeks=WEEKS,
    wing_ks=WING_KS,
    decision_time=dt_time(9, 45),
    early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
    include_prior_eod=True,
    pnl_df=df,
)
sig["month"] = sig["week"].astype(str).str.rsplit("_W", n=1).str[0]
sig_path = OUT_DIR / "stress_months_early_window_signals.csv"
sig.to_csv(sig_path, index=False)
print("signals", sig.shape, "->", sig_path)
display(sig.head(2))
"""
    ),
    md("### Signal pivots (09:16 → 09:45)"),
    code(
        """
SIGNAL_PIVOTS_0916 = [
    ("d_vix_0916", "Delta India VIX 09:16->09:45"),
    ("d_pair_iv_0916", "Delta pair IV 09:16->09:45"),
    ("d_pe_iv_0916", "Delta PE IV 09:16->09:45"),
    ("d_ce_iv_0916", "Delta CE IV 09:16->09:45"),
    ("d_abs_delta_sum_0916", "Delta |dPE|+|dCE| 09:16->09:45"),
    ("d_pe_gamma_0916", "Delta PE gamma 09:16->09:45"),
    ("d_ce_gamma_0916", "Delta CE gamma 09:16->09:45"),
    ("d_pe_vega_0916", "Delta PE vega 09:16->09:45"),
    ("d_ce_vega_0916", "Delta CE vega 09:16->09:45"),
    ("d_spot_pct_0916", "Spot % 09:16->09:45"),
]
for col, title in SIGNAL_PIVOTS_0916:
    if col not in sig.columns:
        print("missing", col)
        continue
    display(Markdown(f"#### {title}"))
    display(pivot_pnl(sig, col, WING_KS).round(4))
"""
    ),
    md("### Same signals for 09:30 / 09:40 / prior EOD → 09:45"),
    code(
        """
for tag, label in [("0930", "09:30->09:45"), ("0940", "09:40->09:45"), ("prior_eod", "prior EOD->09:45")]:
    display(Markdown(f"### Window `{label}`"))
    for metric, nice in [
        (f"d_vix_{tag}", "Delta VIX"),
        (f"d_pair_iv_{tag}", "Delta pair IV"),
        (f"d_pe_iv_{tag}", "Delta PE IV"),
        (f"d_ce_iv_{tag}", "Delta CE IV"),
        (f"d_abs_delta_sum_{tag}", "Delta |delta| sum"),
        (f"d_pe_gamma_{tag}", "Delta PE gamma"),
        (f"d_ce_gamma_{tag}", "Delta CE gamma"),
        (f"d_spot_pct_{tag}", "Spot %"),
        (f"both_iv_up_{tag}", "both IV up flag"),
        (f"vix_up_{tag}", "VIX up flag"),
    ]:
        if metric not in sig.columns:
            continue
        display(Markdown(f"#### {nice}"))
        display(pivot_pnl(sig, metric, WING_KS).round(4))
"""
    ),
    md(
        """
## Lift: signals on EOD-neg vs EOD-pos (wing5, all stress months)

`lift_med` = median(EOD-neg) − median(EOD-pos).
"""
    ),
    code(
        """
METRIC_COLS = []
for tag in ["0916", "0930", "0940", "prior_eod"]:
    METRIC_COLS.extend([
        f"d_vix_{tag}", f"d_pair_iv_{tag}", f"d_pe_iv_{tag}", f"d_ce_iv_{tag}",
        f"d_abs_delta_sum_{tag}", f"d_pe_gamma_{tag}", f"d_ce_gamma_{tag}",
        f"d_pe_vega_{tag}", f"d_ce_vega_{tag}", f"d_spot_pct_{tag}",
        f"both_iv_up_{tag}", f"vix_up_{tag}",
    ])
METRIC_COLS += [
    "vix_decision", "pair_iv_decision", "abs_delta_sum_decision",
    "pnl_0916_to_decision", "pnl_0930_to_decision", "pnl_0940_to_decision",
    "pnl_prior_eod_to_decision",
]
lift = batch_signal_lifts(sig, METRIC_COLS, wing_k=5)
display(Markdown("### Top |lift| metrics (wing5, pooled stress months)"))
display(lift.head(30).round(4))
lift.to_csv(OUT_DIR / "stress_months_signal_lift_wing5.csv", index=False)

# also per-month lifts for a few key metrics
key_metrics = ["d_vix_0916", "d_pair_iv_0916", "d_pe_gamma_0940", "d_pe_vega_0940", "d_abs_delta_sum_0940", "vix_up_0940"]
per_month_lifts = []
for month, g in sig.groupby("month"):
    for m in key_metrics:
        if m not in g.columns:
            continue
        lt = batch_signal_lifts(g, [m], wing_k=5)
        if lt.empty:
            continue
        lt = lt.copy()
        lt.insert(0, "month", month)
        per_month_lifts.append(lt)
if per_month_lifts:
    pml = pd.concat(per_month_lifts, ignore_index=True)
    display(Markdown("### Key metric lifts by month (wing5)"))
    display(pml.round(4))
    pml.to_csv(OUT_DIR / "stress_months_key_lifts_by_month_wing5.csv", index=False)
"""
    ),
    md("## Wing5 detail: EOD-neg days — VIX / IV / Greeks"),
    code(
        """
w5s = sig.loc[sig["wing_k"] == 5].copy()
w5s["eod_neg"] = w5s["eod_return_pct"] < 0
cols = [
    "month", "week", "day", "eod_return_pct", "eod_neg",
    "pnl_0916_to_decision", "pnl_0930_to_decision", "pnl_0940_to_decision",
    "d_vix_0916", "d_vix_0930", "d_vix_0940",
    "d_pair_iv_0916", "d_pe_iv_0916", "d_ce_iv_0916",
    "d_abs_delta_sum_0916", "d_pe_gamma_0916", "d_ce_gamma_0916",
    "d_pe_vega_0940", "d_pe_gamma_0940",
    "d_spot_pct_0916", "both_iv_up_0916", "vix_up_0916",
    "vix_decision", "pair_iv_decision",
]
cols = [c for c in cols if c in w5s.columns]
display(Markdown("### EOD-negative days only"))
display(w5s.loc[w5s["eod_neg"], cols].sort_values(["month", "week", "day"]).round(4))
w5s[cols].to_csv(OUT_DIR / "stress_months_wing5_signals_side_by_side.csv", index=False)
"""
    ),
    md(
        """
## Simple rule screens (wings 2 / 4 / 5 / 8 / 10)

Precision/recall of binary flags → EOD neg, including delta / gamma / vega changes. Pooled across all stress months, then broken out by month for wing5.
"""
    ),
    code(
        """
RULE_WINGS = [2, 4, 5, 8, 10]
TAGS = [("0916", "09:16->09:45"), ("0930", "09:30->09:45"), ("0940", "09:40->09:45")]


def flag_stats(frame: pd.DataFrame, flag_col: str, label: str, wing_k: int, month: str | None = None) -> dict:
    s = frame.dropna(subset=["eod_return_pct", flag_col]).copy()
    y = s["eod_return_pct"] < 0
    f = s[flag_col].astype(bool)
    tp = int((f & y).sum()); fp = int((f & ~y).sum()); fn = int((~f & y).sum()); tn = int((~f & ~y).sum())
    out = {
        "wing_k": wing_k,
        "rule": label,
        "n_fire": int(f.sum()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_eod_neg": int(y.sum()),
        "n_days": int(len(s)),
    }
    if month is not None:
        out["month"] = month
    return out


def attach_rule_flags(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    for tag, _lab in TAGS:
        out[f"early_pnl_neg_{tag}"] = out[f"pnl_{tag}_to_decision"] < 0
        out[f"vix_up_{tag}_f"] = out[f"vix_up_{tag}"] == 1
        out[f"both_iv_up_{tag}_f"] = out[f"both_iv_up_{tag}"] == 1
        out[f"pair_iv_up_{tag}"] = out[f"d_pair_iv_{tag}"] > 0
        out[f"abs_delta_up_{tag}"] = out[f"d_abs_delta_sum_{tag}"] > 0
        out[f"pe_abs_delta_rise_{tag}"] = (
            out[f"d_pe_delta_{tag}"].notna()
            & (out[f"pe_delta_decision"].abs() > (out[f"pe_delta_decision"] - out[f"d_pe_delta_{tag}"]).abs())
        )
        out[f"ce_abs_delta_rise_{tag}"] = (
            out[f"d_ce_delta_{tag}"].notna()
            & (out[f"ce_delta_decision"].abs() > (out[f"ce_delta_decision"] - out[f"d_ce_delta_{tag}"]).abs())
        )
        out[f"pe_gamma_up_{tag}"] = out[f"d_pe_gamma_{tag}"] > 0
        out[f"ce_gamma_up_{tag}"] = out[f"d_ce_gamma_{tag}"] > 0
        out[f"either_gamma_up_{tag}"] = (out[f"d_pe_gamma_{tag}"] > 0) | (out[f"d_ce_gamma_{tag}"] > 0)
        out[f"both_gamma_up_{tag}"] = (out[f"d_pe_gamma_{tag}"] > 0) & (out[f"d_ce_gamma_{tag}"] > 0)
        out[f"pe_vega_up_{tag}"] = out[f"d_pe_vega_{tag}"] > 0
        out[f"ce_vega_up_{tag}"] = out[f"d_ce_vega_{tag}"] > 0
        out[f"either_vega_up_{tag}"] = (out[f"d_pe_vega_{tag}"] > 0) | (out[f"d_ce_vega_{tag}"] > 0)
        out[f"both_vega_up_{tag}"] = (out[f"d_pe_vega_{tag}"] > 0) & (out[f"d_ce_vega_{tag}"] > 0)
        out[f"combo_vix_iv_{tag}"] = (out[f"d_vix_{tag}"] > 0) & (out[f"d_pair_iv_{tag}"] > 0)
        out[f"combo_stress_{tag}"] = (out[f"d_vix_{tag}"] > 0) & (
            (out[f"d_pe_iv_{tag}"] > 0) | (out[f"d_ce_iv_{tag}"] > 0)
        )
        out[f"combo_vix_gamma_{tag}"] = (out[f"d_vix_{tag}"] > 0) & out[f"either_gamma_up_{tag}"]
        out[f"combo_vix_vega_{tag}"] = (out[f"d_vix_{tag}"] > 0) & out[f"either_vega_up_{tag}"]
        out[f"combo_iv_gamma_{tag}"] = (out[f"d_pair_iv_{tag}"] > 0) & out[f"either_gamma_up_{tag}"]
    return out


def rule_specs(tag: str, lab: str) -> list[tuple[str, str]]:
    return [
        (f"early_pnl_neg_{tag}", f"early pnl red ({lab})"),
        (f"vix_up_{tag}_f", f"VIX up ({lab})"),
        (f"both_iv_up_{tag}_f", f"both IV up ({lab})"),
        (f"pair_iv_up_{tag}", f"pair IV up ({lab})"),
        (f"abs_delta_up_{tag}", f"|delta| sum up ({lab})"),
        (f"pe_abs_delta_rise_{tag}", f"PE |delta| rise ({lab})"),
        (f"ce_abs_delta_rise_{tag}", f"CE |delta| rise ({lab})"),
        (f"pe_gamma_up_{tag}", f"PE gamma up ({lab})"),
        (f"ce_gamma_up_{tag}", f"CE gamma up ({lab})"),
        (f"either_gamma_up_{tag}", f"either gamma up ({lab})"),
        (f"both_gamma_up_{tag}", f"both gamma up ({lab})"),
        (f"pe_vega_up_{tag}", f"PE vega up ({lab})"),
        (f"ce_vega_up_{tag}", f"CE vega up ({lab})"),
        (f"either_vega_up_{tag}", f"either vega up ({lab})"),
        (f"both_vega_up_{tag}", f"both vega up ({lab})"),
        (f"combo_vix_iv_{tag}", f"VIX up & pair IV up ({lab})"),
        (f"combo_stress_{tag}", f"VIX up & either leg IV up ({lab})"),
        (f"combo_vix_gamma_{tag}", f"VIX up & either gamma up ({lab})"),
        (f"combo_vix_vega_{tag}", f"VIX up & either vega up ({lab})"),
        (f"combo_iv_gamma_{tag}", f"pair IV up & either gamma up ({lab})"),
    ]


# pooled across months
rules_rows = []
for wk in RULE_WINGS:
    sub = attach_rule_flags(sig.loc[sig["wing_k"] == wk])
    for tag, lab in TAGS:
        for col, name in rule_specs(tag, lab):
            if col in sub.columns:
                rules_rows.append(flag_stats(sub, col, name, wk))

rules_df = (
    pd.DataFrame(rules_rows)
    .sort_values(["wing_k", "precision", "recall", "n_fire"], ascending=[True, False, False, False])
)
rules_path = OUT_DIR / "stress_months_rule_screens_pooled.csv"
rules_df.to_csv(rules_path, index=False)
print("saved", rules_path, "rows", len(rules_df))

for wk in RULE_WINGS:
    display(Markdown(f"### Wing {wk} — top pooled rules"))
    display(rules_df.loc[rules_df["wing_k"] == wk].head(15).round(3))

display(Markdown("### Greek/delta rules with precision >= 0.5 and n_fire >= 5 (pooled)"))
greek_mask = (
    rules_df["rule"].str.contains("delta|gamma|vega", case=False)
    & (rules_df["precision"] >= 0.5)
    & (rules_df["n_fire"] >= 5)
)
display(rules_df.loc[greek_mask].round(3))

# by month, wing5 only
month_rows = []
for month, g0 in sig.loc[sig["wing_k"] == 5].groupby("month"):
    sub = attach_rule_flags(g0)
    for tag, lab in TAGS:
        for col, name in rule_specs(tag, lab):
            if col in sub.columns:
                month_rows.append(flag_stats(sub, col, name, 5, month=month))
rules_by_month = (
    pd.DataFrame(month_rows)
    .sort_values(["month", "precision", "recall"], ascending=[True, False, False])
)
rules_by_month.to_csv(OUT_DIR / "stress_months_rule_screens_wing5_by_month.csv", index=False)
for month in sorted(rules_by_month["month"].unique()):
    display(Markdown(f"### Wing5 — {month} top rules"))
    display(rules_by_month.loc[rules_by_month["month"] == month].head(12).round(3))
"""
    ),
    md(
        """
## Notes

- Weeks are labeled `{YYYY-MM}_W#` via `stress_months_weeks()` in `early_window_mtm.py`.
- Outputs under `data/models/v1/nifty/exploration_early_window_vs_eod/stress_months/`.
- Feb-only notebook remains: `explore_early_window_vs_eod_sign_feb2026.ipynb`.
- Election week (2024-06) is included for diagnosis; do not tune production on it alone.
"""
    ),
]

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "pygments_lexer": "ipython3"},
    },
    "nbformat": 4,
    "nbformat_minor": 5,
}

OUT.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("wrote", OUT, "cells", len(cells))
