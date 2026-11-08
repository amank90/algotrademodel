"""Compute Feb 2026 early-window VIX/IV/Greeks signals and dump tables."""
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from early_window_mtm import (  # noqa: E402
    compute_early_vs_eod,
    feb2026_weeks,
    find_repo_dir,
)
from early_window_signals import batch_signal_lifts, compute_early_signals  # noqa: E402

REPO = find_repo_dir()
OUT = REPO / "data" / "models" / "v1" / "nifty" / "exploration_early_window_vs_eod" / "feb2026"
OUT.mkdir(parents=True, exist_ok=True)
WING_KS = [4, 5, 6, 8, 10]

print("computing pnl...")
df = compute_early_vs_eod(
    repo=REPO,
    weeks=feb2026_weeks(),
    wing_ks=WING_KS,
    decision_time=dt_time(9, 45),
    early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
    include_prior_eod=True,
)
print("pnl", df.shape)

print("computing signals...")
sig = compute_early_signals(
    repo=REPO,
    weeks=feb2026_weeks(),
    wing_ks=WING_KS,
    decision_time=dt_time(9, 45),
    early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
    include_prior_eod=True,
    pnl_df=df,
)
sig_path = OUT / "feb2026_early_window_signals.csv"
sig.to_csv(sig_path, index=False)
print("signals", sig.shape, "->", sig_path)

METRIC_COLS = []
for tag in ["0916", "0930", "0940", "prior_eod"]:
    METRIC_COLS.extend(
        [
            f"d_vix_{tag}",
            f"d_pair_iv_{tag}",
            f"d_pe_iv_{tag}",
            f"d_ce_iv_{tag}",
            f"d_abs_delta_sum_{tag}",
            f"d_pe_gamma_{tag}",
            f"d_ce_gamma_{tag}",
            f"d_pe_vega_{tag}",
            f"d_ce_vega_{tag}",
            f"d_spot_pct_{tag}",
            f"both_iv_up_{tag}",
            f"vix_up_{tag}",
        ]
    )
METRIC_COLS += [
    "vix_decision",
    "pair_iv_decision",
    "abs_delta_sum_decision",
    "pnl_0916_to_decision",
    "pnl_0930_to_decision",
    "pnl_0940_to_decision",
    "pnl_prior_eod_to_decision",
]

lift = batch_signal_lifts(sig, METRIC_COLS, wing_k=5)
lift_path = OUT / "feb2026_signal_lift_wing5.csv"
lift.to_csv(lift_path, index=False)
print("lift top12:")
print(lift.head(12).to_string(index=False))

w5 = sig.loc[sig["wing_k"] == 5].copy()
w5["eod_neg"] = w5["eod_return_pct"] < 0
cols = [
    c
    for c in [
        "week",
        "day",
        "eod_return_pct",
        "eod_neg",
        "d_vix_0916",
        "d_pair_iv_0916",
        "d_pe_iv_0916",
        "d_ce_iv_0916",
        "d_abs_delta_sum_0916",
        "d_spot_pct_0916",
        "vix_up_0916",
        "both_iv_up_0916",
        "vix_decision",
        "pair_iv_decision",
    ]
    if c in w5.columns
]
side = OUT / "feb2026_wing5_signals_side_by_side.csv"
w5[cols].sort_values(["week", "day"]).to_csv(side, index=False)
print("n_neg", int(w5["eod_neg"].sum()), "/", len(w5))
print("EOD-neg wing5:")
print(w5.loc[w5["eod_neg"], cols].to_string(index=False))

# rule screens
def flag_stats(frame, flag_col, label):
    s = frame.dropna(subset=["eod_return_pct", flag_col]).copy()
    y = s["eod_return_pct"] < 0
    f = s[flag_col].astype(bool)
    tp = int((f & y).sum())
    fp = int((f & ~y).sum())
    fn = int((~f & y).sum())
    tn = int((~f & ~y).sum())
    return {
        "rule": label,
        "n_fire": int(f.sum()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


w5r = sig.loc[sig["wing_k"] == 5].copy()
rules = []
for tag, lab in [("0916", "09:16->09:45"), ("0930", "09:30->09:45"), ("0940", "09:40->09:45")]:
    w5r[f"early_pnl_neg_{tag}"] = w5r[f"pnl_{tag}_to_decision"] < 0
    w5r[f"vix_up_{tag}_f"] = w5r[f"vix_up_{tag}"] == 1
    w5r[f"both_iv_up_{tag}_f"] = w5r[f"both_iv_up_{tag}"] == 1
    w5r[f"pair_iv_up_{tag}"] = w5r[f"d_pair_iv_{tag}"] > 0
    w5r[f"combo_vix_iv_{tag}"] = (w5r[f"d_vix_{tag}"] > 0) & (w5r[f"d_pair_iv_{tag}"] > 0)
    for col, name in [
        (f"early_pnl_neg_{tag}", f"early pnl red ({lab})"),
        (f"vix_up_{tag}_f", f"VIX up ({lab})"),
        (f"both_iv_up_{tag}_f", f"both IV up ({lab})"),
        (f"pair_iv_up_{tag}", f"pair IV up ({lab})"),
        (f"combo_vix_iv_{tag}", f"VIX up & pair IV up ({lab})"),
    ]:
        rules.append(flag_stats(w5r, col, name))

rules_df = __import__("pandas").DataFrame(rules).sort_values(
    ["precision", "recall"], ascending=False
)
rules_path = OUT / "feb2026_rule_screens_wing5.csv"
rules_df.to_csv(rules_path, index=False)
print("rules top:")
print(rules_df.head(10).to_string(index=False))
print("done")
