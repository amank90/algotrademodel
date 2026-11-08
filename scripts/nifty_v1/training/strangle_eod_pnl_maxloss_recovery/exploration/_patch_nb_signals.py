"""Patch explore_early_window_vs_eod_sign_feb2026.ipynb with VIX/IV/Greeks tables."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name("explore_early_window_vs_eod_sign_feb2026.ipynb")


def md(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    src = [ln + "\n" for ln in lines]
    if src:
        src[-1] = src[-1].rstrip("\n") + ("\n" if not src[-1].endswith("\n") else "")
    return {"cell_type": "markdown", "metadata": {}, "source": src}


def code(text: str) -> dict:
    lines = text.strip("\n").split("\n")
    src = [ln + "\n" for ln in lines]
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src,
    }


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    nb["cells"][0] = md(
        """
# Explore: early-window signals vs EOD sign — Feb 2026

For weeks where **EOD short-strangle return is often negative**, check whether moves **before 09:45** already show stress.

## Setup

1. At **09:45**, pick balanced wing (`wing_k` ∈ {4,5,6,8,10}) → freeze **PE / CE / expiry**.
2. **Table A / B** — premium MTM / EOD return:
   - prior EOD / 09:16 / 09:30 / 09:40 → 09:45
   - EOD from short @09:45
3. **Extra signal tables** (same windows, same frozen wing):
   - **India VIX** Δ
   - **PE/CE IV** and **pair IV** Δ
   - **Greeks**: delta / |Δ| sum, gamma, vega
   - **Spot** Δ / %
   - Lift: median on EOD-neg vs EOD-pos days

Same slip / lot / capital as targets: 0.5%/leg, lot 65, capital ₹225k.
"""
    )

    # patch imports
    src = "".join(nb["cells"][1]["source"])
    if "early_window_signals" not in src:
        old = """from early_window_mtm import (
    compute_early_vs_eod,
    early_vs_eod_sign_stats,
    feb2026_weeks,
    filter_eod_negative_days,
    find_repo_dir,
    pivot_pnl,
)
"""
        new = """from early_window_mtm import (
    compute_early_vs_eod,
    early_vs_eod_sign_stats,
    feb2026_weeks,
    filter_eod_negative_days,
    find_repo_dir,
    pivot_pnl,
)
from early_window_signals import (
    batch_signal_lifts,
    compute_early_signals,
)
"""
        if old not in src:
            raise SystemExit("import block not found")
        src = src.replace(old, new)
        nb["cells"][1]["source"] = [ln + "\n" for ln in src.split("\n")]
        if nb["cells"][1]["source"] and nb["cells"][1]["source"][-1] == "\n":
            nb["cells"][1]["source"].pop()
        nb["cells"][1]["execution_count"] = None
        nb["cells"][1]["outputs"] = []

    new_cells = [
        md(
            """
## VIX / IV / Greeks / Spot — same early windows → 09:45

Compute deltas on the **same frozen wing** as Table A. Positive `d_vix` / `d_pair_iv` = fear rising into 09:45.
"""
        ),
        code(
            """
sig = compute_early_signals(
    repo=REPO,
    weeks=feb2026_weeks(),
    wing_ks=WING_KS,
    decision_time=dt_time(9, 45),
    early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
    include_prior_eod=True,
    pnl_df=df,  # reuse Table A/B already computed
)
sig_path = OUT_DIR / "feb2026_early_window_signals.csv"
sig.to_csv(sig_path, index=False)
print("signals", sig.shape, "->", sig_path)
display(sig.head(2))
"""
        ),
        md("### Signal pivots by day × wing (09:16 → 09:45)"),
        code(
            """
SIGNAL_PIVOTS_0916 = [
    ("d_vix_0916", "Delta India VIX 09:16->09:45"),
    ("d_pair_iv_0916", "Delta pair IV (mean PE/CE) 09:16->09:45"),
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
        md("### Same signals for 09:30→09:45, 09:40→09:45, prior EOD→09:45"),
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
## Lift: do signals separate EOD-neg vs EOD-pos? (wing5)

`lift_med` = median(EOD-neg days) − median(EOD-pos days). Large |lift| = useful separator.
"""
        ),
        code(
            """
METRIC_COLS = []
for tag in ["0916", "0930", "0940", "prior_eod"]:
    METRIC_COLS.extend([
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
    ])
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
display(Markdown("### Top |lift| metrics (wing5)"))
display(lift.head(25).round(4))
lift.to_csv(OUT_DIR / "feb2026_signal_lift_wing5.csv", index=False)
"""
        ),
        md("## Wing5 detail: EOD-neg days only — VIX / IV / Greeks"),
        code(
            """
w5s = sig.loc[sig["wing_k"] == 5].copy()
w5s["eod_neg"] = w5s["eod_return_pct"] < 0
cols = [
    "week", "day", "eod_return_pct", "eod_neg",
    "pnl_0916_to_decision", "pnl_0930_to_decision", "pnl_0940_to_decision",
    "d_vix_0916", "d_vix_0930", "d_vix_0940",
    "d_pair_iv_0916", "d_pe_iv_0916", "d_ce_iv_0916",
    "d_abs_delta_sum_0916", "d_pe_gamma_0916", "d_ce_gamma_0916",
    "d_spot_pct_0916", "both_iv_up_0916", "vix_up_0916",
    "vix_decision", "pair_iv_decision",
]
cols = [c for c in cols if c in w5s.columns]
display(Markdown("### All days (wing5)"))
display(w5s[cols].sort_values(["week", "day"]).round(4))
display(Markdown("### EOD-negative days only"))
display(w5s.loc[w5s["eod_neg"], cols].sort_values(["week", "day"]).round(4))
w5s[cols].to_csv(OUT_DIR / "feb2026_wing5_signals_side_by_side.csv", index=False)
"""
        ),
        md(
            """
## Simple rule screens (wing5)

Precision/recall of binary flags → EOD neg.
"""
        ),
        code(
            """
def flag_stats(frame: pd.DataFrame, flag_col: str, label: str) -> dict:
    s = frame.dropna(subset=["eod_return_pct", flag_col]).copy()
    y = s["eod_return_pct"] < 0
    f = s[flag_col].astype(bool)
    tp = int((f & y).sum()); fp = int((f & ~y).sum()); fn = int((~f & y).sum()); tn = int((~f & ~y).sum())
    return {
        "rule": label,
        "n_fire": int(f.sum()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }

w5r = sig.loc[sig["wing_k"] == 5].copy()
rules = []
for tag, lab in [("0916", "09:16->09:45"), ("0930", "09:30->09:45"), ("0940", "09:40->09:45")]:
    w5r[f"early_pnl_neg_{tag}"] = w5r[f"pnl_{tag}_to_decision"] < 0
    w5r[f"vix_up_{tag}_f"] = w5r[f"vix_up_{tag}"] == 1
    w5r[f"both_iv_up_{tag}_f"] = w5r[f"both_iv_up_{tag}"] == 1
    w5r[f"pair_iv_up_{tag}"] = w5r[f"d_pair_iv_{tag}"] > 0
    w5r[f"abs_delta_up_{tag}"] = w5r[f"d_abs_delta_sum_{tag}"] > 0
    w5r[f"combo_vix_iv_{tag}"] = (w5r[f"d_vix_{tag}"] > 0) & (w5r[f"d_pair_iv_{tag}"] > 0)
    w5r[f"combo_stress_{tag}"] = (
        (w5r[f"d_vix_{tag}"] > 0) & ((w5r[f"d_pe_iv_{tag}"] > 0) | (w5r[f"d_ce_iv_{tag}"] > 0))
    )
    for col, name in [
        (f"early_pnl_neg_{tag}", f"early pnl red ({lab})"),
        (f"vix_up_{tag}_f", f"VIX up ({lab})"),
        (f"both_iv_up_{tag}_f", f"both IV up ({lab})"),
        (f"pair_iv_up_{tag}", f"pair IV up ({lab})"),
        (f"abs_delta_up_{tag}", f"|delta| sum up ({lab})"),
        (f"combo_vix_iv_{tag}", f"VIX up & pair IV up ({lab})"),
        (f"combo_stress_{tag}", f"VIX up & either leg IV up ({lab})"),
    ]:
        if col in w5r.columns:
            rules.append(flag_stats(w5r, col, name))

rules_df = pd.DataFrame(rules).sort_values(["precision", "recall"], ascending=False)
display(rules_df.round(3))
rules_df.to_csv(OUT_DIR / "feb2026_rule_screens_wing5.csv", index=False)
"""
        ),
        md(
            """
## Notes / next months

- Re-run with another `weeks=` dict using `compute_early_vs_eod` + `compute_early_signals`.
- Prior-EOD → 09:45 premium is usually **green** (theta); use **IV/VIX** overnight gaps instead for stress.
- Combine features start at 09:45; early VIX/IV/greeks come from raw India VIX + option processed tape.
- Early green + EOD red ⇒ damage mostly **after** 09:45; combine with post-open path / recovery head.
"""
        ),
    ]

    # drop old trailing notes if present, keep cells through last content before notes
    # Find last markdown that starts with "## Notes"
    cut = len(nb["cells"])
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", []))
        if c["cell_type"] == "markdown" and s.lstrip().startswith("## Notes"):
            cut = i
            break
    nb["cells"] = nb["cells"][:cut] + new_cells

    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("patched", NB, "cells=", len(nb["cells"]))


if __name__ == "__main__":
    main()
