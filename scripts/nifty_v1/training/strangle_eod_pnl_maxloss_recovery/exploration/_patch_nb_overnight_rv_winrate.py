"""Patch stress-months notebook: overnight rules + RV/IV-RV + winrate."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name("explore_early_window_vs_eod_sign_stress_months.ipynb")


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


ENRICH_MD = """
## Enrich: RV, IV−RV, overnight rules, wing win-rates

**RV duration vs IV (recommendation):**
- Option `pair_iv` is ~DTE-horizon implied vol (annualized decimal).
- Best single compare: **`pair_iv − RV_1d`** (same annualization; day-scale RV vs short-dated IV).
- Secondary: `pair_iv − RV_1h` for morning regime.
- Avoid `IV − RV_5m` as primary — 5m RV is micro-noise vs option IV.

**RV expansion:** `RV_5m / RV_15m` at 09:45 (and change from 09:16). >1 ⇒ short-horizon vol spiking.

**Wing win-rate:** from target EOD history, no leakage (only days before today):
- `wing_win_yday`, `wing_winrate_7d`, `wing_winrate_20d`, `wing_winrate_1d_minus_7d`
"""

ENRICH_CODE = r'''
from early_window_signals import enrich_sig_rv_iv_winrate

sig = enrich_sig_rv_iv_winrate(sig, repo=REPO, decision_time=dt_time(9, 45), early_time=dt_time(9, 16))
sig_path = OUT_DIR / "stress_months_early_window_signals_enriched.csv"
sig.to_csv(sig_path, index=False)
print("enriched", sig.shape, "->", sig_path)

# quick sanity
show = [
    "month", "day", "wing_k", "eod_return_pct",
    "pair_iv_decision", "rv_1d_decision", "pair_iv_minus_rv_1d",
    "rv_5m_decision", "rv_15m_decision", "rv5_over_rv15_decision",
    "wing_win_yday", "wing_winrate_7d", "wing_winrate_20d", "wing_winrate_1d_minus_7d",
]
show = [c for c in show if c in sig.columns]
display(sig.loc[sig["wing_k"] == 5, show].head(8).round(4))
'''

LIFT_EXTRA = r'''
# --- re-run lift including overnight + RV/IV-RV + winrate ---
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
    # RV / IV-RV
    "rv_5m_decision", "rv_15m_decision", "rv_1h_decision", "rv_1d_decision",
    "rv5_over_rv15_decision", "d_rv5_over_rv15_0916",
    "pair_iv_minus_rv_1d", "pair_iv_minus_rv_1h",
    "d_rv_1d_prior_eod", "d_rv_5m_0916", "d_rv_15m_0916",
    "iv_rich_vs_rv1d", "rv5_expands_vs_rv15",
    # win-rate
    "wing_win_yday", "wing_winrate_7d", "wing_winrate_20d", "wing_winrate_1d_minus_7d",
]
lift = batch_signal_lifts(sig, METRIC_COLS, wing_k=5)
display(Markdown("### Top |lift| (wing5) — includes overnight + RV + winrate"))
display(lift.head(35).round(4))
lift.to_csv(OUT_DIR / "stress_months_signal_lift_wing5.csv", index=False)

rv_like = lift.loc[lift["metric"].str.contains("rv|iv_minus|win_", case=False)]
display(Markdown("### RV / IV−RV / winrate lifts only"))
display(rv_like.round(4))
'''

RULES_MD = """
## Simple rule screens (wings 2 / 4 / 5 / 8 / 10) — includes overnight

Precision/recall of binary flags → EOD neg.
Windows: **prior EOD→09:45**, 09:16, 09:30, 09:40, plus RV/IV−RV and wing win-rate flags.
"""

RULES_CODE = r'''
RULE_WINGS = [2, 4, 5, 8, 10]
TAGS = [
    ("prior_eod", "prior EOD->09:45"),
    ("0916", "09:16->09:45"),
    ("0930", "09:30->09:45"),
    ("0940", "09:40->09:45"),
]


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
        # premium only exists for same-day tags + prior_eod pnl column
        pnl_col = "pnl_prior_eod_to_decision" if tag == "prior_eod" else f"pnl_{tag}_to_decision"
        if pnl_col in out.columns:
            out[f"early_pnl_neg_{tag}"] = out[pnl_col] < 0
        if f"vix_up_{tag}" in out.columns:
            out[f"vix_up_{tag}_f"] = out[f"vix_up_{tag}"] == 1
        if f"both_iv_up_{tag}" in out.columns:
            out[f"both_iv_up_{tag}_f"] = out[f"both_iv_up_{tag}"] == 1
        if f"d_pair_iv_{tag}" in out.columns:
            out[f"pair_iv_up_{tag}"] = out[f"d_pair_iv_{tag}"] > 0
        if f"d_abs_delta_sum_{tag}" in out.columns:
            out[f"abs_delta_up_{tag}"] = out[f"d_abs_delta_sum_{tag}"] > 0
        if f"d_pe_delta_{tag}" in out.columns and "pe_delta_decision" in out.columns:
            out[f"pe_abs_delta_rise_{tag}"] = (
                out[f"d_pe_delta_{tag}"].notna()
                & (out["pe_delta_decision"].abs() > (out["pe_delta_decision"] - out[f"d_pe_delta_{tag}"]).abs())
            )
        if f"d_ce_delta_{tag}" in out.columns and "ce_delta_decision" in out.columns:
            out[f"ce_abs_delta_rise_{tag}"] = (
                out[f"d_ce_delta_{tag}"].notna()
                & (out["ce_delta_decision"].abs() > (out["ce_delta_decision"] - out[f"d_ce_delta_{tag}"]).abs())
            )
        for leg in ("pe", "ce"):
            if f"d_{leg}_gamma_{tag}" in out.columns:
                out[f"{leg}_gamma_up_{tag}"] = out[f"d_{leg}_gamma_{tag}"] > 0
            if f"d_{leg}_vega_{tag}" in out.columns:
                out[f"{leg}_vega_up_{tag}"] = out[f"d_{leg}_vega_{tag}"] > 0
        if f"d_pe_gamma_{tag}" in out.columns and f"d_ce_gamma_{tag}" in out.columns:
            out[f"either_gamma_up_{tag}"] = (out[f"d_pe_gamma_{tag}"] > 0) | (out[f"d_ce_gamma_{tag}"] > 0)
            out[f"both_gamma_up_{tag}"] = (out[f"d_pe_gamma_{tag}"] > 0) & (out[f"d_ce_gamma_{tag}"] > 0)
        if f"d_pe_vega_{tag}" in out.columns and f"d_ce_vega_{tag}" in out.columns:
            out[f"either_vega_up_{tag}"] = (out[f"d_pe_vega_{tag}"] > 0) | (out[f"d_ce_vega_{tag}"] > 0)
            out[f"both_vega_up_{tag}"] = (out[f"d_pe_vega_{tag}"] > 0) & (out[f"d_ce_vega_{tag}"] > 0)
        if f"d_vix_{tag}" in out.columns and f"d_pair_iv_{tag}" in out.columns:
            out[f"combo_vix_iv_{tag}"] = (out[f"d_vix_{tag}"] > 0) & (out[f"d_pair_iv_{tag}"] > 0)
        if f"d_vix_{tag}" in out.columns and f"d_pe_iv_{tag}" in out.columns:
            out[f"combo_stress_{tag}"] = (out[f"d_vix_{tag}"] > 0) & (
                (out[f"d_pe_iv_{tag}"] > 0) | (out[f"d_ce_iv_{tag}"] > 0)
            )
        if f"d_vix_{tag}" in out.columns and f"either_gamma_up_{tag}" in out.columns:
            out[f"combo_vix_gamma_{tag}"] = (out[f"d_vix_{tag}"] > 0) & out[f"either_gamma_up_{tag}"]
        if f"d_vix_{tag}" in out.columns and f"either_vega_up_{tag}" in out.columns:
            out[f"combo_vix_vega_{tag}"] = (out[f"d_vix_{tag}"] > 0) & out[f"either_vega_up_{tag}"]
        if f"d_pair_iv_{tag}" in out.columns and f"either_gamma_up_{tag}" in out.columns:
            out[f"combo_iv_gamma_{tag}"] = (out[f"d_pair_iv_{tag}"] > 0) & out[f"either_gamma_up_{tag}"]
        # overnight spot / RV specific
        if tag == "prior_eod":
            if "d_spot_pct_prior_eod" in out.columns:
                out["spot_down_prior_eod"] = out["d_spot_pct_prior_eod"] < 0
            if "d_rv_1d_prior_eod" in out.columns:
                out["rv1d_up_prior_eod"] = out["d_rv_1d_prior_eod"] > 0
    # global RV / winrate flags (decision-time)
    if "iv_rich_vs_rv1d" in out.columns:
        out["iv_rich_vs_rv1d_f"] = out["iv_rich_vs_rv1d"] == 1
    if "rv5_expands_vs_rv15" in out.columns:
        out["rv5_expands_vs_rv15_f"] = out["rv5_expands_vs_rv15"] == 1
    if "rv5_expands_more_0916" in out.columns:
        out["rv5_expands_more_0916_f"] = out["rv5_expands_more_0916"] == 1
    if "wing_win_yday_flag" in out.columns:
        out["wing_lose_yday"] = out["wing_win_yday_flag"] == 0
    if "wing_cold_7d" in out.columns:
        out["wing_cold_7d_f"] = out["wing_cold_7d"] == 1
    if "wing_winrate_1d_minus_7d" in out.columns:
        out["wing_yday_worse_than_7d"] = out["wing_winrate_1d_minus_7d"] < 0
    return out


def rule_specs(tag: str, lab: str) -> list[tuple[str, str]]:
    specs = [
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
    if tag == "prior_eod":
        specs.extend([
            ("spot_down_prior_eod", "spot down overnight"),
            ("rv1d_up_prior_eod", "RV_1d up overnight"),
        ])
    return specs


GLOBAL_RULES = [
    ("iv_rich_vs_rv1d_f", "IV rich vs RV_1d (pair_iv > RV_1d)"),
    ("rv5_expands_vs_rv15_f", "RV_5m > RV_15m at decision"),
    ("rv5_expands_more_0916_f", "RV5/RV15 expands 09:16->09:45"),
    ("wing_lose_yday", "wing lost yesterday"),
    ("wing_cold_7d_f", "wing winrate_7d < 0.5"),
    ("wing_yday_worse_than_7d", "yday win < 7d winrate"),
    ("wing_hot_yday_cold_7d", "won yday but cold 7d"),
]

rules_rows = []
for wk in RULE_WINGS:
    sub = attach_rule_flags(sig.loc[sig["wing_k"] == wk])
    for tag, lab in TAGS:
        for col, name in rule_specs(tag, lab):
            if col in sub.columns:
                rules_rows.append(flag_stats(sub, col, name, wk))
    for col, name in GLOBAL_RULES:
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
    display(Markdown(f"### Wing {wk} — top pooled rules (incl overnight / RV / winrate)"))
    display(rules_df.loc[rules_df["wing_k"] == wk].head(20).round(3))

display(Markdown("### Overnight-only rules (all wings)"))
display(rules_df.loc[rules_df["rule"].str.contains("overnight|prior EOD", case=False)].round(3))

display(Markdown("### RV / IV−RV / winrate rules (all wings)"))
display(rules_df.loc[rules_df["rule"].str.contains("RV_|IV rich|winrate|yday|yesterday|cold|won yday", case=False)].round(3))

# by month wing5
month_rows = []
for month, g0 in sig.loc[sig["wing_k"] == 5].groupby("month"):
    sub = attach_rule_flags(g0)
    for tag, lab in TAGS:
        for col, name in rule_specs(tag, lab):
            if col in sub.columns:
                month_rows.append(flag_stats(sub, col, name, 5, month=month))
    for col, name in GLOBAL_RULES:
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
'''


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    # patch imports cell to include enrich
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if "from early_window_signals import" in src and "enrich_sig_rv_iv_winrate" not in src:
            src = src.replace(
                "from early_window_signals import (\n    batch_signal_lifts,\n    compute_early_signals,\n)",
                "from early_window_signals import (\n    batch_signal_lifts,\n    compute_early_signals,\n    enrich_sig_rv_iv_winrate,\n)",
            )
            c["source"] = [ln + "\n" for ln in src.split("\n")]
            if c["source"] and c["source"][-1] == "\n":
                c["source"].pop()

    # find rule markdown/code and lift code
    rule_md_i = rule_code_i = lift_code_i = sig_code_i = None
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", []))
        if c["cell_type"] == "markdown" and "Simple rule screens" in s:
            rule_md_i = i
        if c["cell_type"] == "code" and "RULE_WINGS" in s and "flag_stats" in s:
            rule_code_i = i
        if c["cell_type"] == "code" and "METRIC_COLS" in s and "batch_signal_lifts" in s:
            lift_code_i = i
        if c["cell_type"] == "code" and "compute_early_signals(" in s and "sig =" in s:
            sig_code_i = i

    if rule_md_i is not None:
        nb["cells"][rule_md_i] = md(RULES_MD)
    if rule_code_i is not None:
        nb["cells"][rule_code_i] = code(RULES_CODE)
    if lift_code_i is not None:
        # append re-lift after existing lift cell content by replacing
        nb["cells"][lift_code_i] = code(
            "".join(nb["cells"][lift_code_i]["source"]).rstrip()
            + "\n\n"
            + LIFT_EXTRA.strip("\n")
            if False
            else LIFT_EXTRA
        )
        # actually just replace with original key parts + extra — simpler: replace fully with load from earlier METRIC + extra
        # Keep a compact lift cell:
        nb["cells"][lift_code_i] = code(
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
display(Markdown("### Top |lift| metrics (wing5, early signals only — run enrich cell first for RV/winrate)"))
display(lift.head(30).round(4))
lift.to_csv(OUT_DIR / "stress_months_signal_lift_wing5.csv", index=False)
"""
        )

    # insert enrich + post-enrich lift before rule screens
    insert_at = rule_md_i if rule_md_i is not None else len(nb["cells"]) - 1
    new_cells = [
        md(ENRICH_MD),
        code(ENRICH_CODE),
        md("## Lift after enrich (overnight continuous + RV + winrate)"),
        code(LIFT_EXTRA),
    ]
    # avoid duplicate insert if already patched
    already = any(
        "enrich_sig_rv_iv_winrate" in "".join(c.get("source", []))
        for c in nb["cells"]
        if c["cell_type"] == "code"
    )
    if not already:
        nb["cells"] = nb["cells"][:insert_at] + new_cells + nb["cells"][insert_at:]
    else:
        # still refresh rule cells; find enrich code cell and update
        for i, c in enumerate(nb["cells"]):
            s = "".join(c.get("source", []))
            if "enrich_sig_rv_iv_winrate(sig" in s:
                nb["cells"][i] = code(ENRICH_CODE)
            if "RV / IV−RV / winrate lifts only" in s or (
                c["cell_type"] == "code" and "pair_iv_minus_rv_1d" in s and "batch_signal_lifts" in s
            ):
                nb["cells"][i] = code(LIFT_EXTRA)

    # re-find and set rules after possible insert
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", []))
        if c["cell_type"] == "markdown" and "Simple rule screens" in s:
            nb["cells"][i] = md(RULES_MD)
        if c["cell_type"] == "code" and "RULE_WINGS" in s and "flag_stats" in s:
            nb["cells"][i] = code(RULES_CODE)

    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("patched", NB, "cells", len(nb["cells"]))


if __name__ == "__main__":
    main()
