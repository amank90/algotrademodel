"""Patch notebook rule-screen cell for multi-wing + greeks."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name("explore_early_window_vs_eod_sign_feb2026.ipynb")

NEW_MD = """## Simple rule screens (wings 2 / 4 / 5 / 8 / 10)

Precision/recall of binary flags → EOD neg, including **delta / gamma / vega** changes.
Also recomputes signals with `wing_k=2` included.
"""

NEW_CODE = r'''
RULE_WINGS = [2, 4, 5, 8, 10]
# ensure wing2 is in signal frame (recompute if missing)
if 2 not in set(sig["wing_k"].astype(int)):
    WING_KS_EXT = sorted(set(list(WING_KS) + RULE_WINGS))
    df_ext = compute_early_vs_eod(
        repo=REPO,
        weeks=feb2026_weeks(),
        wing_ks=WING_KS_EXT,
        decision_time=dt_time(9, 45),
        early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
        include_prior_eod=True,
    )
    sig = compute_early_signals(
        repo=REPO,
        weeks=feb2026_weeks(),
        wing_ks=WING_KS_EXT,
        decision_time=dt_time(9, 45),
        early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
        include_prior_eod=True,
        pnl_df=df_ext,
    )
    sig.to_csv(OUT_DIR / "feb2026_early_window_signals.csv", index=False)
    print("recomputed signals with wings", sorted(sig["wing_k"].unique()))

TAGS = [("0916", "09:16->09:45"), ("0930", "09:30->09:45"), ("0940", "09:40->09:45")]


def flag_stats(frame: pd.DataFrame, flag_col: str, label: str, wing_k: int) -> dict:
    s = frame.dropna(subset=["eod_return_pct", flag_col]).copy()
    y = s["eod_return_pct"] < 0
    f = s[flag_col].astype(bool)
    tp = int((f & y).sum()); fp = int((f & ~y).sum()); fn = int((~f & y).sum()); tn = int((~f & ~y).sum())
    return {
        "wing_k": wing_k,
        "rule": label,
        "n_fire": int(f.sum()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n_eod_neg": int(y.sum()),
        "n_days": int(len(s)),
    }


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
rules_path = OUT_DIR / "feb2026_rule_screens_wings_2_4_5_8_10.csv"
rules_df.to_csv(rules_path, index=False)
print("saved", rules_path, "rows", len(rules_df))

for wk in RULE_WINGS:
    display(Markdown(f"### Wing {wk} — top rules by precision"))
    display(rules_df.loc[rules_df["wing_k"] == wk].head(20).round(3))

display(Markdown("### Greek / delta rules with precision ≥ 0.5 and n_fire ≥ 3"))
greek_mask = rules_df["rule"].str.contains("delta|gamma|vega", case=False) & (rules_df["precision"] >= 0.5) & (rules_df["n_fire"] >= 3)
display(rules_df.loc[greek_mask].round(3))
'''


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    # expand WING_KS in compute cell if present
    for c in nb["cells"]:
        if c["cell_type"] != "code":
            continue
        src = "".join(c["source"])
        if src.startswith("WING_KS = [4, 5, 6, 8, 10]"):
            src = src.replace(
                "WING_KS = [4, 5, 6, 8, 10]",
                "WING_KS = [2, 4, 5, 6, 8, 10]",
            )
            c["source"] = [ln + "\n" for ln in src.split("\n")]
            if c["source"] and c["source"][-1] == "\n":
                c["source"].pop()

    # find rule screen cells
    rule_code_i = None
    rule_md_i = None
    for i, c in enumerate(nb["cells"]):
        s = "".join(c.get("source", []))
        if c["cell_type"] == "code" and "flag_stats" in s and "rules_df" in s:
            rule_code_i = i
        if c["cell_type"] == "markdown" and "Simple rule screens" in s:
            rule_md_i = i

    if rule_md_i is not None:
        nb["cells"][rule_md_i] = {
            "cell_type": "markdown",
            "metadata": {},
            "source": [ln + "\n" for ln in NEW_MD.strip("\n").split("\n")],
        }
    if rule_code_i is None:
        raise SystemExit("rule screen code cell not found")

    nb["cells"][rule_code_i] = {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [ln + "\n" for ln in NEW_CODE.strip("\n").split("\n")],
    }

    NB.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print("patched cell", rule_code_i, "md", rule_md_i)


if __name__ == "__main__":
    main()
