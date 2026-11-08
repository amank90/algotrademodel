"""Build multi-wing rule screens with VIX/IV/Greeks flags."""
from __future__ import annotations

import sys
from datetime import time as dt_time
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from early_window_mtm import compute_early_vs_eod, feb2026_weeks, find_repo_dir  # noqa: E402
from early_window_signals import compute_early_signals  # noqa: E402

REPO = find_repo_dir()
OUT = REPO / "data" / "models" / "v1" / "nifty" / "exploration_early_window_vs_eod" / "feb2026"
OUT.mkdir(parents=True, exist_ok=True)

# include wing2 as requested; keep existing set too
WING_KS = [2, 4, 5, 6, 8, 10]
RULE_WINGS = [2, 4, 5, 8, 10]
TAGS = [("0916", "09:16->09:45"), ("0930", "09:30->09:45"), ("0940", "09:40->09:45")]


def flag_stats(frame: pd.DataFrame, flag_col: str, label: str, wing_k: int) -> dict:
    s = frame.dropna(subset=["eod_return_pct", flag_col]).copy()
    y = s["eod_return_pct"] < 0
    f = s[flag_col].astype(bool)
    tp = int((f & y).sum())
    fp = int((f & ~y).sum())
    fn = int((~f & y).sum())
    tn = int((~f & ~y).sum())
    return {
        "wing_k": wing_k,
        "rule": label,
        "n_fire": int(f.sum()),
        "precision": tp / max(1, tp + fp),
        "recall": tp / max(1, tp + fn),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_eod_neg": int(y.sum()),
        "n_days": int(len(s)),
    }


def attach_rule_flags(frame: pd.DataFrame) -> pd.DataFrame:
    """Add boolean rule columns for each early window (inplace-safe copy)."""
    out = frame.copy()
    for tag, _lab in TAGS:
        out[f"early_pnl_neg_{tag}"] = out[f"pnl_{tag}_to_decision"] < 0
        out[f"vix_up_{tag}_f"] = out[f"vix_up_{tag}"] == 1
        out[f"both_iv_up_{tag}_f"] = out[f"both_iv_up_{tag}"] == 1
        out[f"pair_iv_up_{tag}"] = out[f"d_pair_iv_{tag}"] > 0
        out[f"abs_delta_up_{tag}"] = out[f"d_abs_delta_sum_{tag}"] > 0
        # |delta| increase per leg (short riskier if |Δ| rises)
        out[f"pe_abs_delta_rise_{tag}"] = (
            out[f"d_pe_delta_{tag}"].notna()
            & (
                out[f"pe_delta_decision"].abs()
                > (out[f"pe_delta_decision"] - out[f"d_pe_delta_{tag}"]).abs()
            )
        )
        out[f"ce_abs_delta_rise_{tag}"] = (
            out[f"d_ce_delta_{tag}"].notna()
            & (
                out[f"ce_delta_decision"].abs()
                > (out[f"ce_delta_decision"] - out[f"d_ce_delta_{tag}"]).abs()
            )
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


def build_rules(sig: pd.DataFrame, wings: list[int]) -> pd.DataFrame:
    rows: list[dict] = []
    for wk in wings:
        sub = attach_rule_flags(sig.loc[sig["wing_k"] == wk])
        if sub.empty:
            continue
        for tag, lab in TAGS:
            for col, name in rule_specs(tag, lab):
                if col in sub.columns:
                    rows.append(flag_stats(sub, col, name, wk))
    return pd.DataFrame(rows).sort_values(
        ["wing_k", "precision", "recall", "n_fire"], ascending=[True, False, False, False]
    )


def main() -> None:
    print("computing pnl...", flush=True)
    df = compute_early_vs_eod(
        repo=REPO,
        weeks=feb2026_weeks(),
        wing_ks=WING_KS,
        decision_time=dt_time(9, 45),
        early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
        include_prior_eod=True,
    )
    df.to_csv(OUT / "feb2026_early_window_vs_eod.csv", index=False)
    print("pnl", df.shape, flush=True)

    print("computing signals...", flush=True)
    sig = compute_early_signals(
        repo=REPO,
        weeks=feb2026_weeks(),
        wing_ks=WING_KS,
        decision_time=dt_time(9, 45),
        early_times=[dt_time(9, 16), dt_time(9, 30), dt_time(9, 40)],
        include_prior_eod=True,
        pnl_df=df,
    )
    sig.to_csv(OUT / "feb2026_early_window_signals.csv", index=False)
    print("signals", sig.shape, flush=True)

    rules = build_rules(sig, RULE_WINGS)
    path = OUT / "feb2026_rule_screens_wings_2_4_5_8_10.csv"
    rules.to_csv(path, index=False)
    print("saved", path, "rows", len(rules), flush=True)

    # top per wing
    for wk in RULE_WINGS:
        sub = rules.loc[rules["wing_k"] == wk].head(12)
        print(f"\n=== wing{wk} top12 ===", flush=True)
        print(sub.to_string(index=False), flush=True)

    # greek-only summary across wings (precision >= 0.5, n_fire>=3)
    greek_kw = ("delta", "gamma", "vega")
    g = rules.loc[
        rules["rule"].str.contains("|".join(greek_kw), case=False)
        & (rules["precision"] >= 0.5)
        & (rules["n_fire"] >= 3)
    ]
    print("\n=== greek rules precision>=0.5 n_fire>=3 ===", flush=True)
    print(g.to_string(index=False) if not g.empty else "(none)", flush=True)


if __name__ == "__main__":
    main()
