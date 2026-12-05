from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import pandas as pd

REPO = Path(r"C:\Users\gargk\Documents\algotrade_study_new")
sys.path.insert(
    0,
    str(REPO / "algotrademodel/scripts/nifty_v1/training/strangle_new_strategy_model/training"),
)
import train_strangle_new_strategy_lib as T

common = dict(
    train_months=6,
    fit_frac=0.75,
    val_split_mode="random",
    val_split_seed=42,
    nearest_only=True,
    target_min_winrate=0.55,
    target_min_trade_rate=0.20,
    target_max_trade_rate=0.50,
)

WEEKS = {
    "w2": dict(
        train_start=pd.Timestamp("2023-02-11"),
        train_end=pd.Timestamp("2023-08-11"),
        oot_mon=pd.Timestamp("2023-08-14"),
        oot_fri=pd.Timestamp("2023-08-18"),
        out_name="oot_aug2023_w2",
        groups={
            "entry_90m": ("strangle_fwd_binary_lean_0945_1315_5m_y90_aug2023_w2_6m", 0.1, "90m"),
            "entry_120m": ("strangle_fwd_binary_lean_0945_1315_5m_y120_aug2023_w2_6m", 0.15, "120m"),
            "path_hold": ("strangle_path_binary_lean_0945_1400_5m_y_exit_aug2023_w2_6m", 0.2, "path"),
        },
    ),
    "w3": dict(
        train_start=pd.Timestamp("2023-02-18"),
        train_end=pd.Timestamp("2023-08-18"),
        oot_mon=pd.Timestamp("2023-08-21"),
        oot_fri=pd.Timestamp("2023-08-25"),
        out_name="oot_aug2023_w3",
        groups={
            "entry_90m": ("strangle_fwd_binary_lean_0945_1315_5m_y90_aug2023_w3_6m", 0.1, "90m"),
            "entry_120m": ("strangle_fwd_binary_lean_0945_1315_5m_y120_aug2023_w3_6m", 0.15, "120m"),
            "path_hold": ("strangle_path_binary_lean_0945_1400_5m_y_exit_aug2023_w3_6m", 0.2, "path"),
        },
    ),
}


def make_cfg(group, thr, kind, oot_mon, oot_fri):
    kw = dict(
        common,
        model_group=group,
        pos_threshold=thr,
        oot_first_monday=oot_mon,
        data_through=oot_fri,
    )
    if kind == "90m":
        return T.cfg_entry_90m(REPO, **kw)
    if kind == "120m":
        return T.cfg_entry_120m(REPO, **kw)
    return T.cfg_path_hold(REPO, **kw)


prob_rows = []

for week, meta in WEEKS.items():
    print("\n" + "=" * 80)
    print(
        f"WEEK {week.upper()}  train {meta['train_start'].date()}->{meta['train_end'].date()}  "
        f"OOT {meta['oot_mon'].date()}->{meta['oot_fri'].date()}"
    )
    print("=" * 80)
    for head, (group, thr_lab, kind) in meta["groups"].items():
        cfg = make_cfg(group, thr_lab, kind, meta["oot_mon"], meta["oot_fri"])
        out = cfg.model_dir / meta["out_name"]
        summary = json.loads((out / "summary.json").read_text())
        thr = float(summary["chosen_thr"])
        imp = pd.read_csv(out / "importance_binary.csv").head(15)
        print(
            f"\n--- {head} | label>{thr_lab} | chosen_thr={thr:.2f} | "
            f"pos_rate_train={summary['pos_rate_train']:.3f} "
            f"pos_rate_oot={summary['pos_rate_oot']:.3f} ---"
        )
        print(imp[["rank", "feature", "gain", "gain_share", "split"]].to_string(index=False))

        with open(out / "lgbm_binary_pos.pkl", "rb") as f:
            model = pickle.load(f)
        feature_cols = pd.read_csv(out / "features.csv")["feature"].tolist()
        cat_features = [
            c for c in feature_cols if c == "day_of_week" or c.endswith("__day_of_week")
        ]

        raw = T.load_combine_span(cfg, meta["train_start"], meta["oot_fri"])
        train_df = raw.loc[
            (raw["TradeDate"] >= meta["train_start"].normalize())
            & (raw["TradeDate"] <= meta["train_end"].normalize())
        ].copy()
        oot_df = raw.loc[
            (raw["TradeDate"] >= meta["oot_mon"].normalize())
            & (raw["TradeDate"] <= meta["oot_fri"].normalize())
        ].copy()
        _, val_df, _, _ = T.split_fit_val(train_df, cfg)

        for split_name, df in (("val", val_df), ("oot", oot_df)):
            X, _ = T.xy(df, feature_cols, cfg.label_col, cat_features)
            p = T.predict_proba(model, X)
            stats = T.summarize_pred_distribution(p, name=f"{week}/{head}/{split_name}")
            stats["week"] = week
            stats["head"] = head
            stats["split"] = split_name
            stats["chosen_thr"] = thr
            stats["pos_rate_label"] = float(df[cfg.label_col].mean())
            stats["frac_ge_chosen_thr"] = float((p >= thr).mean())
            print(
                f"    % >= chosen_thr {thr:.2f}: {100 * stats['frac_ge_chosen_thr']:.1f}%  "
                f"(label pos_rate={stats['pos_rate_label']:.3f})"
            )
            prob_rows.append(stats)

prob_tbl = pd.DataFrame(prob_rows)
cols = [
    "week",
    "head",
    "split",
    "n",
    "mean",
    "p50",
    "p90",
    "p99",
    "max",
    "frac_lt_0.20",
    "frac_lt_0.30",
    "frac_ge_0.50",
    "frac_ge_chosen_thr",
    "chosen_thr",
    "pos_rate_label",
]
print("\n\n===== PROB SUMMARY =====")
print(prob_tbl[cols].to_string(index=False))
out_csv = REPO / "data" / "backtests" / "v1" / "nifty" / "strangle_fwd_path_3model_prob_diag_w2_w3.csv"
out_csv.parent.mkdir(parents=True, exist_ok=True)
prob_tbl[cols].to_csv(out_csv, index=False)
print("wrote", out_csv)
