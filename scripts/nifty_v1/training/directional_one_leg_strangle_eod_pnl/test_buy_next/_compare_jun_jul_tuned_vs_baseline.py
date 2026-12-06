"""Compare Jun–Jul 2026 tuned backtest (new pipeline models) vs baseline tuned sheet."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "backtests").is_dir():
        break
    REPO = REPO.parent
else:
    raise FileNotFoundError("workspace root not found")

BT = REPO / "data" / "backtests" / "v1" / "nifty"
BASELINE = (
    BT
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "trade_sheet_all_latest.csv"
)
NEW = (
    BT
    / (
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
        "_tuned_dsp005_tp6_rev005_max2_cd15"
    )
    / "trade_sheet_all_latest.csv"
)
OUT = (
    BT
    / (
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
        "_tuned_dsp005_tp6_rev005_max2_cd15"
    )
    / "compare_vs_baseline_2022_2026_tuned"
)
WIN_START = pd.Timestamp("2026-06-01")
WIN_END = pd.Timestamp("2026-07-31")

KEY = [
    "TradeDate",
    "entry_i",
    "entry_clock",
    "signal_bar",
    "side",
    "wing_k",
    "strike",
    "exit_clock",
    "exit_reason",
]
COMPARE_NUM = [
    "rank_score",
    "pred_p_10m",
    "pred_p_15m",
    "pred_p_20m",
    "pred_p_30m",
    "entry_premium",
    "exit_premium",
    "exit_return_pct",
    "premium_points",
    "pnl_rupees",
]


def _load(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    m = (df["TradeDate"] >= WIN_START) & (df["TradeDate"] <= WIN_END)
    out = df.loc[m].copy()
    out = out.dropna(subset=["entry_clock"]).reset_index(drop=True)
    return out


def _week_mon(s: pd.Series) -> pd.Series:
    d = pd.to_datetime(s).dt.normalize()
    return d - pd.to_timedelta(d.dt.weekday, unit="D")


def summarize(df: pd.DataFrame, label: str) -> dict:
    ret = pd.to_numeric(df["exit_return_pct"], errors="coerce")
    eq = ret.fillna(0.0).cumsum()
    mdd = float((eq - eq.cummax()).min()) if len(eq) else float("nan")
    return {
        "label": label,
        "n_trades": int(len(df)),
        "sum_ret_pct": float(ret.sum()) if len(df) else 0.0,
        "mean_ret_pct": float(ret.mean()) if len(df) else float("nan"),
        "winrate": float(pd.to_numeric(df.get("y_booked"), errors="coerce").mean())
        if len(df)
        else float("nan"),
        "max_dd": mdd,
        "n_tp": int((df["exit_reason"] == "take_profit").sum()) if len(df) else 0,
        "n_rev": int((df["exit_reason"] == "rev_spot").sum()) if len(df) else 0,
        "n_hold": int(df["exit_reason"].astype(str).str.startswith("hold").sum())
        if len(df)
        else 0,
    }


def main() -> None:
    if not NEW.exists():
        raise FileNotFoundError(f"new trade sheet missing: {NEW}")
    if not BASELINE.exists():
        raise FileNotFoundError(f"baseline trade sheet missing: {BASELINE}")

    OUT.mkdir(parents=True, exist_ok=True)
    base = _load(BASELINE)
    new = _load(NEW)

    summary = pd.DataFrame([summarize(base, "baseline_2022_2026_tuned"), summarize(new, "jun_jul_pipeline_tuned")])
    summary.to_csv(OUT / "summary.csv", index=False)
    print(summary.to_string(index=False))

    for name, df in ("baseline", base), ("new", new):
        w = df.copy()
        w["week_mon"] = _week_mon(w["TradeDate"])
        g = (
            w.groupby("week_mon", sort=True)
            .agg(
                n=("exit_return_pct", "size"),
                sum_ret=("exit_return_pct", "sum"),
                winrate=("y_booked", "mean"),
            )
            .reset_index()
        )
        g["week_mon"] = g["week_mon"].dt.strftime("%Y-%m-%d")
        g.to_csv(OUT / f"by_week_{name}.csv", index=False)

    # Outer merge on trade keys
    b = base.copy()
    n = new.copy()
    for c in KEY:
        if c not in b.columns or c not in n.columns:
            raise KeyError(c)
    b["TradeDate"] = pd.to_datetime(b["TradeDate"]).dt.strftime("%Y-%m-%d")
    n["TradeDate"] = pd.to_datetime(n["TradeDate"]).dt.strftime("%Y-%m-%d")
    for c in ("wing_k", "strike", "entry_i"):
        b[c] = pd.to_numeric(b[c], errors="coerce")
        n[c] = pd.to_numeric(n[c], errors="coerce")

    merged = b.merge(n, on=KEY, how="outer", suffixes=("_base", "_new"), indicator=True)
    only_base = int((merged["_merge"] == "left_only").sum())
    only_new = int((merged["_merge"] == "right_only").sum())
    both = merged.loc[merged["_merge"] == "both"].copy()

    diffs = []
    for c in COMPARE_NUM:
        cb, cn = f"{c}_base", f"{c}_new"
        if cb not in both.columns or cn not in both.columns:
            continue
        vb = pd.to_numeric(both[cb], errors="coerce")
        vn = pd.to_numeric(both[cn], errors="coerce")
        abs_diff = (vb - vn).abs()
        close = np.isclose(vb.fillna(np.nan), vn.fillna(np.nan), rtol=1e-5, atol=1e-5, equal_nan=True)
        diffs.append(
            {
                "field": c,
                "n_both": int(len(both)),
                "n_mismatch": int((~close).sum()),
                "max_abs_diff": float(abs_diff.max()) if len(abs_diff) else float("nan"),
                "mean_abs_diff": float(abs_diff.mean()) if len(abs_diff) else float("nan"),
            }
        )
    diff_df = pd.DataFrame(diffs)
    diff_df.to_csv(OUT / "field_diffs_on_matched_keys.csv", index=False)

    mismatch_rows = both.copy()
    bad = np.zeros(len(both), dtype=bool)
    for c in COMPARE_NUM:
        cb, cn = f"{c}_base", f"{c}_new"
        if cb not in both.columns:
            continue
        vb = pd.to_numeric(both[cb], errors="coerce")
        vn = pd.to_numeric(both[cn], errors="coerce")
        bad |= ~np.isclose(vb.fillna(np.nan), vn.fillna(np.nan), rtol=1e-5, atol=1e-5, equal_nan=True)
    mismatch_rows = mismatch_rows.loc[bad]
    mismatch_rows.to_csv(OUT / "mismatched_trades.csv", index=False)
    merged.loc[merged["_merge"] != "both"].to_csv(OUT / "unmatched_trades.csv", index=False)

    meta = {
        "baseline": str(BASELINE),
        "new": str(NEW),
        "window": [str(WIN_START.date()), str(WIN_END.date())],
        "n_baseline": int(len(base)),
        "n_new": int(len(new)),
        "n_matched_keys": int(len(both)),
        "only_baseline": only_base,
        "only_new": only_new,
        "n_value_mismatch_rows": int(len(mismatch_rows)),
        "exact_match": bool(
            only_base == 0
            and only_new == 0
            and len(mismatch_rows) == 0
            and len(base) == len(new)
        ),
    }
    (OUT / "compare_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps(meta, indent=2))
    print("\nfield diffs:")
    print(diff_df.to_string(index=False))
    print("OUT:", OUT)


if __name__ == "__main__":
    main()
