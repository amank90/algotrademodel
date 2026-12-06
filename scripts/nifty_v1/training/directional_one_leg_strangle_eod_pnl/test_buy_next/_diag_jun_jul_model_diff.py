"""Diagnose why jun_jul pipeline models differ from main rolling models."""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve()
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent
else:
    raise FileNotFoundError("workspace root not found")

MAIN = (
    REPO
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
)
TEST = (
    REPO
    / "data"
    / "models"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
)
WEEK = "2026-06-01"
H = "10m"


def load_summary(root: Path) -> dict:
    p = root / WEEK / H / "summary.json"
    return json.loads(p.read_text(encoding="utf-8"))


def load_feats(root: Path) -> list[str]:
    p = root / WEEK / H / "features.csv"
    return pd.read_csv(p)["feature"].astype(str).tolist()


def load_model(root: Path):
    p = root / WEEK / H / "lgbm_binary_pos.pkl"
    obj = pickle.loads(p.read_bytes())
    return obj["model"] if isinstance(obj, dict) and "model" in obj else obj


def main() -> None:
    sm, st = load_summary(MAIN), load_summary(TEST)
    keys = sorted(set(sm) | set(st))
    print(f"=== summary {WEEK}/{H} ===")
    for k in keys:
        a, b = sm.get(k), st.get(k)
        mark = "" if a == b else " DIFF"
        if isinstance(a, float) and isinstance(b, float):
            mark = "" if abs(a - b) < 1e-12 else " DIFF"
        print(f"{k}: main={a!r} test={b!r}{mark}")

    fm, ft = load_feats(MAIN), load_feats(TEST)
    print("\nfeatures equal:", fm == ft, "n_main", len(fm), "n_test", len(ft))
    if fm != ft:
        print("only_main", sorted(set(fm) - set(ft))[:20])
        print("only_test", sorted(set(ft) - set(fm))[:20])

    mm, mt = load_model(MAIN), load_model(TEST)
    print("\nbest_iteration", getattr(mm, "best_iteration", None), getattr(mt, "best_iteration", None))
    print("num_trees", mm.num_trees(), mt.num_trees())

    # Score one day of preds from scored caches if available
    base_trades = (
        REPO
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
        / "trade_sheet_all_latest.csv"
    )
    new_trades = (
        REPO
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / (
            "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
            "_tuned_dsp005_tp6_rev005_max2_cd15"
        )
        / "trade_sheet_all_latest.csv"
    )
    b = pd.read_csv(base_trades, parse_dates=["TradeDate"])
    n = pd.read_csv(new_trades, parse_dates=["TradeDate"])
    b = b.loc[(b["TradeDate"] >= "2026-06-01") & (b["TradeDate"] <= "2026-07-31")]
    print("\nbaseline trade dates:", sorted(b["TradeDate"].dt.strftime("%Y-%m-%d").unique()))
    print("new trade dates:", sorted(n["TradeDate"].dt.strftime("%Y-%m-%d").unique()))


if __name__ == "__main__":
    main()
