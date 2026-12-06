"""Compare one week×horizon booster vs MAIN (model_to_string / features list)."""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402


def load_obj(path: Path):
    with open(path, "rb") as f:
        return pickle.load(f)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--week", default="2026-06-01")
    ap.add_argument("--horizon", default="10m")
    args = ap.parse_args(argv)

    week, h = args.week, args.horizon
    test_p = C.MODEL_DIR / week / h / "lgbm_binary_pos.pkl"
    main_p = C.MAIN_MODEL_DIR / week / h / "lgbm_binary_pos.pkl"
    print("TEST", test_p, "exists", test_p.exists(), flush=True)
    print("MAIN", main_p, "exists", main_p.exists(), flush=True)
    if not test_p.exists() or not main_p.exists():
        raise FileNotFoundError("Need both MAIN and test models for this week/horizon")

    t_obj, m_obj = load_obj(test_p), load_obj(main_p)
    t_model = t_obj["model"] if isinstance(t_obj, dict) and "model" in t_obj else t_obj
    m_model = m_obj["model"] if isinstance(m_obj, dict) and "model" in m_obj else m_obj

    t_str = t_model.model_to_string() if hasattr(t_model, "model_to_string") else None
    m_str = m_model.model_to_string() if hasattr(m_model, "model_to_string") else None
    same = t_str == m_str if t_str is not None and m_str is not None else None

    tf = C.MODEL_DIR / week / h / "features.csv"
    mf = C.MAIN_MODEL_DIR / week / h / "features.csv"
    feats_same = None
    if tf.exists() and mf.exists():
        feats_same = (
            pd.read_csv(tf)["feature"].astype(str).tolist()
            == pd.read_csv(mf)["feature"].astype(str).tolist()
        )

    out = {
        "week": week,
        "horizon": h,
        "model_to_string_equal": same,
        "features_equal": feats_same,
        "test_best_iteration": int(getattr(t_model, "best_iteration", 0) or 0),
        "main_best_iteration": int(getattr(m_model, "best_iteration", 0) or 0),
        "test_num_trees": int(t_model.num_trees()) if hasattr(t_model, "num_trees") else None,
        "main_num_trees": int(m_model.num_trees()) if hasattr(m_model, "num_trees") else None,
    }
    C.PARITY_DIR.mkdir(parents=True, exist_ok=True)
    fp = C.PARITY_DIR / f"model_compare_{week}_{h}.json"
    fp.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2), flush=True)
    print("Wrote", fp, flush=True)


if __name__ == "__main__":
    main()
