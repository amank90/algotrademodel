"""ALIGN_TO_MAIN_CACHE=False: train Jun–Jul into a separate MODEL_GROUP, OOT-prob check vs MAIN each week, then tuned BT vs baseline.

Does not overwrite the aligned jun_jul models.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE
while REPO.parent != REPO:
    if (REPO / "algotrademodel").is_dir() and (REPO / "data" / "models").is_dir():
        break
    REPO = REPO.parent

PIPE_NB = HERE / "pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
BT_NB = HERE / (
    "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_"
    "jun_jul2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)
COMPARE_PY = HERE / "_compare_jun_jul_tuned_vs_baseline.py"

OLD_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
NEW_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_no_align"
MAIN_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
CACHE_NAME = "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"
UNFIXED_BAK = (
    REPO
    / "data/models/v1/nifty"
    / OLD_GROUP
    / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.before_old_overlay.parquet"
)
NEW_DIR = REPO / "data/models/v1/nifty" / NEW_GROUP
MAIN_DIR = REPO / "data/models/v1/nifty" / MAIN_GROUP
BT_OUT_SUFFIX = (
    "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_"
    "no_align_tuned_dsp005_tp6_rev005_max2_cd15"
)


class _DisplayStub:
    def __call__(self, *args, **kwargs):
        for a in args:
            try:
                print(a)
            except Exception:
                print(repr(a))


def _install_ipython() -> None:
    ipython = types.ModuleType("IPython")
    display_mod = types.ModuleType("IPython.display")
    display_mod.display = _DisplayStub()
    display_mod.Markdown = lambda x: x
    ipython.display = display_mod
    sys.modules["IPython"] = ipython
    sys.modules["IPython.display"] = display_mod


def setup_no_align_cache() -> None:
    NEW_DIR.mkdir(parents=True, exist_ok=True)
    # wipe prior no_align week models
    for p in list(NEW_DIR.iterdir()):
        if p.is_dir() and p.name[:4].isdigit():
            shutil.rmtree(p)
        elif p.name.startswith("rolling_index") or p.name.endswith(".csv") or p.name == "run_meta.json":
            p.unlink()
    dst = NEW_DIR / CACHE_NAME
    if not UNFIXED_BAK.exists():
        raise FileNotFoundError(
            f"Need unfixed backup cache: {UNFIXED_BAK}\n"
            "(before feature overlay — ALIGN=False experiment)"
        )
    print(f"copying UNFIXED cache -> {NEW_GROUP}/{CACHE_NAME}")
    shutil.copy2(UNFIXED_BAK, dst)
    print("cache bytes", dst.stat().st_size)


def oot_closeness_label(corr: float, mean_abs: float, gate60_pct: float) -> str:
    # "quite close" if highly correlated and small avg shift / few gate flips
    if corr >= 0.99 and mean_abs <= 0.005 and gate60_pct <= 1.0:
        return "quite close"
    if corr >= 0.98 and mean_abs <= 0.01 and gate60_pct <= 2.5:
        return "moderately close"
    return "not very close"


def inject_oot_check(train_src: str) -> str:
    """After each horizon model is trained/scored, compare OOT probs to MAIN original."""
    needle = "            p_oot = predict_proba(model, X_oot)\n"
    if needle not in train_src:
        raise RuntimeError("could not find p_oot assignment to inject OOT check")
    inject = r'''            p_oot = predict_proba(model, X_oot)

            # --- OOT closeness vs original MAIN rolling model ---
            try:
                _main_pkl = (
                    REPO_DIR / "data" / "models" / "v1" / "nifty"
                    / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"
                    / pd.Timestamp(oot_mon).strftime("%Y-%m-%d") / key / "lgbm_binary_pos.pkl"
                )
                if _main_pkl.exists():
                    _mo = pickle.loads(_main_pkl.read_bytes())["model"]
                    _n_iter = int(_mo.best_iteration or 0)
                    if _n_iter <= 0:
                        _n_iter = -1
                    _p_main = _mo.predict(X_oot.to_numpy(dtype=float), num_iteration=_n_iter)
                    _p_new = np.asarray(p_oot, dtype=float)
                    _d = np.abs(_p_main - _p_new)
                    _corr = float(np.corrcoef(_p_main, _p_new)[0, 1]) if len(_p_main) > 1 else float("nan")
                    _gate = float(((_p_main >= 0.60) != (_p_new >= 0.60)).mean() * 100.0)
                    _mean = float(_d.mean())
                    if _corr >= 0.99 and _mean <= 0.005 and _gate <= 1.0:
                        _lbl = "quite close"
                    elif _corr >= 0.98 and _mean <= 0.01 and _gate <= 2.5:
                        _lbl = "moderately close"
                    else:
                        _lbl = "not very close"
                    print(
                        f"    OOT vs MAIN: {_lbl} | corr={_corr:.4f} mean|d|={_mean:.5f} "
                        f"max|d|={float(_d.max()):.5f} gate0.60_flip={_gate:.2f}% n={len(_p_new):,}"
                    )
                else:
                    print(f"    OOT vs MAIN: skip (no MAIN pkl {_main_pkl})")
            except Exception as _exc:
                print(f"    OOT vs MAIN: check failed ({_exc})")
'''
    return train_src.replace(needle, inject, 1)


def run_part_c_no_align() -> None:
    data = json.loads(PIPE_NB.read_text(encoding="utf-8"))
    cell_idxs = [2, 14, 16, 18, 20, 22, 24]
    os.chdir(REPO)
    g: dict = {
        "__name__": "__main__",
        "__file__": str(PIPE_NB),
        "ALIGN_TO_MAIN_CACHE": False,
        "REBUILD_JOINED_CACHE": False,
        "SKIP_EXISTING": False,
        "RESTART_FROM_BEGINNING": True,
    }
    for idx in cell_idxs:
        cell = data["cells"][idx]
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if idx != 2:
            src = "".join(
                ln for ln in src.splitlines(True) if not ln.startswith("from __future__")
            )
        if "MODEL_GROUP =" in src and "LGBM_PARAMS" in src:
            src = src.replace(
                f'MODEL_GROUP = "{OLD_GROUP}"',
                f'MODEL_GROUP = "{NEW_GROUP}"',
            )
            src = src.replace("ALIGN_TO_MAIN_CACHE = True", "ALIGN_TO_MAIN_CACHE = False")
            src = src.replace("SKIP_EXISTING = True", "SKIP_EXISTING = False")
            src = src.replace(
                "RESTART_FROM_BEGINNING = False", "RESTART_FROM_BEGINNING = True"
            )
        if "REBUILD_JOINED_CACHE =" in src:
            src = src.replace("REBUILD_JOINED_CACHE = True", "REBUILD_JOINED_CACHE = False")
            # keep False
        if idx == 22:
            src = inject_oot_check(src)
        print(f"\n===== exec pipe cell {idx} ({len(src)} chars) =====", flush=True)
        exec(compile(src, f"{PIPE_NB.name}:cell{idx}", "exec"), g, g)
        g["ALIGN_TO_MAIN_CACHE"] = False
        g["REBUILD_JOINED_CACHE"] = False
        g["SKIP_EXISTING"] = False
        g["RESTART_FROM_BEGINNING"] = True
        g["SKIP_SAVED"] = False
        if "MODEL_GROUP" in g:
            assert g["MODEL_GROUP"] == NEW_GROUP, g["MODEL_GROUP"]
    print("\nPart C no_align train finished.")


def run_backtest_no_align() -> Path:
    data = json.loads(BT_NB.read_text(encoding="utf-8"))
    os.chdir(REPO)
    g: dict = {"__name__": "__main__", "__file__": str(BT_NB)}
    old_out = (
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026_"
        "tuned_dsp005_tp6_rev005_max2_cd15"
    )
    for idx, cell in enumerate(data["cells"]):
        if cell.get("cell_type") != "code":
            continue
        src = "".join(cell.get("source", []))
        if not src.strip():
            continue
        if idx != 1:
            src = "".join(
                ln for ln in src.splitlines(True) if not ln.startswith("from __future__")
            )
        if "MODEL_GROUP =" in src:
            src = src.replace(
                f'MODEL_GROUP = "{OLD_GROUP}"',
                f'MODEL_GROUP = "{NEW_GROUP}"',
            )
            src = src.replace(old_out, BT_OUT_SUFFIX)
            src = src.replace("REBUILD_SCORE_CACHE = False", "REBUILD_SCORE_CACHE = True")
            # force rebuild scores for new models
            if "REBUILD_SCORE_CACHE = True" not in src and "REBUILD_SCORE_CACHE" in src:
                src = src.replace("REBUILD_SCORE_CACHE = False", "REBUILD_SCORE_CACHE = True")
        print(f"\n===== exec bt cell {idx} ({len(src)} chars) =====", flush=True)
        exec(compile(src, f"{BT_NB.name}:cell{idx}", "exec"), g, g)
    out = Path(g["OUT_DIR"])
    print("BT OUT_DIR", out)
    return out


def compare_to_baseline(bt_out: Path) -> None:
    src = COMPARE_PY.read_text(encoding="utf-8")
    # Point NEW + OUT at this no_align backtest folder (all occurrences)
    old_tag = (
        "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"
        "_tuned_dsp005_tp6_rev005_max2_cd15"
    )
    src2 = src.replace(old_tag, BT_OUT_SUFFIX)
    assert BT_OUT_SUFFIX in src2, "failed to patch compare paths"
    print("\n===== compare vs baseline =====", flush=True)
    print("NEW trades:", bt_out / "trade_sheet_all_latest.csv")
    exec(compile(src2, str(COMPARE_PY), "exec"), {"__name__": "__main__", "__file__": str(COMPARE_PY)})


def summary_model_eq() -> None:
    hs = ["10m", "15m", "20m", "30m"]
    weeks = sorted(
        p.name
        for p in NEW_DIR.iterdir()
        if p.is_dir() and p.name.startswith("2026-0")
    )
    n = eq = 0
    print("\n=== model_to_string vs MAIN ===")
    for w in weeks:
        for h in hs:
            a = MAIN_DIR / w / h / "lgbm_binary_pos.pkl"
            b = NEW_DIR / w / h / "lgbm_binary_pos.pkl"
            if not (a.exists() and b.exists()):
                print(w, h, "missing")
                continue
            n += 1
            same = (
                pickle.loads(a.read_bytes())["model"].model_to_string()
                == pickle.loads(b.read_bytes())["model"].model_to_string()
            )
            eq += int(same)
            print(w, h, "model_eq", same)
    print(f"model_eq {eq}/{n}")


def main() -> None:
    _install_ipython()
    print("REPO", REPO)
    print("NEW_GROUP", NEW_GROUP)
    print("ALIGN_TO_MAIN_CACHE = False (unfixed before_old_overlay cache)")
    setup_no_align_cache()
    run_part_c_no_align()
    summary_model_eq()
    bt_out = run_backtest_no_align()
    compare_to_baseline(bt_out)
    print("\nALL DONE")


if __name__ == "__main__":
    main()
