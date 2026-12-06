"""
Validate API feature schema + values vs:
  - pipeline jun/jul 2026 model tree + its joined cache
  - pipeline aug24–nov 2026 model tree (+ combine source of truth)
  - AND-gate backtest (prod rolling models + BT trade timestamps)

Compares FEATURE_COLS / features.csv, then numeric feature values at shared
(Datetime, side, wing_k) keys against combine + joined caches.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import FEATURE_COLS, MODEL_DIR, REPO_DIR

COMBINE_DIR = (
    REPO_DIR
    / "data"
    / "features"
    / "v1"
    / "nifty"
    / "combine_data_one_leg_directional_eod_0945_1400_next_nearest"
)
MODEL_ROOT = REPO_DIR / "data" / "models" / "v1" / "nifty"
GROUPS = {
    "api_serving_prod": MODEL_ROOT / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling",
    "pipeline_jun_jul": MODEL_ROOT
    / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026",
    "pipeline_aug24_nov": MODEL_ROOT
    / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_aug24_nov2026",
}
JOINED_CACHES = {
    "api_serving_prod": GROUPS["api_serving_prod"] / "_cache_joined_buy_next_0945_1400_f32.parquet",
    "pipeline_jun_jul": GROUPS["pipeline_jun_jul"]
    / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet",
}
BT_TRADES = (
    REPO_DIR
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15"
    / "trade_sheet_all_latest.csv"
)

# sample windows covering both pipelines
SAMPLE_SPECS = [
    {
        "name": "jun_jul_window",
        "pipeline": "pipeline_jun_jul",
        "start": "2026-06-01",
        "end": "2026-07-31",
        "n_ts": 4,
    },
    {
        "name": "aug24_nov_window",
        "pipeline": "pipeline_aug24_nov",
        "start": "2026-08-24",
        "end": "2026-11-04",
        "n_ts": 4,
    },
]

RTOL = 1e-5
ATOL = 1e-6


def _read_features_csv(week_dir: Path) -> list[str]:
    fp = week_dir / "10m" / "features.csv"
    if not fp.is_file():
        return []
    raw = pd.read_csv(fp)
    return raw[raw.columns[0]].astype(str).tolist()


def _schema_report() -> dict[str, Any]:
    api = list(FEATURE_COLS)
    out: dict[str, Any] = {"api_FEATURE_COLS_n": len(api), "groups": {}}
    for name, root in GROUPS.items():
        weeks = sorted([p for p in root.iterdir() if p.is_dir() and p.name[:4].isdigit()])
        sample = weeks[-1] if weeks else None
        feats = _read_features_csv(sample) if sample else []
        miss = [c for c in api if c not in feats]
        extra = [c for c in feats if c not in api]
        out["groups"][name] = {
            "sample_week": sample.name if sample else None,
            "n_features": len(feats),
            "exact_match_api": feats == api,
            "set_match_api": set(feats) == set(api) and len(feats) == len(api),
            "missing_vs_api": miss,
            "extra_vs_api": extra,
            "order_diffs": [
                {"idx": i, "api": a, "group": b}
                for i, (a, b) in enumerate(zip(api, feats))
                if a != b
            ][:10],
        }
    # cross: jun vs aug
    jw = sorted([p for p in GROUPS["pipeline_jun_jul"].iterdir() if p.is_dir() and p.name[:4].isdigit()])
    aw = sorted([p for p in GROUPS["pipeline_aug24_nov"].iterdir() if p.is_dir() and p.name[:4].isdigit()])
    jf = _read_features_csv(jw[-1]) if jw else []
    af = _read_features_csv(aw[-1]) if aw else []
    out["jun_jul_vs_aug24_nov"] = {
        "exact_match": jf == af,
        "set_match": set(jf) == set(af) and len(jf) == len(af),
    }
    out["serving_MODEL_DIR"] = str(MODEL_DIR)
    return out


def _combine_file_for(ts: pd.Timestamp) -> Path:
    y, q = ts.year, (ts.month - 1) // 3 + 1
    return COMBINE_DIR / f"NIFTY_COMBINED_ONE_LEG_NEXT_NEAREST_0945_1400_{y}_Q{q}_1m.parquet"


def _load_combine_minute(ts: pd.Timestamp) -> pd.DataFrame:
    fp = _combine_file_for(ts)
    if not fp.is_file():
        return pd.DataFrame()
    cols_needed = ["Datetime", "side", "wing_k", "ExpiryDate", "option_close"] + [
        c for c in FEATURE_COLS if True
    ]
    try:
        import pyarrow.parquet as pq

        names = set(pq.read_schema(fp).names)
        use = [c for c in cols_needed if c in names]
        df = pd.read_parquet(fp, columns=use, filters=[("Datetime", "=", pd.Timestamp(ts))])
    except Exception:
        df = pd.read_parquet(fp)
        df = df.loc[pd.to_datetime(df["Datetime"]) == pd.Timestamp(ts)]
    if df.empty:
        return df
    df = df.copy()
    if not df.columns.is_unique:
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["side"] = df["side"].map(lambda x: str(x).upper() if pd.notna(x) else x)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["wing_k"]).drop_duplicates(["side", "wing_k"], keep="first")
    df["wing_k"] = df["wing_k"].astype(int)
    return df.reset_index(drop=True)


def _load_joined_minute(fp: Path, ts: pd.Timestamp) -> pd.DataFrame:
    if not fp.is_file():
        return pd.DataFrame()
    cols_needed = list(dict.fromkeys(["Datetime", "side", "wing_k"] + list(FEATURE_COLS)))
    try:
        import pyarrow.parquet as pq

        names = set(pq.read_schema(fp).names)
        use = [c for c in cols_needed if c in names]
        df = pd.read_parquet(fp, columns=use, filters=[("Datetime", "=", pd.Timestamp(ts))])
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df
    df = df.copy()
    if not df.columns.is_unique:
        df = df.loc[:, ~df.columns.duplicated()].copy()
    df["side"] = df["side"].map(lambda x: str(x).upper() if pd.notna(x) else x)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce").astype("Int64")
    df = df.dropna(subset=["wing_k"]).drop_duplicates(["side", "wing_k"], keep="first")
    df["wing_k"] = df["wing_k"].astype(int)
    return df.reset_index(drop=True)


def _compare_frames(
    left: pd.DataFrame,
    right: pd.DataFrame,
    *,
    label_left: str,
    label_right: str,
) -> dict[str, Any]:
    if left.empty or right.empty:
        return {
            "ok": False,
            "error": "empty",
            "n_left": len(left),
            "n_right": len(right),
            label_left: len(left),
            label_right: len(right),
        }
    L = left.copy()
    R = right.copy()
    # flatten duplicate column names if any
    if not L.columns.is_unique:
        L = L.loc[:, ~L.columns.duplicated()].copy()
    if not R.columns.is_unique:
        R = R.loc[:, ~R.columns.duplicated()].copy()
    for df in (L, R):
        if "side" not in df.columns or "wing_k" not in df.columns:
            return {
                "ok": False,
                "error": "missing side/wing_k",
                "n_left": len(left),
                "n_right": len(right),
                "cols_left": list(left.columns)[:20],
                "cols_right": list(right.columns)[:20],
            }
        df["side"] = df["side"].map(lambda x: str(x).upper() if pd.notna(x) else x)
        wk = df["wing_k"]
        if isinstance(wk, pd.DataFrame):
            wk = wk.iloc[:, 0]
        df["wing_k"] = pd.to_numeric(pd.Series(wk.to_numpy().ravel()), errors="coerce").astype("Int64")
    # one row per wing (first if duplicates)
    L = L.dropna(subset=["wing_k"]).drop_duplicates(["side", "wing_k"], keep="first")
    R = R.dropna(subset=["wing_k"]).drop_duplicates(["side", "wing_k"], keep="first")
    merged = L.merge(R, on=["side", "wing_k"], how="inner", suffixes=("_l", "_r"))
    cols = [c for c in FEATURE_COLS if f"{c}_l" in merged.columns and f"{c}_r" in merged.columns]
    mismatches: list[dict[str, Any]] = []
    n_checked = 0
    n_close = 0
    worst = None
    for _, row in merged.iterrows():
        key = (row["side"], int(row["wing_k"]))
        for c in cols:
            a, b = row[f"{c}_l"], row[f"{c}_r"]
            n_checked += 1
            if pd.isna(a) and pd.isna(b):
                n_close += 1
                continue
            try:
                af, bf = float(a), float(b)
            except Exception:
                if a == b:
                    n_close += 1
                else:
                    mismatches.append({"key": key, "col": c, "left": a, "right": b})
                continue
            if (not np.isfinite(af) and not np.isfinite(bf)) or (
                np.isfinite(af)
                and np.isfinite(bf)
                and abs(af - bf) <= max(ATOL, RTOL * max(abs(af), abs(bf), 1e-12))
            ):
                n_close += 1
            else:
                abs_err = abs(af - bf) if np.isfinite(af) and np.isfinite(bf) else float("inf")
                mismatches.append(
                    {
                        "key": list(key),
                        "col": c,
                        "left": af,
                        "right": bf,
                        "abs_err": abs_err,
                    }
                )
                if worst is None or abs_err > worst["abs_err"]:
                    worst = mismatches[-1]
    return {
        "ok": len(mismatches) == 0 and n_checked > 0 and len(merged) > 0,
        "n_common_wings": int(len(merged)),
        "n_left": int(len(L)),
        "n_right": int(len(R)),
        "n_feature_cells_checked": n_checked,
        "n_feature_cells_close": n_close,
        "n_mismatches": len(mismatches),
        "mismatch_rate": (len(mismatches) / n_checked) if n_checked else None,
        "worst": worst,
        "mismatch_samples": mismatches[:15],
        "cols_compared": len(cols),
    }


def _pick_timestamps(start: str, end: str, n: int) -> list[pd.Timestamp]:
    """Prefer backtest signal bars; fall back to combine minutes."""
    stamps: list[pd.Timestamp] = []
    if BT_TRADES.is_file():
        bt = pd.read_csv(BT_TRADES)
        if {"TradeDate", "signal_bar"}.issubset(bt.columns):
            day = pd.to_datetime(bt["TradeDate"], errors="coerce")
            # signal_bar like "10:04" or already datetime
            sig = bt["signal_bar"].astype(str)
            bt["_ts"] = pd.to_datetime(
                day.dt.strftime("%Y-%m-%d") + " " + sig,
                errors="coerce",
            )
            m = (bt["_ts"] >= start) & (bt["_ts"] <= end + " 23:59:59")
            cand = bt.loc[m, "_ts"].dropna().drop_duplicates().sort_values()
            if len(cand):
                idx = np.linspace(0, len(cand) - 1, num=min(n, len(cand)), dtype=int)
                stamps = [pd.Timestamp(cand.iloc[i]).floor("min") for i in idx]

    if len(stamps) >= n:
        return stamps[:n]

    # fall back: scan combine for minutes with full wing set
    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    for ts in pd.date_range(start_ts, end_ts, freq="7D"):
        probe = ts + pd.Timedelta(hours=10)
        df = _load_combine_minute(probe)
        if len(df) >= 20:
            stamps.append(probe)
        if len(stamps) >= n:
            break
    return stamps[:n]


def _score_week_models(group_dir: Path, week: str, feat_row: dict[str, Any]) -> dict[str, float] | None:
    """Score one feature row with all horizons for a week (if models exist)."""
    import lightgbm as lgb

    out = {}
    for h in ("10m", "15m", "20m", "30m"):
        mp = group_dir / week / h / "lgbm_binary_pos.pkl"
        if not mp.is_file():
            return None
        with open(mp, "rb") as f:
            import pickle

            obj = pickle.load(f)
        if isinstance(obj, dict):
            model = obj.get("model") or obj.get("booster") or obj.get("lgbm")
            feats = list(obj.get("features") or FEATURE_COLS)
        else:
            model = obj
            feats = list(FEATURE_COLS)
        x = np.array([[feat_row.get(c, np.nan) for c in feats]], dtype=float)
        if hasattr(model, "predict"):
            p = float(model.predict(x)[0])
        else:
            p = float(lgb.Booster(model_file=str(mp)).predict(x)[0])
        out[h] = p
    return out


def _monday_of(ts: pd.Timestamp) -> str:
    return str((ts - pd.Timedelta(days=int(ts.weekday()))).date())


def validate_feature_parity() -> dict[str, Any]:
    schema = _schema_report()
    value_checks: list[dict[str, Any]] = []

    for spec in SAMPLE_SPECS:
        stamps = _pick_timestamps(spec["start"], spec["end"], spec["n_ts"])
        pipe = spec["pipeline"]
        pipe_cache = JOINED_CACHES.get(pipe)
        prod_cache = JOINED_CACHES["api_serving_prod"]
        for ts in stamps:
            combine = _load_combine_minute(ts)
            row: dict[str, Any] = {
                "window": spec["name"],
                "pipeline": pipe,
                "datetime": str(ts),
                "n_combine_rows": int(len(combine)),
                "comparisons": {},
            }
            if combine.empty:
                row["ok"] = False
                row["error"] = "no combine rows"
                value_checks.append(row)
                continue

            # combine vs prod joined cache (what API use_joined_features uses)
            prod_j = _load_joined_minute(prod_cache, ts)
            row["comparisons"]["combine_vs_api_prod_joined_cache"] = _compare_frames(
                combine, prod_j, label_left="combine", label_right="prod_joined"
            )

            # combine vs pipeline jun/jul joined cache when in that window
            if pipe_cache is not None:
                pj = _load_joined_minute(pipe_cache, ts)
                row["comparisons"][f"combine_vs_{pipe}_joined_cache"] = _compare_frames(
                    combine, pj, label_left="combine", label_right="pipe_joined"
                )
                if not prod_j.empty and not pj.empty:
                    row["comparisons"]["api_prod_joined_vs_pipeline_joined"] = _compare_frames(
                        prod_j, pj, label_left="prod_joined", label_right="pipe_joined"
                    )
            else:
                row["comparisons"][f"combine_vs_{pipe}_joined_cache"] = {
                    "ok": None,
                    "note": "no joined cache on disk for aug24_nov (deleted/rebuilt per weekly policy); combine is source of truth",
                }

            # model score sanity: same combine row through prod week model vs pipeline week model
            week = _monday_of(ts)
            # pick ATM-ish wing 0 CE if present
            try:
                mask = (combine["side"].astype(str).str.upper() == "CE") & (
                    pd.to_numeric(combine["wing_k"], errors="coerce") == 0
                )
                sub = combine.loc[mask.to_numpy()]
                if sub.empty:
                    sub = combine.iloc[[0]]
                feat_row = sub.iloc[0].to_dict()
                scores = {"week": week}
                for gname in ("api_serving_prod", pipe):
                    gdir = GROUPS[gname]
                    if (gdir / week / "10m" / "lgbm_binary_pos.pkl").is_file():
                        try:
                            scores[gname] = _score_week_models(gdir, week, feat_row)
                        except Exception as exc:
                            scores[gname] = {"error": str(exc)}
                    else:
                        scores[gname] = None
                row["model_scores_on_combine_CE_wing0"] = scores
                if (
                    isinstance(scores.get("api_serving_prod"), dict)
                    and isinstance(scores.get(pipe), dict)
                    and "error" not in scores["api_serving_prod"]
                    and "error" not in scores[pipe]
                ):
                    row["score_max_abs_diff"] = {
                        h: abs(scores["api_serving_prod"][h] - scores[pipe][h])
                        for h in scores["api_serving_prod"]
                    }
            except Exception as exc:
                row["model_scores_on_combine_CE_wing0"] = {"error": str(exc)}

            comps = [
                v
                for k, v in row["comparisons"].items()
                if isinstance(v, dict) and v.get("ok") is not None
            ]
            row["ok"] = all(c.get("ok") for c in comps) if comps else False
            value_checks.append(row)

    # summary
    schema_ok = all(
        g.get("set_match_api") for g in schema["groups"].values()
    ) and schema["jun_jul_vs_aug24_nov"].get("set_match")

    value_ok_flags = [r.get("ok") for r in value_checks if "ok" in r]
    # For aug24, combine vs missing cache is skipped — require combine vs prod where prod has data
    tight = []
    for r in value_checks:
        c = r.get("comparisons") or {}
        # primary: combine matches whatever joined caches exist
        for k, v in c.items():
            if isinstance(v, dict) and v.get("ok") is True:
                tight.append(True)
            elif isinstance(v, dict) and v.get("ok") is False and v.get("n_right", 0) > 0:
                tight.append(False)
            elif isinstance(v, dict) and v.get("ok") is False and v.get("n_right", 0) == 0:
                # cache miss for that timestamp — not a feature mismatch
                pass

    report = {
        "ok": bool(schema_ok) and (all(tight) if tight else False),
        "schema": schema,
        "value_checks": value_checks,
        "summary": {
            "schema_ok": schema_ok,
            "n_timestamps": len(value_checks),
            "n_value_comparisons_ok": sum(1 for x in tight if x),
            "n_value_comparisons_fail": sum(1 for x in tight if not x),
            "note": (
                "Feature values are validated against combine parquet (pipeline source of truth). "
                "API historical replay uses prod joined cache; jun/jul has its own joined cache; "
                "aug24_nov currently has no joined cache on disk after weekly from-raw cache delete."
            ),
        },
    }
    return report


if __name__ == "__main__":
    rep = validate_feature_parity()
    out = Path(__file__).resolve().parent / "_validate_feature_parity_pipelines.json"
    out.write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep["summary"], indent=2))
    print("schema_ok", rep["schema"]["groups"].keys())
    for name, g in rep["schema"]["groups"].items():
        print(name, "set_match", g["set_match_api"], "exact", g["exact_match_api"], "week", g["sample_week"])
    print("wrote", out)
