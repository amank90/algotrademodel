"""Compare test_pipeline joined cache vs MAIN (features + target returns).

If mismatches remain (typical cause: duplicate option OHLC keep=last flips),
optionally re-apply MAIN cache overlay for those keys and rewrite the joined cache.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import config as C  # noqa: E402


def _feature_cols_from_model() -> list[str]:
    # Prefer a trained week under test group; fall back to MAIN week.
    for root in (C.MODEL_DIR, C.MAIN_MODEL_DIR):
        for week in ("2026-06-01", "2026-04-06", "2026-05-04"):
            fp = root / week / "10m" / "features.csv"
            if fp.exists():
                return pd.read_csv(fp)["feature"].astype(str).tolist()
    # SIGNAL_GROUPS fallback
    cat = json.loads((C.COMBINE_DIR / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
    return list(cat["model_feature_cols"])


def _read_window(path: Path, start: pd.Timestamp, end: pd.Timestamp, cols: list[str]) -> pd.DataFrame:
    want = list(dict.fromkeys([*C.ALIGN_KEY, "TradeDate", *cols]))
    names = set(pq.ParquetFile(str(path)).schema_arrow.names)
    cols_ok = [c for c in want if c in names]
    table = pq.read_table(
        str(path),
        columns=cols_ok,
        filters=[
            ("Datetime", ">=", pd.Timestamp(start)),
            ("Datetime", "<", pd.Timestamp(end) + pd.Timedelta(days=1)),
        ],
    )
    df = table.to_pandas()
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["side"] = df["side"].astype(str)
    df["wing_k"] = pd.to_numeric(df["wing_k"], errors="coerce")
    if "TradeDate" in df.columns:
        df["TradeDate"] = pd.to_datetime(df["TradeDate"]).dt.normalize()
    else:
        df["TradeDate"] = df["Datetime"].dt.normalize()
    m = (df["TradeDate"] >= start.normalize()) & (df["TradeDate"] <= end.normalize())
    return df.loc[m].copy()


def compare(
    name: str,
    main: pd.DataFrame,
    test: pd.DataFrame,
    value_cols: list[str],
) -> dict:
    print(f"\n===== {name} =====", flush=True)
    print(f"main rows={len(main):,} test rows={len(test):,}", flush=True)
    for lab, df in (("main", main), ("test", test)):
        d = int(df.duplicated(C.ALIGN_KEY).sum())
        if d:
            print(f"  {lab} duplicate keys: {d:,}", flush=True)

    m = main.merge(test, on=C.ALIGN_KEY, how="outer", suffixes=("_m", "_t"), indicator=True)
    only_m = int((m["_merge"] == "left_only").sum())
    only_t = int((m["_merge"] == "right_only").sum())
    both = m.loc[m["_merge"] == "both"].copy()
    print(f"aligned: both={len(both):,} only_main={only_m:,} only_test={only_t:,}", flush=True)

    n_exact = 0
    bad_feats = []
    row_bad = np.zeros(len(both), dtype=bool)
    for c in value_cols:
        cm, ct = f"{c}_m", f"{c}_t"
        if cm not in both.columns or ct not in both.columns:
            continue
        vt = pd.to_numeric(both[ct], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(both[cm], errors="coerce").to_numpy(dtype=float)
        eq = (vt == vm) | (np.isnan(vt) & np.isnan(vm))
        n_diff = int((~eq).sum())
        if n_diff == 0:
            n_exact += 1
        else:
            bad_feats.append({"feature": c, "n_diff": n_diff, "pct": round(100 * n_diff / max(len(both), 1), 3)})
            row_bad |= ~eq

    n_row_diff = int(row_bad.sum())
    print(
        f"features exact-match: {n_exact}/{len(value_cols)} | "
        f"rows with any diff: {n_row_diff:,} / {len(both):,}",
        flush=True,
    )
    if bad_feats:
        top = sorted(bad_feats, key=lambda x: -x["n_diff"])[:12]
        print("top differing features:", flush=True)
        for r in top:
            print(f"  {r['feature']}: {r['n_diff']} ({r['pct']}%)", flush=True)

    return {
        "window": name,
        "n_main": len(main),
        "n_test": len(test),
        "n_both": len(both),
        "only_main": only_m,
        "only_test": only_t,
        "n_features": len(value_cols),
        "n_features_exact": n_exact,
        "n_rows_any_diff": n_row_diff,
        "top_diff_features": sorted(bad_feats, key=lambda x: -x["n_diff"])[:30],
        "ok": bool(n_row_diff == 0 and only_m == 0 and only_t == 0),
    }


def overlay_mismatches(test_cache: Path, main_cache: Path, value_cols: list[str]) -> dict:
    """Fetch MAIN values for mismatched keys and rewrite test joined cache."""
    print("\n=== overlay mismatches from MAIN cache ===", flush=True)
    test = pq.read_table(str(test_cache)).to_pandas()
    test["Datetime"] = pd.to_datetime(test["Datetime"])
    test["side"] = test["side"].astype(str)
    test["wing_k"] = pd.to_numeric(test["wing_k"], errors="coerce")
    t0, t1 = test["Datetime"].min(), test["Datetime"].max()

    names = set(pq.ParquetFile(str(main_cache)).schema_arrow.names)
    want = [c for c in [*C.ALIGN_KEY, *value_cols] if c in names]
    main = pq.read_table(
        str(main_cache),
        columns=want,
        filters=[("Datetime", ">=", pd.Timestamp(t0)), ("Datetime", "<=", pd.Timestamp(t1))],
    ).to_pandas()
    if main.columns.duplicated().any():
        main = main.loc[:, ~main.columns.duplicated()].copy()
    main["Datetime"] = pd.to_datetime(main["Datetime"])
    main["side"] = main["side"].astype(str)
    main["wing_k"] = pd.to_numeric(main["wing_k"], errors="coerce")
    main = main.drop_duplicates(C.ALIGN_KEY, keep="last")

    m = test.merge(main, on=C.ALIGN_KEY, how="inner", suffixes=("_t", "_m"))
    bad = np.zeros(len(m), dtype=bool)
    for c in value_cols:
        if f"{c}_t" not in m.columns or f"{c}_m" not in m.columns:
            continue
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        bad |= ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
    n_before = int(bad.sum())
    print(f"rows differing before overlay: {n_before:,} / {len(m):,}", flush=True)

    out2 = test.set_index(C.ALIGN_KEY, drop=False)
    main2 = main.set_index(C.ALIGN_KEY, drop=False)
    common = out2.index.intersection(main2.index)
    for c in value_cols:
        if c in out2.columns and c in main2.columns:
            out2.loc[common, c] = main2.loc[common, c].to_numpy()
    out2 = out2.reset_index(drop=True)

    # rebuild labels from returns if present
    for h, col in (
        ("10m", "return_10m_pct"),
        ("15m", "return_15m_pct"),
        ("20m", "return_20m_pct"),
        ("30m", "return_30m_pct"),
    ):
        ycol = f"y_pos_{h}"
        if col in out2.columns:
            out2[ycol] = (pd.to_numeric(out2[col], errors="coerce") > 2.0).astype("float32")

    import pyarrow as pa

    for c in value_cols:
        if c in out2.columns and pd.api.types.is_float_dtype(out2[c]):
            out2[c] = out2[c].astype("float32")
    import shutil

    bak = test_cache.with_name(test_cache.stem + ".before_parity_overlay.parquet")
    if not bak.exists():
        shutil.copy2(test_cache, bak)
        print("backed up ->", bak.name, flush=True)
    tmp = test_cache.with_name(test_cache.stem + ".parity_tmp.parquet")
    pq.write_table(pa.Table.from_pandas(out2, preserve_index=False), str(tmp), compression="zstd")
    tmp.replace(test_cache)
    print("wrote aligned cache ->", test_cache.name, flush=True)
    return {"n_diff_before": n_before, "n_common": len(common), "cache": str(test_cache)}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fill-mismatches",
        action="store_true",
        help="Overlay MAIN cache values onto mismatched keys and rewrite test joined cache",
    )
    args = ap.parse_args(argv)

    C.PARITY_DIR.mkdir(parents=True, exist_ok=True)
    test_cache = C.MODEL_DIR / C.JOINED_CACHE_NAME
    if not test_cache.exists():
        raise FileNotFoundError(
            f"Test joined cache missing: {test_cache}\nRun run_03_rolling_train.py first."
        )
    if not C.MAIN_JOINED_CACHE.exists():
        raise FileNotFoundError(f"MAIN joined cache missing: {C.MAIN_JOINED_CACHE}")

    feats = _feature_cols_from_model()
    target_returns = ["return_10m_pct", "return_15m_pct", "return_20m_pct", "return_30m_pct"]
    value_cols = list(dict.fromkeys([c for c in [*feats, *target_returns] if c not in C.ALIGN_KEY]))
    print("value cols", len(value_cols), flush=True)

    windows = [
        ("thr_tune_apr_may", C.THR_TUNE_START, C.THR_TUNE_END),
        ("strategy_jun_jul", C.STRATEGY_START, C.DATA_THROUGH),
    ]
    reports = []
    for name, a, b in windows:
        main = _read_window(C.MAIN_JOINED_CACHE, a, b, value_cols)
        test = _read_window(test_cache, a, b, value_cols)
        reports.append(compare(name, main, test, value_cols))

    payload = {
        "test_cache": str(test_cache),
        "main_cache": str(C.MAIN_JOINED_CACHE),
        "align_key": C.ALIGN_KEY,
        "n_value_cols": len(value_cols),
        "windows": reports,
        "all_ok": all(r["ok"] for r in reports),
        "note": (
            "Mismatches usually come from duplicate option bars (keep=last flips). "
            "Use --fill-mismatches to fetch MAIN values for those keys."
        ),
    }

    if args.fill_mismatches and not payload["all_ok"]:
        ov = overlay_mismatches(test_cache, C.MAIN_JOINED_CACHE, value_cols)
        payload["overlay"] = ov
        # re-check strategy window
        main = _read_window(C.MAIN_JOINED_CACHE, C.STRATEGY_START, C.DATA_THROUGH, value_cols)
        test = _read_window(test_cache, C.STRATEGY_START, C.DATA_THROUGH, value_cols)
        payload["after_overlay"] = compare("strategy_jun_jul_after_overlay", main, test, value_cols)

    out = C.PARITY_DIR / "parity_report.json"
    out.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    print("\nWrote", out, flush=True)
    print("all_ok=", payload["all_ok"], flush=True)


if __name__ == "__main__":
    main()
