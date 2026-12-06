"""Patch jun_jul pipeline notebook: align joined cache to MAIN (features + returns)."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).resolve().parent / (
    "pipeline_buy_next_nearest_target_combine_rolling_jun_jul2026.ipynb"
)

ALIGN_FN = r'''
def align_joined_to_main_cache(df: pd.DataFrame) -> pd.DataFrame:
    """Overlay FEATURE_COLS + TARGET_RETURNS from the original rolling MAIN cache.

    Scratch rebuild of jun–jul combine/target can disagree with MAIN on a small
    set of rows (duplicate OHLC keep=last flips). Matching MAIN on features *and*
    returns is required to recreate the Nov rolling boosters.
    """
    if not bool(ALIGN_TO_MAIN_CACHE):
        print("ALIGN_TO_MAIN_CACHE=False — skip MAIN overlay")
        return df

    main_dir = REPO_DIR / "data" / "models" / "v1" / "nifty" / MAIN_MODEL_GROUP
    main_cache = main_dir / "_cache_joined_buy_next_0945_1400_f32.parquet"
    if not main_cache.exists():
        raise FileNotFoundError(f"MAIN joined cache missing: {main_cache}")

    align_key = ["Datetime", "side", "wing_k"]
    value_cols = list(
        dict.fromkeys([c for c in [*FEATURE_COLS, *TARGET_RETURNS] if c not in align_key])
    )
    t0, t1 = pd.to_datetime(df["Datetime"]).min(), pd.to_datetime(df["Datetime"]).max()
    print(
        f"ALIGN_TO_MAIN: overlay {len(value_cols)} cols from {MAIN_MODEL_GROUP} "
        f"on key={align_key} span {t0} -> {t1}"
    )

    import pyarrow.parquet as pq

    names = set(pq.ParquetFile(str(main_cache)).schema_arrow.names)
    want = [c for c in [*align_key, *value_cols] if c in names]
    main = pq.read_table(
        str(main_cache),
        columns=want,
        filters=[
            ("Datetime", ">=", pd.Timestamp(t0)),
            ("Datetime", "<=", pd.Timestamp(t1)),
        ],
    ).to_pandas()
    if main.columns.duplicated().any():
        main = main.loc[:, ~main.columns.duplicated()].copy()
    main["Datetime"] = pd.to_datetime(main["Datetime"])
    main["side"] = main["side"].astype(str)
    main["wing_k"] = pd.to_numeric(main["wing_k"], errors="coerce")
    main = main.drop_duplicates(align_key, keep="last")

    out = df.copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["side"] = out["side"].astype(str)
    out["wing_k"] = pd.to_numeric(out["wing_k"], errors="coerce")

    m = out.merge(main, on=align_key, how="inner", suffixes=("_t", "_m"))
    bad_before = np.zeros(len(m), dtype=bool)
    for c in value_cols:
        if f"{c}_t" not in m.columns or f"{c}_m" not in m.columns:
            continue
        vt = pd.to_numeric(m[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(m[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        bad_before |= ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
    print(f"  rows differing before overlay: {int(bad_before.sum()):,} / {len(m):,}")

    out2 = out.set_index(align_key, drop=False)
    main2 = main.set_index(align_key, drop=False)
    common = out2.index.intersection(main2.index)
    for c in value_cols:
        if c in out2.columns and c in main2.columns:
            out2.loc[common, c] = main2.loc[common, c].to_numpy()
    out2 = out2.reset_index(drop=True)

    m2 = out2.merge(main, on=align_key, how="inner", suffixes=("_t", "_m"))
    bad_after = np.zeros(len(m2), dtype=bool)
    for c in value_cols:
        if f"{c}_t" not in m2.columns or f"{c}_m" not in m2.columns:
            continue
        vt = pd.to_numeric(m2[f"{c}_t"], errors="coerce").to_numpy(dtype=float)
        vm = pd.to_numeric(m2[f"{c}_m"], errors="coerce").to_numpy(dtype=float)
        bad_after |= ~((vt == vm) | (np.isnan(vt) & np.isnan(vm)))
    print(f"  rows differing after overlay: {int(bad_after.sum()):,} / {len(m2):,}")

    # Persist into jun_jul joined cache so resume / later cells see the fix
    cache_path = MODEL_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.parquet"
    try:
        import pyarrow as pa

        for c in value_cols:
            if c in out2.columns and pd.api.types.is_float_dtype(out2[c]):
                out2[c] = out2[c].astype("float32")
        tmp = MODEL_DIR / "_cache_joined_buy_next_0945_1400_jun_jul2026_f32.align_tmp.parquet"
        pq.write_table(pa.Table.from_pandas(out2, preserve_index=False), str(tmp), compression="zstd")
        tmp.replace(cache_path)
        print(f"  wrote aligned cache -> {cache_path.name}")
    except Exception as exc:
        print(f"  WARNING: could not rewrite cache ({exc}); in-memory raw still aligned")

    return out2

'''


def set_source(cell: dict, text: str) -> None:
    if not text.endswith("\n"):
        text += "\n"
    cell["source"] = text.splitlines(keepends=True)


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    # --- markdown intro ---
    md = "".join(nb["cells"][0]["source"])
    if "ALIGN_TO_MAIN_CACHE" not in md:
        note = (
            "\n**Match original rolling models:** after the jun–jul joined cache is built/loaded, "
            "Part C sets `ALIGN_TO_MAIN_CACHE=True` and overlays `FEATURE_COLS` + `TARGET_RETURNS` "
            "from `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling` onto matching "
            "`(Datetime, side, wing_k)` keys (fixes the small duplicate-OHLC / label drift). "
            "Set `ALIGN_TO_MAIN_CACHE=False` to train on scratch combine/target only.\n"
        )
        # insert after first blank line following title
        lines = md.splitlines(keepends=True)
        set_source(nb["cells"][0], lines[0] + note + "".join(lines[1:]))

    # --- config cell 14 ---
    cfg = "".join(nb["cells"][14]["source"])
    if "ALIGN_TO_MAIN_CACHE" not in cfg:
        needle = 'MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_test_jun_jul2026"\n'
        insert = (
            needle
            + "MODEL_DIR = REPO_DIR / \"data\" / \"models\" / \"v1\" / \"nifty\" / MODEL_GROUP\n"
            + "MODEL_DIR.mkdir(parents=True, exist_ok=True)\n"
        )
        # MODEL_DIR lines may already follow — avoid duplicating. Just add after MODEL_GROUP block.
        # Find MODEL_DIR.mkdir line and insert after it
        if "MODEL_DIR.mkdir" in cfg:
            cfg = cfg.replace(
                "MODEL_DIR.mkdir(parents=True, exist_ok=True)\n",
                "MODEL_DIR.mkdir(parents=True, exist_ok=True)\n"
                "\n"
                "# Overlay jun–jul joined rows onto original rolling MAIN cache (features + returns)\n"
                "ALIGN_TO_MAIN_CACHE = True\n"
                'MAIN_MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"\n',
                1,
            )
        else:
            cfg = cfg.replace(
                needle,
                needle
                + "\n# Overlay jun–jul joined rows onto original rolling MAIN cache (features + returns)\n"
                + "ALIGN_TO_MAIN_CACHE = True\n"
                + 'MAIN_MODEL_GROUP = "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling"\n',
                1,
            )
        if "ALIGN_TO_MAIN_CACHE" not in cfg:
            raise SystemExit("failed to insert ALIGN_TO_MAIN_CACHE into config")
        # print flag
        if "ALIGN_TO_MAIN_CACHE=" not in cfg.split("print(")[-1] if False else True:
            cfg = cfg.rstrip() + (
                "\nprint("
                'f"ALIGN_TO_MAIN_CACHE={ALIGN_TO_MAIN_CACHE} MAIN_MODEL_GROUP={MAIN_MODEL_GROUP}"'
                ")\n"
            )
        set_source(nb["cells"][14], cfg)

    # --- load cell 16 ---
    load = "".join(nb["cells"][16]["source"])
    if "def align_joined_to_main_cache" not in load:
        # insert function before REBUILD_JOINED_CACHE block
        marker = "# Need ~6m history before first OOT"
        if marker not in load:
            raise SystemExit("marker not found in load cell")
        load = load.replace(marker, ALIGN_FN + "\n" + marker, 1)

    if "raw = align_joined_to_main_cache(raw)" not in load:
        old = (
            "raw = load_joined(LOAD_START, DATA_THROUGH)\n"
            "missing = [c for c in FEATURE_COLS if c not in raw.columns]\n"
        )
        new = (
            "raw = load_joined(LOAD_START, DATA_THROUGH)\n"
            "raw = align_joined_to_main_cache(raw)\n"
            "missing = [c for c in FEATURE_COLS if c not in raw.columns]\n"
        )
        if old not in load:
            raise SystemExit("load_joined call block not found")
        load = load.replace(old, new, 1)

    set_source(nb["cells"][16], load)

    # clear outputs on edited code cells lightly? keep as-is
    NB.write_text(json.dumps(nb, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    joined = "\n".join("".join(c.get("source", [])) for c in nb["cells"])
    assert "ALIGN_TO_MAIN_CACHE = True" in joined
    assert "def align_joined_to_main_cache" in joined
    assert "raw = align_joined_to_main_cache(raw)" in joined
    print("patched", NB)


if __name__ == "__main__":
    main()
