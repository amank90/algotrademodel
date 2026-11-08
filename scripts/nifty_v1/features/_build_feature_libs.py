"""One-shot script: extract feature libs from notebooks into importable .py modules."""
from __future__ import annotations

import json
from pathlib import Path

BASE = Path(__file__).resolve().parent


def cell_src(nb_name: str, idx: int) -> str:
    nb = json.loads((BASE / nb_name).read_text(encoding="utf-8"))
    return "".join(nb["cells"][idx].get("source", []))


def strip_side_effects(src: str, drop_prefixes: tuple[str, ...]) -> str:
    keep: list[str] = []
    for line in src.splitlines(True):
        if any(line.startswith(p) for p in drop_prefixes):
            continue
        keep.append(line)
    return "".join(keep).strip() + "\n"


def write_spot() -> None:
    drop = (
        "print(",
        "REPO_DIR =",
        "SPOT_PATH =",
        "OUT_DIR =",
        "OUT_PARQUET =",
        "OUT_CSV =",
        "spot = ",
        "from __future__",
        "from pathlib",
        "import numpy",
        "import pandas",
        "def find_repo_dir",
    )
    # cell 2 has find_repo_dir + config; keep config only by taking from ANN/WINDOWS onward via cells 5-16
    parts = [
        '"""Nifty spot minute features (from spot_features_nifty.ipynb)."""\n',
        "from __future__ import annotations\n\n",
        "from pathlib import Path\n\n",
        "import numpy as np\n",
        "import pandas as pd\n\n",
    ]
    # Config from cell 2 — extract from START_YEAR / ANN_FACTOR
    c2 = cell_src("spot_features_nifty.ipynb", 2)
    marker = "START_YEAR = 2023"
    if marker not in c2:
        marker = "ANN_FACTOR"
    c2 = c2[c2.index(marker) :]
    c2 = strip_side_effects(c2, ("print(",))
    # Rename START_YEAR default usage — keep as module default
    parts.append(c2)
    parts.append("\n")
    for idx in range(3, 17):
        src = cell_src("spot_features_nifty.ipynb", idx)
        if src.strip().startswith("#") and "def " not in src and "class " not in src:
            # markdown-ish code cell
            if "def " not in src:
                continue
        src = strip_side_effects(
            src,
            ("print(", "spot = ", "FEATURE_COLS =", "from __future__", "from pathlib", "import "),
        )
        if "def " in src or "FEATURE_COLS" in src or src.strip().startswith("def"):
            parts.append(f"# --- cell {idx} ---\n")
            parts.append(src)
            parts.append("\n")
    # cell 16 includes FEATURE_COLS = build... print — strip prints already
    c16 = cell_src("spot_features_nifty.ipynb", 16)
    c16 = strip_side_effects(c16, ("print(",))
    # ensure FEATURE_COLS assignment kept if present
    parts.append("\n\ndef spot_features_paths(repo_dir: Path) -> tuple[Path, Path, Path]:\n")
    parts.append('    """Return (raw_spot_csv, out_parquet, out_csv)."""\n')
    parts.append('    raw = repo_dir / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"\n')
    parts.append('    out_dir = repo_dir / "data" / "features" / "v1" / "nifty"\n')
    parts.append('    out_dir.mkdir(parents=True, exist_ok=True)\n')
    parts.append('    return raw, out_dir / "NIFTY_SPOT_FEATURES.parquet", out_dir / "NIFTY_SPOT_FEATURES.csv"\n\n\n')
    parts.append("def build_spot_features(\n")
    parts.append("    repo_dir: Path,\n")
    parts.append("    *,\n")
    parts.append("    start_year: int = START_YEAR,\n")
    parts.append("    rebuild: bool = False,\n")
    parts.append("    save: bool = True,\n")
    parts.append(") -> pd.DataFrame:\n")
    parts.append('    """Load raw spot, compute features, optionally save parquet/csv."""\n')
    parts.append("    raw, out_pq, out_csv = spot_features_paths(repo_dir)\n")
    parts.append("    if out_pq.exists() and not rebuild:\n")
    parts.append('        print(f"[spot] reuse {out_pq.name}")\n')
    parts.append("        return pd.read_parquet(out_pq, engine=\"pyarrow\")\n")
    parts.append('    print(f"[spot] building from {raw}")\n')
    parts.append("    spot = load_spot(raw, start_year)\n")
    parts.append("    featured = compute_all_features(spot)\n")
    parts.append("    keep = [\"Datetime\"] + [c for c in build_feature_columns() if c in featured.columns]\n")
    parts.append("    featured = featured[keep]\n")
    parts.append("    if save:\n")
    parts.append("        featured.to_parquet(out_pq, index=False)\n")
    parts.append("        featured.to_csv(out_csv, index=False)\n")
    parts.append('        print(f"[spot] saved {out_pq}")\n')
    parts.append("    return featured\n")

    # Rebuild body carefully: include cells 3,5-16 properly without duplicate c16
    body: list[str] = [
        '"""Nifty spot minute features (from spot_features_nifty.ipynb)."""\n',
        "from __future__ import annotations\n\n",
        "from pathlib import Path\n\n",
        "import numpy as np\n",
        "import pandas as pd\n\n",
    ]
    c2 = cell_src("spot_features_nifty.ipynb", 2)
    # keep from START_YEAR through end, drop find_repo and paths and prints
    start = c2.find("START_YEAR")
    c2 = c2[start:]
    c2 = strip_side_effects(c2, ("print(",))
    body.append(c2)
    body.append("\n")
    for idx in (3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16):
        src = cell_src("spot_features_nifty.ipynb", idx)
        src = strip_side_effects(src, ("print(", "FEATURE_COLS = build_feature_columns()"))
        # drop trailing FEATURE_COLS assignment if any leftover
        lines = []
        for line in src.splitlines(True):
            if line.startswith("FEATURE_COLS"):
                continue
            lines.append(line)
        src = "".join(lines).rstrip() + "\n"
        if not src.strip():
            continue
        body.append(f"\n# --- cell {idx} ---\n")
        body.append(src)

    body.append(
        '''

def spot_features_paths(repo_dir: Path) -> tuple[Path, Path, Path]:
    """Return (raw_spot_csv, out_parquet, out_csv)."""
    raw = repo_dir / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
    out_dir = repo_dir / "data" / "features" / "v1" / "nifty"
    out_dir.mkdir(parents=True, exist_ok=True)
    return raw, out_dir / "NIFTY_SPOT_FEATURES.parquet", out_dir / "NIFTY_SPOT_FEATURES.csv"


def build_spot_features(
    repo_dir: Path,
    *,
    start_year: int | None = None,
    rebuild: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Load raw spot, compute features, optionally save parquet/csv."""
    sy = START_YEAR if start_year is None else start_year
    raw, out_pq, out_csv = spot_features_paths(repo_dir)
    if out_pq.exists() and not rebuild:
        print(f"[spot] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow")
    print(f"[spot] building from {raw} (start_year={sy})")
    spot = load_spot(raw, sy)
    featured = compute_all_features(spot)
    keep = ["Datetime"] + [c for c in build_feature_columns() if c in featured.columns]
    featured = featured[keep]
    if save:
        featured.to_parquet(out_pq, index=False)
        featured.to_csv(out_csv, index=False)
        print(f"[spot] saved {out_pq}")
    return featured
'''
    )
    (BASE / "spot_features_lib.py").write_text("".join(body), encoding="utf-8")
    print("wrote spot_features_lib.py")


def write_vix() -> None:
    body: list[str] = [
        '"""India VIX minute features (from india_vix_features.ipynb)."""\n',
        "from __future__ import annotations\n\n",
        "from pathlib import Path\n\n",
        "import numpy as np\n",
        "import pandas as pd\n\n",
    ]
    c2 = cell_src("india_vix_features.ipynb", 2)
    # Keep WINDOWS and horizons; drop path resolution globals
    start = c2.find("START_YEAR")
    c2 = c2[start:]
    # Remove VIX_PATH / OUT assignments if present after START
    lines = []
    for line in c2.splitlines(True):
        if line.startswith(("print(", "VIX_PATH", "OUT_DIR", "OUT_PARQUET", "OUT_CSV", "VIX_DIR", "VIX_PARQUET", "VIX_CSV", "def find_repo", "def resolve_vix", "REPO_DIR")):
            continue
        if line.strip().startswith("def resolve_vix"):
            continue
        lines.append(line)
    # Also drop the resolve function body if partially included — rewrite cleanly
    text = "".join(lines)
    # If resolve still in text, cut it
    if "def resolve_vix_input_path" in text:
        text = text[: text.find("def resolve_vix_input_path")]
    body.append(text.rstrip() + "\n\n")

    for idx in (3, 5, 6, 7, 8):
        src = cell_src("india_vix_features.ipynb", idx)
        src = strip_side_effects(
            src,
            ("print(", "vix = ", "FEATURE_COLS =", "from __future__", "from pathlib", "import "),
        )
        lines = [ln for ln in src.splitlines(True) if not ln.startswith("FEATURE_COLS") and not ln.startswith("vix")]
        src = "".join(lines).rstrip() + "\n"
        if not src.strip():
            continue
        body.append(f"\n# --- cell {idx} ---\n")
        body.append(src)

    body.append(
        '''

def resolve_vix_input_path(repo_dir: Path) -> Path:
    vix_dir = repo_dir / "data" / "raw_data" / "india_vix"
    for path in (
        vix_dir / "INDIA_VIX_1m_2023_present.parquet",
        vix_dir / "INDIA_VIX_1m_2023_present.csv",
    ):
        if path.exists():
            return path
    raise FileNotFoundError(
        f"No VIX input found in {vix_dir}. Run fetch_india_vix_breeze.ipynb first."
    )


def vix_features_paths(repo_dir: Path) -> tuple[Path, Path, Path]:
    """Return (raw_vix, out_parquet, out_csv)."""
    raw = resolve_vix_input_path(repo_dir)
    out_dir = repo_dir / "data" / "features" / "v1" / "india_vix"
    out_dir.mkdir(parents=True, exist_ok=True)
    return raw, out_dir / "INDIA_VIX_FEATURES.parquet", out_dir / "INDIA_VIX_FEATURES.csv"


def build_vix_features(
    repo_dir: Path,
    *,
    start_year: int | None = None,
    rebuild: bool = False,
    save: bool = True,
) -> pd.DataFrame:
    """Load raw India VIX, compute features, optionally save."""
    sy = START_YEAR if start_year is None else start_year
    raw, out_pq, out_csv = vix_features_paths(repo_dir)
    if out_pq.exists() and not rebuild:
        print(f"[vix] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow")
    print(f"[vix] building from {raw} (start_year={sy})")
    vix = load_vix(raw, sy)
    featured = compute_vix_features(vix)
    if save:
        featured.to_parquet(out_pq, index=False)
        featured.to_csv(out_csv, index=False)
        print(f"[vix] saved {out_pq}")
    return featured
'''
    )
    (BASE / "india_vix_features_lib.py").write_text("".join(body), encoding="utf-8")
    print("wrote india_vix_features_lib.py")


def write_pair() -> None:
    """Extract option pair logic cells into a library with build_pair_features_quarter."""
    body: list[str] = [
        '"""Strangle pair option features (from option_features_nifty_strangle_pair_1m.ipynb)."""\n',
        "from __future__ import annotations\n\n",
        "from datetime import time as dt_time\n",
        "from pathlib import Path\n\n",
        "import numpy as np\n",
        "import pandas as pd\n\n",
    ]
    # Cell 2: config without find_repo / prints / path globals that bind REPO
    c2 = cell_src("option_features_nifty_strangle_pair_1m.ipynb", 2)
    # Drop find_repo_dir through REPO_DIR assignment; keep from NIFTY_DIR? Better parameterize.
    # Keep constants from SAVE_INTERVAL_MIN onward but NIFTY_DIR needs repo.
    start = c2.find("SAVE_INTERVAL_MIN")
    c2 = c2[start:]
    c2 = strip_side_effects(c2, ("print(",))
    # Remove path helpers that assume NIFTY_DIR global — we'll redefine
    for fn in ("def processed_path", "def features_path", "def target_path"):
        if fn in c2:
            # cut from fn to next def or end — messy; remove by line filter
            pass
    lines = []
    skip = False
    skip_fns = {"processed_path", "features_path", "target_path"}
    for line in c2.splitlines(True):
        if line.startswith("def ") and any(line.startswith(f"def {n}") for n in skip_fns):
            skip = True
            continue
        if skip:
            if line.startswith("def ") or (line.strip() and not line.startswith((" ", "\t")) and not line.startswith(")")):
                if line.startswith("def "):
                    skip = False
                elif not line.startswith((" ", "\t", ")", "#")) and line.strip():
                    skip = False
                else:
                    continue
            else:
                if line.startswith("def "):
                    skip = False
                else:
                    # still in function
                    if line.startswith(" ") or line.startswith("\t") or line.strip() == "":
                        continue
                    skip = False
        if skip:
            continue
        if line.startswith(("OUT_DIR =", "TARGET_DIR =", "NIFTY_DIR =", "REPO_DIR =")):
            continue
        if "OUT_DIR.mkdir" in line:
            continue
        lines.append(line)
    body.append("".join(lines).rstrip() + "\n\n")

    for idx in (4, 6):
        src = cell_src("option_features_nifty_strangle_pair_1m.ipynb", idx)
        src = strip_side_effects(src, ("print(",))
        # Keep prints inside functions — strip_side_effects only drops line-start print at any indent? 
        # Our strip only checks startswith so indented prints kept. Good.
        # But we also stripped unindented prints in process loops — those are inside functions with indent.
        body.append(f"\n# --- cell {idx} ---\n")
        body.append(src)
        body.append("\n")

    # Patch: cell 6 uses OUT_DIR, NIFTY_DIR, processed_path, features_path — add wrappers
    body.append(
        '''

# ── Path helpers (parameterized by repo) ───────────────────────────

def nifty_feature_dir(repo_dir: Path) -> Path:
    return repo_dir / "data" / "features" / "v1" / "nifty"


def pair_out_dir(repo_dir: Path) -> Path:
    d = nifty_feature_dir(repo_dir) / "option_features_strangle_pair_1m"
    d.mkdir(parents=True, exist_ok=True)
    return d


def processed_path(repo_dir: Path, year: int) -> Path:
    return nifty_feature_dir(repo_dir) / f"NIFTY_OPTION_PROCESSED_{year}.parquet"


def features_path(repo_dir: Path, year: int, quarter: int) -> Path:
    return (
        pair_out_dir(repo_dir)
        / f"NIFTY_STRANGLE_PAIR_FEATURES_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
    )


def target_path(repo_dir: Path, year: int, quarter: int) -> Path:
    return (
        nifty_feature_dir(repo_dir)
        / "target_variable_strangle_pnl"
        / f"NIFTY_TARGET_STRANGLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
    )


def _bind_repo(repo_dir: Path) -> None:
    """Set module-level NIFTY_DIR/OUT_DIR used by process_one_quarter internals."""
    global NIFTY_DIR, OUT_DIR, TARGET_DIR
    NIFTY_DIR = nifty_feature_dir(repo_dir)
    OUT_DIR = pair_out_dir(repo_dir)
    TARGET_DIR = NIFTY_DIR / "target_variable_strangle_pnl"


# Monkey-patch path helpers used inside extracted process_one_quarter (1-arg forms)
def _install_legacy_path_helpers(repo_dir: Path) -> None:
    global processed_path, features_path, target_path
    _bind_repo(repo_dir)

    def _processed(year: int) -> Path:
        return nifty_feature_dir(repo_dir) / f"NIFTY_OPTION_PROCESSED_{year}.parquet"

    def _features(year: int, quarter: int) -> Path:
        return (
            pair_out_dir(repo_dir)
            / f"NIFTY_STRANGLE_PAIR_FEATURES_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
        )

    def _target(year: int, quarter: int) -> Path:
        return (
            nifty_feature_dir(repo_dir)
            / "target_variable_strangle_pnl"
            / f"NIFTY_TARGET_STRANGLE_{year}_Q{quarter}_{SAVE_INTERVAL_MIN}m.parquet"
        )

    processed_path = _processed  # type: ignore[misc, assignment]
    features_path = _features  # type: ignore[misc, assignment]
    target_path = _target  # type: ignore[misc, assignment]


def build_pair_features_quarter(
    repo_dir: Path,
    year: int,
    quarter: int,
    *,
    rebuild: bool = False,
    save: bool = True,
    pairs: list[dict[str, int]] | None = None,
    mom_tail: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    """Build one quarter of strangle pair features. Returns (df, mom_tail)."""
    _install_legacy_path_helpers(repo_dir)
    out_pq = features_path(year, quarter)
    if out_pq.exists() and not rebuild:
        print(f"[pair] reuse {out_pq.name}")
        return pd.read_parquet(out_pq, engine="pyarrow"), mom_tail
    if not processed_path(year).exists():
        print(f"[pair] SKIP missing processed options: {processed_path(year).name}")
        return None, mom_tail
    use_pairs = pairs if pairs is not None else STRANGLE_PAIRS
    print(f"[pair] building {year} Q{quarter} …")
    df, new_tail = process_one_quarter(year, quarter, use_pairs, mom_tail=mom_tail)
    if df is None or df.empty:
        return None, new_tail
    if save and SAVE_OUTPUT:
        df.to_parquet(out_pq, index=False)
        print(f"[pair] saved {out_pq.name} rows={len(df):,}")
    return df, new_tail


def build_all_pair_features(
    repo_dir: Path,
    years: list[int],
    *,
    rebuild: bool = False,
    save: bool = True,
) -> list[Path]:
    """Build pair features for all years/quarters; returns list of parquet paths written/reused."""
    _install_legacy_path_helpers(repo_dir)
    pairs = build_strangle_pairs()
    written: list[Path] = []
    mom_tail: pd.DataFrame | None = None
    for year in years:
        for quarter in (1, 2, 3, 4):
            if quarter == 1 and WARMUP_PRIOR_Q_FOR_Q1 and mom_tail is None:
                # warm from prior year Q4 if available
                prev = features_path(year - 1, 4)
                # warmup_prior_q4 uses processed data; call if present
                try:
                    mom_tail = warmup_prior_q4(year)
                except Exception as exc:  # noqa: BLE001
                    print(f"[pair] warmup skip: {exc}")
                    mom_tail = None
            df, mom_tail = build_pair_features_quarter(
                repo_dir, year, quarter, rebuild=rebuild, save=save, pairs=pairs, mom_tail=mom_tail
            )
            pq = features_path(year, quarter)
            if pq.exists():
                written.append(pq)
    return written


def list_available_pair_quarters(repo_dir: Path) -> list[tuple[int, int]]:
    d = pair_out_dir(repo_dir)
    out: list[tuple[int, int]] = []
    for p in sorted(d.glob(f"NIFTY_STRANGLE_PAIR_FEATURES_*_Q*_{SAVE_INTERVAL_MIN}m.parquet")):
        # NIFTY_STRANGLE_PAIR_FEATURES_2023_Q1_1m.parquet
        parts = p.stem.split("_")
        try:
            year = int(parts[-3])
            q = int(parts[-2].replace("Q", ""))
            out.append((year, q))
        except Exception:  # noqa: BLE001
            continue
    return out
'''
    )
    (BASE / "strangle_pair_features_lib.py").write_text("".join(body), encoding="utf-8")
    print("wrote strangle_pair_features_lib.py")


if __name__ == "__main__":
    write_spot()
    write_vix()
    write_pair()
    print("done")
