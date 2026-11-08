"""Sync max-excursion notebooks with feb2024w2 v1 model + backtest patterns."""
from __future__ import annotations

import json
import uuid
from pathlib import Path

VOL_DIR = Path(__file__).resolve().parent
REF_NB = VOL_DIR / "train_max_excursion_q90_end_20240209_feb2024w2_monfri_weeks_v1.ipynb"

TARGETS = [
    "train_max_excursion_q90_end_2024_07_aug_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2024_08_sep_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2024_09_oct_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2024_10_nov_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2024_11_dec_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2024_12_jan_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2025_01_feb_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2025_12_jan_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2026_01_feb_monfri_weeks.ipynb",
    "train_max_excursion_q90_end_2026_02_mar_monfri_weeks.ipynb",
]

WING_PICK_MD_OLD = (
    "- **`STRANGLE_WING_PICK`:** `range_tightest` (tightest pass ≥ floor) | **`range_farthest`** "
    "(farthest pass ≥ floor) | `tightest` | `widest` | `median`"
)
WING_PICK_MD_NEW = (
    "- **`STRANGLE_WING_PICK`:** apply **after** IV + liquidity + credit filters on each wing; then "
    "`range_tightest` (tightest tradeable ≥ floor) | **`range_farthest`** (farthest tradeable ≥ floor) | "
    "`tightest` | `widest` | `median` (median of tradeable wings from **range floor** `k_range_min` "
    "through `STRANGLE_WING_MAX`; even count → **higher** central wing)"
)

FEAT_SEL_MD_OLD = (
    "Feature selection: top ±20 Spearman ρ vs target on **fit** rows only, plus **`TradeDay`** "
    "(Mon=0 … Fri=4) always included (41 model features)."
)
FEAT_SEL_MD_NEW = (
    "Feature selection: top ±20 Spearman ρ vs target on **fit** rows only, plus always included: "
    "**`TradeDay`**, **`near_tte_minutes`**, **`next_tte_minutes`**."
)
FEAT_SEL_MD_OLD2 = "Feature selection: top ±20 Spearman ρ vs target on **fit** rows only."

BUILD_MODEL_OLD = """def build_model_features(corr_selected: list[str]) -> list[str]:
    cols = list(dict.fromkeys(corr_selected))
    if TRADE_DAY_COL not in cols:
        cols.append(TRADE_DAY_COL)
    return cols"""

BUILD_MODEL_NEW = """def build_model_features(corr_selected: list[str]) -> list[str]:
    cols = list(dict.fromkeys(CORR_MUST_INCLUDE + corr_selected))
    if TRADE_DAY_COL not in cols:
        cols.append(TRADE_DAY_COL)
    return cols"""

PICK_CORR_OLD = """def pick_corr_subset(corr_df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    top_pos = corr_df.head(CORR_TOP_N)["feature"].tolist()
    top_neg = corr_df.nsmallest(CORR_TOP_N, "rho")["feature"].tolist()
    selected = list(dict.fromkeys(top_pos + top_neg))
    selected_df = corr_df[corr_df["feature"].isin(selected)].sort_values("rho", ascending=False)
    return selected, selected_df"""

PICK_CORR_NEW = """def pick_corr_subset(corr_df: pd.DataFrame) -> tuple[list[str], pd.DataFrame]:
    top_pos = corr_df.head(CORR_TOP_N)["feature"].tolist()
    top_neg = corr_df.nsmallest(CORR_TOP_N, "rho")["feature"].tolist()
    selected = list(dict.fromkeys(CORR_MUST_INCLUDE + top_pos + top_neg))
    selected_df = corr_df[corr_df["feature"].isin(selected)].copy()
    missing = [f for f in CORR_MUST_INCLUDE if f not in set(corr_df["feature"])]
    if missing:
        pad = pd.DataFrame({"feature": missing, "rho": np.nan})
        selected_df = pd.concat([selected_df, pad], ignore_index=True)
    selected_df = selected_df.sort_values("rho", ascending=False, na_position="last")
    return selected, selected_df"""

TTE_CONFIG_MODERN = """TRADE_DAY_COL = "TradeDay"
TTE_ALWAYS_FEATURES = ("near_tte_minutes", "next_tte_minutes")
CORR_MUST_INCLUDE = list(TTE_ALWAYS_FEATURES)
ALWAYS_INCLUDE_FEATURES = (TRADE_DAY_COL,) + TTE_ALWAYS_FEATURES
TRADE_DAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri")
TRADE_DAYS = tuple(range(len(TRADE_DAY_LABELS)))
CORR_EXCLUDE = set(DROP_FROM_FEATURES + LEAKAGE_COLS + list(ALWAYS_INCLUDE_FEATURES))"""

TTE_CONFIG_LEGACY = """TRADE_DAY_COL = "TradeDay"
TTE_ALWAYS_FEATURES = ("near_tte_minutes", "next_tte_minutes")
CORR_MUST_INCLUDE = list(TTE_ALWAYS_FEATURES)
ALWAYS_INCLUDE_FEATURES = (TRADE_DAY_COL,) + TTE_ALWAYS_FEATURES
CORR_EXCLUDE = set(DROP_FROM_FEATURES + LEAKAGE_COLS + list(ALWAYS_INCLUDE_FEATURES))"""

ADD_TRADE_DAY_FN = '''

def add_trade_day_feature(df: pd.DataFrame) -> pd.DataFrame:
    """Mon=0 … Fri=4 from Datetime (weekday, IST session rows are Mon–Fri only)."""
    out = df.copy()
    out[TRADE_DAY_COL] = pd.to_datetime(out["Datetime"]).dt.dayofweek.astype(np.int8)
    return out
'''

BUILD_MODEL_LEGACY = '''
def build_model_features(corr_selected: list[str]) -> list[str]:
    cols = list(dict.fromkeys(CORR_MUST_INCLUDE + corr_selected))
    if TRADE_DAY_COL not in cols:
        cols.append(TRADE_DAY_COL)
    return cols
'''


def cell_text(cell: dict) -> str:
    return "".join(cell.get("source", []))


def set_cell_text(cell: dict, text: str) -> None:
    if text.endswith("\n"):
        lines = text.splitlines(keepends=True)
    else:
        lines = text.splitlines(keepends=True) or [text]
        if lines and not lines[-1].endswith("\n"):
            pass
    cell["source"] = lines


def replace_in_notebook(nb: dict, pairs: list[tuple[str, str]]) -> int:
    n = 0
    for cell in nb["cells"]:
        if cell["cell_type"] not in ("code", "markdown"):
            continue
        text = cell_text(cell)
        orig = text
        for old, new in pairs:
            if old in text:
                text = text.replace(old, new)
        if text != orig:
            set_cell_text(cell, text)
            n += 1
    return n


def has_trade_day_col(nb: dict) -> bool:
    return any("TRADE_DAY_COL" in cell_text(c) for c in nb["cells"] if c["cell_type"] == "code")


def has_next_expiry(nb: dict) -> bool:
    return any("EXPIRY_MODE_NEXT" in cell_text(c) for c in nb["cells"])


def extract_next_expiry_cells(ref: dict, oot_tag: str = "w1") -> tuple[dict, dict]:
    md_cell = None
    code_cell = None
    for cell in ref["cells"]:
        t = cell_text(cell)
        if cell["cell_type"] == "markdown" and "next expiry only" in t.lower():
            md_cell = json.loads(json.dumps(cell))
            set_cell_text(md_cell, t.replace("OOT week 2", "OOT week 1"))
        if cell["cell_type"] == "code" and "EXPIRY_MODE_NEXT" in t:
            code_cell = json.loads(json.dumps(cell))
            t = t.replace("feb2024_w2", "w1")
            t = t.replace("_oot_w2_", f"_oot_{oot_tag}_")
            set_cell_text(code_cell, t)
    if md_cell is None or code_cell is None:
        raise RuntimeError("Reference notebook missing next-expiry cells")
    md_cell["id"] = str(uuid.uuid4())[:8]
    code_cell["id"] = str(uuid.uuid4())[:8]
    md_cell["outputs"] = []
    code_cell["outputs"] = []
    code_cell["execution_count"] = None
    return md_cell, code_cell


def patch_modern(nb: dict) -> list[str]:
    changes: list[str] = []
    pairs = [
        (FEAT_SEL_MD_OLD, FEAT_SEL_MD_NEW),
        (FEAT_SEL_MD_OLD2, FEAT_SEL_MD_NEW),
        (
            'TRADE_DAY_COL = "TradeDay"\nTRADE_DAY_LABELS = ("Mon", "Tue", "Wed", "Thu", "Fri")\n'
            'TRADE_DAYS = tuple(range(len(TRADE_DAY_LABELS)))\n'
            "CORR_EXCLUDE = set(DROP_FROM_FEATURES + LEAKAGE_COLS + [TRADE_DAY_COL])",
            TTE_CONFIG_MODERN,
        ),
        (BUILD_MODEL_OLD, BUILD_MODEL_NEW),
        (PICK_CORR_OLD, PICK_CORR_NEW),
        (
            'print(f"\\nSelected {len(selected_cols)} features (top +/-{CORR_TOP_N} Spearman vs {TARGET_COL})")\n'
            'print(f"Model input: {len(model_feature_cols)} features ({TRADE_DAY_COL} added: Mon=0 … Fri=4)")',
            'print(f"CORR_MUST_INCLUDE: {CORR_MUST_INCLUDE}")\n'
            'print(f"\\nSelected {len(selected_cols)} features (top +/-{CORR_TOP_N} Spearman + must-include)")\n'
            'print(f"Model input: {len(model_feature_cols)} features ({TRADE_DAY_COL} + TTE always included)")',
        ),
        (
            "model_feature_cols = build_model_features(selected_cols)\n",
            "model_feature_cols = build_model_features(selected_cols)\n"
            'assert len(model_feature_cols) == len(set(model_feature_cols)), "duplicate feature columns"\n',
        ),
        (
            '        "feature_cols": model_feature_cols,\n        "median_fill": medians,',
            '        "feature_cols": model_feature_cols,\n        "corr_must_include": CORR_MUST_INCLUDE,\n        "median_fill": medians,',
        ),
        (WING_PICK_MD_OLD, WING_PICK_MD_NEW),
        ("- TP **10%** / SL **12%**", "- TP **8%** / SL **12%**"),
        ('STRANGLE_WING_MAX = 7\n', 'STRANGLE_WING_MAX = 10\n'),
        ('STRANGLE_WING_MAX = 8\n', 'STRANGLE_WING_MAX = 10\n'),
        ('STRANGLE_WING_PICK = "range_tightest"\n', 'STRANGLE_WING_PICK = "median"\n'),
        ("TAKE_PROFIT_PCT = 10.0\n", "TAKE_PROFIT_PCT = 8.0\n"),
        ("TAKE_PROFIT_PCT = 10\n", "TAKE_PROFIT_PCT = 8.0\n"),
        (
            'STRANGLE_OUT_DIR = MODEL_DIR / "strangle_oot_w1_range_tightest"\n',
            'STRANGLE_OUT_DIR = MODEL_DIR / f"strangle_oot_w1_{STRANGLE_WING_PICK}"\n',
        ),
    ]
    n = replace_in_notebook(nb, pairs)
    if n:
        changes.append(f"text_replacements({n} cells)")
    return changes


def patch_legacy(nb: dict) -> list[str]:
    changes: list[str] = []
    pairs = [
        (FEAT_SEL_MD_OLD2, FEAT_SEL_MD_NEW),
        (
            "CORR_TOP_N = 20\nCORR_EXCLUDE = set(DROP_FROM_FEATURES + LEAKAGE_COLS)\n",
            f"CORR_TOP_N = 20\n{TTE_CONFIG_LEGACY}\n",
        ),
        (PICK_CORR_OLD, PICK_CORR_NEW),
        (
            "selected_cols, selected_df = pick_corr_subset(corr_df)\n"
            'print(f"\\nSelected {len(selected_cols)} features (top +/-{CORR_TOP_N} Spearman vs {TARGET_COL})")',
            "selected_cols, selected_df = pick_corr_subset(corr_df)\n"
            "model_feature_cols = build_model_features(selected_cols)\n"
            'print(f"CORR_MUST_INCLUDE: {CORR_MUST_INCLUDE}")\n'
            'print(f"\\nSelected {len(selected_cols)} features (top +/-{CORR_TOP_N} Spearman + must-include)")\n'
            'print(f"Model input: {len(model_feature_cols)} features ({TRADE_DAY_COL} + TTE always included)")\n'
            'assert len(model_feature_cols) == len(set(model_feature_cols)), "duplicate feature columns"',
        ),
        ("prepare_xy(fit_df, selected_cols)", "prepare_xy(fit_df, model_feature_cols)"),
        ("evaluate_frame(model, frame, selected_cols,", "evaluate_frame(model, frame, model_feature_cols,"),
        ("score_frame(frame, selected_cols,", "score_frame(frame, model_feature_cols,"),
        ("evaluate_frame(model, slice_df, selected_cols,", "evaluate_frame(model, slice_df, model_feature_cols,"),
        ("score_frame(slice_df, selected_cols,", "score_frame(slice_df, model_feature_cols,"),
        (
            '        "feature_cols": selected_cols,',
            '        "feature_cols": model_feature_cols,\n        "corr_must_include": CORR_MUST_INCLUDE,',
        ),
    ]
    n = replace_in_notebook(nb, pairs)
    if n:
        changes.append(f"legacy_text({n} cells)")

    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        text = cell_text(cell)
        if "def load_quarters(" in text and "add_trade_day_feature" not in text:
            if "return out\n" in text and 'out["Datetime"]' in text:
                text = text.replace(
                    '    out["Datetime"] = pd.to_datetime(out["Datetime"])\n    return out\n',
                    '    out["Datetime"] = pd.to_datetime(out["Datetime"])\n    return add_trade_day_feature(out)\n',
                )
                if "def add_trade_day_feature" not in text:
                    text = text.replace(
                        "def load_quarters(quarters: list[tuple[int, int]]) -> pd.DataFrame:",
                        ADD_TRADE_DAY_FN.lstrip("\n") + "\n\ndef load_quarters(quarters: list[tuple[int, int]]) -> pd.DataFrame:",
                    )
                set_cell_text(cell, text)
                changes.append("load_quarters+TradeDay")
        if "def pick_corr_subset" in text and "def build_model_features" not in text:
            text = text.replace(
                "def pick_corr_subset(corr_df: pd.DataFrame)",
                BUILD_MODEL_LEGACY.lstrip("\n") + "\n\ndef pick_corr_subset(corr_df: pd.DataFrame)",
            )
            set_cell_text(cell, text)
            changes.append("build_model_features")

    # Replace legacy RV-ratio strangle block with MaxExcursion-only block from reference
    strangle_md_idx = None
    strangle_cfg_idx = None
    for i, cell in enumerate(nb["cells"]):
        t = cell_text(cell)
        if cell["cell_type"] == "markdown" and "## Strangle" in t and "RV Q90" in t:
            strangle_md_idx = i
        if cell["cell_type"] == "code" and "Range + tightest strangle" in t:
            strangle_cfg_idx = i

    if strangle_cfg_idx is not None:
        ref = json.loads(REF_NB.read_text(encoding="utf-8"))
        ref_md = next(c for c in ref["cells"] if c["cell_type"] == "markdown" and "## Strangle" in cell_text(c) and "next expiry" not in cell_text(c).lower())
        ref_cfg = next(c for c in ref["cells"] if c["cell_type"] == "code" and "# ── Range strangle" in cell_text(c))
        new_md = json.loads(json.dumps(ref_md))
        new_cfg = json.loads(json.dumps(ref_cfg))
        new_md["id"] = str(uuid.uuid4())[:8]
        new_cfg["id"] = str(uuid.uuid4())[:8]
        new_md["outputs"] = []
        new_cfg["outputs"] = []
        new_cfg["execution_count"] = None
        md_t = cell_text(new_md).replace("OOT week 2", "OOT week 1")
        cfg_t = cell_text(new_cfg)
        cfg_t = cfg_t.replace("strangle_oot_feb2024_w2_", "strangle_oot_w1_")
        cfg_t = cfg_t.replace("MAX_PRED_EXCURSION_PCT = 0.0062", "MAX_PRED_EXCURSION_PCT = 0.0066  # tune per OOT week")
        set_cell_text(new_md, md_t)
        set_cell_text(new_cfg, cfg_t)
        if strangle_md_idx is not None:
            nb["cells"][strangle_md_idx] = new_md
        if strangle_cfg_idx is not None:
            nb["cells"][strangle_cfg_idx] = new_cfg
        changes.append("replaced_legacy_strangle_config")

    return changes


LEGACY_RUN_OLD_MARKER = "def load_rv_q90_artifact(model_dir: Path) -> dict:"


REF_RUN_NB = VOL_DIR / "train_max_excursion_q90_end_2024_07_aug_monfri_weeks.ipynb"


def patch_legacy_strangle_run(nb: dict) -> bool:
    ref = json.loads(REF_RUN_NB.read_text(encoding="utf-8"))
    ref_run = next(
        c
        for c in ref["cells"]
        if c["cell_type"] == "code"
        and "# ── Score OOT w1: MaxExcursion Q90 for range floor ──" in cell_text(c)
    )
    new_run = json.loads(json.dumps(ref_run))
    new_run["id"] = str(uuid.uuid4())[:8]
    new_run["outputs"] = []
    new_run["execution_count"] = None
    run_text = cell_text(new_run).replace("OOT week 2", "OOT week 1")
    set_cell_text(new_run, run_text)
    for i, cell in enumerate(nb["cells"]):
        if cell["cell_type"] == "code" and LEGACY_RUN_OLD_MARKER in cell_text(cell):
            nb["cells"][i] = new_run
            return True
    return False


def sync_notebook(path: Path) -> list[str]:
    text = path.read_text(encoding="utf-8")
    nb = json.loads(text)
    changes: list[str] = []

    if "TTE_ALWAYS_FEATURES" not in text:
        if has_trade_day_col(nb):
            changes.extend(patch_modern(nb))
        else:
            changes.extend(patch_legacy(nb))
    else:
        changes.append("tte_present")

    if not has_next_expiry(nb):
        ref = json.loads(REF_NB.read_text(encoding="utf-8"))
        md_cell, code_cell = extract_next_expiry_cells(ref)
        nb["cells"].extend([md_cell, code_cell])
        changes.append("added_next_expiry_cells")
    else:
        changes.append("nextexp_present")

    # Idempotent strangle / model doc patches even when TTE already present
    n = replace_in_notebook(
        nb,
        [
            (WING_PICK_MD_OLD, WING_PICK_MD_NEW),
            (FEAT_SEL_MD_OLD, FEAT_SEL_MD_NEW),
            (FEAT_SEL_MD_OLD2, FEAT_SEL_MD_NEW),
            ('STRANGLE_WING_MAX = 7\n', 'STRANGLE_WING_MAX = 10\n'),
            ('STRANGLE_WING_PICK = "range_tightest"\n', 'STRANGLE_WING_PICK = "median"\n'),
            ("TAKE_PROFIT_PCT = 10.0\n", "TAKE_PROFIT_PCT = 8.0\n"),
            ("- TP **10%** / SL **12%**", "- TP **8%** / SL **12%**"),
        ],
    )
    if n:
        changes.append(f"strangle_patches({n})")

    if "duplicate feature columns" not in text and "model_feature_cols = build_model_features" in text:
        replace_in_notebook(
            nb,
            [
                (
                    "model_feature_cols = build_model_features(selected_cols)\n",
                    "model_feature_cols = build_model_features(selected_cols)\n"
                    'assert len(model_feature_cols) == len(set(model_feature_cols)), "duplicate feature columns"\n',
                ),
            ],
        )
        changes.append("assert_duplicates")

    if '"corr_must_include"' not in text:
        replace_in_notebook(
            nb,
            [
                (
                    '        "feature_cols": model_feature_cols,\n        "median_fill": medians,',
                    '        "feature_cols": model_feature_cols,\n        "corr_must_include": CORR_MUST_INCLUDE,\n        "median_fill": medians,',
                ),
                (
                    '        "feature_cols": selected_cols,',
                    '        "feature_cols": model_feature_cols,\n        "corr_must_include": CORR_MUST_INCLUDE,',
                ),
            ],
        )
        changes.append("artifact_corr_must_include")

    if patch_legacy_strangle_run(nb):
        changes.append("replaced_legacy_strangle_run")

    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return changes


def main() -> None:
    for name in TARGETS:
        path = VOL_DIR / name
        if not path.exists():
            print(f"SKIP missing: {name}")
            continue
        try:
            changes = sync_notebook(path)
            print(f"{name}: {', '.join(changes) or 'no changes'}")
        except Exception as e:
            print(f"{name}: ERROR {e}")


if __name__ == "__main__":
    main()
