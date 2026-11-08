"""Apply VAL_SPLIT_MODE chrono|random day-split to all training_new + training_recovery nbs."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FOLDERS = [ROOT / "training_new", ROOT / "training_recovery"]

CONFIG_BLOCK_OLD = re.compile(
    r"FIT_FRAC\s*=\s*[0-9.]+\n(?!VAL_SPLIT_MODE)",
    re.M,
)

CONFIG_INSERT = (
    "FIT_FRAC = 0.7\n"
    "# Fit/Val split within TRAIN_START..TRAIN_END (by trading day, not row):\n"
    '#   "chrono" — first FIT_FRAC days = Fit, last (1-FIT_FRAC) = Val (current default)\n'
    '#   "random" — random FIT_FRAC of days = Fit, rest = Val (latest days can land in Fit)\n'
    'VAL_SPLIT_MODE = "chrono"  # "chrono" | "random"\n'
    "VAL_SPLIT_SEED = 42  # used only when VAL_SPLIT_MODE == \"random\"\n"
)

# Preserve existing FIT_FRAC value if present
def inject_config(text: str) -> str:
    if "VAL_SPLIT_MODE" in text:
        return text
    m = re.search(r"FIT_FRAC\s*=\s*([0-9.]+)", text)
    frac = m.group(1) if m else "0.7"
    insert = CONFIG_INSERT.replace("FIT_FRAC = 0.7", f"FIT_FRAC = {frac}", 1)
    text2, n = re.subn(
        r"FIT_FRAC\s*=\s*[0-9.]+\n",
        insert,
        text,
        count=1,
    )
    if n != 1:
        raise RuntimeError("FIT_FRAC inject failed")
    return text2


def patch_print(text: str) -> str:
    old = 'print(f"Fit/Val: {FIT_FRAC:.0%} / {1 - FIT_FRAC:.0%} by trading day")'
    new = (
        "print(\n"
        '    f"Fit/Val: {FIT_FRAC:.0%} / {1 - FIT_FRAC:.0%} by trading day | "\n'
        '    f"mode={VAL_SPLIT_MODE}"\n'
        '    + (f" seed={VAL_SPLIT_SEED}" if VAL_SPLIT_MODE == "random" else "")\n'
        ")"
    )
    if old in text:
        return text.replace(old, new)
    # already patched?
    if "mode={VAL_SPLIT_MODE}" in text:
        return text
    raise RuntimeError("Fit/Val print not found")


SPLIT_OLD = '''train_df["TradeDate"] = train_df["Datetime"].dt.normalize()
days = np.array(sorted(train_df["TradeDate"].unique()))
n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
fit_days = set(days[:n_fit_days])
val_days = set(days[n_fit_days:])
fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()'''

SPLIT_NEW = '''train_df["TradeDate"] = train_df["Datetime"].dt.normalize()
days = np.array(sorted(train_df["TradeDate"].unique()))
n_fit_days = max(1, int(np.floor(len(days) * FIT_FRAC)))
n_fit_days = min(n_fit_days, max(1, len(days) - 1))  # keep at least 1 val day when possible

mode = str(globals().get("VAL_SPLIT_MODE", "chrono")).strip().lower()
if mode not in {"chrono", "random"}:
    raise ValueError(f"VAL_SPLIT_MODE must be 'chrono' or 'random', got {mode!r}")

if mode == "chrono":
    # Current behavior: oldest days -> Fit, newest days -> Val
    fit_days = set(days[:n_fit_days])
    val_days = set(days[n_fit_days:])
else:
    # Random day split: latest days can land in Fit
    rng = np.random.default_rng(int(globals().get("VAL_SPLIT_SEED", 42)))
    perm = rng.permutation(len(days))
    fit_idx = perm[:n_fit_days]
    val_idx = perm[n_fit_days:]
    fit_days = set(days[fit_idx])
    val_days = set(days[val_idx])

fit_df = train_df.loc[train_df["TradeDate"].isin(fit_days)].copy()
val_df = train_df.loc[train_df["TradeDate"].isin(val_days)].copy()
print(f"VAL_SPLIT_MODE={mode} | fit_days={len(fit_days)} val_days={len(val_days)} (of {len(days)} train days)")'''


def patch_split(text: str) -> str:
    if "VAL_SPLIT_MODE={mode}" in text or 'VAL_SPLIT_MODE={mode}' in text or "Random day split" in text:
        return text
    if SPLIT_OLD not in text:
        # try normalized newlines already ok; maybe slight diff
        raise RuntimeError("split block not found")
    return text.replace(SPLIT_OLD, SPLIT_NEW)


def patch_markdown(text: str) -> str:
    if text.strip().startswith("## Fit / Val / OOT splits") and "VAL_SPLIT_MODE" not in text:
        return (
            "## Fit / Val / OOT splits\n"
            "\n"
            "Within `TRAIN_START`→`TRAIN_END`, Fit/Val are split **by trading day** via `VAL_SPLIT_MODE`:\n"
            "\n"
            "- **`chrono`** (default): first `FIT_FRAC` days → Fit, remaining (newest) → Val\n"
            "- **`random`**: random `FIT_FRAC` of days → Fit, rest → Val (`VAL_SPLIT_SEED`)\n"
            "\n"
            "OOT weeks stay fully held out either way.\n"
        )
    return text


def patch_meta(text: str) -> str:
    if '"val_split_mode"' in text:
        return text
    # Insert after train_end line inside metadata dict
    pat = re.compile(
        r'("train_end":\s*str\(TRAIN_END\.date\(\)\),\n)',
    )
    repl = (
        r'\1'
        r'        "fit_frac": float(FIT_FRAC),\n'
        r'        "val_split_mode": str(globals().get("VAL_SPLIT_MODE", "chrono")),\n'
        r'        "val_split_seed": int(globals().get("VAL_SPLIT_SEED", 42)),\n'
    )
    text2, n = pat.subn(repl, text, count=1)
    if n != 1:
        # alternate formatting
        pat2 = re.compile(
            r'("train_end":\s*str\(TRAIN_END\.date\(\)\),\n)(\s*"oot_)',
        )
        text2, n = pat2.subn(
            r'\1        "fit_frac": float(FIT_FRAC),\n'
            r'        "val_split_mode": str(globals().get("VAL_SPLIT_MODE", "chrono")),\n'
            r'        "val_split_seed": int(globals().get("VAL_SPLIT_SEED", 42)),\n'
            r'\2',
            text,
            count=1,
        )
    if n != 1:
        raise RuntimeError("metadata train_end insert failed")
    return text2


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_nb(path: Path) -> list[str]:
    nb = json.loads(path.read_text(encoding="utf-8"))
    done: list[str] = []
    for cell in nb["cells"]:
        t = "".join(cell.get("source", []))
        orig = t
        if cell.get("cell_type") == "markdown" and "## Fit / Val / OOT splits" in t:
            t = patch_markdown(t)
        elif cell.get("cell_type") == "code":
            if "FIT_FRAC" in t and "COMBINE_DIR" in t or ("FIT_FRAC" in t and "TRAIN_END" in t and "MODEL_GROUP" in t):
                if "VAL_SPLIT_MODE" not in t:
                    t = inject_config(t)
                if 'print(f"Fit/Val:' in t or "Fit/Val: {FIT_FRAC" in t:
                    try:
                        t = patch_print(t)
                    except RuntimeError:
                        if "mode={VAL_SPLIT_MODE}" not in t:
                            raise
            if 'train_df["TradeDate"]' in t and "n_fit_days" in t:
                t = patch_split(t)
            if '"train_end"' in t and "run_tag" in t:
                t = patch_meta(t)
        if t != orig:
            set_src(cell, t)
            done.append(cell.get("cell_type", "?"))
    if not done and "VAL_SPLIT_MODE" in path.read_text(encoding="utf-8"):
        return ["already"]
    if "VAL_SPLIT_MODE" not in "".join("".join(c.get("source", [])) for c in nb["cells"]):
        raise RuntimeError(f"patch incomplete for {path.name}")
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return done


def main() -> None:
    files: list[Path] = []
    for d in FOLDERS:
        files.extend(sorted(d.glob("train_strangle_eod_binary_lean_*_oot.ipynb")))
    assert len(files) == 24, len(files)

    for fp in files:
        try:
            done = patch_nb(fp)
            print(f"OK {fp.parent.name}/{fp.name}: {done}")
        except Exception as e:
            print(f"FAIL {fp.parent.name}/{fp.name}: {e}")
            raise

    # verify
    for fp in files:
        t = fp.read_text(encoding="utf-8")
        assert "VAL_SPLIT_MODE" in t, fp
        assert "Random day split" in t or "VAL_SPLIT_MODE={mode}" in t or 'mode == "chrono"' in t, fp
        assert "val_split_mode" in t, fp
    print(f"Verified {len(files)} notebooks")


if __name__ == "__main__":
    main()
