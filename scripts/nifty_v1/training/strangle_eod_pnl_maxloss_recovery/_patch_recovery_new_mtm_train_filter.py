"""
Apply REQUIRE_NEGATIVE_MTM_TO_CUT at training level in recovery_new notebooks.

When True:
  - after load, keep only rows with MTM capital return vs entry < 0
  - fit / val / OOT score on that filtered universe
  - OOT exit sim still uses the same flag when deciding to cut
"""
from __future__ import annotations

import json
import re
from pathlib import Path

DST = Path(__file__).resolve().parent / "recovery_new"

CONFIG_INSERT = (
    "REQUIRE_NEGATIVE_MTM_TO_CUT = True  # train/score only bars with MTM vs entry < 0; "
    "also gates OOT exit cuts\n"
)

MTM_FILTER_BLOCK = '''
# Capital MTM vs entry (same formula as OOT exit sim / EOD target constants)
_MTM_LOT = 65
_MTM_CAPITAL = 225_000.0
_MTM_SLIP_E = 0.5 / 100.0
_MTM_SLIP_X = 0.5 / 100.0


def add_mtm_return_pct(df: pd.DataFrame) -> pd.DataFrame:
    """MTM capital return % at bar vs entry credit on locked strikes."""
    out = df.copy()
    need = ["pair_credit", "pair_credit_pct_spot", "d_pair_credit_pct_entry", "entry_spot"]
    missing = [c for c in need if c not in out.columns]
    if missing:
        raise KeyError(f"Cannot compute mtm_return_pct; missing {missing}")
    pct = pd.to_numeric(out["pair_credit_pct_spot"], errors="coerce")
    d_entry = pd.to_numeric(out["d_pair_credit_pct_entry"], errors="coerce")
    entry_spot = pd.to_numeric(out["entry_spot"], errors="coerce")
    cur = pd.to_numeric(out["pair_credit"], errors="coerce")
    entry_credit = (pct - d_entry) * entry_spot
    points = entry_credit * (1.0 - _MTM_SLIP_E) - cur * (1.0 + _MTM_SLIP_X)
    out["mtm_return_pct"] = points * float(_MTM_LOT) / float(_MTM_CAPITAL) * 100.0
    return out


raw = add_mtm_return_pct(raw)
n_before = len(raw)
if REQUIRE_NEGATIVE_MTM_TO_CUT:
    raw = raw.loc[raw["mtm_return_pct"] < 0.0].copy()
    print(
        f"REQUIRE_NEGATIVE_MTM_TO_CUT=True: kept {len(raw):,}/{n_before:,} rows "
        f"with mtm_return_pct < 0 "
        f"(dropped {n_before - len(raw):,} flat/green bars)"
    )
else:
    print(f"REQUIRE_NEGATIVE_MTM_TO_CUT=False: using all {n_before:,} rows")
'''


def src_text(cell: dict) -> str:
    s = cell.get("source", [])
    return "".join(s) if isinstance(s, list) else str(s)


def set_src(cell: dict, text: str) -> None:
    lines = text.splitlines(keepends=True)
    if lines and not lines[-1].endswith("\n"):
        lines[-1] += "\n"
    cell["source"] = lines


def patch_config(text: str) -> str:
    if "NEG_THRESHOLD" not in text or "MODEL_GROUP" not in text:
        return text
    if "train/score only bars with MTM" in text:
        return text
    # Remove a bare duplicate if someone already put the exit-only comment in config
    if 'LABEL_COL = "y_pos"' in text and "REQUIRE_NEGATIVE_MTM_TO_CUT" not in text:
        text = text.replace(
            'LABEL_COL = "y_pos"\n',
            'LABEL_COL = "y_pos"\n' + CONFIG_INSERT,
        )
    elif 'LABEL_COL = "y_pos"' in text and "REQUIRE_NEGATIVE_MTM_TO_CUT" in text:
        # upgrade comment if old exit-only wording somehow in config (unlikely)
        pass
    else:
        text = text.replace(
            "NEG_THRESHOLD = 0.1",
            "NEG_THRESHOLD = 0.1\n" + CONFIG_INSERT.rstrip(),
            1,
        )
    if 'print(f"Label: {TARGET_RETURN} < {NEG_THRESHOLD} -> {LABEL_COL}=1 (bad/weak EOD)")\n' in text:
        if "train on underwater MTM bars only" not in text:
            text = text.replace(
                'print(f"Label: {TARGET_RETURN} < {NEG_THRESHOLD} -> {LABEL_COL}=1 (bad/weak EOD)")\n',
                'print(f"Label: {TARGET_RETURN} < {NEG_THRESHOLD} -> {LABEL_COL}=1 (bad/weak EOD)")\n'
                'print(f"REQUIRE_NEGATIVE_MTM_TO_CUT={REQUIRE_NEGATIVE_MTM_TO_CUT} '
                '(train on underwater MTM bars only)")\n',
            )
    return text


def patch_load(text: str) -> str:
    if "raw = load_joined" not in text:
        return text
    if "add_mtm_return_pct" in text:
        return text
    m = re.search(r"raw = load_joined\(LOAD_START, LOAD_END\)\n", text)
    if not m:
        raise RuntimeError("raw = load_joined not found")
    return text[: m.end()] + MTM_FILTER_BLOCK + text[m.end() :]


def patch_intro_md(text: str) -> str:
    if "Binary label:" not in text:
        return text
    text = text.replace(
        "Binary label: **`y=1` if `eod_return_pct < 0.1`** (predict weak/negative EOD). "
        "OOT exit sim stops when **P(bad) is high**.",
        "Binary label: **`y=1` if `eod_return_pct < 0.1`** (predict weak/negative EOD). "
        "Optional **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: train/score only on bars with "
        "**MTM return vs entry < 0**; OOT exit also requires that to cut.",
    )
    return text


def patch_meta(text: str) -> str:
    if '"neg_threshold": NEG_THRESHOLD' in text and "require_negative_mtm_to_cut" not in text:
        text = text.replace(
            '"neg_threshold": NEG_THRESHOLD,',
            '"neg_threshold": NEG_THRESHOLD,\n'
            '    "require_negative_mtm_to_cut": bool(REQUIRE_NEGATIVE_MTM_TO_CUT),',
        )
    return text


def patch_exit_sim(text: str) -> str:
    if "recovery_exit_log" not in text:
        return text
    text = re.sub(
        r"^REQUIRE_NEGATIVE_MTM_TO_CUT = True  # only cut when MTM return vs entry is < 0 at that bar\n",
        "REQUIRE_NEGATIVE_MTM_TO_CUT = bool(globals().get(\"REQUIRE_NEGATIVE_MTM_TO_CUT\", True))  "
        "# from config: train filter + OOT cut gate\n",
        text,
        count=1,
        flags=re.M,
    )
    return text


def patch_exit_md(text: str) -> str:
    text = text.replace(
        "4. Optional filter **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: only cut if "
        "MTM capital return vs entry is **negative** at that bar "
        "(skip cuts while still green).",
        "4. **`REQUIRE_NEGATIVE_MTM_TO_CUT`** (config): training already kept only "
        "MTM<0 bars; OOT cut also requires MTM vs entry **negative** at the bar.",
    )
    text = text.replace(
        "4. Optional **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: only cut if MTM return "
        "vs entry is **negative** at that bar.",
        "4. **`REQUIRE_NEGATIVE_MTM_TO_CUT`** (config): train on MTM<0 bars only; "
        "OOT cut also requires MTM vs entry **negative**.",
    )
    return text


def patch_checklist(text: str) -> str:
    if "Summary checklist" not in text:
        return text
    if "restricted to `mtm_return_pct < 0`" in text:
        return text
    return text.rstrip() + (
        "\n- **`REQUIRE_NEGATIVE_MTM_TO_CUT`**: when True, Fit/Val/OOT rows are "
        "restricted to `mtm_return_pct < 0` (underwater vs entry) before training.\n"
    )


def main() -> None:
    nbs = sorted(DST.glob("train_strangle_eod_binary_lean_1000_1400_recovery_neg01_*_oot.ipynb"))
    assert len(nbs) == 12, len(nbs)
    for p in nbs:
        nb = json.loads(p.read_text(encoding="utf-8"))
        for c in nb["cells"]:
            t = src_text(c)
            if c.get("cell_type") == "markdown":
                nt = patch_intro_md(t)
                nt = patch_exit_md(nt)
                nt = patch_checklist(nt)
            else:
                nt = patch_config(t)
                nt = patch_load(nt)
                nt = patch_meta(nt)
                nt = patch_exit_sim(nt)
            if nt != t:
                set_src(c, nt)
        blob = "\n".join(src_text(c) for c in nb["cells"])
        if "add_mtm_return_pct" not in blob:
            raise AssertionError(f"{p.name}: missing add_mtm_return_pct")
        if 'raw["mtm_return_pct"] < 0.0' not in blob:
            raise AssertionError(f"{p.name}: missing mtm filter mask")
        if "train/score only bars with MTM" not in blob:
            raise AssertionError(f"{p.name}: missing config training flag")
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print("OK", p.name)


if __name__ == "__main__":
    main()
