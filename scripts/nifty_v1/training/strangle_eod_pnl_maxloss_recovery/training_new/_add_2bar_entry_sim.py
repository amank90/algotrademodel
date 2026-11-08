"""Add 2-bar confirmation OOT entry simulation to all training_new notebooks."""
from __future__ import annotations

import json
import re
from pathlib import Path

DIR = Path(__file__).resolve().parent
REF = DIR / "train_strangle_eod_binary_lean_0945_1015_15m_feb2026_w3_oot.ipynb"


def main() -> None:
    nb_ref = json.loads(REF.read_text(encoding="utf-8"))
    ref_md = ref_code = None
    for c in nb_ref["cells"]:
        src = "".join(c.get("source", []))
        if "2-bar confirmation" in src and c["cell_type"] == "markdown":
            ref_md = c
        if "ENTRY_PROB_THR_BASE_2BAR" in src and c["cell_type"] == "code":
            ref_code = c
    if ref_md is None or ref_code is None:
        raise SystemExit("reference 2-bar cells not found in feb2026_w3 notebook")

    patched: list[str] = []
    skipped: list[str] = []

    for p in sorted(DIR.glob("train_strangle_eod_binary_lean_0945_1015_15m_*_oot.ipynb")):
        nb = json.loads(p.read_text(encoding="utf-8"))
        already = any(
            "ENTRY_PROB_THR_BASE_2BAR" in "".join(c.get("source", [])) for c in nb["cells"]
        )
        if already:
            skipped.append(f"{p.name} (already)")
            continue

        text = json.dumps(nb)
        m = re.search(r'entry_path = out_sub / "(oot_[^"]+_entry_lag1)', text)
        csv_prefix = m.group(1).replace("_entry_lag1", "") if m else None

        m3 = re.search(r"### OOT ([^`]+) entries \(thr=\{ENTRY_PROB_THR\}", text)
        display = m3.group(1) if m3 else None

        m4 = re.search(r"Uses scored \*\*OOT ([^*]+)\*\*", text)
        scored_label = m4.group(1).strip() if m4 else display

        if not csv_prefix or not display:
            # fallback from filename
            mm = re.search(r"_(feb|mar|jul)(2026|2024)_w(\d)_oot", p.name)
            if not mm:
                skipped.append(f"{p.name} (no pattern)")
                continue
            mon, year, w = mm.group(1), mm.group(2), mm.group(3)
            if mon == "feb":
                csv_prefix = f"oot_feb_w{w}"
                display = f"Feb W{w}"
            elif mon == "mar":
                csv_prefix = f"oot_mar{year}_w{w}"
                display = f"Mar W{w}"
            else:
                csv_prefix = f"oot_jul{year}_w{w}"
                display = f"Jul {year} W{w}"
            scored_label = display

        md_src = "".join(ref_md["source"])
        code_src = "".join(ref_code["source"])

        md_src = re.sub(
            r"Uses scored \*\*OOT [^*]+\*\*",
            f"Uses scored **OOT {scored_label}** (`scored_oot1`)",
            md_src,
        )
        # title line may still say Feb W3 in examples — keep examples generic
        code_src = code_src.replace("OOT Feb W3 entries", f"OOT {display} entries")
        code_src = re.sub(
            r"oot_feb_w3_entry_lag1_2bar_thr",
            f"{csv_prefix}_entry_lag1_2bar_thr",
            code_src,
        )

        insert_at = None
        for i, c in enumerate(nb["cells"]):
            src = "".join(c.get("source", []))
            if c["cell_type"] == "markdown" and (
                "Summary checklist" in src or src.strip().startswith("## Next")
            ):
                insert_at = i
                break
        if insert_at is None:
            for i, c in enumerate(nb["cells"]):
                if "ENTRY_CLOCK_START" in "".join(c.get("source", [])):
                    insert_at = i + 1
            if insert_at is None:
                insert_at = len(nb["cells"])

        for c in nb["cells"]:
            if c["cell_type"] != "markdown":
                continue
            src = "".join(c.get("source", []))
            if "Lag-1 entry sim" in src and "2-bar confirm" not in src:
                if not src.endswith("\n"):
                    src += "\n"
                src += (
                    "6. **2-bar confirm entry sim** (09:47–10:16): same wing must clear thr "
                    "on consecutive signal minutes (e.g. 09:45+09:46 → enter 09:47).\n"
                )
                c["source"] = src.splitlines(keepends=True)

        new_md = {
            "cell_type": "markdown",
            "metadata": {},
            "source": md_src.splitlines(keepends=True),
        }
        new_code = {
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": code_src.splitlines(keepends=True),
        }
        nb["cells"][insert_at:insert_at] = [new_md, new_code]
        p.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        patched.append(f"{p.name} | {display} | {csv_prefix} | @{insert_at}")

    print(f"patched {len(patched)}")
    for x in patched:
        print(" ", x)
    print(f"skipped {len(skipped)}")
    for x in skipped:
        print(" ", x)


if __name__ == "__main__":
    main()
