import json
from pathlib import Path

p = Path(
    "recovery_new/train_strangle_eod_binary_lean_1000_1400_recovery_neg01_jul2024_w3_oot.ipynb"
)
nb = json.loads(p.read_text(encoding="utf-8"))
for i, c in enumerate(nb["cells"]):
    src = "".join(c.get("source", []))
    if "recovery_exit_log" in src:
        # extract knobs + stop block
        lines = src.splitlines()
        chunks = []
        for j, ln in enumerate(lines):
            if "EXIT_PROB" in ln or "EXIT_USE" in ln or "REQUIRE" in ln or "signal_p" in ln or "fill_t" in ln or "stopped" in ln or "stop_pred" in ln or "MONITOR_END" in ln and "fill" in "".join(lines[max(0,j-2):j+3]):
                chunks.append(f"{j}: {ln}")
        Path("_exit_snip.txt").write_text(
            f"cell {i}\n" + "\n".join(chunks) + "\n\n---FULL KNOBS---\n" + "\n".join(lines[0:40]) + "\n\n---STOP---\n" + "\n".join(lines[200:280]),
            encoding="utf-8",
        )
        print("wrote", i)
        break
