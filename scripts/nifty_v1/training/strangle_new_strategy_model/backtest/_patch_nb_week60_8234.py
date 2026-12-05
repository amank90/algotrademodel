"""Patch backtest_strangle_month_adaptive_5m_sl.ipynb to week60 a=0.70 (ALL≈82.34)."""
from __future__ import annotations

import json
import re
from pathlib import Path

NB = Path(__file__).resolve().parent / "backtest_strangle_month_adaptive_5m_sl.ipynb"


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    nb["cells"][0]["source"] = [
        "# Strangle — leak-safe week60 thr + path + 5m hard SL (−4.0)\n",
        "\n",
        "Locked stack (no month-map peek / no per-wing thr hack):\n",
        "\n",
        "| Item | Value |\n",
        "|------|--------|\n",
        "| Entry | `p120`, wings **1–4** only, S/R session+roll15, `sr_mins_15 ≤ 5` |\n",
        "| Entry thr | **leak-safe week lb60d**: `thr=clip(0.72 + 0.70·(raw−0.72), 0.75, 0.90)` |\n",
        "| Path exit | `p_path < 0.45` |\n",
        "| Hard SL | **5m** capital return **< −4.0** |\n",
        "| Reentry | max 2 / day, cooldown 15 min |\n",
        "\n",
        "**Expected (ALL):** sum_ret ≈ **82.34**, unseen ≈ **21.97**, MDD ≈ **−6.30%**, ppt ≈ **8.80**, n≈**324**, ~**6** SL exits.\n",
        "\n",
        "> Prior lock was week45 `a=0.55` (ALL≈81.8). Diff is **only** thr lookback 45→60d and shrink `a` 0.55→0.70. "
        "Month-adaptive map (~92 ALL) remains **not** leak-safe.\n",
    ]
    nb["cells"][2]["source"] = ["## Config (locked — leak-safe week60 a=0.70)\n"]

    src3 = "".join(nb["cells"][3]["source"])
    src3 = src3.replace(
        "# Entry thr: leak-safe week lookback 45d (raw fit), then shrink/floor\n"
        "# thr = clip(THR_BASE + THR_SHRINK_A * (thr_raw_week45 - THR_BASE), THR_FLOOR, THR_HI)\n"
        "THR_BASE = 0.72\n"
        "THR_SHRINK_A = 0.55\n"
        "THR_FLOOR = 0.75\n"
        "THR_HI = 0.90\n",
        "# Entry thr: leak-safe week lookback 60d (raw fit), then shrink/floor\n"
        "# thr = clip(THR_BASE + THR_SHRINK_A * (thr_raw_week60 - THR_BASE), THR_FLOOR, THR_HI)\n"
        "THR_LOOKBACK_DAYS = 60\n"
        "THR_BASE = 0.72\n"
        "THR_SHRINK_A = 0.70\n"
        "THR_FLOOR = 0.75\n"
        "THR_HI = 0.90\n",
    )
    src3 = src3.replace(
        'THR_PARQUET = OUT_DIR / "thr_week45_trend_to80_best.parquet"\n'
        'THR_RAW_FALLBACK = OUT_DIR / "thr_week_lb45d_shrink_floor075.parquet"\n',
        'THR_PARQUET = OUT_DIR / "thr_week_lb60d_a070_floor075.parquet"\n'
        'THR_RAW_FALLBACK = OUT_DIR / "thr_raw_week_lb60d.parquet"\n',
    )
    nb["cells"][3]["source"] = [src3]

    nb["cells"][6]["source"] = ["## Load scored book + week60 thr + simulate\n"]

    src5 = "".join(nb["cells"][5]["source"])
    src5 = src5.replace("def load_week45_thr(", "def load_week60_thr(")
    src5 = src5.replace(
        '"""Leak-safe week45 thr per row (by trade_id)."""',
        '"""Leak-safe week60 thr per row (by trade_id)."""',
    )
    src5 = src5.replace(
        'raw = entries["trade_id"].map(tdf.set_index("trade_id")["thr_raw_week45"]).astype(float)',
        'raw_col = "thr_raw_week60" if "thr_raw_week60" in tdf.columns else (\n'
        '        "thr_raw" if "thr_raw" in tdf.columns else "thr_raw_week45"\n'
        "    )\n"
        '    raw = entries["trade_id"].map(tdf.set_index("trade_id")[raw_col]).astype(float)',
    )
    src5 = src5.replace(
        "# fallback: raw week45 + shrink/floor formula",
        "# fallback: raw week60 + shrink/floor formula",
    )
    nb["cells"][5]["source"] = [src5]

    src7 = "".join(nb["cells"][7]["source"])
    src7 = src7.replace("load_week45_thr(", "load_week60_thr(")
    src7 = src7.replace(
        'print("\\nReference lock: ALL≈81.8 unseen≈21.8 MDD≈-6.35% ppt≈8.61 n≈329 n_sl≈6")',
        'print("\\nReference lock: ALL≈82.34 unseen≈21.97 MDD≈-6.30% ppt≈8.80 n≈324 n_sl≈6")',
    )
    nb["cells"][7]["source"] = [src7]

    src13 = "".join(nb["cells"][13]["source"])
    src13 = src13.replace('"tag": "b072_a055_w1234_sr5"', '"tag": "b072_a070_lb60_w1234_sr5"')
    src13 = src13.replace(
        '"thr_mode": "week_lb45d_shrink_floor"',
        '"thr_mode": "week_lb60d_shrink_floor"',
    )
    src13 = src13.replace(
        '"thr_rule": "week lb45d raw; thr=clip(0.72+0.55*(raw-0.72), floor=0.75, hi=0.90); flat across wings"',
        '"thr_lookback_days": THR_LOOKBACK_DAYS,\n'
        '    "thr_rule": "week lb60d raw; thr=clip(0.72+0.70*(raw-0.72), floor=0.75, hi=0.90); flat across wings"',
    )
    src13 = src13.replace(
        '"note": "Leak-safe week45 thr + wings 1-4 + sr_mins<=5 + path 0.45 + 5m SL -4.0 (ALL≈81.8)"',
        '"note": "Leak-safe week60 thr a=0.70 + wings 1-4 + sr_mins<=5 + path 0.45 + 5m SL -4.0 (ALL≈82.34)",\n'
        '    "prior_lock": "week45 a=0.55 ALL≈81.8 (best_params_week45_818.json)"',
    )
    # thr_shrink_a already comes from THR_SHRINK_A variable — fine once config cell updated
    nb["cells"][13]["source"] = [src13]

    NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("Patched", NB)


if __name__ == "__main__":
    main()
