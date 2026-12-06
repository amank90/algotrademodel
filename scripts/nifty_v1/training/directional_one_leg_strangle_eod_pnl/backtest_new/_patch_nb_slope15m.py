"""Add FORCE_SLOPE_15M_THR entry filter to tuned AND-gate notebook."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name(
    "backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb"
)


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        # intro table
        if src.startswith("# Backtest — **Tuned** AND-gate") and "force_slope" not in src:
            src = src.replace(
                "| Dir head | **`force_dsp0916_0.05`** (CE if spot≥+0.05%, PE if ≤−0.05%) |\n",
                "| Dir head | **`force_dsp0916_0.05`** (CE if spot≥+0.05%, PE if ≤−0.05%) |\n"
                "| Slope15m | **`FORCE_SLOPE_15M_THR`** (optional; CE if `d_spot_pct_15m`≥thr, PE if ≤−thr) |\n",
            )
            c["source"] = src.splitlines(keepends=True)

        # config knobs
        if "FORCE_DSP0916_THR: float | None = 0.05" in src and "FORCE_SLOPE_15M_THR" not in src:
            src = src.replace(
                "FORCE_DSP0916_THR: float | None = 0.05\n",
                "FORCE_DSP0916_THR: float | None = 0.05\n"
                "\n"
                "# Last-15m spot move (slope proxy). CE if d_spot_pct_15m>=thr, PE if <=-thr.\n"
                "# None disables. Explore via _explore_slope15m_entry_tuned.py\n"
                "FORCE_SLOPE_15M_THR: float | None = None\n",
            )
            src = src.replace(
                'print(f"RANK_MODE={RANK_MODE} | FORCE_DSP0916_THR={FORCE_DSP0916_THR}',
                'print(f"RANK_MODE={RANK_MODE} | FORCE_DSP0916_THR={FORCE_DSP0916_THR} | '
                'FORCE_SLOPE_15M_THR={FORCE_SLOPE_15M_THR}',
            )
            c["source"] = src.splitlines(keepends=True)

        # ensure dir features include slope
        if 'DIR_FEAT_COLS = ["d_spot_pct_0916"]' in src:
            src = src.replace(
                'DIR_FEAT_COLS = ["d_spot_pct_0916"]',
                'DIR_FEAT_COLS = ["d_spot_pct_0916", "d_spot_pct_15m"]',
            )
            c["source"] = src.splitlines(keepends=True)

        # run_andgate entry filter after force_dsp
        if (
            "if FORCE_DSP0916_THR is not None:" in src
            and "FORCE_SLOPE_15M_THR" in "".join(c.get("source", []))
            or (
                "if FORCE_DSP0916_THR is not None:" in src
                and "force_slope" not in src
                and "def run_andgate" in src
            )
        ):
            needle = (
                "                m &= (\n"
                '                    ((side_arr == "CE") & (dsp >= thr_d))\n'
                '                    | ((side_arr == "PE") & (dsp <= -thr_d))\n'
                "                )\n"
            )
            insert = (
                needle
                + "            if FORCE_SLOPE_15M_THR is not None:\n"
                + '                if "d_spot_pct_15m" not in cand.columns:\n'
                + '                    raise KeyError("FORCE_SLOPE_15M_THR set but d_spot_pct_15m missing")\n'
                + '                slp = pd.to_numeric(cand["d_spot_pct_15m"], errors="coerce").to_numpy(dtype=float)\n'
                + '                side_arr = cand["side"].astype(str).str.upper().to_numpy()\n'
                + "                thr_s = float(FORCE_SLOPE_15M_THR)\n"
                + "                m &= (\n"
                + '                    ((side_arr == "CE") & (slp >= thr_s))\n'
                + '                    | ((side_arr == "PE") & (slp <= -thr_s))\n'
                + "                )\n"
            )
            if needle in src and "FORCE_SLOPE_15M_THR is not None:" not in src:
                src = src.replace(needle, insert)
                c["source"] = src.splitlines(keepends=True)

        # save params
        if '"force_dsp0916_thr": FORCE_DSP0916_THR' in src and "force_slope_15m_thr" not in src:
            src = src.replace(
                '"force_dsp0916_thr": FORCE_DSP0916_THR,\n',
                '"force_dsp0916_thr": FORCE_DSP0916_THR,\n'
                '    "force_slope_15m_thr": FORCE_SLOPE_15M_THR,\n',
            )
            c["source"] = src.splitlines(keepends=True)

    NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("patched", NB.name)


if __name__ == "__main__":
    main()
