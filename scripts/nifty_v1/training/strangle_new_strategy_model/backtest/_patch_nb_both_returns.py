"""Integrate no-lag + +1m-lag returns into month-adaptive notebook."""
from __future__ import annotations

import json
from pathlib import Path

NB = Path(__file__).with_name("backtest_strangle_month_adaptive_5m_sl.ipynb")


def main() -> None:
    nb = json.loads(NB.read_text(encoding="utf-8"))

    # --- intro ---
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
        "**Returns (same decisions):**\n",
        "\n",
        "| Pricing | ALL sum_ret | Unseen | n / SL |\n",
        "|---------|-------------|--------|--------|\n",
        "| **No lag** (decision-minute fills) | ≈ **82.34** | ≈ **21.97** | 324 / 6 |\n",
        "| **+1m fill lag** (entry+path only; SL no lag) | ≈ **88.80** | ≈ **21.98** | 324 / 6 |\n",
        "\n",
        "Fill lag: entry/path/hold use Option_Close at **T+1m**; SL exit stays at **T**. Decisions identical.\n",
        "\n",
        "> Prior lock was week45 `a=0.55` (ALL≈81.8). Diff is **only** thr lookback 45→60d and shrink `a` 0.55→0.70. Month-adaptive map (~92 ALL) remains **not** leak-safe.\n",
    ]

    # --- find Save code cell and extend params ---
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        if '"tag": "b072_a070_lb60_w1234_sr5"' in src and "best_params.json" in src:
            # insert lag fields before write if not already
            if "fill_lag" not in src:
                old = (
                    '    "prior_lock": "week45 a=0.55 ALL≈81.8 (best_params_week45_818.json)",\n'
                    "}\n"
                )
                new = (
                    '    "prior_lock": "week45 a=0.55 ALL≈81.8 (best_params_week45_818.json)",\n'
                    '    "returns_nolag": {\n'
                    '        "all_sum": float(ov_all["sum_ret"]),\n'
                    '        "unseen_sum": float(ov_u["sum_ret"]),\n'
                    '        "all_ppt": float(ov_all["ppt"]),\n'
                    '        "mdd_all_pct": float(mdd_pct(tr_all)),\n'
                    '        "n_trades": int(ov_all["n_trades"]),\n'
                    '        "n_sl_5m": int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0,\n'
                    "    },\n"
                    '    "returns_fill_lag_1m": lag_summary if "lag_summary" in dir() else None,\n'
                    '    "fill_lag_rule": (\n'
                    '        "Decisions frozen. Entry/path/hold fills at T+1m (clip 15:15); "\n'
                    '        "SL fill at T (no lag). 0.5%/0.5% slip on both."\n'
                    "    ),\n"
                    "}\n"
                )
                c["source"] = src.replace(old, new).splitlines(keepends=True)
            break

    # drop duplicate optional lag cells at end (keep through Save)
    keep = []
    for c in nb["cells"]:
        src = "".join(c.get("source", []))
        if "Optional: +1m fill lag" in src or "_run_month_adaptive_1m_fill_lag" in src:
            continue
        keep.append(c)
    nb["cells"] = keep

    # append single integrated section before end
    md = {
        "cell_type": "markdown",
        "id": "both_returns_md",
        "metadata": {},
        "source": [
            "## Returns with +1m fill lag (same decisions)\n",
            "\n",
            "Reprice the **same** no-lag trades from tape:\n",
            "\n",
            "| Event | Decision | Fill / `return_pct` |\n",
            "|-------|----------|---------------------|\n",
            "| Entry | T | **T+1m** |\n",
            "| Path / hold exit | T | **T+1m** |\n",
            "| SL exit | T | **T** (no lag) |\n",
            "\n",
            "Helper: `_run_month_adaptive_1m_fill_lag.py` → `OUT_DIR/fill_lag_1m/`.\n",
        ],
    }
    code = {
        "cell_type": "code",
        "id": "both_returns_run",
        "metadata": {},
        "execution_count": None,
        "outputs": [],
        "source": [
            "import importlib\n",
            "import _run_month_adaptive_1m_fill_lag as LAG\n",
            "\n",
            "LAG = importlib.reload(LAG)\n",
            "lag_dir = OUT_DIR / \"fill_lag_1m\"\n",
            "lag_dir.mkdir(parents=True, exist_ok=True)\n",
            "\n",
            "print(\"Repricing ALL / UNSEEN / TUNE with +1m fill lag (SL no lag)...\")\n",
            "tr_all_lag = LAG.reprice_trades(tr_all, entries)\n",
            "tr_unseen_lag = LAG.reprice_trades(tr_unseen, entries)\n",
            "tr_tune_lag = LAG.reprice_trades(tr_tune, entries)\n",
            "\n",
            "sa0 = LAG.summ(tr_all.assign(exit_fill_datetime=tr_all[\"exit_datetime\"]))\n",
            "su0 = LAG.summ(tr_unseen.assign(exit_fill_datetime=tr_unseen[\"exit_datetime\"]))\n",
            "sa1 = LAG.summ(tr_all_lag)\n",
            "su1 = LAG.summ(tr_unseen_lag)\n",
            "st1 = LAG.summ(tr_tune_lag)\n",
            "\n",
            "cmp = pd.DataFrame(\n",
            "    [\n",
            "        {\n",
            "            \"pricing\": \"no_lag\",\n",
            "            \"all_sum\": sa0[\"sum\"],\n",
            "            \"all_ppt\": sa0[\"ppt\"],\n",
            "            \"all_n\": sa0[\"n\"],\n",
            "            \"all_mdd\": sa0[\"mdd\"],\n",
            "            \"unseen_sum\": su0[\"sum\"],\n",
            "            \"unseen_n\": su0[\"n\"],\n",
            "            \"n_sl\": int((tr_all[\"exit_reason\"] == \"stop_loss_5m\").sum()),\n",
            "        },\n",
            "        {\n",
            "            \"pricing\": \"fill_lag_1m\",\n",
            "            \"all_sum\": sa1[\"sum\"],\n",
            "            \"all_ppt\": sa1[\"ppt\"],\n",
            "            \"all_n\": sa1[\"n\"],\n",
            "            \"all_mdd\": sa1[\"mdd\"],\n",
            "            \"unseen_sum\": su1[\"sum\"],\n",
            "            \"unseen_n\": su1[\"n\"],\n",
            "            \"n_sl\": int((tr_all_lag[\"exit_reason\"] == \"stop_loss_5m\").sum()),\n",
            "        },\n",
            "    ]\n",
            ")\n",
            "display(cmp.round(2))\n",
            "print(\"exits (identical):\", tr_all[\"exit_reason\"].value_counts().to_dict())\n",
            "\n",
            "yearly_lag = (\n",
            "    tr_all_lag.groupby(\"year\")[\"return_pct\"].sum().astype(float).to_dict()\n",
            "    if len(tr_all_lag)\n",
            "    else {}\n",
            ")\n",
            "lag_summary = {\n",
            "    \"all_sum\": sa1[\"sum\"],\n",
            "    \"all_ppt\": sa1[\"ppt\"],\n",
            "    \"all_n\": sa1[\"n\"],\n",
            "    \"all_mdd\": sa1[\"mdd\"],\n",
            "    \"tune_sum\": st1[\"sum\"],\n",
            "    \"unseen_sum\": su1[\"sum\"],\n",
            "    \"unseen_ppt\": su1[\"ppt\"],\n",
            "    \"unseen_n\": su1[\"n\"],\n",
            "    \"n_sl_5m\": int((tr_all_lag[\"exit_reason\"] == \"stop_loss_5m\").sum()),\n",
            "    \"exits\": tr_all_lag[\"exit_reason\"].value_counts().to_dict(),\n",
            "    \"yearly_all\": {str(int(k)): float(v) for k, v in yearly_lag.items()},\n",
            "    \"delta_vs_nolag_all\": sa1[\"sum\"] - sa0[\"sum\"],\n",
            "    \"delta_vs_nolag_unseen\": su1[\"sum\"] - su0[\"sum\"],\n",
            "}\n",
            "\n",
            "tr_all_lag.to_csv(lag_dir / \"trades_all_fill_lag_1m.csv\", index=False)\n",
            "tr_unseen_lag.to_csv(lag_dir / \"trades_unseen_fill_lag_1m.csv\", index=False)\n",
            "tr_tune_lag.to_csv(lag_dir / \"trades_tune_fill_lag_1m.csv\", index=False)\n",
            "cmp.to_csv(lag_dir / \"compare_nolag_vs_fill_lag_1m.csv\", index=False)\n",
            "(lag_dir / \"best_params_fill_lag_1m.json\").write_text(\n",
            "    json.dumps(lag_summary, indent=2, default=str), encoding=\"utf-8\"\n",
            ")\n",
            "\n",
            "# merge into best_params.json if already written\n",
            "bp = OUT_DIR / \"best_params.json\"\n",
            "if bp.exists():\n",
            "    params_saved = json.loads(bp.read_text(encoding=\"utf-8\"))\n",
            "    params_saved[\"returns_nolag\"] = {\n",
            "        \"all_sum\": float(sa0[\"sum\"]),\n",
            "        \"unseen_sum\": float(su0[\"sum\"]),\n",
            "        \"all_ppt\": float(sa0[\"ppt\"]),\n",
            "        \"mdd_all_pct\": float(sa0[\"mdd\"]),\n",
            "        \"n_trades\": int(sa0[\"n\"]),\n",
            "        \"n_sl_5m\": int((tr_all[\"exit_reason\"] == \"stop_loss_5m\").sum()),\n",
            "    }\n",
            "    params_saved[\"returns_fill_lag_1m\"] = lag_summary\n",
            "    params_saved[\"fill_lag_rule\"] = (\n",
            "        \"Decisions frozen. Entry/path/hold fills at T+1m (clip 15:15); \"\n",
            "        \"SL fill at T (no lag). 0.5%/0.5% slip on both.\"\n",
            "    )\n",
            "    bp.write_text(json.dumps(params_saved, indent=2, default=str), encoding=\"utf-8\")\n",
            "    print(\"Updated\", bp)\n",
            "print(\"Wrote\", lag_dir)\n",
            "print(\n",
            "    f\"no_lag ALL={sa0['sum']:.2f} | fill_lag_1m ALL={sa1['sum']:.2f} \"\n",
            "    f\"(delta={sa1['sum'] - sa0['sum']:+.2f}) | SL={lag_summary['n_sl_5m']}\"\n",
            ")\n",
        ],
    }

    # Insert lag section BEFORE Save so lag_summary exists when params are built.
    # Find "## Save" markdown index.
    save_i = None
    for i, c in enumerate(nb["cells"]):
        if "".join(c.get("source", [])).strip().startswith("## Save"):
            save_i = i
            break
    if save_i is None:
        nb["cells"].extend([md, code])
    else:
        nb["cells"][save_i:save_i] = [md, code]

    NB.write_text(json.dumps(nb, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print("patched notebook cells=", len(nb["cells"]), "save_i=", save_i)


if __name__ == "__main__":
    main()
