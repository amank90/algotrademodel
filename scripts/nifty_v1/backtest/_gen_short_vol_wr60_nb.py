"""Generate backtest_strategy_nifty_1m_model_short_vol_wr60.ipynb from base short_vol notebook."""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
src = HERE / "backtest_strategy_nifty_1m_model_short_vol.ipynb"
dst = HERE / "backtest_strategy_nifty_1m_model_short_vol_wr60.ipynb"

nb = json.loads(src.read_text(encoding="utf-8"))
for cell in nb["cells"]:
    if cell["cell_type"] == "code":
        cell["execution_count"] = None
        cell["outputs"] = []

text = json.dumps(nb, ensure_ascii=False, indent=1)

replacements: list[tuple[str, str]] = [
    (
        "# Nifty — Model-routed short volatility backtest (1m, 6m rolling)",
        "# Nifty — Model-routed short vol backtest WR60+ (1m, 6m rolling)",
    ),
    (
        "**MR-SV Router** — sell-only intraday short premium (one balanced CE+PE structure per day).",
        "**MR-SV Router WR60+** — same sell-only router as the base short-vol notebook, "
        "tuned for **≥60% win rate** on traded days.",
    ),
    (
        "### MR-SV Router (Q1 2025 probe: ~90% trade rate with credit-based P&L)",
        "### MR-SV Router WR60+ (wider wings, easier TP, green exit)",
    ),
    (
        "- Skip day when avg **buy** regime `prob_2` > `SKIP_BUY_PROB` (0.42).",
        "- Skip day when avg **buy** regime `prob_2` ≥ `SKIP_BUY_PROB` (0.40).",
    ),
    (
        "- Exit **15:20**, take-profit **10%**, stop-loss **12%** (loss clamped at SL).",
        "- Exit **15:20**; **TP 7%** / **SL 17%** on premium; **green exit** after 13:00 if profit ≥ 2%.",
    ),
    (
        "model_short_vol_1m_6m_rolling",
        "model_short_vol_wr60_1m_6m_rolling",
    ),
    (
        "Strategy: MR-SV Router (sell-only short vol)",
        "Strategy: MR-SV Router WR60+ (sell-only short vol)",
    ),
    (
        "# ── MR-SV Router strategy ───────────────────────────────────────────",
        "# ── MR-SV Router WR60+ strategy ─────────────────────────────────────",
    ),
    (
        'TAKE_PROFIT_PCT = 10.0\\n",\n    "STOP_LOSS_PCT = 12.0\\n",\n    "SKIP_BUY_PROB = 0.42\\n",\n    "\\n",\n    "STRUCTURES: dict[str, dict[str, int]] = {\\n",\n    "    \\"SHORT_STRADDLE\\": {\\"pe_offset\\": 0, \\"ce_offset\\": 0},\\n",\n    "    \\"SHORT_STRANGLE\\": {\\"pe_offset\\": -1, \\"ce_offset\\": 1},\\n",\n    "    \\"WIDE_STRANGLE\\": {\\"pe_offset\\": -2, \\"ce_offset\\": 2},\\n",\n    "    \\"EXPLORER_STRANGLE\\": {\\"pe_offset\\": -3, \\"ce_offset\\": 3},\\n",\n    "    \\"FALLBACK_STRANGLE\\": {\\"pe_offset\\": -2, \\"ce_offset\\": 2},\\n",\n    "}\\n",',
        'TAKE_PROFIT_PCT = 7.0           # easier TP vs base 10%\\n",\n    "STOP_LOSS_PCT = 17.0            # wider SL vs base 12%\\n",\n    "SKIP_BUY_PROB = 0.40            # skip high breakout-risk days\\n",\n    "MIN_SELL_EDGE = 0.01            # mild sell-edge filter at primary entry\\n",\n    "GREEN_EXIT_TIME = time(13, 0)   # lock small wins after lunch\\n",\n    "GREEN_EXIT_MIN_PCT = 2.0        # min premium profit % for green exit\\n",\n    "TARGET_WIN_RATE_PCT = 60.0\\n",\n    "\\n",\n    "STRUCTURES: dict[str, dict[str, int]] = {\\n",\n    "    \\"SHORT_STRANGLE\\": {\\"pe_offset\\": -2, \\"ce_offset\\": 2},\\n",\n    "    \\"WIDE_STRANGLE\\": {\\"pe_offset\\": -3, \\"ce_offset\\": 3},\\n",\n    "    \\"EXPLORER_STRANGLE\\": {\\"pe_offset\\": -4, \\"ce_offset\\": 4},\\n",\n    "    \\"FALLBACK_STRANGLE\\": {\\"pe_offset\\": -3, \\"ce_offset\\": 3},\\n",\n    "}\\n",',
    ),
    (
        'f\\"TP {TAKE_PROFIT_PCT}% SL {STOP_LOSS_PCT}% | cost {TRADE_COST_PCT}% | skip if prob_2>{SKIP_BUY_PROB}\\"',
        'f\\"TP {TAKE_PROFIT_PCT}% SL {STOP_LOSS_PCT}% green>={GREEN_EXIT_MIN_PCT}%@{GREEN_EXIT_TIME} | \\"\\n    f\\"cost {TRADE_COST_PCT}% | skip prob_2>={SKIP_BUY_PROB} | target WR {TARGET_WIN_RATE_PCT}%\\"',
    ),
    (
        '\\"\\"\\"Route short-vol structure from model regime (sell-only).\\"\\"\\"',
        '\\"\\"\\"Route short-vol structure — OTM wings preferred for higher win rate.\\"\\"\\"',
    ),
    (
        '    if scores[\\"edge\\"] >= 0.12 and scores[\\"sell\\"] >= 0.28:\\n",\n    "        return \\"SHORT_STRADDLE\\"\\n",\n    "    if scores[\\"edge\\"] >= 0.05 and scores[\\"buy\\"] < 0.36:\\n",\n    "        return \\"SHORT_STRANGLE\\"\\n",\n    "    if scores[\\"neutral\\"] >= 0.48 or scores[\\"edge\\"] >= 0.0:\\n",\n    "        return \\"WIDE_STRANGLE\\"\\n",\n    "    return \\"EXPLORER_STRANGLE\\"\\n",',
        '    if scores[\\"edge\\"] < MIN_SELL_EDGE and scores[\\"neutral\\"] < 0.47:\\n",\n    "        return None\\n",\n    "    if scores[\\"buy\\"] >= 0.35:\\n",\n    "        return \\"EXPLORER_STRANGLE\\"\\n",\n    "    if scores[\\"edge\\"] >= 0.08 and scores[\\"buy\\"] < 0.33:\\n",\n    "        return \\"SHORT_STRANGLE\\"\\n",\n    "    if scores[\\"neutral\\"] >= 0.46 or scores[\\"edge\\"] >= 0.02:\\n",\n    "        return \\"WIDE_STRANGLE\\"\\n",\n    "    return \\"EXPLORER_STRANGLE\\"\\n",',
    ),
    ("range(pe_off, pe_off - 3, -1)", "range(pe_off, pe_off - 4, -1)"),
    ("range(ce_off, ce_off + 3)", "range(ce_off, ce_off + 4)"),
    (
        'if scores[\\"buy\\"] < SKIP_BUY_PROB:\\n",',
        'if scores[\\"buy\\"] < SKIP_BUY_PROB and scores[\\"edge\\"] >= -0.02:\\n",',
    ),
    (
        '        hit_tp = prem_pct >= TAKE_PROFIT_PCT\\n",\n    "        hit_sl = prem_pct <= -STOP_LOSS_PCT\\n",\n    "        is_last_bar = minute == minutes[-1]\\n",\n    "        force_exit = _time_ge(ts, SESSION_END) or (is_last_bar and ts.time() >= time(15, 15))\\n",\n    "\\n",\n    "        if hit_tp or hit_sl or force_exit:\\n",\n    "            raw_clamped, net_pnl, net_amount, credit = _net_pnl_from_gross(\\n",\n    "                capital, legs, price_lookup, hit_tp, hit_sl,\\n",\n    "            )\\n",\n    "            new_capital = capital + net_amount\\n",\n    "            reason = \\"take_profit\\" if hit_tp else \\"stop_loss\\" if hit_sl else \\"session_end\\"\\n",',
        '        hit_tp = prem_pct >= TAKE_PROFIT_PCT\\n",\n    "        hit_sl = prem_pct <= -STOP_LOSS_PCT\\n",\n    "        hit_green = _time_ge(ts, GREEN_EXIT_TIME) and prem_pct >= GREEN_EXIT_MIN_PCT\\n",\n    "        is_last_bar = minute == minutes[-1]\\n",\n    "        force_exit = _time_ge(ts, SESSION_END) or (is_last_bar and ts.time() >= time(15, 15))\\n",\n    "\\n",\n    "        if hit_tp or hit_sl or hit_green or force_exit:\\n",\n    "            raw_clamped, net_pnl, net_amount, credit = _net_pnl_from_gross(\\n",\n    "                capital, legs, price_lookup, hit_tp, hit_sl,\\n",\n    "            )\\n",\n    "            new_capital = capital + net_amount\\n",\n    "            if hit_tp:\\n",\n    "                reason = \\"take_profit\\"\\n",\n    "            elif hit_sl:\\n",\n    "                reason = \\"stop_loss\\"\\n",\n    "            elif hit_green:\\n",\n    "                reason = \\"green_exit\\"\\n",\n    "            else:\\n",\n    "                reason = \\"session_end\\"\\n",',
    ),
    ("short_vol_summary_", "short_vol_wr60_summary_"),
    ("short_vol_trades_detail_", "short_vol_wr60_trades_detail_"),
    ("short_vol_monthly_returns_", "short_vol_wr60_monthly_returns_"),
    (
        "BACKTEST SUMMARY — MR-SV Router (short vol)",
        "BACKTEST SUMMARY — MR-SV Router WR60+ (short vol)",
    ),
    (
        '\\"skip_buy_prob\\": SKIP_BUY_PROB,',
        '\\"skip_buy_prob\\": SKIP_BUY_PROB,\\n            \\"target_win_rate_pct\\": TARGET_WIN_RATE_PCT,\\n            \\"green_exit_time\\": str(GREEN_EXIT_TIME),\\n            \\"green_exit_min_pct\\": GREEN_EXIT_MIN_PCT,',
    ),
    (
        'print(f\\"Win / loss:      {len(wins)} / {len(losses)} (win rate {win_rate:.1f}%)\\")\\n",\n    "print(f\\"Avg win:',
        'print(f\\"Win / loss:      {len(wins)} / {len(losses)} (win rate {win_rate:.1f}%)\\")\\n",\n    "print(f\\"Target win rate: {TARGET_WIN_RATE_PCT:.0f}% -> {\\"OK\\" if win_rate >= TARGET_WIN_RATE_PCT else \\"BELOW TARGET\\"}\\")\\n",\n    "print(f\\"Avg win:',
    ),
]

missing = []
for old, new in replacements:
    if old not in text:
        missing.append(old[:100])
    text = text.replace(old, new)

if missing:
    raise SystemExit("Missing replacements:\n" + "\n".join(missing))

dst.write_text(text, encoding="utf-8")
print(f"Wrote {dst}")
