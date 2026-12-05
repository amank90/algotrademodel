"""Write compact Postman-ready inputs from latest capture."""
from __future__ import annotations

import json
from pathlib import Path

root = Path(__file__).resolve().parent
cap = json.loads((root / "_api_scenario_outputs.json").read_text(encoding="utf-8"))


def without_ed(key: str) -> dict:
    return {k: v for k, v in (cap[key]["input"] or {}).items() if k != "entry_details"}


for k in [
    "decide_enter",
    "decide_hold",
    "decide_stop_loss",
    "decide_cooldown",
    "decide_max_entries",
    "decide_path_before",
    "decide_path_latch",
    "decide_path_exit",
    "decide_path_hold",
    "decide_exit_off_5m",
]:
    o = cap[k]["output"]
    r = o.get("result") or {}
    pm = o.get("path_model") or r.get("path_model")
    print(
        f"{k}: http={cap[k]['http']} "
        f"action={r.get('action') or o.get('action') or r.get('reason')} "
        f"path={None if not pm else pm.get('path_action')}"
    )

fixtures = {
    "_note": (
        "Order: load -> reset -> enter_wings_1_4. "
        "Paste entry_details from enter response into exit bodies that omit it. "
        "path_exit can omit entry_details if session still has open_trade."
    ),
    "1_load": cap["models_load"]["input"],
    "2_reset": cap["session_prepare"]["input"],
    "3_enter_wings_1_4": cap["decide_enter"]["input"],
    "4_hold_before_path": without_ed("decide_path_before"),
    "5_path_latch_p03": without_ed("decide_path_latch"),
    "6_path_exit_1300": cap["decide_path_exit"]["input"],
    "7_path_hold_p06": without_ed("decide_path_hold"),
    "8_sl_5m": without_ed("decide_stop_loss"),
    "9_exit_off_5m_expect_400": without_ed("decide_exit_off_5m"),
}
(root / "_postman_quick_inputs.json").write_text(
    json.dumps(fixtures, indent=2, ensure_ascii=False), encoding="utf-8"
)
print("wrote _postman_quick_inputs.json")
