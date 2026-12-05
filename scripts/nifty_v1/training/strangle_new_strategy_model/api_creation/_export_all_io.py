"""Export all captured API Input/Output JSON pairs."""
from __future__ import annotations

import json
from pathlib import Path

root = Path(__file__).resolve().parent
cap = json.loads((root / "_api_scenario_outputs.json").read_text(encoding="utf-8"))


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, list):
        return [clean(v) for v in o]
    if isinstance(o, float) and o != o:  # NaN
        return None
    return o


order = [
    "models_load",
    "session_prepare",
    "decide_enter",
    "decide_hold",
    "decide_stop_loss",
    "decide_cooldown",
    "decide_max_entries",
    "decide_path_before",
    "decide_path_hold",
    "decide_enter_0945_for_path_latch",
    "decide_path_latch",
    "decide_path_exit",
    "decide_exit_off_5m",
    "feed_minute",
    "decide_scored_book",
    "train_validate",
    "train_weekly_dry",
    "health",
    "strategy_config",
]

out: dict = {}
for k in order:
    if k in cap:
        c = cap[k]
        out[k] = {
            "method": c["method"],
            "path": c["path"],
            "http": c["http"],
            "input": clean(c["input"]),
            "output": clean(c["output"]),
        }
for k, c in cap.items():
    if k not in out:
        out[k] = {
            "method": c["method"],
            "path": c["path"],
            "http": c["http"],
            "input": clean(c["input"]),
            "output": clean(c["output"]),
        }

master = root / "API_ALL_INPUT_OUTPUT.json"
master.write_text(json.dumps(out, indent=2), encoding="utf-8")

split = root / "api_io_json"
split.mkdir(exist_ok=True)
for k, v in out.items():
    (split / f"{k}.json").write_text(json.dumps(v, indent=2), encoding="utf-8")

print("master", master)
print("split_dir", split)
for k, v in out.items():
    print(f"{k}: {v['method']} {v['path']} HTTP {v['http']}")
