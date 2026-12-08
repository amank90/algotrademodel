"""Strip IV/greeks from _postman_*.json wing objects (raw-style wire format)."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DROP = {"iv", "delta", "abs_delta", "vega", "gamma", "theta", "greek_source"}


def scrub(obj):
    if isinstance(obj, list):
        return [scrub(x) for x in obj]
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in DROP:
                continue
            out[k] = scrub(v)
        return out
    return obj


def main() -> None:
    n = 0
    for fp in sorted(ROOT.glob("_postman_*.json")):
        data = json.loads(fp.read_text(encoding="utf-8"))
        cleaned = scrub(data)
        fp.write_text(json.dumps(cleaned, indent=2) + "\n", encoding="utf-8")
        n += 1
        print("scrubbed", fp.name)
    print("done", n, "files")


if __name__ == "__main__":
    main()
