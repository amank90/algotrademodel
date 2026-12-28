"""Per OOT Monday entry threshold + wing set (weekly_finetune_job → weekly_params.parquet)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import STRATEGY, THR_PARQUET, thr_applied_from_raw


class ThrStore:
    def __init__(self) -> None:
        self._by_monday: dict[str, float] = {}
        self._wings_by_monday: dict[str, tuple[int, ...]] = {}
        self._loaded = False

    def load(self, path: Path | None = None) -> dict[str, Any]:
        fp = Path(path or THR_PARQUET)
        if not fp.is_file():
            self._by_monday = {}
            self._wings_by_monday = {}
            self._loaded = False
            return {"ok": False, "error": f"weekly params parquet missing: {fp}", "n_weeks": 0}
        df = pd.read_parquet(fp)
        df["oot_monday"] = pd.to_datetime(df["oot_monday"]).dt.strftime("%Y-%m-%d")
        g = df.groupby("oot_monday", sort=True).last()
        self._by_monday = {str(k): float(v) for k, v in g["thr_applied"].items()}
        self._wings_by_monday = {}
        if "wings_allow" in g.columns:
            for k, v in g["wings_allow"].items():
                if isinstance(v, str) and v.strip():
                    self._wings_by_monday[str(k)] = tuple(int(w) for w in v.split(","))
        self._loaded = True
        return {
            "ok": True,
            "path": str(fp),
            "n_weeks": len(self._by_monday),
            "tail": [
                {"oot_monday": m, "thr_applied": t, "wings_allow": list(self.wings_for_week(m))}
                for m, t in list(self._by_monday.items())[-5:]
            ],
        }

    def thr_for_week(self, oot_monday: str, *, thr_raw: float | None = None) -> float:
        if not self._loaded:
            self.load()
        mon = str(pd.Timestamp(oot_monday).date())
        if mon in self._by_monday:
            return float(self._by_monday[mon])
        if thr_raw is not None:
            return thr_applied_from_raw(float(thr_raw))
        # conservative default = floor
        return float(STRATEGY["thr_floor"])

    def wings_for_week(self, oot_monday: str) -> tuple[int, ...]:
        """Allowed wings for the week; default 1-4 when the week was not fine-tuned."""
        if not self._loaded:
            self.load()
        mon = str(pd.Timestamp(oot_monday).date())
        return self._wings_by_monday.get(mon, tuple(int(w) for w in STRATEGY["wings_allow"]))

    def params_for_week(self, oot_monday: str) -> dict[str, Any]:
        if not self._loaded:
            self.load()
        mon = str(pd.Timestamp(oot_monday).date())
        return {
            "oot_monday": mon,
            "thr_applied": self.thr_for_week(mon),
            "wings_allow": list(self.wings_for_week(mon)),
            "fine_tuned": mon in self._by_monday,
        }

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "n_weeks": len(self._by_monday),
            "parquet": str(THR_PARQUET),
            "last_week": next(reversed(self._by_monday), None) if self._by_monday else None,
            "formula": (
                f"clip({STRATEGY['thr_base']}+{STRATEGY['thr_shrink_a']}*(raw-"
                f"{STRATEGY['thr_base']}), floor={STRATEGY['thr_floor']}, hi={STRATEGY['thr_hi']})"
            ),
            "wing_rule": (
                f"{list(STRATEGY['wings_dynamic'])} if wing 0 beat {list(STRATEGY['wings_allow'])} "
                f"over prior {STRATEGY['wing0_lookback_days']}d, else {list(STRATEGY['wings_allow'])}"
            ),
        }


THR = ThrStore()
