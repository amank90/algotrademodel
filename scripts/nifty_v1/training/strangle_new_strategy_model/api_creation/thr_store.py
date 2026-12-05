"""Week60 leak-safe entry threshold lookup (flat per OOT Monday)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import STRATEGY, THR_PARQUET, thr_applied_from_raw


class ThrStore:
    def __init__(self) -> None:
        self._by_monday: dict[str, float] = {}
        self._loaded = False

    def load(self, path: Path | None = None) -> dict[str, Any]:
        fp = Path(path or THR_PARQUET)
        if not fp.is_file():
            self._by_monday = {}
            self._loaded = False
            return {"ok": False, "error": f"thr parquet missing: {fp}", "n_weeks": 0}
        df = pd.read_parquet(fp)
        df["oot_monday"] = pd.to_datetime(df["oot_monday"]).dt.strftime("%Y-%m-%d")
        g = df.groupby("oot_monday", sort=True)["thr_applied"].first()
        self._by_monday = {str(k): float(v) for k, v in g.items()}
        self._loaded = True
        return {
            "ok": True,
            "path": str(fp),
            "n_weeks": len(self._by_monday),
            "tail": list(self._by_monday.items())[-5:],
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

    def status(self) -> dict[str, Any]:
        return {
            "loaded": self._loaded,
            "n_weeks": len(self._by_monday),
            "parquet": str(THR_PARQUET),
            "formula": (
                f"clip({STRATEGY['thr_base']}+{STRATEGY['thr_shrink_a']}*(raw-"
                f"{STRATEGY['thr_base']}), floor={STRATEGY['thr_floor']}, hi={STRATEGY['thr_hi']})"
            ),
        }


THR = ThrStore()
