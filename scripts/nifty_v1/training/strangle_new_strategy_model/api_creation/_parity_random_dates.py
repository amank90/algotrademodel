"""Random-date strangle raw /decide vs BT parity (wraps _parity_raw_vs_bt)."""
from __future__ import annotations

import numpy as np
import pandas as pd

import _parity_raw_vs_bt as base


def _pick_random(sheet: pd.DataFrame, n: int = 20, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    td = pd.to_datetime(sheet["TradeDate"])
    recent = sheet.loc[td >= "2024-01-01"].copy()
    if recent.empty:
        recent = sheet.copy()
        td = pd.to_datetime(recent["TradeDate"])
    else:
        td = pd.to_datetime(recent["TradeDate"])
    days = sorted(td.dt.normalize().unique())
    if len(days) > n:
        pick_idx = sorted(rng.choice(len(days), size=n, replace=False).tolist())
        picked = {pd.Timestamp(days[i]).normalize() for i in pick_idx}
    else:
        picked = {pd.Timestamp(d).normalize() for d in days}
    rows = []
    for d in sorted(picked):
        sub = recent.loc[pd.to_datetime(recent["TradeDate"]).dt.normalize() == d]
        if sub.empty:
            continue
        rows.append(sub.iloc[int(rng.integers(0, len(sub)))])
    out = pd.DataFrame(rows)
    print("strangle random days:", [str(pd.Timestamp(x).date()) if not isinstance(x, str) else x for x in out["TradeDate"].tolist()])
    return out


def main() -> None:
    base._pick_trades = lambda sheet, n=10: _pick_random(sheet, n=20, seed=42)
    base.OUT = base.root / "_parity_random_results.json"
    base.main()


if __name__ == "__main__":
    main()
