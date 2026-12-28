"""Keep only path check rows on the strategy/API schedule (one-off clean).

Kept row = horizon in (180, 240, 300, 360), exit == min(entry+h, 15:15),
pred == exit − 60m. Drops the 120m-horizon rows (check at entry+60, e.g. 10:45
for a 09:45 entry) and rows whose exit was snapped off-schedule.

--dry-run prints counts only.

Original folder is renamed to <name>_backup_<tag>; cleaned files are written to
the original folder name (plus SIGNAL_GROUPS.json / FEATURE_CATALOG.csv copies).
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pandas as pd

HORIZONS = (180, 240, 300, 360)
EOD_MIN = 15 * 60 + 15
LEAD_MIN = 60
TAG = "20261227"


def keep_mask(d: pd.DataFrame) -> pd.Series:
    ent = pd.to_datetime(d["entry_datetime"])
    pred = pd.to_datetime(d["pred_datetime"])
    ext = pd.to_datetime(d["exit_datetime"])
    h = pd.to_numeric(d["horizon_min"], errors="coerce")
    sched = pd.concat(
        [ent + pd.to_timedelta(h, unit="m"), ent.dt.normalize() + pd.Timedelta(minutes=EOD_MIN)], axis=1
    ).min(axis=1)
    return (
        h.isin(HORIZONS)
        & (ext == sched)
        & (pred == ext - pd.Timedelta(minutes=LEAD_MIN))
    )


def main() -> int:
    repo = Path(__file__).resolve().parents[6]
    src = repo / "data" / "features" / "v1" / "nifty" / "combine_data_strangle_path_hourly_0945_1400_lean_5m"
    if "--dry-run" in sys.argv:
        for f in sorted(src.glob("*.parquet")):
            d = pd.read_parquet(f, columns=["entry_datetime", "pred_datetime", "exit_datetime", "horizon_min"])
            m = keep_mask(d)
            drop = d.loc[~m]
            print(
                f"{f.name}: rows={len(d):,} drop={len(drop):,} "
                f"(h120={int((drop['horizon_min'] == 120).sum()):,}, off_schedule={int((drop['horizon_min'] != 120).sum()):,})",
                flush=True,
            )
        return 0
    bak = src.with_name(f"{src.name}_backup_{TAG}")
    if bak.exists():
        print("backup already exists, refusing to overwrite:", bak)
        return 1
    src.rename(bak)
    src.mkdir()
    for f in bak.iterdir():
        if f.suffix != ".parquet":
            shutil.copy2(f, src / f.name)
    tot_in = tot_out = 0
    for f in sorted(bak.glob("*.parquet")):
        d = pd.read_parquet(f)
        m = keep_mask(d)
        out = d.loc[m].reset_index(drop=True)
        out.to_parquet(src / f.name, index=False)
        tot_in += len(d)
        tot_out += len(out)
        hz = out["horizon_min"].value_counts().sort_index().to_dict()
        print(f"{f.name}: {len(d):,} -> {len(out):,} (dropped {len(d) - len(out):,}) horizons={hz}", flush=True)
        del d, out
    print(f"TOTAL {tot_in:,} -> {tot_out:,} | backup: {bak}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
