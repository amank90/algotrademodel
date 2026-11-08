"""Quick prob012 sample: 2 seen + 2 unseen months."""
import importlib.util
import sys
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "prob_probe",
    "algotrademodel/scripts/nifty_v1/_probe_prob012_distribution.py",
)
p = importlib.util.module_from_spec(spec)
sys.modules["prob_probe"] = p
spec.loader.exec_module(p)

rows_m, rows_d = [], []
for split, m in [("seen", "2025-01"), ("seen", "2025-02"), ("unseen", "2025-04"), ("unseen", "2025-05")]:
    print(f"month {m} ({split})...", flush=True)
    mi, da = p.score_month(split, m)
    if not mi.empty:
        rows_m.append(mi)
        rows_d.append(da)

minutes = pd.concat(rows_m, ignore_index=True)
days = pd.concat(rows_d, ignore_index=True)

for split in ("seen", "unseen"):
    sm = minutes[minutes["split"] == split]
    sd = days[days["split"] == split]
    print(f"\n=== {split.upper()} ===")
    print(f"months: {sorted(sm['month'].unique())}")
    print(f"session days: {len(sd)}  |  minute bars: {len(sm)}")
    for col in ("prob_0", "prob_1", "prob_2"):
        s = sm[col]
        print(
            f"  {col} (minute ATM±3): mean={s.mean():.3f}  "
            f"p25={s.quantile(0.25):.3f}  p50={s.quantile(0.50):.3f}  "
            f"p75={s.quantile(0.75):.3f}  p90={s.quantile(0.90):.3f}  max={s.max():.3f}"
        )
    mx = sd["max_prob_0"]
    print(
        f"  day max prob_0: mean={mx.mean():.3f}  p50={mx.quantile(0.50):.3f}  "
        f"p75={mx.quantile(0.75):.3f}  p90={mx.quantile(0.90):.3f}  max={mx.max():.3f}"
    )
    for thr in (0.25, 0.28, 0.30, 0.32, 0.35):
        print(f"  days with max prob_0 >= {thr:.2f}: {100 * (mx >= thr).mean():.1f}%")
