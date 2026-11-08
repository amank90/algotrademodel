"""Discover trading weeks in lean 15m combine for rolling OOT schedule."""
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

repo = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
cdir = repo / "data/features/v1/nifty/combine_data_strangle_eod_explainable_0945_1015_lean_15m"

frames = []
for p in sorted(cdir.glob("NIFTY_COMBINED_STRANGLE_EXPLAINABLE_*_1m.parquet")):
    # only Datetime
    t = pq.read_table(p, columns=["Datetime"])
    s = t.column("Datetime").to_pandas()
    frames.append(pd.to_datetime(s).dt.normalize().drop_duplicates())
    print(p.name, s.min(), s.max(), "days", s.dt.normalize().nunique())

days = pd.Series(pd.concat(frames, ignore_index=True).unique()).sort_values()
days = pd.to_datetime(days)
print("ALL", days.min().date(), days.max().date(), "n_days", len(days))

# Mon-Fri weeks keyed by Monday
mondays = days - pd.to_timedelta(days.dt.dayofweek, unit="D")
weeks = (
    pd.DataFrame({"TradeDate": days, "Monday": mondays})
    .groupby("Monday")["TradeDate"]
    .agg(["min", "max", "count"])
    .reset_index()
    .sort_values("Monday")
)
weeks["Friday"] = weeks["Monday"] + pd.Timedelta(days=4)
# Q2 2021 start
q2 = pd.Timestamp("2021-04-01")
q3_end = pd.Timestamp("2026-09-30")
in_span = weeks[(weeks["Friday"] >= q2) & (weeks["Monday"] <= q3_end)]
print("weeks with any day in Q2-2021..Q3-2026", len(in_span))
print("first 3:")
print(in_span.head(3).to_string(index=False))
print("last 4:")
print(in_span.tail(4).to_string(index=False))
# second last as last primary OOT: drop last week
oot = in_span.iloc[:-1]
print("primary OOT weeks", len(oot), "first", oot.iloc[0]["Monday"].date(), "last", oot.iloc[-1]["Monday"].date())
print("held last week", in_span.iloc[-1]["Monday"].date(), "->", in_span.iloc[-1]["Friday"].date())
