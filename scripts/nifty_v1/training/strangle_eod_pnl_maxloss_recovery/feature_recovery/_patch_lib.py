"""Transform copied lean lib into recovery 10:00-14:00 lean combine."""
from __future__ import annotations

from pathlib import Path

LIB = Path(
    r"c:\Users\gargk\Documents\algotrade_study_new\algotrademodel\scripts\nifty_v1"
    r"\training\strangle_eod_pnl_maxloss_recovery\feature_recovery\combine_lean_1000_1400_lib.py"
)

text = LIB.read_text(encoding="utf-8")

# --- header / constants ---
text = text.replace(
    '''"""
Lean combine helpers for strangle EOD features in 09:45–10:15.

At each bar t (e.g. 10:00), levels + multi-horizon deltas:
  - t vs t-5m   (e.g. 09:55 -> 10:00)
  - t vs 09:45  (entry anchor)
  - t vs 09:16  (early open)
  - t vs prior EOD 15:15 (overnight)

Universe: wings 0..10, nearest expiry + next-nearest expiry only.
Win-rate: wing_winrate_3d / 7d (no yesterday-only).
"""''',
    '''"""
Lean recovery combine helpers for strangle features in 10:00–14:00.

At each bar t (e.g. 11:00), levels + multi-horizon deltas:
  - t vs t-30m  (e.g. 10:30 -> 11:00)
  - t vs 09:16  (early open)
  - t vs prior EOD 15:15 (overnight)

Sample control (like recovery underwater):
  - emit only on a 5-minute grid (10:00, 10:05, ..., 14:00)
  - wings 0..10, nearest + next-nearest expiry only

Win-rate: wing_winrate_3d / 7d (from prior-day EOD @ 09:45 targets).
No 5m and no 09:45 horizons.
"""''',
)

text = text.replace(
    """FOCUS_WINGS = tuple(range(0, 11))  # wing_k 0..10
ENTRY_START = dt_time(9, 45)
ENTRY_END = dt_time(10, 15)
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0945 = dt_time(9, 45)
ANCHOR_0916 = dt_time(9, 16)
LOOKBACK_5M = pd.Timedelta(minutes=5)

# Extended tape times needed for lookbacks into the output window
TAPE_START = dt_time(9, 16)  # include 09:16
TAPE_END = ENTRY_END
""",
    """FOCUS_WINGS = tuple(range(0, 11))  # wing_k 0..10
ENTRY_START = dt_time(10, 0)   # recovery monitor window start
ENTRY_END = dt_time(14, 0)     # 2 PM
OUTPUT_STEP_MIN = 5            # subsample emits to 5m grid (sample control)
SESSION_OPEN = dt_time(9, 15)
SESSION_EOD = dt_time(15, 15)
ANCHOR_0945 = dt_time(9, 45)   # winrate target snapshot only
ANCHOR_0916 = dt_time(9, 16)
LOOKBACK_30M = pd.Timedelta(minutes=30)

# Tape: 09:16 + continuous 09:30..14:00 (30m lookback at 10:00 needs 09:30)
TAPE_START = dt_time(9, 16)
TAPE_CONTINUOUS_START = dt_time(9, 30)
TAPE_END = ENTRY_END
""",
)

text = text.replace(
    """HORIZONS = [
    ("5m", "t_minus_5m"),       # e.g. 09:55 vs 10:00
    ("0945", "anchor_0945"),    # 09:45 vs t
    ("0916", "anchor_0916"),    # 09:16 vs t
    ("prior_eod", "prior_eod"), # prior 15:15 vs t
]
""",
    """HORIZONS = [
    ("30m", "t_minus_30m"),     # e.g. 10:30 vs 11:00
    ("0916", "anchor_0916"),    # 09:16 vs t
    ("prior_eod", "prior_eod"), # prior 15:15 vs t
]
""",
)

text = text.replace(
    """SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_5m": [c for c in MODEL_DELTAS if c.endswith("_5m")],
    "delta_since_0945": [c for c in MODEL_DELTAS if c.endswith("_0945")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}
""",
    """SIGNAL_GROUPS = {
    "structure_tte_expiry": MODEL_STRUCTURE,
    "levels_at_timestamp": MODEL_LEVELS,
    "delta_30m": [c for c in MODEL_DELTAS if c.endswith("_30m")],
    "delta_since_0916": [c for c in MODEL_DELTAS if c.endswith("_0916")],
    "delta_prior_eod": [c for c in MODEL_DELTAS if c.endswith("_prior_eod")],
    "wing_winrate": MODEL_WINRATE,
}
""",
)

text = text.replace(
    """for c in MODEL_DELTAS:
    if c.endswith("_5m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_5m",
            "why": "Value at t minus value at t-5m (e.g. 09:55 vs 10:00)",
        }
    elif c.endswith("_0945"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0945",
            "why": "Value at t minus same-contract value at 09:45",
        }
    elif c.endswith("_0916"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0916",
            "why": "Value at t minus same-contract value at 09:16",
        }
    elif c.endswith("_prior_eod"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_prior_eod",
            "why": "Value at t minus prior trading-day 15:15 (overnight into t)",
        }
""",
    """for c in MODEL_DELTAS:
    if c.endswith("_30m"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_30m",
            "why": "Value at t minus value at t-30m (e.g. 10:30 vs 11:00)",
        }
    elif c.endswith("_0916"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_0916",
            "why": "Value at t minus same-contract value at 09:16",
        }
    elif c.endswith("_prior_eod"):
        FEATURE_EXPLAINABILITY[c] = {
            "group": "delta_prior_eod",
            "why": "Value at t minus prior trading-day 15:15 (overnight into t)",
        }
""",
)

text = text.replace(
    'd = repo / "data" / "features" / "v1" / "nifty" / "combine_data_strangle_eod_explainable_0945_1015_lean"',
    'd = repo / "data" / "features" / "v1" / "nifty" / "combine_data_strangle_eod_explainable_1000_1400_lean_recovery"',
)

# filter_output_window + 5m thin
text = text.replace(
    """def filter_output_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["Datetime"].dt.time
    return df.loc[(t >= ENTRY_START) & (t <= ENTRY_END)].copy()
""",
    """def filter_output_window(df: pd.DataFrame) -> pd.DataFrame:
    t = df["Datetime"].dt.time
    out = df.loc[(t >= ENTRY_START) & (t <= ENTRY_END)].copy()
    # Sample control: keep only OUTPUT_STEP_MIN grid (like recovery underwater)
    if OUTPUT_STEP_MIN > 1 and not out.empty:
        mins = out["Datetime"].dt.hour * 60 + out["Datetime"].dt.minute
        out = out.loc[(mins % OUTPUT_STEP_MIN) == 0].copy()
    return out
""",
)

text = text.replace(
    '''    Load PE/CE IV/Delta/Gamma/Vega/Spot for contract strikes/expiries
    at prior EOD + 09:16..10:15 (for lookbacks).
    ''',
    '''    Load PE/CE IV/Delta/Gamma/Vega/Spot for contract strikes/expiries
    at prior EOD + 09:16 and 09:30..14:00 (for 30m / 0916 lookbacks).
    ''',
)

text = text.replace(
    """    # Timestamps to materialize per trade day: 09:16 and every minute 09:40..10:15
    # (09:40 needed for 5m lookback at 09:45)
    session_times = [ANCHOR_0916] + [
        t.time()
        for t in pd.date_range("1990-01-01 09:40:00", "1990-01-01 10:15:00", freq="1min")
    ]
""",
    """    # Timestamps: 09:16 + every minute 09:30..14:00 (30m lookback at 10:00 needs 09:30)
    session_times = [ANCHOR_0916] + [
        t.time()
        for t in pd.date_range("1990-01-01 09:30:00", "1990-01-01 14:00:00", freq="1min")
    ]
""",
)

# add_multi_horizon_deltas body
text = text.replace(
    '''def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """
    For each output bar at t, attach:
      d_*_5m, d_*_0945, d_*_0916, d_*_prior_eod
''',
    '''def add_multi_horizon_deltas(out: pd.DataFrame, tape: pd.DataFrame) -> pd.DataFrame:
    """
    For each output bar at t, attach:
      d_*_30m, d_*_0916, d_*_prior_eod
''',
)

# Need to see rest of add_multi_horizon docstring and anchor building
old_lb = '''        # lookback timestamps
        ts_5m = t_now - LOOKBACK_5M
        ts_0945 = a.get("0945")
        ts_0916 = a.get("0916")
        ts_prior = a.get("prior_eod")

        lb_rows = {
            "5m": lookup_row(keys, ts_5m),
            "0945": lookup_row(keys, ts_0945) if ts_0945 is not None else None,
            "0916": lookup_row(keys, ts_0916) if ts_0916 is not None else None,
            "prior_eod": lookup_row(keys, ts_prior) if ts_prior is not None else None,
        }
'''
new_lb = '''        # lookback timestamps
        ts_30m = t_now - LOOKBACK_30M
        ts_0916 = a.get("0916")
        ts_prior = a.get("prior_eod")

        lb_rows = {
            "30m": lookup_row(keys, ts_30m),
            "0916": lookup_row(keys, ts_0916) if ts_0916 is not None else None,
            "prior_eod": lookup_row(keys, ts_prior) if ts_prior is not None else None,
        }
'''
if old_lb not in text:
    raise SystemExit("lookback block not found")
text = text.replace(old_lb, new_lb)

# anchors dict still has 0945 - update
old_anchors = '''        # 09:45
        ts_0945 = pd.Timestamp.combine(day.date(), ANCHOR_0945)
        # 09:16
        ts_0916 = pd.Timestamp.combine(day.date(), ANCHOR_0916)
        # prior eod: tape rows with anchor==prior_eod (Datetime is previous day 15:15)
        prior_rows = g.loc[g["anchor"] == "prior_eod"] if "anchor" in g.columns else g.iloc[0:0]
        prior_ts = prior_rows["Datetime"].iloc[-1] if len(prior_rows) else None
        anchors[keys] = {"0945": ts_0945, "0916": ts_0916, "prior_eod": prior_ts}
'''
new_anchors = '''        # 09:16
        ts_0916 = pd.Timestamp.combine(day.date(), ANCHOR_0916)
        # prior eod: tape rows with anchor==prior_eod (Datetime is previous day 15:15)
        prior_rows = g.loc[g["anchor"] == "prior_eod"] if "anchor" in g.columns else g.iloc[0:0]
        prior_ts = prior_rows["Datetime"].iloc[-1] if len(prior_rows) else None
        anchors[keys] = {"0916": ts_0916, "prior_eod": prior_ts}
'''
if old_anchors not in text:
    raise SystemExit("anchors block not found")
text = text.replace(old_anchors, new_anchors)

text = text.replace(
    "    # option tape for 09:16 / 5m / prior EOD lookbacks\n",
    "    # option tape for 09:16 / 30m / prior EOD lookbacks\n",
)

text = text.replace(
    '''    print("Window:", ENTRY_START, "->", ENTRY_END)
    print("Horizons: 5m | since 09:45 | since 09:16 | prior EOD -> t")
    print("Model features:", len(MODEL_FEATURE_COLS))
''',
    '''    print("Window:", ENTRY_START, "->", ENTRY_END, f"(emit every {OUTPUT_STEP_MIN}m)")
    print("Horizons: 30m | since 09:16 | prior EOD -> t")
    print("Model features:", len(MODEL_FEATURE_COLS))
''',
)

text = text.replace(
    'fp = odir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{y}_Q{q}_1m.parquet"',
    'fp = odir / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{y}_Q{q}_5m.parquet"',
)

text = text.replace(
    '''    catalog = {
        "entry_window": {"start": str(ENTRY_START), "end": str(ENTRY_END)},
        "focus_wings": list(wings),
        "expiries": "nearest + next-nearest only",
        "horizons": {
            "5m": "t vs t-5m (e.g. 09:55 vs 10:00)",
            "0945": "t vs 09:45",
            "0916": "t vs 09:16",
            "prior_eod": "t vs prior day 15:15",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Levels at timestamp include IV (pe/ce/pair) and TTE",
            "Deltas are always (value_at_t - value_at_lookback)",
            "No yesterday winrate; wing_winrate_3d and wing_winrate_7d only",
        ],
    }
''',
    '''    catalog = {
        "entry_window": {
            "start": str(ENTRY_START),
            "end": str(ENTRY_END),
            "emit_step_minutes": OUTPUT_STEP_MIN,
        },
        "focus_wings": list(wings),
        "expiries": "nearest + next-nearest only",
        "horizons": {
            "30m": "t vs t-30m (e.g. 10:30 vs 11:00)",
            "0916": "t vs 09:16",
            "prior_eod": "t vs prior day 15:15",
        },
        "model_feature_cols": list(MODEL_FEATURE_COLS),
        "signal_groups": SIGNAL_GROUPS,
        "feature_explainability": FEATURE_EXPLAINABILITY,
        "notes": [
            "Recovery midday window 10:00-14:00 with 5m emit thinning (sample control)",
            "No 5m and no 09:45 horizons",
            "Levels at timestamp include IV (pe/ce/pair) and TTE",
            "Deltas are always (value_at_t - value_at_lookback)",
            "No yesterday winrate; wing_winrate_3d and wing_winrate_7d only",
            "No underwater/MTM target baked in — join at training time",
        ],
    }
''',
)

# Fix empty MODEL_DELTAS init for horizons that reference LOOKBACK_5M if any leftover
if "LOOKBACK_5M" in text:
    raise SystemExit("LOOKBACK_5M still present")
if '"5m"' in text or "_5m" in text and "OUTPUT_STEP_MIN" not in text:
    # allow _5m in filename and OUTPUT notes
    pass
if "d_*_5m" in text or 'endswith("_5m")' in text:
    raise SystemExit("5m delta refs remain")

LIB.write_text(text, encoding="utf-8")
print("patched", LIB)
print("features", end=" ")

# quick import check
import importlib.util
spec = importlib.util.spec_from_file_location("rec_lib", LIB)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
print(len(mod.MODEL_FEATURE_COLS), "horizons", [h[0] for h in mod.HORIZONS])
print("groups", list(mod.SIGNAL_GROUPS.keys()))
print("window", mod.ENTRY_START, "->", mod.ENTRY_END, "step", mod.OUTPUT_STEP_MIN)
