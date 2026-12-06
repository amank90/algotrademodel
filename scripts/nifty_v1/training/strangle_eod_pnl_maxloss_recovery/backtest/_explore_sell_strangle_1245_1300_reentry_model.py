"""Explore sell-strangle using ONLY the 1030-1330 reentry model.

Window: 12:45–13:00, exit 15:15.
Trend (ER / M) computed on spot over the last 30m or 60m ending at 12:45
(before the entry window). Sweep prob thr x trend gates x hard SL.

Does NOT modify notebooks. Anti-overfit: prefer configs with trades in
most years, strong min-year return, and stable ppt — not just peak in-sample.
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from datetime import time as dt_time
from pathlib import Path

import lightgbm as lgb  # noqa: F401
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

REPO = Path(r"c:\Users\gargk\Documents\algotrade_study_new")
NIFTY = REPO / "data" / "features" / "v1" / "nifty"
RAW = REPO / "data" / "raw_data" / "nifty"
COMBINE = NIFTY / "combine_data_strangle_eod_explainable_1030_1330_lean_15m"
TARGET = NIFTY / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
MODEL_DIR = REPO / "data" / "models" / "v1" / "nifty" / "strangle_eod_binary_lean_1030_1330_15m_rolling"
SPOT_PATH = RAW / "NIFTY_SPOT.csv"
OUT = (
    REPO
    / "data"
    / "backtests"
    / "v1"
    / "nifty"
    / "strangle_entry_recovery_rolling_trend_er_m_pm_exit"
    / "reentry_explore_1245_1300_sell_strangle"
)
OUT.mkdir(parents=True, exist_ok=True)

LOT, CAP = 65, 225_000.0
M_PT = CAP / (LOT * 100.0)
SLIP_ENTRY = 0.005
SLIP_EXIT = 0.005
PRED_COL = "pred_p_pos"
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]
ENTRY_START = dt_time(12, 45)
ENTRY_END = dt_time(13, 0)  # inclusive
TREND_END = dt_time(12, 45)  # compute trend up to / at window open
SESSION_EOD_T = dt_time(15, 15)
HARD_STOP_SWITCH_T = dt_time(10, 0)  # unused in this window but kept for sim API

catalog = json.loads((COMBINE / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys([c for c in catalog["model_feature_cols"] if c != "is_nearest_expiry"])
)

THR_GRID = [round(x, 2) for x in np.arange(0.45, 0.86, 0.05)] + [0.55, 0.57, 0.60, 0.65, 0.70, 0.75]
THR_GRID = sorted(set(THR_GRID))
LOOKBACKS = [30, 60]  # minutes before 12:45
# trend gates: (name, er_min, m_min, m_skip) — skip trade if trending
TREND_GATES = [
    ("no_gate", None, None, None),
    ("m_skip_0.75", None, None, 0.75),
    ("m_skip_1.00", None, None, 1.00),
    ("m_skip_1.25", None, None, 1.25),
    ("er40_m50", 0.40, 0.50, None),
    ("er40_m50_msk75", 0.40, 0.50, 0.75),
    ("er50_m75", 0.50, 0.75, None),
    ("er35_m40", 0.35, 0.40, None),
]
SL_GRID = [
    (None, None),
    (-0.5, -0.5),
    (-0.7, -0.7),
    (-0.7, -0.8),
    (-1.0, -1.0),
    (-1.2, -1.2),
    (-1.5, -1.5),
    (-2.0, -2.0),
]


def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def oot_monday(day: pd.Timestamp) -> pd.Timestamp:
    d = pd.Timestamp(day).normalize()
    return d - pd.Timedelta(days=int(d.weekday()))


def load_bundle(week_dir: Path) -> dict:
    with open(week_dir / "lgbm_binary_pos.pkl", "rb") as f:
        bundle = pickle.load(f)
    if "model" not in bundle:
        raise KeyError(f"pickle has no model: {week_dir}")
    return bundle


def predict_proba(bundle: dict, df: pd.DataFrame) -> np.ndarray:
    feats = list(bundle["features"])
    X = df.reindex(columns=feats).apply(pd.to_numeric, errors="coerce")
    if "day_of_week" in X.columns:
        codes = pd.to_numeric(X["day_of_week"], errors="coerce").round()
        X["day_of_week"] = (
            codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
        )
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(
        getattr(model, "best_iteration", 0) or 0
    )
    return model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def ret_to_pts(ret) -> float:
    return float(ret) * float(M_PT)


# ---- spot / trend maps ----
def _load_trend_maps():
    df = pd.read_csv(SPOT_PATH, parse_dates=["Date"])
    df = df.loc[df["Date"] >= "2021-12-01"].copy()
    df["day"] = df["Date"].dt.normalize()
    df["minute"] = df["Date"].dt.hour * 60 + df["Date"].dt.minute
    paths = {}
    for day, g in df.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        paths[pd.Timestamp(day)] = (
            g["minute"].to_numpy(dtype=np.int32),
            g["Close"].to_numpy(dtype=np.float64),
        )
    high = df.groupby("day")["High"].max()
    low = df.groupby("day")["Low"].min()
    close = (
        df.loc[df["minute"] == 15 * 60 + 15, ["day", "Close"]]
        .drop_duplicates("day", keep="last")
        .set_index("day")["Close"]
    )
    days = [pd.Timestamp(d) for d in high.index.sort_values()]
    c_map = {pd.Timestamp(d): float(close.loc[d]) for d in close.index}
    r_map = {}
    for i, d in enumerate(days):
        ratios = []
        for k in range(max(1, i - 5), i):
            prev_c = c_map.get(days[k - 1])
            if prev_c is None or prev_c <= 0:
                continue
            ratios.append((float(high.loc[days[k]]) - float(low.loc[days[k]])) / prev_c)
        r_map[d] = float(np.mean(ratios)) if len(ratios) >= 3 else np.nan
        if d not in c_map and len(paths[d][1]):
            c_map[d] = float(paths[d][1][-1])
    yday = {}
    for i, d in enumerate(days):
        yday[d] = c_map.get(days[i - 1]) if i else None
    print(f"Trend maps: {len(days)} spot days")
    return paths, r_map, yday


TREND_PATHS, TREND_R5, TREND_YDAY = _load_trend_maps()


def trend_lookback(day: pd.Timestamp, lookback_min: int, end_t: dt_time = TREND_END):
    """ER and local-M over [end-lookback, end] on spot. Computed at/before entry window."""
    day = pd.Timestamp(day).normalize()
    packed = TREND_PATHS.get(day)
    if packed is None:
        return float("nan"), float("nan")
    mins, closes = packed
    end_m = int(end_t.hour) * 60 + int(end_t.minute)
    start_m = end_m - int(lookback_min)
    mask = (mins >= start_m) & (mins <= end_m)
    sub_m, sub_c = mins[mask], closes[mask]
    if len(sub_c) < 2:
        return float("nan"), float("nan")
    # require coverage near ends
    if int(sub_m[0]) > start_m + 2 or int(sub_m[-1]) < end_m - 1:
        return float("nan"), float("nan")
    path = float(np.sum(np.abs(np.diff(sub_c))))
    net = float(abs(sub_c[-1] - sub_c[0]))
    er = net / path if path > 1e-12 else float("nan")
    r5 = TREND_R5.get(day, float("nan"))
    c0 = float(sub_c[0])
    if not np.isfinite(r5) or r5 <= 0 or c0 <= 0:
        return er, float("nan")
    m = abs(float(sub_c[-1]) - c0) / (c0 * float(r5))
    return er, m


def passes_trend_gate(er, m, er_min, m_min, m_skip) -> bool:
    """True if trade ALLOWED."""
    if er_min is not None and m_min is not None:
        if np.isfinite(er) and np.isfinite(m) and er >= er_min and m >= m_min:
            return False
    if m_skip is not None and np.isfinite(m) and m >= m_skip:
        return False
    return True


def load_window_quarter(year: int, quarter: int) -> pd.DataFrame | None:
    cp = COMBINE / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_1m.parquet"
    tp = TARGET / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{year}_Q{quarter}_1m.parquet"
    if not cp.exists() or not tp.exists():
        print(f"  skip missing {year} Q{quarter}")
        return None
    feat = pd.read_parquet(cp, engine="pyarrow")
    tgt = pd.read_parquet(tp, engine="pyarrow")
    for df in (feat, tgt):
        df["Datetime"] = pd.to_datetime(df["Datetime"])
        df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
        df["pe_strike"] = df["pe_strike"].astype(float)
        df["ce_strike"] = df["ce_strike"].astype(float)
    # window filter early
    t = feat["Datetime"].dt.time
    feat = feat.loc[(t >= ENTRY_START) & (t <= ENTRY_END)].copy()
    if feat.empty:
        return None
    keep_t = JOIN_KEYS + ["eod_return_pct"]
    tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep="last")
    if "eod_return_pct" in feat.columns:
        feat = feat.drop(columns=["eod_return_pct"])
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    if "is_nearest_expiry" in m.columns:
        m = m.loc[m["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()
    m = m.dropna(subset=["eod_return_pct"])
    m["TradeDate"] = m["Datetime"].dt.normalize()
    print(f"  {year} Q{quarter}: window rows={len(m):,}")
    del feat, tgt
    gc.collect()
    return m


# ---- score / cache candidates ----
cand_path = OUT / "day_candidates_1245_1300.parquet"
if cand_path.exists():
    day_cands = pd.read_parquet(cand_path)
    day_cands["TradeDate"] = pd.to_datetime(day_cands["TradeDate"]).dt.normalize()
    day_cands["signal_dt"] = pd.to_datetime(day_cands["signal_dt"])
    day_cands["ExpiryDate"] = pd.to_datetime(day_cands["ExpiryDate"]).dt.normalize()
    print(f"loaded candidates {len(day_cands)} from cache")
else:
    # quarters 2022..2026
    qset = [(y, q) for y in range(2022, 2027) for q in range(1, 5)]
    frames = []
    for y, q in qset:
        part = load_window_quarter(y, q)
        if part is not None and len(part):
            frames.append(part)
    feat_all = pd.concat(frames, ignore_index=True)
    del frames
    gc.collect()
    feat_all["oot_monday"] = feat_all["TradeDate"].map(oot_monday).astype(str)
    print(f"total window rows: {len(feat_all):,} days={feat_all.TradeDate.nunique()}")

    model_weeks = {
        p.name for p in MODEL_DIR.iterdir() if (p / "lgbm_binary_pos.pkl").exists()
    }
    scored_parts = []
    for oot, sub in feat_all.groupby("oot_monday", sort=True):
        week = str(oot)[:10]
        if week not in model_weeks:
            # try previous mondays up to 4 weeks
            found = None
            d0 = pd.Timestamp(week)
            for k in range(0, 5):
                w = (d0 - pd.Timedelta(days=7 * k)).strftime("%Y-%m-%d")
                if w in model_weeks:
                    found = w
                    break
            if found is None:
                print(f"  missing model week {week}")
                continue
            week = found
        bundle = load_bundle(MODEL_DIR / week)
        sub = sub.copy()
        sub[PRED_COL] = predict_proba(bundle, sub)
        scored_parts.append(sub)
        print(f"  scored oot={oot} model={week} rows={len(sub):,}")
    scored = pd.concat(scored_parts, ignore_index=True)
    del feat_all, scored_parts
    gc.collect()
    print("scored", len(scored))

    # best wing per bar, then keep all bars for policy picks
    bar_rows = []
    for (day, sig), g in scored.groupby(["TradeDate", "Datetime"], sort=True):
        best = g.loc[g[PRED_COL].idxmax()]
        bar_rows.append(
            {
                "TradeDate": pd.Timestamp(day).normalize(),
                "signal_dt": pd.Timestamp(sig),
                "ExpiryDate": best["ExpiryDate"],
                "pe_strike": float(best["pe_strike"]),
                "ce_strike": float(best["ce_strike"]),
                "wing_k": float(best["wing_k"]) if pd.notna(best.get("wing_k", np.nan)) else np.nan,
                "pred": float(best[PRED_COL]),
                "eod_return_pct": float(best["eod_return_pct"]),
            }
        )
    bars = pd.DataFrame(bar_rows)
    # attach trend lookbacks (once per day)
    trend_rows = []
    for day in bars["TradeDate"].unique():
        er30, m30 = trend_lookback(day, 30)
        er60, m60 = trend_lookback(day, 60)
        trend_rows.append(
            {"TradeDate": day, "er_30": er30, "m_30": m30, "er_60": er60, "m_60": m60}
        )
    trends = pd.DataFrame(trend_rows)
    bars = bars.merge(trends, on="TradeDate", how="left")
    bars["year"] = bars["TradeDate"].dt.year
    bars.to_parquet(cand_path, index=False)
    day_cands = bars
    print(f"wrote {cand_path} bars={len(day_cands)} days={day_cands.TradeDate.nunique()}")
    del scored, bars
    gc.collect()


# ---- path sim helpers ----
_LEG_CACHE: dict[pd.Timestamp, pd.DataFrame] = {}


def capital_return(entry_credit: float, exit_credit: float) -> float:
    if not np.isfinite(entry_credit) or not np.isfinite(exit_credit):
        return float("nan")
    points = entry_credit * (1.0 - SLIP_ENTRY) - exit_credit * (1.0 + SLIP_EXIT)
    return float(points) * float(LOT) / float(CAP) * 100.0


def day_option_tape(day: pd.Timestamp, strikes: list[float]) -> pd.DataFrame:
    day = pd.Timestamp(day).normalize()
    need = {int(round(float(s))) for s in strikes if pd.notna(s)}
    cached = _LEG_CACHE.get(day)
    have: set[int] = set()
    if cached is not None and len(cached):
        have = set(cached["StrikePrice"].round().astype(int))
    if cached is not None and need <= have:
        return cached
    empty = pd.DataFrame(
        columns=[
            "Datetime",
            "ExpiryDate",
            "StrikePrice",
            "CE_PE",
            "Option_Close",
            "Option_Open",
            "Spot_Close",
        ]
    )
    fp = NIFTY / f"NIFTY_OPTION_PROCESSED_{int(day.year)}.parquet"
    if not fp.exists() or not need:
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    strike_ints = sorted(need | have)
    try:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[
                ("Datetime", ">=", day),
                ("Datetime", "<", day + pd.Timedelta(days=1)),
                ("StrikePrice", "in", strike_ints),
            ],
        )
    except Exception:
        tape = pd.read_parquet(
            fp,
            columns=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Close", "Spot_Close"],
            filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
        )
        tape = tape.loc[tape["StrikePrice"].round().astype(int).isin(strike_ints)]
    if tape.empty:
        _LEG_CACHE[day] = empty if cached is None else cached
        return _LEG_CACHE[day]
    tape["Datetime"] = pd.to_datetime(tape["Datetime"])
    tape["ExpiryDate"] = pd.to_datetime(tape["ExpiryDate"]).dt.normalize()
    tape["StrikePrice"] = tape["StrikePrice"].astype(float)
    tape["CE_PE"] = tape["CE_PE"].astype(str).str.upper()
    rfp = RAW / f"NIFTY_OPTION_{int(day.year)}.parquet"
    if rfp.exists():
        try:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[
                    ("Datetime", ">=", day),
                    ("Datetime", "<", day + pd.Timedelta(days=1)),
                    ("StrikePrice", "in", strike_ints),
                ],
            )
        except Exception:
            raw = pd.read_parquet(
                rfp,
                columns=["Datetime", "ExpiryDate", "StrikePrice", "CE/PE", "Open"],
                filters=[("Datetime", ">=", day), ("Datetime", "<", day + pd.Timedelta(days=1))],
            )
            raw = raw.loc[raw["StrikePrice"].round().astype(int).isin(strike_ints)]
        if len(raw):
            raw = raw.rename(columns={"CE/PE": "CE_PE", "Open": "Option_Open"})
            raw["Datetime"] = pd.to_datetime(raw["Datetime"])
            raw["ExpiryDate"] = pd.to_datetime(raw["ExpiryDate"]).dt.normalize()
            raw["StrikePrice"] = raw["StrikePrice"].astype(float)
            raw["CE_PE"] = raw["CE_PE"].astype(str).str.upper()
            raw = raw.drop_duplicates(
                ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
            )
            tape = tape.merge(
                raw[["Datetime", "ExpiryDate", "StrikePrice", "CE_PE", "Option_Open"]],
                on=["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"],
                how="left",
            )
        else:
            tape["Option_Open"] = np.nan
    else:
        tape["Option_Open"] = np.nan
    if cached is not None and len(cached):
        tape = pd.concat([cached, tape], ignore_index=True)
    tape = tape.drop_duplicates(
        ["Datetime", "ExpiryDate", "StrikePrice", "CE_PE"], keep="last"
    )
    _LEG_CACHE[day] = tape
    return tape


def fill_quote(day, when, expiry, pe_strike, ce_strike) -> dict:
    tape = day_option_tape(day, [pe_strike, ce_strike])
    when = pd.Timestamp(when)
    exp = pd.Timestamp(expiry).normalize()

    def one(side, strike):
        sub = tape.loc[
            (tape["CE_PE"] == side)
            & (np.isclose(tape["StrikePrice"], float(strike)))
            & (tape["ExpiryDate"] == exp)
            & (tape["Datetime"] <= when)
        ]
        if sub.empty:
            return float("nan"), float("nan")
        row = sub.sort_values("Datetime").iloc[-1]
        if pd.Timestamp(row["Datetime"]).floor("min") != when.floor("min"):
            return float("nan"), float("nan")
        return float(row["Option_Close"]), float(row["Spot_Close"])

    pe, sp = one("PE", pe_strike)
    ce, sc = one("CE", ce_strike)
    credit = pe + ce if np.isfinite(pe) and np.isfinite(ce) else float("nan")
    return {"credit": credit, "spot": sp if np.isfinite(sp) else sc}


def simulate_path(entry_dt, expiry, pe_strike, ce_strike, stop_before, stop_after):
    day = pd.Timestamp(entry_dt).normalize()
    entry_q = fill_quote(day, entry_dt, expiry, pe_strike, ce_strike)
    if not np.isfinite(entry_q["credit"]):
        return "no_quote", float("nan")
    start = pd.Timestamp(entry_dt).floor("min")
    end = pd.Timestamp.combine(day.date(), SESSION_EOD_T)
    tape = day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return "no_tape", float("nan")
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return "no_legs", float("nan")
    pe["minute"] = pe["Datetime"].dt.floor("min")
    ce["minute"] = ce["Datetime"].dt.floor("min")
    pe = pe.drop_duplicates("minute", keep="last").set_index("minute")
    ce = ce.drop_duplicates("minute", keep="last").set_index("minute")
    minutes = pe.index.intersection(ce.index)
    minutes = minutes[(minutes >= start) & (minutes <= end)].sort_values()

    def limit_at(ts):
        if pd.Timestamp(ts).time() < HARD_STOP_SWITCH_T:
            return stop_before
        return stop_after

    if stop_before is not None or stop_after is not None:
        for m in minutes:
            lim = limit_at(m)
            if lim is None:
                continue
            for px_col in ("Option_Open", "Option_Close"):
                if px_col not in pe.columns or px_col not in ce.columns:
                    continue
                pe_px = float(pe.at[m, px_col])
                ce_px = float(ce.at[m, px_col])
                if not (np.isfinite(pe_px) and np.isfinite(ce_px)):
                    continue
                ret = capital_return(float(entry_q["credit"]), pe_px + ce_px)
                if np.isfinite(ret) and ret < float(lim):
                    return "stop_loss", ret

    eod_q = fill_quote(day, end, expiry, pe_strike, ce_strike)
    ret = capital_return(float(entry_q["credit"]), float(eod_q["credit"]))
    return "hold_to_eod", ret


# Precompute SL path returns for each day's best-in-window candidate (no thr),
# then thr/trend filters select subsets. Using best_in_window among pred>=thr
# equals global max if max>=thr — so one day_best row is enough IF we store
# the global max bar. For thr gating that's correct.
day_best = (
    day_cands.sort_values(["TradeDate", "pred", "signal_dt"], ascending=[True, False, True])
    .groupby("TradeDate", sort=False)
    .head(1)
    .reset_index(drop=True)
)
print(
    f"day_best n={len(day_best)} pred[{day_best.pred.min():.2f},{day_best.pred.max():.2f}] "
    f"years={sorted(day_best.year.unique())}"
)

path_cache = OUT / "day_best_sl_paths.parquet"
if path_cache.exists():
    paths = pd.read_parquet(path_cache)
    paths["TradeDate"] = pd.to_datetime(paths["TradeDate"]).dt.normalize()
    print(f"loaded path cache {len(paths)}")
else:
    print("simulating SL paths on day_best...")
    rows = []
    for i, r in day_best.iterrows():
        for stop_b, stop_a in SL_GRID:
            if stop_b is None:
                reason, ret = "target_eod", float(r["eod_return_pct"])
            else:
                reason, ret = simulate_path(
                    r["signal_dt"],
                    r["ExpiryDate"],
                    r["pe_strike"],
                    r["ce_strike"],
                    stop_b,
                    stop_a,
                )
                if not np.isfinite(ret):
                    reason, ret = "target_eod_fallback", float(r["eod_return_pct"])
            sl_label = "EOD" if stop_b is None else f"SL_{stop_b}/{stop_a}"
            rows.append(
                {
                    "TradeDate": r["TradeDate"],
                    "year": int(r["year"]),
                    "pred": float(r["pred"]),
                    "er_30": float(r["er_30"]) if pd.notna(r["er_30"]) else np.nan,
                    "m_30": float(r["m_30"]) if pd.notna(r["m_30"]) else np.nan,
                    "er_60": float(r["er_60"]) if pd.notna(r["er_60"]) else np.nan,
                    "m_60": float(r["m_60"]) if pd.notna(r["m_60"]) else np.nan,
                    "sl_label": sl_label,
                    "exit_reason": reason,
                    "return_pct": float(ret),
                }
            )
        if (i + 1) % 50 == 0 or (i + 1) == len(day_best):
            print(f"  {i+1}/{len(day_best)}")
    paths = pd.DataFrame(rows)
    paths.to_parquet(path_cache, index=False)
    print("wrote", path_cache)


def eval_hits(sub: pd.DataFrame) -> dict:
    if sub.empty:
        return {
            "n": 0,
            "ppt": np.nan,
            "wr": np.nan,
            "sum_ret": 0.0,
            "mean_year_ret": np.nan,
            "min_year_ret": np.nan,
            "n_years": 0,
            "n_pos_years": 0,
        }
    rets = sub["return_pct"].to_numpy(dtype=float)
    years = sub["year"].to_numpy(dtype=int)
    by = {int(y): float(rets[years == y].sum()) for y in np.unique(years)}
    # fill missing calendar years 2022-2026 as 0 if we want full span — better leave absent
    yvals = list(by.values())
    return {
        "n": int(len(rets)),
        "ppt": float((rets * M_PT).mean()),
        "wr": float((rets > 0).mean()),
        "sum_ret": float(rets.sum()),
        "mean_year_ret": float(np.mean(yvals)) if yvals else np.nan,
        "min_year_ret": float(np.min(yvals)) if yvals else np.nan,
        "n_years": int(len(by)),
        "n_pos_years": int(sum(v > 0 for v in yvals)),
        "year_rets": by,
    }


# ---- sweep ----
print("sweeping...")
sweep_rows = []
year_rows = []
for lb in LOOKBACKS:
    er_col, m_col = f"er_{lb}", f"m_{lb}"
    for gate_name, er_min, m_min, m_skip in TREND_GATES:
        for thr in THR_GRID:
            for stop_b, stop_a in SL_GRID:
                sl_label = "EOD" if stop_b is None else f"SL_{stop_b}/{stop_a}"
                pool = paths.loc[paths["sl_label"] == sl_label].copy()
                # thr
                pool = pool.loc[pool["pred"] + 1e-12 >= thr]
                # trend
                keep = [
                    passes_trend_gate(getattr(r, er_col), getattr(r, m_col), er_min, m_min, m_skip)
                    for r in pool.itertuples()
                ]
                pool = pool.loc[keep]
                s = eval_hits(pool)
                # anti-overfit score: balance ppt, mean yearly ret, min yearly ret
                # require breadth
                if s["n"] >= 15 and s["n_years"] >= 4:
                    score = (
                        0.35 * (s["ppt"] if np.isfinite(s["ppt"]) else -999)
                        + 0.40 * (s["mean_year_ret"] if np.isfinite(s["mean_year_ret"]) else -999)
                        + 0.25 * (s["min_year_ret"] if np.isfinite(s["min_year_ret"]) else -999)
                    )
                else:
                    score = -999.0
                row = {
                    "lookback": lb,
                    "gate": gate_name,
                    "thr": thr,
                    "sl_label": sl_label,
                    "n": s["n"],
                    "ppt": s["ppt"],
                    "wr": s["wr"],
                    "sum_ret": s["sum_ret"],
                    "mean_year_ret": s["mean_year_ret"],
                    "min_year_ret": s["min_year_ret"],
                    "n_years": s["n_years"],
                    "n_pos_years": s["n_pos_years"],
                    "score": score,
                    "n_stopped": int((pool["exit_reason"] == "stop_loss").sum()) if len(pool) else 0,
                }
                for y, v in s.get("year_rets", {}).items():
                    row[f"ret_{y}"] = v
                sweep_rows.append(row)
                for y, v in s.get("year_rets", {}).items():
                    yy = pool.loc[pool["year"] == y, "return_pct"]
                    year_rows.append(
                        {
                            "lookback": lb,
                            "gate": gate_name,
                            "thr": thr,
                            "sl_label": sl_label,
                            "year": y,
                            "n": int(len(yy)),
                            "sum_ret": float(v),
                            "ppt": float((yy * M_PT).mean()) if len(yy) else np.nan,
                            "wr": float((yy > 0).mean()) if len(yy) else np.nan,
                        }
                    )

sweep = pd.DataFrame(sweep_rows)
by_year = pd.DataFrame(year_rows)
sweep.to_csv(OUT / "sweep_thr_trend_sl.csv", index=False)
by_year.to_csv(OUT / "sweep_by_year.csv", index=False)

ok = sweep[sweep["score"] > -900].copy()
print(f"\nvalid configs (n>=15, years>=4): {len(ok)} / {len(sweep)}")

print("\n=== TOP 15 by anti-overfit score ===")
top = ok.sort_values(["score", "min_year_ret", "ppt"], ascending=False).head(15)
cols = [
    "lookback",
    "gate",
    "thr",
    "sl_label",
    "n",
    "ppt",
    "wr",
    "sum_ret",
    "mean_year_ret",
    "min_year_ret",
    "n_pos_years",
    "score",
    "ret_2022",
    "ret_2023",
    "ret_2024",
    "ret_2025",
    "ret_2026",
]
show = [c for c in cols if c in top.columns]
print(top[show].round(3).to_string(index=False))

print("\n=== TOP 10 by ppt (n>=20, years>=4, min_year_ret>=-1) ===")
robust = ok[(ok.n >= 20) & (ok.min_year_ret >= -1.0)].sort_values(
    ["ppt", "mean_year_ret"], ascending=False
).head(10)
print(robust[show].round(3).to_string(index=False))

print("\n=== TOP 10 by mean_year_ret (n>=20, years>=4, min_year_ret>=-1) ===")
by_myr = ok[(ok.n >= 20) & (ok.min_year_ret >= -1.0)].sort_values(
    ["mean_year_ret", "min_year_ret", "ppt"], ascending=False
).head(10)
print(by_myr[show].round(3).to_string(index=False))

print("\n=== TOP 10 by min_year_ret (stability) n>=20 ===")
by_min = ok[ok.n >= 20].sort_values(
    ["min_year_ret", "mean_year_ret", "ppt"], ascending=False
).head(10)
print(by_min[show].round(3).to_string(index=False))

# Recommended: best score
if len(ok):
    best = ok.sort_values(["score", "min_year_ret", "ppt"], ascending=False).iloc[0]
    print("\n=== RECOMMENDED (best score) ===")
    print(best[show].to_string())
    # year detail
    ydet = by_year[
        (by_year.lookback == best.lookback)
        & (by_year.gate == best.gate)
        & np.isclose(by_year.thr, best.thr)
        & (by_year.sl_label == best.sl_label)
    ].sort_values("year")
    print(ydet[["year", "n", "sum_ret", "ppt", "wr"]].round(3).to_string(index=False))

    # also a ppt-focused robust pick
    if len(robust):
        bp = robust.iloc[0]
        print("\n=== PPT-FOCUSED ROBUST ===")
        print(bp[show].to_string())
        ydet2 = by_year[
            (by_year.lookback == bp.lookback)
            & (by_year.gate == bp.gate)
            & np.isclose(by_year.thr, bp.thr)
            & (by_year.sl_label == bp.sl_label)
        ].sort_values("year")
        print(ydet2[["year", "n", "sum_ret", "ppt", "wr"]].round(3).to_string(index=False))

# Baseline: no gate, EOD, thr ladder
print("\n=== Baseline ladder: lb=30 no_gate EOD ===")
base = sweep[
    (sweep.lookback == 30) & (sweep.gate == "no_gate") & (sweep.sl_label == "EOD")
].sort_values("thr")
print(
    base[
        [c for c in ["thr", "n", "ppt", "wr", "sum_ret", "mean_year_ret", "min_year_ret",
                     "ret_2022", "ret_2023", "ret_2024", "ret_2025", "ret_2026"] if c in base.columns]
    ]
    .round(3)
    .to_string(index=False)
)

ok.sort_values(["score"], ascending=False).head(40).to_csv(
    OUT / "top_anti_overfit.csv", index=False
)
print("\nWrote", OUT)
