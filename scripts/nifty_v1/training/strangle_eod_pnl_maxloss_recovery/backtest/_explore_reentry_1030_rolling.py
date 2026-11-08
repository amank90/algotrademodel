"""Offline re-entry exploration for pm_exit book using 1030-1330 rolling model.

Does NOT modify any notebook. Writes CSVs under
data/backtests/.../strangle_entry_recovery_rolling_trend_er_m_pm_exit/reentry_explore_1030/
"""
from __future__ import annotations

import gc
import json
import pickle
from datetime import time as dt_time
from pathlib import Path

import lightgbm as lgb  # noqa: F401
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve()
while True:
    if (REPO / "data" / "features").is_dir() and (REPO / "algotrademodel").is_dir():
        break
    if REPO.parent == REPO:
        raise FileNotFoundError("repo root not found")
    REPO = REPO.parent

NIFTY = REPO / "data" / "features" / "v1" / "nifty"
BT = REPO / "data" / "backtests" / "v1" / "nifty" / "strangle_entry_recovery_rolling_trend_er_m_pm_exit"
COMBINE = NIFTY / "combine_data_strangle_eod_explainable_1030_1330_lean_15m"
TARGET = NIFTY / "target_variable_strangle_pnl_eod_maxloss_0945_1400"
MODEL_DIR = REPO / "data" / "models" / "v1" / "nifty" / "strangle_eod_binary_lean_1030_1330_15m_rolling"
SPOT_PATH = REPO / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv"
OUT = BT / "reentry_explore_1030_1330"
OUT.mkdir(parents=True, exist_ok=True)

LOT_SIZE = 65
CAPITAL_BASE = 225000.0
PRED_COL = "pred_p_pos"
REENTRY_START = dt_time(10, 30)
REENTRY_END = dt_time(13, 30)  # inclusive signal bars through 13:30
JOIN_KEYS = ["Datetime", "pe_strike", "ce_strike", "ExpiryDate"]

catalog = json.loads((COMBINE / "SIGNAL_GROUPS.json").read_text(encoding="utf-8"))
FEATURE_COLS = list(
    dict.fromkeys([c for c in catalog["model_feature_cols"] if c != "is_nearest_expiry"])
)


def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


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
        X["day_of_week"] = codes.where(codes.isin([0, 1, 2, 3, 4, 5, 6]), other=-1).fillna(-1).astype(int)
    model = bundle["model"]
    n_iter = int(bundle.get("best_iteration") or 0) or int(getattr(model, "best_iteration", 0) or 0)
    return model.predict(X.to_numpy(dtype=float), num_iteration=n_iter or None)


def ret_to_pts(ret: float) -> float:
    return float(ret) * float(CAPITAL_BASE) / (float(LOT_SIZE) * 100.0)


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
    print(f"Trend maps: {len(days)} spot days, R5 ready for {sum(np.isfinite(v) for v in r_map.values())}")
    return paths, r_map, yday


TREND_PATHS, TREND_R5, TREND_YDAY = _load_trend_maps()
TREND_ANCHOR_MIN = 9 * 60 + 15


def trend_at(day, signal_time) -> tuple[float, float]:
    day = pd.Timestamp(day).normalize()
    packed = TREND_PATHS.get(day)
    sig_min = int(signal_time.hour) * 60 + int(signal_time.minute)
    if packed is None:
        return float("nan"), float("nan")
    mins, closes = packed
    mask = (mins >= TREND_ANCHOR_MIN) & (mins <= sig_min)
    sub_m, sub_c = mins[mask], closes[mask]
    if len(sub_c) < 2 or int(sub_m[0]) != TREND_ANCHOR_MIN or int(sub_m[-1]) != sig_min:
        return float("nan"), float("nan")
    path = float(np.sum(np.abs(np.diff(sub_c))))
    net = float(abs(sub_c[-1] - sub_c[0]))
    er = net / path if path > 1e-12 else float("nan")
    c_y = TREND_YDAY.get(day)
    r5 = TREND_R5.get(day, float("nan"))
    if c_y is None or not np.isfinite(r5) or c_y == 0 or r5 <= 0:
        return er, float("nan")
    m = abs(float(sub_c[-1]) - float(c_y)) / (float(c_y) * float(r5))
    return er, m


def load_joined_quarter(year: int, quarter: int) -> pd.DataFrame | None:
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
    keep_t = JOIN_KEYS + ["eod_return_pct"]
    tgt = tgt[keep_t].drop_duplicates(JOIN_KEYS, keep="last")
    if "eod_return_pct" in feat.columns:
        feat = feat.drop(columns=["eod_return_pct"])
    m = feat.merge(tgt, on=JOIN_KEYS, how="inner")
    if "is_nearest_expiry" in m.columns:
        m = m.loc[m["is_nearest_expiry"].fillna(0).astype(int) == 1].copy()
    m = m.dropna(subset=["eod_return_pct"])
    m["TradeDate"] = m["Datetime"].dt.normalize()
    print(f"  {year} Q{quarter}: {len(m):,}")
    del feat, tgt
    gc.collect()
    return m


def summarize_returns(r: pd.Series) -> dict:
    r = pd.to_numeric(r, errors="coerce").dropna()
    pts = r.map(ret_to_pts)
    return {
        "n": int(len(r)),
        "sum_ret": float(r.sum()) if len(r) else 0.0,
        "mean_pts": float(pts.mean()) if len(r) else float("nan"),
        "winrate": float((r > 0).mean()) if len(r) else float("nan"),
    }


def passes_trend_gate(er, m, er_min, m_min, m_skip) -> bool:
    """Return True if re-entry is ALLOWED."""
    if er_min is not None and m_min is not None:
        if np.isfinite(er) and np.isfinite(m) and er >= er_min and m >= m_min:
            return False
    if m_skip is not None and np.isfinite(m) and m >= m_skip:
        return False
    return True


def pick_hit(g: pd.DataFrame, thr: float, policy: str, er_min, m_min, m_skip):
    g = g.sort_values("signal_dt")
    ok = g.loc[g["pred"] >= thr].copy()
    if ok.empty:
        return None
    # trend filter
    keep = [
        passes_trend_gate(r.path_eff, r.move_vs_r5, er_min, m_min, m_skip)
        for r in ok.itertuples()
    ]
    ok = ok.loc[keep]
    if ok.empty:
        return None
    if policy == "first_hit":
        return ok.iloc[0]
    # best_in_window
    return ok.loc[ok["pred"].idxmax()]


def main() -> None:
    trades = pd.read_csv(BT / "trades_all.csv")
    taken = trades[trades["return_pct"].notna()].copy()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"]).dt.normalize()
    taken["exit_dt"] = pd.to_datetime(taken["exit_datetime"])
    taken["exit_t"] = taken["exit_dt"].dt.time
    taken["oot_monday"] = taken["oot_monday"].astype(str)
    taken["ExpiryDate"] = pd.to_datetime(taken["ExpiryDate"]).dt.normalize()
    taken["wing_k"] = pd.to_numeric(taken["wing_k"], errors="coerce")

    base = summarize_returns(taken["return_pct"])
    taken["year"] = taken["TradeDate"].dt.year
    base_years = {int(y): float(g["return_pct"].sum()) for y, g in taken.groupby("year")}
    print("BASE", base, "years", base_years)

    early = taken[taken["exit_reason"].isin(["stop_loss", "stop_pred", "trend_exit"])].copy()
    elig = early[early["exit_t"] < REENTRY_END].copy()
    print(
        f"Eligible early exits before 13:00: {len(elig)} "
        f"(trend_exit eligible={int((elig.exit_reason == 'trend_exit').sum())})"
    )
    print(elig["exit_reason"].value_counts().to_string())

    qset = sorted({year_quarter(d) for d in elig["TradeDate"]})
    frames = []
    for y, q in qset:
        part = load_joined_quarter(y, q)
        if part is not None:
            frames.append(part)
    feat_all = pd.concat(frames, ignore_index=True)
    feat_all = feat_all.loc[feat_all["TradeDate"].isin(set(elig["TradeDate"]))].copy()
    print(f"Feature rows on eligible days: {len(feat_all):,}")

    scored_parts = []
    for oot, day_list in elig.groupby("oot_monday")["TradeDate"].apply(lambda s: sorted(set(s))).items():
        week_dir = MODEL_DIR / str(oot)
        if not (week_dir / "lgbm_binary_pos.pkl").exists():
            print(f"  missing model week {oot}")
            continue
        bundle = load_bundle(week_dir)
        sub = feat_all.loc[feat_all["TradeDate"].isin(day_list)].copy()
        if sub.empty:
            continue
        sub[PRED_COL] = predict_proba(bundle, sub)
        scored_parts.append(sub)
        print(f"  scored {oot}: days={len(day_list)} rows={len(sub):,}")
    scored = pd.concat(scored_parts, ignore_index=True)
    del feat_all, frames, scored_parts
    gc.collect()

    by_day = {d: g for d, g in scored.groupby("TradeDate")}
    cand_rows = []
    n_empty = 0
    for _, tr in elig.iterrows():
        day = pd.Timestamp(tr["TradeDate"]).normalize()
        day_df = by_day.get(day)
        if day_df is None or day_df.empty:
            n_empty += 1
            continue
        exit_dt = pd.Timestamp(tr["exit_dt"])
        min_signal = max(pd.Timestamp.combine(day.date(), REENTRY_START), exit_dt)
        max_signal = pd.Timestamp.combine(day.date(), REENTRY_END)
        win = day_df.loc[(day_df["Datetime"] >= min_signal) & (day_df["Datetime"] <= max_signal)]
        if win.empty:
            n_empty += 1
            continue

        # same wing_k + expiry (strikes can drift with spot)
        wk = tr["wing_k"]
        exp0 = pd.Timestamp(tr["ExpiryDate"]).normalize()
        if pd.notna(wk) and "wing_k" in win.columns:
            same = win.loc[
                (pd.to_numeric(win["wing_k"], errors="coerce") == float(wk))
                & (win["ExpiryDate"] == exp0)
            ].sort_values("Datetime")
            for _, row in same.iterrows():
                er, m = trend_at(day, row["Datetime"].time())
                cand_rows.append(
                    {
                        "TradeDate": day,
                        "oot_monday": tr["oot_monday"],
                        "exit_reason": tr["exit_reason"],
                        "exit_dt": exit_dt,
                        "first_return_pct": float(tr["return_pct"]),
                        "mode": "same_wing",
                        "signal_dt": row["Datetime"],
                        "wing_k": float(row["wing_k"]),
                        "pred": float(row[PRED_COL]),
                        "eod_return_pct": float(row["eod_return_pct"]),
                        "path_eff": er,
                        "move_vs_r5": m,
                    }
                )

        for sig_dt, g in win.groupby("Datetime", sort=True):
            best = g.loc[g[PRED_COL].idxmax()]
            er, m = trend_at(day, pd.Timestamp(sig_dt).time())
            cand_rows.append(
                {
                    "TradeDate": day,
                    "oot_monday": tr["oot_monday"],
                    "exit_reason": tr["exit_reason"],
                    "exit_dt": exit_dt,
                    "first_return_pct": float(tr["return_pct"]),
                    "mode": "best_wing",
                    "signal_dt": sig_dt,
                    "wing_k": float(best["wing_k"]) if pd.notna(best.get("wing_k", np.nan)) else np.nan,
                    "pred": float(best[PRED_COL]),
                    "eod_return_pct": float(best["eod_return_pct"]),
                    "path_eff": er,
                    "move_vs_r5": m,
                }
            )

    cands = pd.DataFrame(cand_rows)
    cands.to_csv(OUT / "reentry_candidates_raw.csv", index=False)
    print(
        f"Candidate rows: {len(cands):,} | days={cands['TradeDate'].nunique()} | "
        f"empty/missing window={n_empty}"
    )
    print(cands.groupby(["mode", "exit_reason"]).size().to_string())

    thr_grid = [round(x, 2) for x in np.arange(0.40, 0.86, 0.02)]
    universes = {
        "hard_stop": {"stop_loss"},
        "recovery": {"stop_pred"},
        "both_hs_rec": {"stop_loss", "stop_pred"},
        "all_early": {"stop_loss", "stop_pred", "trend_exit"},
    }
    modes = ["same_wing", "best_wing"]
    policies = ["first_hit", "best_in_window"]
    trend_gates = [
        ("no_trend_gate", None, None, None),
        ("gate_er40_m50", 0.40, 0.50, None),
        ("gate_er40_m50_msk75", 0.40, 0.50, 0.75),
        ("gate_m_skip75", None, None, 0.75),
        ("gate_m_skip100", None, None, 1.00),
    ]

    baseline_map = taken.set_index("TradeDate")["return_pct"].to_dict()
    sweep_rows = []

    for uni_name, reasons in universes.items():
        for mode in modes:
            pool = cands.loc[(cands["mode"] == mode) & (cands["exit_reason"].isin(reasons))]
            if pool.empty:
                continue
            days_u = sorted(pool["TradeDate"].unique())
            for policy in policies:
                for gate_name, er_min, m_min, m_skip in trend_gates:
                    for thr in thr_grid:
                        hits = []
                        for day in days_u:
                            g = pool.loc[pool["TradeDate"] == day]
                            hit = pick_hit(g, thr, policy, er_min, m_min, m_skip)
                            if hit is not None:
                                hits.append(hit)
                        if not hits:
                            continue
                        hit_df = pd.DataFrame(hits)
                        re_rets = hit_df["eod_return_pct"].astype(float)
                        re_s = summarize_returns(re_rets)

                        # Book A: additive extra trades (n grows)
                        book_add = pd.concat(
                            [taken["return_pct"].astype(float), re_rets], ignore_index=True
                        )
                        add_s = summarize_returns(book_add)
                        hit_df = hit_df.copy()
                        hit_df["year"] = pd.to_datetime(hit_df["TradeDate"]).dt.year
                        re_2026 = float(hit_df.loc[hit_df["year"] == 2026, "eod_return_pct"].sum())
                        y2026_add = base_years.get(2026, 0.0) + re_2026

                        # Book B: merge into same day (n stays; day ret = first + reentry)
                        day_rets = taken[["TradeDate", "return_pct", "year"]].copy()
                        boost = hit_df.set_index("TradeDate")["eod_return_pct"]
                        day_rets["ret_merged"] = day_rets["return_pct"] + day_rets["TradeDate"].map(
                            boost
                        ).fillna(0.0)
                        merge_s = summarize_returns(day_rets["ret_merged"])
                        y2026_merge = float(
                            day_rets.loc[day_rets["year"] == 2026, "ret_merged"].sum()
                        )

                        sweep_rows.append(
                            {
                                "universe": uni_name,
                                "mode": mode,
                                "policy": policy,
                                "trend_gate": gate_name,
                                "thr": thr,
                                "n_reentry": int(len(hit_df)),
                                "n_eligible_days": int(len(days_u)),
                                # additive
                                "add_n": add_s["n"],
                                "add_sum_ret": add_s["sum_ret"],
                                "add_mean_pts": add_s["mean_pts"],
                                "add_ret_2026": y2026_add,
                                "add_score": add_s["sum_ret"] + y2026_add,
                                "add_delta_sum": add_s["sum_ret"] - base["sum_ret"],
                                "add_delta_2026": y2026_add - base_years.get(2026, 0.0),
                                # merged day
                                "merge_n": merge_s["n"],
                                "merge_sum_ret": merge_s["sum_ret"],
                                "merge_mean_pts": merge_s["mean_pts"],
                                "merge_ret_2026": y2026_merge,
                                "merge_score": merge_s["sum_ret"] + y2026_merge,
                                "merge_delta_sum": merge_s["sum_ret"] - base["sum_ret"],
                                "merge_delta_2026": y2026_merge - base_years.get(2026, 0.0),
                                # reentry sleeve
                                "re_sum_ret": re_s["sum_ret"],
                                "re_mean_pts": re_s["mean_pts"],
                                "re_winrate": re_s["winrate"],
                            }
                        )

    sweep = pd.DataFrame(sweep_rows)
    sweep.to_csv(OUT / "reentry_threshold_sweep.csv", index=False)

    def dump_top(df: pd.DataFrame, path: Path, cols: list[str], n: int = 20) -> None:
        df.head(n)[cols].to_csv(path, index=False)

    # PPT band on additive book
    band_add = sweep[(sweep["add_mean_pts"] >= 5.5) & (sweep["add_mean_pts"] <= 6.0)].sort_values(
        ["add_score", "add_sum_ret"], ascending=False
    )
    band_add.to_csv(OUT / "band_add_ppt_5p5_6.csv", index=False)

    band_merge = sweep[
        (sweep["merge_mean_pts"] >= 5.5) & (sweep["merge_mean_pts"] <= 6.0)
    ].sort_values(["merge_score", "merge_sum_ret"], ascending=False)
    band_merge.to_csv(OUT / "band_merge_ppt_5p5_6.csv", index=False)

    band_re = sweep[(sweep["re_mean_pts"] >= 5.5) & (sweep["re_mean_pts"] <= 6.0)].sort_values(
        ["add_score", "re_sum_ret"], ascending=False
    )
    band_re.to_csv(OUT / "band_reentry_sleeve_ppt_5p5_6.csv", index=False)

    # Best lifts
    top_add = sweep[sweep["add_delta_sum"] > 0].sort_values(
        ["add_score", "add_sum_ret"], ascending=False
    )
    top_add.head(40).to_csv(OUT / "top_additive_by_score.csv", index=False)
    top_merge = sweep[sweep["merge_delta_sum"] > 0].sort_values(
        ["merge_score", "merge_sum_ret"], ascending=False
    )
    top_merge.head(40).to_csv(OUT / "top_merged_by_score.csv", index=False)

    # Universe comparison at best_wing / best_in_window / no gate
    print("\n=== BASELINE ===")
    print(base, "ret_2026", base_years.get(2026))
    print(f"Sweep configs: {len(sweep)}")
    print(
        f"In PPT 5.5-6: additive={len(band_add)} merged={len(band_merge)} reentry_sleeve={len(band_re)}"
    )

    show = [
        "universe",
        "mode",
        "policy",
        "trend_gate",
        "thr",
        "n_reentry",
        "add_mean_pts",
        "add_sum_ret",
        "add_ret_2026",
        "add_score",
        "add_delta_sum",
        "add_delta_2026",
        "merge_mean_pts",
        "merge_sum_ret",
        "merge_ret_2026",
        "re_mean_pts",
        "re_winrate",
    ]

    print("\n=== TOP 12 additive by score (sum+2026) ===")
    print(top_add[show].head(12).to_string(index=False))

    print("\n=== TOP 12 merged-day by score ===")
    print(top_merge[show].head(12).to_string(index=False))

    if len(band_merge):
        print("\n=== TOP merged in PPT 5.5-6 ===")
        print(band_merge[show].head(12).to_string(index=False))
    if len(band_add):
        print("\n=== TOP additive in PPT 5.5-6 ===")
        print(band_add[show].head(12).to_string(index=False))
    if len(band_re):
        print("\n=== TOP with reentry-sleeve PPT 5.5-6 (by add score) ===")
        print(band_re[show].head(12).to_string(index=False))

    # Per universe best (best_wing, best_in_window, no_trend_gate)
    print("\n=== Best thr per universe (best_wing, best_in_window, no_trend_gate) ===")
    sub = sweep[
        (sweep["mode"] == "best_wing")
        & (sweep["policy"] == "best_in_window")
        & (sweep["trend_gate"] == "no_trend_gate")
    ]
    if len(sub):
        idx = sub.groupby("universe")["add_score"].idxmax()
        print(sub.loc[idx].sort_values("add_score", ascending=False)[show].to_string(index=False))

    print("\n=== Best thr per universe (same_wing, best_in_window, no_trend_gate) ===")
    sub = sweep[
        (sweep["mode"] == "same_wing")
        & (sweep["policy"] == "best_in_window")
        & (sweep["trend_gate"] == "no_trend_gate")
    ]
    if len(sub):
        idx = sub.groupby("universe")["add_score"].idxmax()
        print(sub.loc[idx].sort_values("add_score", ascending=False)[show].to_string(index=False))

    # Hard stop vs recovery vs both at thr that max merge_score with merge_pts in 5.5-6 or nearest
    print("\n=== Hard-stop vs recovery vs both (same_wing, first_hit, no gate): thr sweep summary ===")
    for uni in ["hard_stop", "recovery", "both_hs_rec"]:
        s = sweep[
            (sweep["universe"] == uni)
            & (sweep["mode"] == "same_wing")
            & (sweep["policy"] == "first_hit")
            & (sweep["trend_gate"] == "no_trend_gate")
        ].sort_values("merge_score", ascending=False)
        if len(s):
            print(uni, "best merge:")
            print(s[show].head(3).to_string(index=False))

    print("\nWrote", OUT)


if __name__ == "__main__":
    main()
