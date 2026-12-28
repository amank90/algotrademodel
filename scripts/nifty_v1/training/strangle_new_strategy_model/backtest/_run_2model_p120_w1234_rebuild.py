"""2-model rebuild of the locked month_adaptive_5m_sl stack (no p90 anywhere).

Scored book: every 15m clock 09:45–13:15, wings 1–4 all kept (no min(p90,p120)
pre-pick), scored with entry y120 + path y_exit weekly OOT models only.
Path steps limited to the locked/API horizons 180/240/300/360.

Then the same locked rules as backtest_strangle_month_adaptive_5m_sl.ipynb:
  week lb60d thr (fit_thr_by_week) → clip(0.72+0.70*(raw-0.72), 0.75, 0.90),
  wings 1–4 prefer lower, sess/roll15 break block, sr_mins_15<=5,
  path 0.45, 5m SL −4.0, max 2/day, cooldown 15.

Writes only to OUT_DIR (new folder). Reads the 3-model book read-only for the
sanity re-run of ≈82.34.
"""
from __future__ import annotations

import gc
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
import _run_nb_week45_818 as R  # noqa: E402
from _explore_month_adaptive_wing0_local import _mtm_series_for_row  # noqa: E402
from _explore_walkforward_thr import build_path_exit_cache, fit_thr_by_week  # noqa: E402

T = B.T
REPO = B.find_repo_dir()
TRAIN_MONTHS = 6
WINGS = (1, 2, 3, 4)
PATH_HORIZONS = (180, 240, 300, 360)
THR_BASE, THR_SHRINK_A, THR_FLOOR, THR_HI = 0.72, 0.70, 0.75, 0.90
THR_LOOKBACK_DAYS = 60

NIFTY = REPO / "data" / "backtests" / "v1" / "nifty"
OLD_ENR = NIFTY / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend" / "scored_book_trend"
OLD_OUT = NIFTY / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
OUT_DIR = NIFTY / "strangle_fwd_path_2model_p120_w1234_rolling_6m_5m_sl"
FWD_COMBINE = REPO / "data" / "features" / "v1" / "nifty" / "combine_data_strangle_fwd_0945_1315_lean_5m"

# locked constants used inside R.simulate
R.THR_PATH, R.SL_5M, R.MAX_N, R.CD_MIN = 0.45, -4.0, 2, 15
R.WINGS_ALLOW = set(WINGS)
R.MAX_SR_MINS_15 = 5.0
R.BLOCK_SESS_BREAK = True
R.BLOCK_ROLL15_BREAK = True


class LazyMTM(dict):
    """5m MTM series computed on first use (only traded ids)."""

    def __init__(self, entries: pd.DataFrame, seed: dict | None = None):
        super().__init__(seed or {})
        self._rows = entries.drop_duplicates("trade_id").set_index("trade_id")

    def get(self, tid, default=None):
        tid = int(tid)
        if tid not in self:
            if tid not in self._rows.index:
                return default
            row = self._rows.loc[tid].copy()
            row["trade_id"] = tid
            self[tid] = _mtm_series_for_row(row)
        return dict.get(self, tid, default)


def _score_year(year: int, weeks: pd.DataFrame, e120_dir: Path, path_dir: Path, tid0: int):
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    cfg120 = T.cfg_entry_120m(REPO, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.15)
    cfgp = T.cfg_path_hold(REPO, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.2)
    fwd = T.load_combine_span(cfg120, start, end)
    fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.15)
    path = T.load_combine_span(cfgp, start, end)
    path = path.loc[pd.to_numeric(path["horizon_min"], errors="coerce").isin(PATH_HORIZONS)].copy()
    path["entry_datetime"] = pd.to_datetime(path["entry_datetime"])
    path["_exp"] = pd.to_datetime(path["ExpiryDate"]).dt.normalize()
    if "y_pos_exit" not in path.columns:
        path["y_pos_exit"] = 0

    clocks = set(B.default_entry_clocks_15m())
    fwd["Datetime"] = pd.to_datetime(fwd["Datetime"])
    fwd = fwd.loc[
        fwd["Datetime"].dt.strftime("%H:%M").isin(clocks)
        & pd.to_numeric(fwd["wing_k"], errors="coerce").isin(WINGS)
        & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
    ].copy()
    n_dup = int(fwd.duplicated(["Datetime", "wing_k"]).sum())
    fwd = fwd.drop_duplicates(["Datetime", "wing_k"], keep="first")

    ent_all, st_all = [], []
    tid = tid0
    for _, w in weeks.iterrows():
        mon = pd.Timestamp(w["monday"]).normalize()
        fri = mon + pd.Timedelta(days=4)
        tag = mon.strftime("%Y-%m-%d")
        try:
            m120, f120, thr120_v, _ = T._load_week_model(e120_dir, mon)
            mp, fp, thrp_v, _ = T._load_week_model(path_dir, mon)
        except FileNotFoundError:
            print(f"  skip {tag}: missing model", flush=True)
            continue
        sub = fwd.loc[(fwd["TradeDate"] >= mon) & (fwd["TradeDate"] <= fri)].copy()
        if sub.empty:
            continue
        cat = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        X, _ = T.xy(sub, f120, "y_pos_120m", cat)
        sub["p120"] = T.predict_proba(m120, X)
        sub = sub.sort_values(["Datetime", "wing_k"]).reset_index(drop=True)
        sub["trade_id"] = np.arange(tid + 1, tid + 1 + len(sub))
        tid = int(sub["trade_id"].max())
        e = pd.DataFrame(
            {
                "trade_id": sub["trade_id"].astype(int),
                "oot_monday": tag,
                "TradeDate": pd.to_datetime(sub["TradeDate"]).dt.normalize(),
                "entry_datetime": sub["Datetime"],
                "pe_strike": sub["pe_strike"].astype(float),
                "ce_strike": sub["ce_strike"].astype(float),
                "ExpiryDate": pd.to_datetime(sub["ExpiryDate"]).dt.normalize(),
                "wing_k": sub["wing_k"].astype(int),
                "p120": sub["p120"].astype(float),
                "return_120m_pct": pd.to_numeric(sub["return_120m_pct"], errors="coerce"),
                "val_thr120": float(thr120_v),
                "val_thr_path": float(thrp_v),
            }
        )
        e["year"] = e["TradeDate"].dt.year.astype(int)
        e["month"] = e["TradeDate"].dt.month.astype(int)
        e["entry_hm"] = e["entry_datetime"].dt.strftime("%H:%M")

        pw = path.loc[
            (path["entry_datetime"].dt.normalize() >= mon) & (path["entry_datetime"].dt.normalize() <= fri)
        ]
        keys = e[["trade_id", "entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"]].rename(
            columns={"ExpiryDate": "_exp"}
        )
        pw = pw.assign(pe_strike=pw["pe_strike"].astype(float), ce_strike=pw["ce_strike"].astype(float))
        steps = pw.merge(keys, on=["entry_datetime", "pe_strike", "ce_strike", "_exp"], how="inner")
        if len(steps):
            catp = [c for c in fp if c == "day_of_week" or c.endswith("__day_of_week")]
            Xp, _ = T.xy(steps, fp, "y_pos_exit", catp)
            steps = steps.assign(p_path=T.predict_proba(mp, Xp))
            steps = steps.sort_values(["trade_id", "pred_datetime", "horizon_min"])
            steps["step_i"] = steps.groupby("trade_id").cumcount()
            st_all.append(
                pd.DataFrame(
                    {
                        "trade_id": steps["trade_id"].astype(int),
                        "step_i": steps["step_i"].astype(int),
                        "pred_datetime": pd.to_datetime(steps["pred_datetime"]),
                        "exit_datetime": pd.to_datetime(steps["exit_datetime"]),
                        "horizon_min": steps["horizon_min"].astype(int),
                        "p_path": steps["p_path"].astype(float),
                        "return_to_pred_pct": pd.to_numeric(steps["return_to_pred_pct"], errors="coerce"),
                        "return_to_exit_pct": pd.to_numeric(steps["return_to_exit_pct"], errors="coerce"),
                    }
                )
            )
        ent_all.append(e)
        del m120, mp
    del fwd, path
    gc.collect()
    ents = pd.concat(ent_all, ignore_index=True) if ent_all else pd.DataFrame()
    sts = pd.concat(st_all, ignore_index=True) if st_all else pd.DataFrame()
    print(f"  year {year}: entries={len(ents)} steps={len(sts)} dup_clock_wing_dropped={n_dup}", flush=True)
    return ents, sts, tid


def _load_entry_trend(years) -> pd.DataFrame:
    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            fp = FWD_COMBINE / f"NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet"
            if not fp.exists():
                continue
            import pyarrow.parquet as pq

            names = set(pq.read_schema(fp).names)
            cols = ["Datetime"] + [c for c in B.ENTRY_TREND_COLS if c in names]
            frames.append(pd.read_parquet(fp, columns=cols).drop_duplicates("Datetime", keep="last"))
    out = pd.concat(frames, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    return out.drop_duplicates("Datetime", keep="last")


def build_book() -> tuple[pd.DataFrame, pd.DataFrame]:
    fe, fs = OUT_DIR / "scored_entries_trend.parquet", OUT_DIR / "scored_path_steps.parquet"
    if fe.exists() and fs.exists():
        print("Loading cached 2-model book", flush=True)
        return pd.read_parquet(fe), pd.read_parquet(fs)
    md = B.default_model_dirs(REPO, TRAIN_MONTHS)
    weeks = B.list_common_oot_weeks(md["entry120"], md["path"])
    print(f"OOT weeks {len(weeks)}: {weeks['oot_monday'].iloc[0]} .. {weeks['oot_monday'].iloc[-1]}", flush=True)
    ents, sts, tid = [], [], 0
    for y in sorted(weeks["monday"].dt.year.unique()):
        e, s, tid = _score_year(int(y), weeks.loc[weeks["monday"].dt.year == y], md["entry120"], md["path"], tid)
        ents.append(e)
        sts.append(s)
    entries = pd.concat(ents, ignore_index=True)
    steps = pd.concat(sts, ignore_index=True)
    trend = _load_entry_trend(sorted(entries["year"].unique()))
    entries = entries.merge(trend, left_on="entry_datetime", right_on="Datetime", how="left").drop(columns=["Datetime"])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries.to_parquet(fe, index=False)
    steps.to_parquet(fs, index=False)
    return entries, steps


def thr_for(entries: pd.DataFrame, pack: dict) -> pd.Series:
    fp = OUT_DIR / "thr_week_lb60d_a070_floor075.parquet"
    if fp.exists():
        t = pd.read_parquet(fp)
        s = entries["trade_id"].map(t.set_index("trade_id")["thr_applied"]).astype(float)
        s.index = entries.index
        return s
    path_exits = build_path_exit_cache(pack, thr_path=0.45)
    raw = fit_thr_by_week(entries, path_exits, lookback_days=THR_LOOKBACK_DAYS)
    applied = np.clip(THR_BASE + THR_SHRINK_A * (raw.to_numpy() - THR_BASE), THR_FLOOR, THR_HI)
    pd.DataFrame(
        {
            "trade_id": entries["trade_id"].to_numpy(),
            "oot_monday": entries["oot_monday"].to_numpy(),
            "thr_raw_week60": raw.to_numpy(),
            "thr_applied": applied,
        }
    ).to_parquet(fp, index=False)
    return pd.Series(applied, index=entries.index, dtype=float)


def summary(tr: pd.DataFrame) -> dict:
    if tr is None or tr.empty:
        return {"sum": 0.0, "n": 0, "n_sl": 0, "win": float("nan"), "mdd": float("nan")}
    r = pd.to_numeric(tr["return_pct"], errors="coerce")
    return {
        "sum": round(float(r.sum()), 2),
        "n": int(len(tr)),
        "n_sl": int((tr["exit_reason"] == "stop_loss_5m").sum()),
        "win": round(float((r > 0).mean()), 3),
        "mdd": round(R.mdd_pct(tr), 2),
    }


def run(entries, pack, thr, mtm, label: str) -> dict:
    ym = list(zip(entries["year"].astype(int), entries["month"].astype(int)))
    unseen = np.array([k in R.UNSEEN_YM for k in ym])
    tr_all = R.simulate(entries, pack, thr, mtm)
    tr_u = R.simulate(entries.loc[unseen], pack, thr.loc[unseen], mtm)
    sa, su = summary(tr_all), summary(tr_u)
    print(f"\n=== {label} === ALL={sa}  UNSEEN={su}", flush=True)
    print("yearly:", {k: round(v, 2) for k, v in R.year_sums(tr_all).items()}, flush=True)
    return {"all": sa, "unseen": su, "trades": tr_all}


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results = {}

    # A) sanity: old 3-model book + old thr + old MTM cache → expect ≈82.34
    old_e = pd.read_parquet(OLD_ENR / "scored_entries_trend.parquet")
    old_s = pd.read_parquet(OLD_ENR / "scored_path_steps_trend.parquet")
    old_pack = B._build_step_pack(old_s)
    t = pd.read_parquet(OLD_OUT / "thr_week_lb60d_a070_floor075.parquet")
    old_thr = old_e["trade_id"].map(t.set_index("trade_id")["thr_applied"]).astype(float)
    old_thr.index = old_e.index
    old_mtm = pickle.loads((OLD_OUT / "mtm_5m_cache_3model.pkl").read_bytes())
    results["A_old_3model_book"] = run(old_e, old_pack, old_thr, old_mtm, "A old 3-model book (expect ~82.34)")

    # B) 2-model book
    entries, steps = build_book()
    print(f"\n2-model book: entries={len(entries)} steps={len(steps)} "
          f"{entries['TradeDate'].min().date()}..{entries['TradeDate'].max().date()}", flush=True)
    print("trend coverage path_eff_1h:", round(float(entries["path_eff_1h"].notna().mean()), 4), flush=True)
    print("step horizons:", steps["horizon_min"].value_counts().sort_index().to_dict(), flush=True)
    pack = B._build_step_pack(steps)
    print("Fitting week60 thr on 2-model book (original fit_thr_by_week)...", flush=True)
    thr = thr_for(entries, pack)

    mtm_fp = OUT_DIR / "mtm_5m_cache_2model.pkl"
    seed = pickle.loads(mtm_fp.read_bytes()) if mtm_fp.exists() else {}
    mtm = LazyMTM(entries, seed)

    results["B_2model_full"] = run(entries, pack, thr, mtm, "B 2-model, full range incl May-Jun & Nov-Dec 2026")

    old_days = set(pd.to_datetime(old_e["TradeDate"]).dt.normalize())
    same = entries["TradeDate"].isin(old_days).to_numpy()
    results["C_2model_same_days"] = run(
        entries.loc[same], pack, thr.loc[same], mtm, "C 2-model, only days present in old book"
    )

    mtm_fp.write_bytes(pickle.dumps(dict(mtm), protocol=pickle.HIGHEST_PROTOCOL))

    # 2026 monthly view (old vs new full)
    def by_month(tr):
        if tr is None or tr.empty:
            return {}
        x = tr.loc[tr["year"] == 2026]
        return {int(m): round(float(v), 2) for m, v in x.groupby("month")["return_pct"].sum().items()}

    m_old = by_month(results["A_old_3model_book"]["trades"])
    m_new = by_month(results["B_2model_full"]["trades"])
    print("\n2026 monthly sum_ret  old_3model vs new_2model:")
    for m in range(1, 13):
        print(f"  {m:02d}: {m_old.get(m, float('nan')):>7}  {m_new.get(m, float('nan')):>7}")

    for k, v in results.items():
        v["trades"].to_csv(OUT_DIR / f"trades_{k}.csv", index=False)
    summ = {
        k: {
            "all": v["all"],
            "unseen": v["unseen"],
            "yearly": {str(y): round(s, 2) for y, s in R.year_sums(v["trades"]).items()},
        }
        for k, v in results.items()
    }
    summ["monthly_2026"] = {"old_3model": m_old, "new_2model": m_new}
    (OUT_DIR / "compare_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print("\nWrote", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
