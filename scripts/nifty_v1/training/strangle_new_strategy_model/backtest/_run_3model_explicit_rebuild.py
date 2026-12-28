"""Explicit 3-model strangle stack: p90 + p120 + path, current models, clean path data.

Book: every 15m clock 09:45–13:15, all wings 0–10 scored with entry y90 + y120;
path steps (180/240/300/360) scored for wings 1–4 only.

Rules (all share the locked exit/risk stack: wings 1–4 prefer lower, sess/roll15
block, sr_mins_15<=5, path 0.45, 5m SL −4.0, max 2/day, cd 15, week lb60d thr
fit_thr_by_week → clip(0.72+0.70*(raw-0.72), 0.75, 0.90)):

  A_prepick   per clock keep the wing with max min(p90,p120) over wings 0–10;
              trade only if that wing is 1–4 and p120 >= thr.
  B_min       wings 1–4, min(p90,p120) >= thr (thr fit on min score).
  C_p90floor  wings 1–4, p90 >= FLOOR and p120 >= thr; FLOOR chosen on TUNE
              months only.

Writes only to OUT_DIR.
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
TRADE_WINGS = (1, 2, 3, 4)
PATH_HORIZONS = (180, 240, 300, 360)
THR_BASE, THR_SHRINK_A, THR_FLOOR, THR_HI = 0.72, 0.70, 0.75, 0.90
THR_LOOKBACK_DAYS = 60
P90_FLOOR_GRID = (0.50, 0.55, 0.60, 0.65)

NIFTY = REPO / "data" / "backtests" / "v1" / "nifty"
OLD_ENR = NIFTY / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend" / "scored_book_trend"
OLD_OUT = NIFTY / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
TWO_OUT = NIFTY / "strangle_fwd_path_2model_p120_w1234_rolling_6m_5m_sl"
OUT_DIR = NIFTY / "strangle_fwd_path_3model_explicit_rolling_6m_5m_sl"
FWD_COMBINE = REPO / "data" / "features" / "v1" / "nifty" / "combine_data_strangle_fwd_0945_1315_lean_5m"

R.THR_PATH, R.SL_5M, R.MAX_N, R.CD_MIN = 0.45, -4.0, 2, 15
R.WINGS_ALLOW = set(TRADE_WINGS)
R.MAX_SR_MINS_15 = 5.0
R.BLOCK_SESS_BREAK = True
R.BLOCK_ROLL15_BREAK = True

KEY_COLS = ["entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"]


def _ckey(row) -> tuple:
    return (
        pd.Timestamp(row["entry_datetime"]),
        float(row["pe_strike"]),
        float(row["ce_strike"]),
        pd.Timestamp(row["ExpiryDate"]).normalize(),
    )


class ContractMTM(dict):
    """trade_id → 5m MTM series; cached by contract (entry clock + strikes + expiry)."""

    def __init__(self, entries: pd.DataFrame, by_contract: dict):
        super().__init__()
        self._rows = entries.drop_duplicates("trade_id").set_index("trade_id")
        self.by_contract = by_contract

    def get(self, tid, default=None):
        tid = int(tid)
        if tid in self:
            return dict.get(self, tid)
        if tid not in self._rows.index:
            return default
        row = self._rows.loc[tid].copy()
        k = _ckey(row)
        if k not in self.by_contract:
            self.by_contract[k] = _mtm_series_for_row(row)
        self[tid] = self.by_contract[k]
        return self[tid]


def _seed_contract_cache() -> dict:
    fp = OUT_DIR / "mtm_5m_by_contract.pkl"
    if fp.exists():
        return pickle.loads(fp.read_bytes())
    out: dict = {}
    for ent_fp, mtm_fp in (
        (OLD_ENR / "scored_entries_trend.parquet", OLD_OUT / "mtm_5m_cache_3model.pkl"),
        (TWO_OUT / "scored_entries_trend.parquet", TWO_OUT / "mtm_5m_cache_2model.pkl"),
    ):
        if not (ent_fp.exists() and mtm_fp.exists()):
            continue
        e = pd.read_parquet(ent_fp, columns=["trade_id", *KEY_COLS]).set_index("trade_id")
        m = pickle.loads(mtm_fp.read_bytes())
        for tid, ser in m.items():
            if int(tid) in e.index:
                out[_ckey(e.loc[int(tid)])] = ser
    print("seeded MTM contracts:", len(out), flush=True)
    return out


def _score_year(year: int, weeks: pd.DataFrame, md: dict, tid0: int):
    start, end = pd.Timestamp(f"{year}-01-01"), pd.Timestamp(f"{year}-12-31")
    cfg90 = T.cfg_entry_90m(REPO, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.1)
    cfgp = T.cfg_path_hold(REPO, train_months=TRAIN_MONTHS, nearest_only=True, pos_threshold=0.2)
    fwd = T.load_combine_span(cfg90, start, end)
    fwd = T.apply_pos_label(fwd, "y_pos_90m", "return_90m_pct", 0.1)
    fwd = T.apply_pos_label(fwd, "y_pos_120m", "return_120m_pct", 0.15)
    path = T.load_combine_span(cfgp, start, end)
    path = path.loc[pd.to_numeric(path["horizon_min"], errors="coerce").isin(PATH_HORIZONS)].copy()
    path["entry_datetime"] = pd.to_datetime(path["entry_datetime"])
    path["_exp"] = pd.to_datetime(path["ExpiryDate"]).dt.normalize()
    path["pe_strike"] = path["pe_strike"].astype(float)
    path["ce_strike"] = path["ce_strike"].astype(float)
    if "y_pos_exit" not in path.columns:
        path["y_pos_exit"] = 0

    clocks = set(B.default_entry_clocks_15m())
    fwd["Datetime"] = pd.to_datetime(fwd["Datetime"])
    fwd = fwd.loc[
        fwd["Datetime"].dt.strftime("%H:%M").isin(clocks)
        & pd.to_numeric(fwd["y_pos_90m"], errors="coerce").notna()
        & pd.to_numeric(fwd["y_pos_120m"], errors="coerce").notna()
    ].drop_duplicates(["Datetime", "wing_k"], keep="first")

    ent_all, st_all = [], []
    tid = tid0
    for _, w in weeks.iterrows():
        mon = pd.Timestamp(w["monday"]).normalize()
        fri = mon + pd.Timedelta(days=4)
        tag = mon.strftime("%Y-%m-%d")
        try:
            m90, f90, thr90_v, _ = T._load_week_model(md["entry90"], mon)
            m120, f120, thr120_v, _ = T._load_week_model(md["entry120"], mon)
            mp, fp, thrp_v, _ = T._load_week_model(md["path"], mon)
        except FileNotFoundError:
            print(f"  skip {tag}: missing model", flush=True)
            continue
        sub = fwd.loc[(fwd["TradeDate"] >= mon) & (fwd["TradeDate"] <= fri)].copy()
        if sub.empty:
            continue
        cat90 = [c for c in f90 if c == "day_of_week" or c.endswith("__day_of_week")]
        cat120 = [c for c in f120 if c == "day_of_week" or c.endswith("__day_of_week")]
        X90, _ = T.xy(sub, f90, "y_pos_90m", cat90)
        X120, _ = T.xy(sub, f120, "y_pos_120m", cat120)
        sub["p90"] = T.predict_proba(m90, X90)
        sub["p120"] = T.predict_proba(m120, X120)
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
                "p90": sub["p90"].astype(float),
                "p120": sub["p120"].astype(float),
                "return_120m_pct": pd.to_numeric(sub["return_120m_pct"], errors="coerce"),
                "val_thr90": float(thr90_v),
                "val_thr120": float(thr120_v),
                "val_thr_path": float(thrp_v),
            }
        )
        e["score_min"] = np.minimum(e["p90"], e["p120"])
        e["year"] = e["TradeDate"].dt.year.astype(int)
        e["month"] = e["TradeDate"].dt.month.astype(int)
        e["entry_hm"] = e["entry_datetime"].dt.strftime("%H:%M")

        pw = path.loc[
            (path["entry_datetime"].dt.normalize() >= mon) & (path["entry_datetime"].dt.normalize() <= fri)
        ]
        keys = e.loc[e["wing_k"].isin(TRADE_WINGS), ["trade_id", *KEY_COLS]].rename(columns={"ExpiryDate": "_exp"})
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
        del m90, m120, mp
    del fwd, path
    gc.collect()
    ents = pd.concat(ent_all, ignore_index=True) if ent_all else pd.DataFrame()
    sts = pd.concat(st_all, ignore_index=True) if st_all else pd.DataFrame()
    print(f"  year {year}: entries={len(ents)} steps={len(sts)}", flush=True)
    return ents, sts, tid


def _load_entry_trend(years) -> pd.DataFrame:
    import pyarrow.parquet as pq

    frames = []
    for y in years:
        for q in (1, 2, 3, 4):
            fp = FWD_COMBINE / f"NIFTY_COMBINED_STRANGLE_FWD_0945_1315_{y}_Q{q}_5m.parquet"
            if not fp.exists():
                continue
            names = set(pq.read_schema(fp).names)
            cols = ["Datetime"] + [c for c in B.ENTRY_TREND_COLS if c in names]
            frames.append(pd.read_parquet(fp, columns=cols).drop_duplicates("Datetime", keep="last"))
    out = pd.concat(frames, ignore_index=True)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    return out.drop_duplicates("Datetime", keep="last")


def build_book() -> tuple[pd.DataFrame, pd.DataFrame]:
    fe, fs = OUT_DIR / "scored_entries_all_wings.parquet", OUT_DIR / "scored_path_steps_w1234.parquet"
    if fe.exists() and fs.exists():
        print("Loading cached 3-model book", flush=True)
        return pd.read_parquet(fe), pd.read_parquet(fs)
    md = B.default_model_dirs(REPO, TRAIN_MONTHS)
    weeks = B.list_common_oot_weeks(md["entry90"], md["entry120"], md["path"])
    print(f"OOT weeks {len(weeks)}: {weeks['oot_monday'].iloc[0]} .. {weeks['oot_monday'].iloc[-1]}", flush=True)
    ents, sts, tid = [], [], 0
    for y in sorted(weeks["monday"].dt.year.unique()):
        e, s, tid = _score_year(int(y), weeks.loc[weeks["monday"].dt.year == y], md, tid)
        ents.append(e)
        sts.append(s)
    entries = pd.concat(ents, ignore_index=True)
    steps = pd.concat(sts, ignore_index=True)
    trend = _load_entry_trend(sorted(entries["year"].unique()))
    entries = entries.merge(trend, left_on="entry_datetime", right_on="Datetime", how="left").drop(columns=["Datetime"])
    entries.to_parquet(fe, index=False)
    steps.to_parquet(fs, index=False)
    return entries, steps


def fit_thr(cands: pd.DataFrame, path_exits: dict, tag: str) -> pd.Series:
    """Leak-safe week lb60d thr on the rule's own candidate set (p120 column = rule score)."""
    fp = OUT_DIR / f"thr_{tag}.parquet"
    if fp.exists():
        t = pd.read_parquet(fp).set_index("trade_id")["thr_applied"]
        s = cands["trade_id"].map(t).astype(float)
        s.index = cands.index
        return s
    print(f"  fitting week60 thr for {tag} on {len(cands)} candidates ...", flush=True)
    raw = fit_thr_by_week(cands, path_exits, lookback_days=THR_LOOKBACK_DAYS)
    applied = np.clip(THR_BASE + THR_SHRINK_A * (raw.to_numpy() - THR_BASE), THR_FLOOR, THR_HI)
    pd.DataFrame(
        {"trade_id": cands["trade_id"].to_numpy(), "oot_monday": cands["oot_monday"].to_numpy(),
         "thr_raw_week60": raw.to_numpy(), "thr_applied": applied}
    ).to_parquet(fp, index=False)
    return pd.Series(applied, index=cands.index, dtype=float)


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


def evaluate(cands: pd.DataFrame, pack: dict, thr: pd.Series, mtm, label: str, old_days: set) -> dict:
    ym = list(zip(cands["year"].astype(int), cands["month"].astype(int)))
    unseen = np.array([k in R.UNSEEN_YM for k in ym])
    same = cands["TradeDate"].isin(old_days).to_numpy()
    tr_all = R.simulate(cands, pack, thr, mtm)
    tr_u = R.simulate(cands.loc[unseen], pack, thr.loc[unseen], mtm)
    tr_t = R.simulate(cands.loc[~unseen], pack, thr.loc[~unseen], mtm)
    tr_same = R.simulate(cands.loc[same], pack, thr.loc[same], mtm)
    out = {
        "all": summary(tr_all),
        "tune": summary(tr_t),
        "unseen": summary(tr_u),
        "same_days_as_old": summary(tr_same),
        "yearly": {str(k): round(v, 2) for k, v in R.year_sums(tr_all).items()},
    }
    print(f"\n=== {label} ===", flush=True)
    for k in ("all", "tune", "unseen", "same_days_as_old"):
        print(f"  {k:17s} {out[k]}", flush=True)
    print("  yearly", out["yearly"], flush=True)
    tr_all.to_csv(OUT_DIR / f"trades_{label}.csv", index=False)
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    entries, steps = build_book()
    print(f"book entries={len(entries)} steps={len(steps)} "
          f"{entries['TradeDate'].min().date()}..{entries['TradeDate'].max().date()} "
          f"trend_cov={entries['path_eff_1h'].notna().mean():.4f}", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = build_path_exit_cache(pack, thr_path=0.45)
    mtm_cache = _seed_contract_cache()
    old_days = set(pd.to_datetime(pd.read_parquet(OLD_ENR / "scored_entries_trend.parquet",
                                                  columns=["TradeDate"])["TradeDate"]).dt.normalize())
    res: dict = {}

    # A) explicit pre-pick over wings 0–10 by min(p90, p120)
    a = entries.sort_values(["entry_datetime", "score_min"], ascending=[True, False])
    a = a.drop_duplicates("entry_datetime", keep="first").sort_index().copy()
    thr_a = fit_thr(a, path_exits, "A_prepick")
    res["A_prepick"] = evaluate(a, pack, thr_a, ContractMTM(entries, mtm_cache), "A_prepick", old_days)

    w14 = entries.loc[entries["wing_k"].isin(TRADE_WINGS)].copy()

    # B) wings 1–4, min(p90, p120) >= thr
    b = w14.copy()
    b["p120_model"] = b["p120"]
    b["p120"] = b["score_min"]
    thr_b = fit_thr(b, path_exits, "B_min")
    res["B_min"] = evaluate(b, pack, thr_b, ContractMTM(entries, mtm_cache), "B_min", old_days)

    # C) wings 1–4, p90 >= floor (floor picked on TUNE only), p120 >= thr
    best = None
    for fl in P90_FLOOR_GRID:
        c = w14.loc[w14["p90"] >= fl].copy()
        thr_c = fit_thr(c, path_exits, f"C_p90floor_{fl:.2f}")
        tag = f"C_p90floor_{fl:.2f}"
        res[tag] = evaluate(c, pack, thr_c, ContractMTM(entries, mtm_cache), tag, old_days)
        if best is None or res[tag]["tune"]["sum"] > res[best]["tune"]["sum"]:
            best = tag
    res["C_best_by_tune"] = best
    print("\nC floor chosen on TUNE:", best, flush=True)

    (OUT_DIR / "mtm_5m_by_contract.pkl").write_bytes(pickle.dumps(mtm_cache, protocol=pickle.HIGHEST_PROTOCOL))
    (OUT_DIR / "compare_summary.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print("\nReference old locked (mistaken pre-pick, old models): ALL 82.34 unseen 21.97 n 324 SL 6")
    print("Wrote", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()
