"""Execute locked week60 a=0.70 stack (ALL≈82.34) and write best_params / trades."""
from __future__ import annotations

import json
import pickle
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _run_nb_week45_818 import (  # noqa: E402
    BLOCK_ROLL15_BREAK,
    BLOCK_SESS_BREAK,
    CD_MIN,
    ENR_DIR,
    LOT,
    MAX_N,
    MAX_SR_MINS_15,
    MTM_CACHE,
    OUT_DIR,
    PREFER_LOWER_WING,
    SL_5M,
    THR_PATH,
    UNSEEN_YM,
    WINGS_ALLOW,
    mdd_pct,
    ppt_from_sum_n,
    simulate,
    trade_rate,
    unseen_months_by_year,
    year_sums,
    yearly_table,
)

THR_BASE, THR_SHRINK_A, THR_FLOOR, THR_HI = 0.72, 0.70, 0.75, 0.90
THR_LOOKBACK_DAYS = 60
THR_RAW = OUT_DIR / "thr_raw_week_lb60d.parquet"
THR_APPLIED = OUT_DIR / "thr_week_lb60d_a070_floor075.parquet"


def build_thr(entries: pd.DataFrame) -> pd.Series:
    raw_df = pd.read_parquet(THR_RAW)
    raw = entries["trade_id"].map(raw_df.set_index("trade_id")["thr_raw"]).astype(float)
    raw.index = entries.index
    applied = np.clip(
        THR_BASE + THR_SHRINK_A * (raw.to_numpy() - THR_BASE), THR_FLOOR, THR_HI
    )
    thr = pd.Series(applied, index=entries.index, dtype=float)
    out = pd.DataFrame(
        {
            "trade_id": entries["trade_id"].to_numpy(),
            "oot_monday": entries["oot_monday"].to_numpy()
            if "oot_monday" in entries.columns
            else np.nan,
            "thr_raw_week60": raw.to_numpy(),
            "thr_applied": thr.to_numpy(),
        }
    )
    out.to_parquet(THR_APPLIED, index=False)
    print("Wrote", THR_APPLIED.name, flush=True)
    return thr


def main() -> None:
    # preserve prior 81.8 lock artifact once
    prev = OUT_DIR / "best_params.json"
    bak = OUT_DIR / "best_params_week45_818.json"
    if prev.exists() and not bak.exists():
        shutil.copy2(prev, bak)
        print("Backed up prior lock ->", bak.name, flush=True)

    entries = pd.read_parquet(ENR_DIR / "scored_entries_trend.parquet")
    steps = pd.read_parquet(ENR_DIR / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    thr = build_thr(entries)
    mtm = pickle.loads(MTM_CACHE.read_bytes())
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN_YM for k in ym])

    # monkeypatch module-level constants used inside simulate from week45 runner
    import _run_nb_week45_818 as R818

    R818.THR_PATH = THR_PATH
    R818.SL_5M = SL_5M
    R818.MAX_N = MAX_N
    R818.CD_MIN = CD_MIN
    R818.WINGS_ALLOW = WINGS_ALLOW
    R818.MAX_SR_MINS_15 = MAX_SR_MINS_15
    R818.BLOCK_SESS_BREAK = BLOCK_SESS_BREAK
    R818.BLOCK_ROLL15_BREAK = BLOCK_ROLL15_BREAK

    tr_all = simulate(entries, pack, thr, mtm)
    tr_u = simulate(entries.loc[unseen], pack, thr.loc[unseen], mtm)
    tr_t = simulate(entries.loc[~unseen], pack, thr.loc[~unseen], mtm)

    def ov(tr, uni):
        o = B.summarize_overall(tr)
        n_days, trate = trade_rate(tr, uni)
        o["ppt"] = ppt_from_sum_n(o["sum_ret"], int(o["n_trades"]))
        o["n_days"] = n_days
        o["trade_rate"] = trate
        o["mdd"] = mdd_pct(tr)
        return o

    oa, ou, ot = ov(tr_all, entries), ov(tr_u, entries.loc[unseen]), ov(tr_t, entries.loc[~unseen])
    print("ALL", oa, flush=True)
    print("UNSEEN", ou, flush=True)
    print("TUNE", ot, flush=True)
    ya = yearly_table(tr_all, entries)
    yu = yearly_table(tr_u, entries.loc[unseen])
    print(ya.to_string(index=False), flush=True)

    params = {
        "tag": "b072_a070_lb60_w1234_sr5",
        "leak_safe": True,
        "thr_mode": "week_lb60d_shrink_floor",
        "thr_lookback_days": THR_LOOKBACK_DAYS,
        "thr_base": THR_BASE,
        "thr_shrink_a": THR_SHRINK_A,
        "thr_floor": THR_FLOOR,
        "thr_hi": THR_HI,
        "thr_rule": (
            "week lb60d raw; thr=clip(0.72+0.70*(raw-0.72), floor=0.75, hi=0.90); "
            "flat across wings"
        ),
        "thr_parquet": THR_APPLIED.name,
        "wings_allow": sorted(WINGS_ALLOW),
        "max_sr_mins_15": MAX_SR_MINS_15,
        "prefer_lower_wing": PREFER_LOWER_WING,
        "thr_path": THR_PATH,
        "sl_5m": SL_5M,
        "path_stop_loss": None,
        "block_sess_break": BLOCK_SESS_BREAK,
        "block_roll15_break": BLOCK_ROLL15_BREAK,
        "max_n": MAX_N,
        "cd": CD_MIN,
        "unseen_months": [list(x) for x in sorted(UNSEEN_YM)],
        "unseen_months_by_year": {str(k): v for k, v in unseen_months_by_year().items()},
        "all_sum": float(oa["sum_ret"]),
        "all_ppt": float(oa["ppt"]),
        "all_n_trades": float(oa["n_trades"]),
        "all_n_days": float(oa["n_days"]),
        "all_trade_rate": float(oa["trade_rate"]),
        "unseen_sum": float(ou["sum_ret"]),
        "unseen_trade_rate": float(ou["trade_rate"]),
        "mdd_all_pct": float(oa["mdd"]),
        "n_sl_5m": int((tr_all["exit_reason"] == "stop_loss_5m").sum()) if len(tr_all) else 0,
        "yearly_all": {str(k): v for k, v in year_sums(tr_all).items()},
        "yearly_unseen": {str(k): v for k, v in year_sums(tr_u).items()},
        "yearly_all_detail": ya.to_dict(orient="records"),
        "yearly_unseen_detail": yu.to_dict(orient="records"),
        "prior_lock": "week45 a=0.55 ALL≈81.8 (see best_params_week45_818.json)",
        "note": (
            "Leak-safe week60 thr a=0.70 + wings 1-4 + sr_mins<=5 + path 0.45 + "
            "5m SL -4.0 (ALL≈82.34)"
        ),
    }
    (OUT_DIR / "best_params.json").write_text(json.dumps(params, indent=2), encoding="utf-8")
    (OUT_DIR / "best_week60_a070_8234.json").write_text(
        json.dumps(params, indent=2), encoding="utf-8"
    )
    ya.to_csv(OUT_DIR / "yearly_all.csv", index=False)
    yu.to_csv(OUT_DIR / "yearly_unseen.csv", index=False)
    tr_all.to_csv(OUT_DIR / "trades_all.csv", index=False)
    tr_u.to_csv(OUT_DIR / "trades_unseen.csv", index=False)
    tr_t.to_csv(OUT_DIR / "trades_tune.csv", index=False)
    print("Wrote best_params.json + trades to", OUT_DIR, flush=True)

    from _save_trade_sheet import build_trade_sheet, save_trade_sheet

    thr_by_id = (
        pd.read_parquet(THR_APPLIED).set_index("trade_id")["thr_applied"].astype(float)
    )
    sheet = build_trade_sheet(tr_all, entries, thr_by_trade_id=thr_by_id, params=params)
    written = save_trade_sheet(OUT_DIR, sheet_all=sheet, params=params)
    print("Wrote trade sheet:", ", ".join(written.keys()), flush=True)


if __name__ == "__main__":
    main()
