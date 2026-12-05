"""Quick 5m return% hard SL on month-adaptive stack.

Uses processed option closes resampled to 5m (same capital-return definition
as target/1m SL scripts). Path-prob exit still runs; 5m SL can fire earlier.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402

# reuse tape loader from 1m explore
import _run_1m_sl_reentry_explore as S1  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
BASE, A, LO, HI = 0.75, 0.35, 0.70, 0.90
THR_PATH = 0.45
UNSEEN_YM = {
    (2022, 2),
    (2022, 8),
    (2023, 3),
    (2023, 9),
    (2024, 4),
    (2024, 10),
    (2025, 5),
    (2025, 11),
    (2026, 9),
    (2026, 10),
    (2026, 11),
}


def ppt(ov):
    n, s = ov["n_trades"], ov["sum_ret"]
    return abs(s) / 100 * CAP / (LOT * n) if n else np.nan


def year_sums(tr):
    if tr is None or tr.empty:
        return {}
    t = tr.copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    return {int(y): float(s) for y, s in t.groupby("year")["ret"].sum().items()}


def mdd_pct(tr):
    if tr is None or tr.empty:
        return np.nan
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def applied_thr(e, month_map):
    mt = e["month"].astype(int).map(month_map).astype(float).to_numpy()
    return np.clip(BASE + A * (mt - BASE), LO, HI)


def five_min_sl_scan(entry_dt, expiry, pe_strike, ce_strike, sl_limit, until):
    """Walk 5m closes from entry; return first hit of return_pct < sl_limit."""
    if sl_limit is None:
        return None
    day = pd.Timestamp(entry_dt).normalize()
    entry_dt = pd.Timestamp(entry_dt)
    until = pd.Timestamp(until)
    tape = S1.day_option_tape(day, [pe_strike, ce_strike])
    if tape.empty:
        return None
    exp = pd.Timestamp(expiry).normalize()
    sub = tape.loc[tape["ExpiryDate"] == exp]
    pe = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
    ce = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
    if pe.empty or ce.empty:
        return None
    pe["t5"] = pe["Datetime"].dt.floor("5min")
    ce["t5"] = ce["Datetime"].dt.floor("5min")
    pe = pe.drop_duplicates("t5", keep="last").set_index("t5")
    ce = ce.drop_duplicates("t5", keep="last").set_index("t5")
    ent_m = entry_dt.floor("5min")
    if ent_m not in pe.index or ent_m not in ce.index:
        # try exact minute floor then align
        ent_m = entry_dt.floor("min")
        # rebuild on 1m then resample
        pe1 = sub.loc[(sub["CE_PE"] == "PE") & np.isclose(sub["StrikePrice"], float(pe_strike))].copy()
        ce1 = sub.loc[(sub["CE_PE"] == "CE") & np.isclose(sub["StrikePrice"], float(ce_strike))].copy()
        pe1["minute"] = pe1["Datetime"].dt.floor("min")
        ce1["minute"] = ce1["Datetime"].dt.floor("min")
        pe1 = pe1.drop_duplicates("minute", keep="last").set_index("minute")
        ce1 = ce1.drop_duplicates("minute", keep="last").set_index("minute")
        if ent_m not in pe1.index or ent_m not in ce1.index:
            return None
        entry_credit = float(pe1.at[ent_m, "Option_Close"]) + float(ce1.at[ent_m, "Option_Close"])
        idx = pe1.index.intersection(ce1.index)
        idx = idx[(idx >= ent_m) & (idx <= until.floor("min"))].sort_values()
        # evaluate only on 5m marks (and entry)
        marks = [t for t in idx if (t == ent_m) or (t.minute % 5 == 0)]
        for m in marks:
            if m == ent_m:
                continue
            ret = S1.capital_return(
                entry_credit,
                float(pe1.at[m, "Option_Close"]) + float(ce1.at[m, "Option_Close"]),
            )
            if np.isfinite(ret) and ret < float(sl_limit):
                return {
                    "exit_datetime": pd.Timestamp(m),
                    "return_pct": float(ret),
                    "exit_reason": "stop_loss_5m",
                }
        return None

    entry_credit = float(pe.at[ent_m, "Option_Close"]) + float(ce.at[ent_m, "Option_Close"])
    if not np.isfinite(entry_credit):
        return None
    times = pe.index.intersection(ce.index)
    times = times[(times >= ent_m) & (times <= until.floor("5min"))].sort_values()
    for m in times:
        if m == ent_m:
            continue
        ret = S1.capital_return(
            entry_credit,
            float(pe.at[m, "Option_Close"]) + float(ce.at[m, "Option_Close"]),
        )
        if np.isfinite(ret) and ret < float(sl_limit):
            return {
                "exit_datetime": pd.Timestamp(m),
                "return_pct": float(ret),
                "exit_reason": "stop_loss_5m",
            }
    return None


def simulate(entries_in, pack, month_map, sl_5m=None, max_n=2, cd=15):
    e = entries_in.loc[entries_in["wing_k"].astype(int) != 0].copy()
    if e.empty:
        return pd.DataFrame()
    thr = applied_thr(e, month_map)
    e = e.loc[e["p120"].to_numpy() >= thr].copy()
    e = B._apply_entry_trend_filters(e, block_sess_break=True, block_roll15_break=True)
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(["TradeDate", "entry_datetime", "score_use"], ascending=[True, True, False])
    e = e.drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cooldown = pd.Timedelta(minutes=int(cd))
    trades = []
    n_tot = 0
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            n_tot += 1
            st = pack.get(int(row["trade_id"]))
            if st is None:
                path_ex = {
                    "exit_datetime": entry_ts + pd.Timedelta(minutes=120),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            else:
                ex = B._simulate_path_exit_pack(
                    st,
                    thr_path=float(THR_PATH),
                    stop_loss=None,  # isolate 5m SL
                    path_eff_exit_max=None,
                    sr_break_exit=False,
                )
                path_ex = {
                    "exit_datetime": pd.Timestamp(ex["exit_datetime"]),
                    "return_pct": float(ex["return_pct"]),
                    "exit_reason": str(ex["exit_reason"]),
                }
            sl_hit = five_min_sl_scan(
                entry_ts,
                row["ExpiryDate"],
                row["pe_strike"],
                row["ce_strike"],
                sl_5m,
                until=path_ex["exit_datetime"],
            )
            if sl_hit is not None and pd.Timestamp(sl_hit["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl_hit["exit_datetime"])
                ret = float(sl_hit["return_pct"])
                reason = "stop_loss_5m"
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": entry_ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "entry_i": n_taken,
                    "wing_k": int(row["wing_k"]),
                    "pe_strike": float(row["pe_strike"]),
                    "ce_strike": float(row["ce_strike"]),
                }
            )
            if n_tot % 50 == 0:
                print(f"  ...trades {n_tot}", flush=True)
            if n_taken >= int(max_n):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def eval_sl(entries, pack, month_map, unseen_mask, sl):
    print(f"\n=== SL_5m={sl} ===", flush=True)
    tr_a = simulate(entries, pack, month_map, sl_5m=sl)
    tr_u = simulate(entries.loc[unseen_mask], pack, month_map, sl_5m=sl)
    oa = B.summarize_overall(tr_a)
    ou = B.summarize_overall(tr_u)
    oa["ppt"] = ppt(oa)
    ya = year_sums(tr_a)
    exits = tr_a.exit_reason.value_counts().to_dict() if len(tr_a) else {}
    n_sl = int(exits.get("stop_loss_5m", 0))
    row = dict(
        sl_5m=np.nan if sl is None else float(sl),
        all_sum=float(oa["sum_ret"]),
        all_ppt=float(oa["ppt"]),
        all_n=float(oa["n_trades"]),
        unseen_sum=float(ou["sum_ret"]),
        y2026=float(ya.get(2026, np.nan)),
        y22=float(ya.get(2022, np.nan)),
        y23=float(ya.get(2023, np.nan)),
        y24=float(ya.get(2024, np.nan)),
        y25=float(ya.get(2025, np.nan)),
        mdd_all=mdd_pct(tr_a),
        n_sl=n_sl,
        exits=exits,
    )
    print(
        f"ALL={row['all_sum']:.2f} u={row['unseen_sum']:.2f} y26={row['y2026']:.2f} "
        f"mdd={row['mdd_all']:.2f}% n_sl={n_sl} exits={exits}",
        flush=True,
    )
    print(B.summarize_by_year(tr_a).to_string(index=False), flush=True)
    return row, tr_a, tr_u


def main():
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / f"strangle_fwd_path_3model_rolling_{TRAIN_MONTHS}m_sl_finetune_adaptive_thr"
    )
    month_map = {int(k): float(v) for k, v in json.loads((out / "month_thr_map_tune.json").read_text()).items()}
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")
    pack = B._build_step_pack(steps)
    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen_mask = np.array([k in UNSEEN_YM for k in ym])

    rows = []
    arts = {}
    for sl in [None, -1.0, -1.5, -2.0, -2.5, -3.0, -4.0]:
        r, tr_a, tr_u = eval_sl(entries, pack, month_map, unseen_mask, sl)
        rows.append({k: v for k, v in r.items() if k != "exits"})
        arts[str(sl)] = (tr_a, tr_u, r)

    g = pd.DataFrame(rows)
    g.to_csv(out / "grid_5m_sl.csv", index=False)
    base = g.loc[g.sl_5m.isna()].iloc[0]
    g["d_all"] = g.all_sum - base.all_sum
    g["d_u"] = g.unseen_sum - base.unseen_sum
    g["d_y26"] = g.y2026 - base.y2026
    g["d_mdd"] = g.mdd_all - base.mdd_all
    print("\nSUMMARY vs no 5m SL:")
    print(
        g[
            [
                "sl_5m",
                "all_sum",
                "unseen_sum",
                "y2026",
                "mdd_all",
                "n_sl",
                "d_all",
                "d_u",
                "d_y26",
                "d_mdd",
                "y22",
                "y23",
                "y24",
                "y25",
            ]
        ].to_string(index=False)
    )

    # pick lenient SL that keeps results close
    cand = g[
        g.sl_5m.notna()
        & (g.d_all >= -5)
        & (g.d_u >= -2)
        & (g.d_y26 >= -4)
    ].sort_values(["mdd_all", "all_sum"], ascending=[False, False])
    if len(cand):
        best = cand.iloc[0]
        sl = float(best.sl_5m)
        tr_a, tr_u, r = arts[str(sl) if str(sl) in arts else str(best.sl_5m)]
        # key may be -1.0 vs -1
        key = None
        for k in arts:
            if k != "None" and abs(float(k) - sl) < 1e-9:
                key = k
                break
        tr_a, tr_u, r = arts[key]
        print("\nCHOSEN 5m SL", sl)
        chosen = {
            "sl_5m": sl,
            "thr_mode": "month_delta_shrink",
            "base": BASE,
            "shrink_a": A,
            "lo": LO,
            "hi": HI,
            "month_map_tune": month_map,
            "thr_path": THR_PATH,
            "path_stop_loss": None,
            "all_sum": float(r["all_sum"]),
            "unseen_sum": float(r["unseen_sum"]),
            "y2026": float(r["y2026"]),
            "mdd_all_pct": float(r["mdd_all"]),
            "n_sl": int(r["n_sl"]),
            "baseline_no_5m_sl": {
                "all_sum": float(base.all_sum),
                "unseen_sum": float(base.unseen_sum),
                "y2026": float(base.y2026),
                "mdd_all": float(base.mdd_all),
            },
            "note": "5m hard SL on option closes overlaid on month-adaptive entry + path_exit 0.45",
        }
        (out / "best_params_5m_sl.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
        tr_a.to_csv(out / "trades_all_5m_sl.csv", index=False)
        tr_u.to_csv(out / "trades_unseen_5m_sl.csv", index=False)
    else:
        print("\nNo 5m SL stayed close to baseline; see grid_5m_sl.csv")
    print("Wrote", out)


if __name__ == "__main__":
    main()
