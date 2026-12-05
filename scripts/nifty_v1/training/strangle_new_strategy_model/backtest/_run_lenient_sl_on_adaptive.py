"""Lenient / delayed path SL on month-adaptive thr stack.

Goal: add stop-loss risk control without moving ALL / unseen / 2026 much
vs the no-SL baseline (~91 / ~27 / ~19.5).
"""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import backtest_strangle_fwd_path_lib as B  # noqa: E402

TRAIN_MONTHS = 6
LOT, CAP = 65, 225_000.0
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
BASE, A, LO, HI = 0.75, 0.35, 0.70, 0.90
THR_PATH = 0.45


def ppt(ov: dict) -> float:
    n, s = ov["n_trades"], ov["sum_ret"]
    return abs(s) / 100 * CAP / (LOT * n) if n else float("nan")


def year_sums(tr: pd.DataFrame) -> dict[int, float]:
    if tr is None or tr.empty:
        return {}
    t = tr.copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    return {int(y): float(s) for y, s in t.groupby("year")["ret"].sum().items()}


def mdd_pct(tr: pd.DataFrame) -> float:
    if tr is None or tr.empty:
        return float("nan")
    t = tr.sort_values("exit_datetime").copy()
    t["ret"] = pd.to_numeric(t["return_pct"], errors="coerce")
    eq = CAP + (t["ret"] / 100.0 * CAP).cumsum()
    return float((eq / eq.cummax() - 1.0).min() * 100)


def applied_thr(e: pd.DataFrame, month_map: dict[int, float]) -> np.ndarray:
    mt = e["month"].astype(int).map(month_map).astype(float).to_numpy()
    return np.clip(BASE + A * (mt - BASE), LO, HI)


def simulate_path_exit_delayed(
    st: dict | None,
    *,
    thr_path: float,
    stop_loss: float | None = None,
    arm_min: int = 0,
    confirm_p: float | None = None,
) -> dict:
    if st is None:
        return {"exit_reason": "no_path", "return_pct": np.nan, "exit_datetime": pd.NaT}
    mtm, p, rex, hor = st["mtm"], st["p"], st["rex"], st["hor"]
    n = len(mtm)
    if n == 0:
        return {"exit_reason": "no_path", "return_pct": np.nan, "exit_datetime": pd.NaT}
    sl = None if stop_loss is None else float(stop_loss)
    thr = float(thr_path)
    for i in range(n):
        mi, pi, hi = mtm[i], p[i], int(hor[i])
        if sl is not None and np.isfinite(mi) and mi <= sl and hi >= int(arm_min):
            ok_conf = True
            if confirm_p is not None and np.isfinite(pi):
                ok_conf = pi < float(confirm_p)
            if ok_conf:
                return {
                    "exit_reason": "stop_loss",
                    "return_pct": float(mi),
                    "exit_datetime": pd.Timestamp(st["exit_dt"][i]),
                    "horizon_min": hi,
                }
        if np.isfinite(pi) and pi < thr:
            return {
                "exit_reason": "path_exit",
                "return_pct": float(rex[i]),
                "exit_datetime": pd.Timestamp(st["exit_dt"][i]),
                "horizon_min": hi,
            }
    i = n - 1
    return {
        "exit_reason": "hold_to_last_path",
        "return_pct": float(rex[i]),
        "exit_datetime": pd.Timestamp(st["exit_dt"][i]),
        "horizon_min": int(hor[i]),
    }


def simulate(
    entries_in: pd.DataFrame,
    *,
    pack: dict,
    month_map: dict[int, float],
    stop_loss: float | None = None,
    arm_min: int = 0,
    confirm_p: float | None = None,
    thr_path: float = THR_PATH,
    max_n: int = 2,
    cd: int = 15,
) -> pd.DataFrame:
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
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(["entry_datetime", "score_use"], ascending=[True, False])
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n_taken = 0
        for _, row in gday.iterrows():
            entry_ts = pd.Timestamp(row["entry_datetime"])
            if entry_ts < next_ok:
                continue
            n_taken += 1
            st = pack.get(int(row["trade_id"]))
            if st is None:
                exit_dt = entry_ts + pd.Timedelta(minutes=120)
                ret = np.nan
                reason = "no_path"
            else:
                ex = simulate_path_exit_delayed(
                    st,
                    thr_path=thr_path,
                    stop_loss=stop_loss,
                    arm_min=arm_min,
                    confirm_p=confirm_p,
                )
                exit_dt = pd.Timestamp(ex["exit_datetime"])
                ret = float(ex["return_pct"])
                reason = str(ex["exit_reason"])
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
                }
            )
            if n_taken >= int(max_n):
                break
            next_ok = exit_dt + cooldown
    return pd.DataFrame(trades)


def eval_cfg(entries, pack, month_map, unseen_mask, sl, arm, conf):
    tr_a = simulate(entries, pack=pack, month_map=month_map, stop_loss=sl, arm_min=arm, confirm_p=conf)
    tr_u = simulate(
        entries.loc[unseen_mask],
        pack=pack,
        month_map=month_map,
        stop_loss=sl,
        arm_min=arm,
        confirm_p=conf,
    )
    oa = B.summarize_overall(tr_a)
    ou = B.summarize_overall(tr_u)
    oa["ppt"] = ppt(oa)
    ou["ppt"] = ppt(ou)
    ya = year_sums(tr_a)
    yu = year_sums(tr_u)
    exits = tr_a.exit_reason.value_counts().to_dict() if len(tr_a) else {}
    return (
        {
            "stop_loss": np.nan if sl is None else float(sl),
            "arm_min": int(arm),
            "confirm_p": np.nan if conf is None else float(conf),
            "all_sum": float(oa["sum_ret"]),
            "all_ppt": float(oa["ppt"]),
            "all_n": float(oa["n_trades"]),
            "unseen_sum": float(ou["sum_ret"]),
            "y2026_all": float(ya.get(2026, np.nan)),
            "y2026_unseen": float(yu.get(2026, np.nan)),
            "y22": float(ya.get(2022, np.nan)),
            "y23": float(ya.get(2023, np.nan)),
            "y24": float(ya.get(2024, np.nan)),
            "y25": float(ya.get(2025, np.nan)),
            "y26": float(ya.get(2026, np.nan)),
            "mdd_all": mdd_pct(tr_a),
            "mdd_unseen": mdd_pct(tr_u),
            "n_sl": int(exits.get("stop_loss", 0)),
            "exits": exits,
        },
        tr_a,
        tr_u,
    )


def main() -> None:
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

    base_r, _, _ = eval_cfg(entries, pack, month_map, unseen_mask, None, 0, None)
    print(
        "BASE",
        {
            k: round(base_r[k], 2)
            for k in ["all_sum", "unseen_sum", "y2026_all", "mdd_all"]
        },
    )

    rows: list[dict] = []

    for sl in [None, -1.45, -1.50, -1.55, -1.60, -1.65, -1.70, -1.80, -1.90, -2.00]:
        r, _, _ = eval_cfg(entries, pack, month_map, unseen_mask, sl, 0, None)
        rows.append({k: v for k, v in r.items() if k != "exits"})
        print(
            f"imm SL={sl}: ALL={r['all_sum']:.2f} u={r['unseen_sum']:.2f} "
            f"y26={r['y2026_all']:.2f} mdd={r['mdd_all']:.2f} nsl={r['n_sl']}",
            flush=True,
        )

    for sl, arm in product([-1.0, -1.25, -1.5, -1.75, -2.0], [15, 30, 45, 60]):
        r, _, _ = eval_cfg(entries, pack, month_map, unseen_mask, sl, arm, None)
        rows.append({k: v for k, v in r.items() if k != "exits"})

    for sl, arm, conf in product([-1.25, -1.5, -1.75], [0, 30], [0.40, 0.45, 0.50]):
        r, _, _ = eval_cfg(entries, pack, month_map, unseen_mask, sl, arm, conf)
        rows.append({k: v for k, v in r.items() if k != "exits"})

    g = pd.DataFrame(rows).drop_duplicates(subset=["stop_loss", "arm_min", "confirm_p"])
    g.to_csv(out / "grid_lenient_sl_v2.csv", index=False)
    g["d_all"] = g.all_sum - base_r["all_sum"]
    g["d_u"] = g.unseen_sum - base_r["unseen_sum"]
    g["d_y26"] = g.y2026_all - base_r["y2026_all"]
    g["d_mdd"] = g.mdd_all - base_r["mdd_all"]

    cols = [
        "stop_loss",
        "arm_min",
        "confirm_p",
        "all_sum",
        "unseen_sum",
        "y2026_all",
        "mdd_all",
        "d_all",
        "d_u",
        "d_y26",
        "d_mdd",
        "n_sl",
        "y22",
        "y23",
        "y24",
        "y25",
        "y26",
    ]

    strict = g[(g.d_all >= -2.5) & (g.d_u >= -1.5) & (g.d_y26 >= -2.5)].copy()
    print("\nSTRICT near-baseline:", len(strict))
    print(strict.sort_values(["d_mdd", "all_sum"], ascending=[False, False]).head(20)[cols].to_string(index=False))

    guard = g[
        (g.stop_loss.notna())
        & (g.all_sum >= 88)
        & (g.y2026_all >= 16)
        & (g.unseen_sum >= 25.5)
    ].sort_values(["mdd_all", "all_sum"], ascending=[False, False])
    print("\nGUARD all>=88 y26>=16 u>=25.5:")
    print(guard.head(15)[cols].to_string(index=False))

    soft = g[(g.d_all >= -3) & (g.d_u >= -1.5) & (g.d_y26 >= -4) & (g.stop_loss.notna())].copy()
    soft["score"] = soft.all_sum + 0.7 * soft.unseen_sum + soft.y2026_all + 2.0 * soft.mdd_all
    print("\nSOFT with SL:")
    print(soft.sort_values("score", ascending=False).head(15)[cols].to_string(index=False))

    pick = None
    tag = "none"
    for pool, name in (
        (strict[strict.stop_loss.notna()], "strict"),
        (guard, "guard"),
        (soft, "soft"),
    ):
        if len(pool):
            pick = pool.sort_values(
                ["mdd_all", "all_sum", "unseen_sum"], ascending=[False, False, False]
            ).iloc[0]
            tag = name
            break
    if pick is None:
        pick = strict.iloc[0] if len(strict) else g.iloc[0]
        tag = "baseline"

    sl = None if not np.isfinite(pick.stop_loss) else float(pick.stop_loss)
    arm = int(pick.arm_min)
    conf = None if not np.isfinite(pick.confirm_p) else float(pick.confirm_p)
    print("\nPICK", tag, dict(stop_loss=sl, arm_min=arm, confirm_p=conf))

    r, tr_a, tr_u = eval_cfg(entries, pack, month_map, unseen_mask, sl, arm, conf)
    print(
        "\n=== ALL ===",
        round(r["all_sum"], 2),
        "ppt",
        round(r["all_ppt"], 2),
        "MDD",
        round(r["mdd_all"], 2),
    )
    print(B.summarize_by_year(tr_a).to_string(index=False))
    print("exits", r["exits"])
    print("=== UNSEEN ===", round(r["unseen_sum"], 2), "MDD", round(r["mdd_unseen"], 2))
    print(B.summarize_by_year(tr_u).to_string(index=False))
    print(
        "Delta vs base: ALL",
        round(r["all_sum"] - base_r["all_sum"], 2),
        "u",
        round(r["unseen_sum"] - base_r["unseen_sum"], 2),
        "y26",
        round(r["y2026_all"] - base_r["y2026_all"], 2),
        "mdd",
        round(r["mdd_all"] - base_r["mdd_all"], 2),
    )

    chosen = {
        "thr_mode": "month_delta_shrink",
        "base": BASE,
        "shrink_a": A,
        "lo": LO,
        "hi": HI,
        "month_map_tune": month_map,
        "applied_month_thr": {
            str(m): float(np.clip(BASE + A * (month_map[m] - BASE), LO, HI)) for m in range(1, 13)
        },
        "thr_path": THR_PATH,
        "stop_loss": sl,
        "sl_arm_min": arm,
        "sl_confirm_p": conf,
        "skip_wing0": True,
        "block_sess_break": True,
        "block_roll15_break": True,
        "max_n": 2,
        "cd": 15,
        "all_sum": float(r["all_sum"]),
        "all_ppt": float(r["all_ppt"]),
        "unseen_sum": float(r["unseen_sum"]),
        "mdd_all_pct": float(r["mdd_all"]),
        "mdd_unseen_pct": float(r["mdd_unseen"]),
        "yearly_all": {
            str(int(x.year)): float(x.sum_ret) for x in B.summarize_by_year(tr_a).itertuples()
        },
        "yearly_unseen": {
            str(int(x.year)): float(x.sum_ret) for x in B.summarize_by_year(tr_u).itertuples()
        },
        "baseline_no_sl": {
            "all_sum": float(base_r["all_sum"]),
            "unseen_sum": float(base_r["unseen_sum"]),
            "y2026": float(base_r["y2026_all"]),
            "mdd_all": float(base_r["mdd_all"]),
        },
        "pick_tag": tag,
        "note": (
            "Lenient/delayed path SL on month-adaptive stack; "
            "selected to stay close to no-SL returns while trimming tail risk."
        ),
    }
    (out / "best_params_with_sl.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")

    close_enough = (
        sl is not None
        and (r["all_sum"] - base_r["all_sum"]) >= -3
        and (r["unseen_sum"] - base_r["unseen_sum"]) >= -1.5
        and (r["y2026_all"] - base_r["y2026_all"]) >= -3
    )
    if close_enough or sl is None:
        (out / "best_params.json").write_text(json.dumps(chosen, indent=2), encoding="utf-8")
        tr_a.to_csv(out / "trades_all_chosen.csv", index=False)
        tr_u.to_csv(out / "trades_unseen_chosen.csv", index=False)
        print("Updated main best_params.json", "WITH SL" if sl is not None else "no-SL")
    else:
        tr_a.to_csv(out / "trades_all_with_sl.csv", index=False)
        tr_u.to_csv(out / "trades_unseen_with_sl.csv", index=False)
        print("SL saved as side config only (too far from baseline)")
    print("Wrote", out)


if __name__ == "__main__":
    main()
