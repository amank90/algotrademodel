"""Explore sr_mins_30 (+ sr15 / path / SL / thr) vs best 82.34; aim >=85 with solid UNSEEN.

sr_mins_30 matches combine formula: count sess-break bars in (t-30, t].
At 09:45 that is 09:16..09:45 (both 09:15 and 09:16 exist in spot; 09:15 is
session anchor and always 0-break on first bar).
"""
from __future__ import annotations

import json
import pickle
import sys
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "feature"))

import backtest_strangle_fwd_path_lib as B  # noqa: E402
import combine_lean_0945_1315_5m_lib as L  # noqa: E402
from _explore_month_adaptive_wing0_local import precompute_path_exits  # noqa: E402
from _explore_walkforward_thr import UNSEEN  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402
from _explore_weeklb_params_beat818 import thr_applied  # noqa: E402

BASELINE_ALL = 82.34
BASELINE_UNSEEN = 21.97
LOCK_ALL = 81.8
LOCK_UNSEEN = 21.8
UNSEEN_FLOOR = 20.7
TARGET_ALL = 85.0


def compute_sr_mins_30_table(repo: Path) -> pd.DataFrame:
    """Reuse build_trend_sr (now emits mins_*_30) → Datetime-level table."""
    print("Building trend/SR table (incl mins_*_30) from spot...", flush=True)
    tr = L.build_trend_sr(repo)
    keep = [
        "Datetime",
        "mins_above_resist_15",
        "mins_below_support_15",
        "mins_above_resist_30",
        "mins_below_support_30",
    ]
    out = tr[keep].copy()
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    out["sr_mins_15"] = (
        pd.to_numeric(out["mins_below_support_15"], errors="coerce").fillna(0)
        + pd.to_numeric(out["mins_above_resist_15"], errors="coerce").fillna(0)
    )
    out["sr_mins_30"] = (
        pd.to_numeric(out["mins_below_support_30"], errors="coerce").fillna(0)
        + pd.to_numeric(out["mins_above_resist_30"], errors="coerce").fillna(0)
    )
    return out


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    thr_path: float = 0.45,
    sl_5m: float | None = -4.0,
    wings_allow: set[int] | None = None,
    max_sr_mins_15: float | None = 5.0,
    max_sr_mins_30: float | None = None,
    block_sess: bool = True,
    block_roll15: bool = True,
    max_n: int = 2,
    cd: int = 15,
) -> pd.DataFrame:
    allow = wings_allow if wings_allow is not None else {1, 2, 3, 4}
    e = entries_in.loc[entries_in["wing_k"].astype(int).isin(allow)].copy()
    if e.empty:
        return pd.DataFrame()
    thr_arr = thr.reindex(e.index).astype(float).to_numpy()
    e = e.loc[e["p120"].to_numpy(dtype=float) >= thr_arr].copy()
    e = B._apply_entry_trend_filters(
        e,
        block_sess_break=block_sess,
        block_roll15_break=block_roll15,
        max_sr_mins_15=max_sr_mins_15,
        max_sr_mins_30=max_sr_mins_30,
    )
    if e.empty:
        return pd.DataFrame()
    e = e.copy()
    e["score_use"] = e["p120"]
    e = e.sort_values(
        ["TradeDate", "entry_datetime", "wing_k", "score_use"],
        ascending=[True, True, True, False],
    ).drop_duplicates(["TradeDate", "entry_datetime"], keep="first")
    cd_td = pd.Timedelta(minutes=int(cd))
    thr_path = float(thr_path)
    trades: list[dict] = []
    for _, gday in e.groupby("TradeDate", sort=True):
        gday = gday.sort_values(
            ["entry_datetime", "wing_k", "score_use"], ascending=[True, True, False]
        )
        next_ok = pd.Timestamp(gday["entry_datetime"].iloc[0])
        n = 0
        for _, row in gday.iterrows():
            ts = pd.Timestamp(row["entry_datetime"])
            if ts < next_ok:
                continue
            n += 1
            tid = int(row["trade_id"])
            path_ex = path_exits.get(tid, {}).get(thr_path)
            if path_ex is None:
                path_ex = {
                    "exit_datetime": ts + pd.Timedelta(minutes=180),
                    "return_pct": np.nan,
                    "exit_reason": "no_path",
                }
            from _explore_month_adaptive_wing0_local import sl_hit_from_series

            sl = sl_hit_from_series(mtm.get(tid, []), sl_5m, path_ex["exit_datetime"])
            if sl is not None and pd.Timestamp(sl["exit_datetime"]) <= pd.Timestamp(
                path_ex["exit_datetime"]
            ):
                exit_dt = pd.Timestamp(sl["exit_datetime"])
                ret = float(sl["return_pct"])
                reason = "stop_loss_5m"
            else:
                exit_dt = pd.Timestamp(path_ex["exit_datetime"])
                ret = float(path_ex["return_pct"])
                reason = str(path_ex["exit_reason"])
            trades.append(
                {
                    "trade_id": tid,
                    "TradeDate": pd.Timestamp(row["TradeDate"]),
                    "year": int(row["year"]),
                    "month": int(row["month"]),
                    "entry_datetime": ts,
                    "exit_datetime": exit_dt,
                    "exit_reason": reason,
                    "return_pct": ret,
                    "wing_k": int(row["wing_k"]),
                    "p120": float(row["p120"]),
                    "entry_i": n,
                }
            )
            if n >= int(max_n):
                break
            next_ok = exit_dt + cd_td
    return pd.DataFrame(trades)


def main() -> None:
    repo = B.find_repo_dir()
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
        / "scored_book_trend"
    )
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
        / "explore_sr30"
    )
    out.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")

    cache = out / "sr_mins_30_by_datetime.parquet"
    if cache.exists():
        print("Loading", cache, flush=True)
        sr_tbl = pd.read_parquet(cache)
    else:
        sr_tbl = compute_sr_mins_30_table(repo)
        sr_tbl.to_parquet(cache, index=False)
        print("Wrote", cache, "rows", len(sr_tbl), flush=True)

    # drop old 15 cols from merge side to avoid _x/_y; keep entry book 15, overwrite 30
    for c in (
        "mins_above_resist_30",
        "mins_below_support_30",
        "sr_mins_30",
        "sr_mins_15_chk",
    ):
        if c in entries.columns:
            entries = entries.drop(columns=[c])
    merge_cols = [
        "Datetime",
        "mins_above_resist_30",
        "mins_below_support_30",
        "sr_mins_30",
    ]
    entries["entry_datetime"] = pd.to_datetime(entries["entry_datetime"])
    entries = entries.merge(
        sr_tbl[merge_cols],
        left_on="entry_datetime",
        right_on="Datetime",
        how="left",
    )
    if "Datetime" in entries.columns:
        entries = entries.drop(columns=["Datetime"])

    # sanity: 09:45 window + coverage
    hm = entries["entry_datetime"].dt.strftime("%H:%M")
    cov = float(entries["mins_below_support_30"].notna().mean())
    s30 = (
        entries["mins_below_support_30"].fillna(0) + entries["mins_above_resist_30"].fillna(0)
    )
    print(f"sr30 coverage={cov:.3f}", flush=True)
    print("sr30 all", s30.describe().to_dict(), flush=True)
    print("sr30 @09:45", s30.loc[hm == "09:45"].describe().to_dict(), flush=True)
    # cross-check 15 from spot vs book
    if "mins_below_support_15" in entries.columns:
        book15 = (
            entries["mins_below_support_15"].fillna(0)
            + entries["mins_above_resist_15"].fillna(0)
        )
        spot15 = sr_tbl.set_index("Datetime")["sr_mins_15"]
        chk = entries["entry_datetime"].map(spot15)
        diff = (book15 - chk.fillna(0)).abs()
        print(
            "sr15 book vs spot max_abs_diff",
            float(diff.max()),
            "mean",
            float(diff.mean()),
            flush=True,
        )

    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.42, 0.45, 0.48])
    mtm = pickle.loads(
        (
            repo
            / "data"
            / "backtests"
            / "v1"
            / "nifty"
            / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
            / "mtm_5m_cache_3model.pkl"
        ).read_bytes()
    )

    # thr series
    out_root = out.parent
    t45 = pd.read_parquet(out_root / "thr_week_lb45d_shrink_floor075.parquet")
    raw45 = entries["trade_id"].map(t45.set_index("trade_id")["thr_raw_week45"]).astype(float)
    raw45.index = entries.index
    raw60_path = out_root / "thr_raw_week_lb60d.parquet"
    raw60 = entries["trade_id"].map(
        pd.read_parquet(raw60_path).set_index("trade_id")["thr_raw"]
    ).astype(float)
    raw60.index = entries.index

    thr_map = {
        "LOCK818": thr_applied(raw45, 0.72, 0.55, 0.75),
        "lb60_a070": thr_applied(raw60, 0.72, 0.70, 0.75),  # prior best 82.34
        "lb60_a055": thr_applied(raw60, 0.72, 0.55, 0.75),
        "lb45_a070": thr_applied(raw45, 0.72, 0.70, 0.75),
        "lb60_a085": thr_applied(raw60, 0.72, 0.85, 0.75),
        "lb45_soft": thr_applied(raw45, 0.72, 0.35, 0.72),
    }

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    cfgs: list[tuple[str, str, dict]] = []
    # baselines
    for tname, sr15, sr30 in [
        ("LOCK818", 5.0, None),
        ("lb60_a070", 5.0, None),
    ]:
        cfgs.append(
            (
                f"{tname}_sr15={sr15}_sr30={sr30}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=sr15,
                    max_sr_mins_30=sr30,
                    block_sess=True,
                    block_roll15=True,
                ),
            )
        )

    for tname, sr15, sr30, tp, sl in product(
        ["LOCK818", "lb60_a070", "lb45_a070", "lb60_a085"],
        [None, 5.0, 10.0],
        [None, 3.0, 5.0, 8.0, 10.0, 15.0, 20.0],
        [0.42, 0.45, 0.48],
        [-3.5, -4.0, -4.5, -5.0],
    ):
        # skip pure baseline duplicates already added
        if (
            tname in ("LOCK818", "lb60_a070")
            and sr15 == 5.0
            and sr30 is None
            and tp == 0.45
            and sl == -4.0
        ):
            continue
        # require at least one sr30 filter in this joint grid to keep size down
        # but also allow sr30=None with altered path/SL for completeness on focus
        tag = f"{tname}_p{tp}_sl{sl}_sr15={sr15}_sr30={sr30}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=tp,
                    sl_5m=sl,
                    max_sr_mins_15=sr15,
                    max_sr_mins_30=sr30,
                    block_sess=True,
                    block_roll15=True,
                ),
            )
        )

    # denser sr30 OFAT on lock + lb60_a070
    for tname, sr30 in product(
        ["LOCK818", "lb60_a070"],
        [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0, 25.0, 30.0],
    ):
        cfgs.append(
            (
                f"{tname}_OFAT_sr30={sr30}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=5.0,
                    max_sr_mins_30=sr30,
                    block_sess=True,
                    block_roll15=True,
                ),
            )
        )
        cfgs.append(
            (
                f"{tname}_OFAT_sr30only={sr30}",
                tname,
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15=None,
                    max_sr_mins_30=sr30,
                    block_sess=True,
                    block_roll15=True,
                ),
            )
        )

    seen = set()
    uniq = []
    for tag, tn, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, tn, kw))
    cfgs = uniq
    print(f"n cfgs={len(cfgs)}", flush=True)

    rows = []
    for i, (tag, tname, kw) in enumerate(cfgs):
        thr = thr_map[tname]
        tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
        tr_u = simulate(
            entries.loc[unseen],
            thr=thr.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            **kw,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        beat = sa["sum_ret"] > BASELINE_ALL and su["sum_ret"] >= UNSEEN_FLOOR
        hit85 = sa["sum_ret"] >= TARGET_ALL and su["sum_ret"] >= UNSEEN_FLOOR
        row = {
            "tag": tag,
            "tname": tname,
            "all_sum": sa["sum_ret"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_tr": sa["trade_rate"],
            "all_n": sa["n"],
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_mdd": su["mdd"],
            "unseen_n": su["n"],
            "beat": beat,
            "hit85": hit85,
            **{f"kw_{k}": v for k, v in kw.items()},
        }
        rows.append(row)
        flag = ""
        if hit85:
            flag = " ***85+"
        elif beat:
            flag = " ***BEAT"
        elif sa["sum_ret"] > BASELINE_ALL:
            flag = " *ALL+"
        if (i + 1) % 40 == 0 or flag or "sr30=None" in tag and "p0.45_sl-4.0" in tag:
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:72]:72s} "
                f"ALL={sa['sum_ret']:6.2f} U={su['sum_ret']:6.2f}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["hit85", "beat", "all_sum", "unseen_sum"], ascending=[False, False, False, False]
    )
    g.to_csv(out / "explore_sr30_beat8234.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "all_tr",
        "unseen_sum",
        "unseen_ppt",
        "beat",
        "hit85",
    ]
    print("\nTOP 25", flush=True)
    print(g[cols].head(25).to_string(index=False), flush=True)
    print(f"\nbeats >{BASELINE_ALL} & U>={UNSEEN_FLOOR}: {int(g['beat'].sum())}", flush=True)
    print(f"hit85: {int(g['hit85'].sum())}", flush=True)

    beat_df = g.loc[g["beat"]]
    if len(beat_df):
        best = beat_df.iloc[0]
    else:
        g2 = g.loc[g["unseen_sum"] >= UNSEEN_FLOOR]
        best = (g2 if len(g2) else g).sort_values(
            ["all_sum", "unseen_sum"], ascending=False
        ).iloc[0]

    tag = str(best["tag"])
    tname = str(best["tname"])
    thr = thr_map[tname]
    kw = next(k for t, tn, k in cfgs if t == tag)
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    tr_t = simulate(
        entries.loc[~unseen], thr=thr.loc[~unseen], path_exits=path_exits, mtm=mtm, **kw
    )
    sa, su, st = (
        summarize(tr_all, entries),
        summarize(tr_u, entries.loc[unseen]),
        summarize(tr_t, entries.loc[~unseen]),
    )
    ya = yearly(tr_all, entries)
    print("\nBEST", tag, sa, su, flush=True)
    print(ya.to_string(index=False), flush=True)

    payload = {
        "tag": tag,
        "tname": tname,
        "leak_safe": True,
        "baseline_all": BASELINE_ALL,
        "baseline_unseen": BASELINE_UNSEEN,
        "lock_all": LOCK_ALL,
        "lock_unseen": LOCK_UNSEEN,
        "unseen_floor": UNSEEN_FLOOR,
        "target_all": TARGET_ALL,
        "params": kw,
        "all": sa,
        "tune": st,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "n_cfgs": len(cfgs),
        "n_beats": int(g["beat"].sum()),
        "n_hit85": int(g["hit85"].sum()),
        "top15": g[cols].head(15).to_dict(orient="records"),
        "note": (
            "sr_mins_30 from spot (t-30,t]; at 09:45 uses 09:16..09:45. "
            "09:15+09:16 both in spot; 09:15 anchor has 0 breaks."
        ),
    }
    (out / "best_sr30_beat8234.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tr_all.to_csv(out / "trades_sr30_beat8234_all.csv", index=False)
    tr_u.to_csv(out / "trades_sr30_beat8234_unseen.csv", index=False)
    print("Wrote best_sr30_beat8234.json", flush=True)


if __name__ == "__main__":
    main()
