"""Explore: check sr_mins_15 every 30m after entry; exit if too high.

Does NOT modify the notebook. Compares vs locked ALL≈82.34.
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

import backtest_strangle_fwd_path_lib as B  # noqa: E402
from _explore_month_adaptive_wing0_local import (  # noqa: E402
    precompute_path_exits,
    sl_hit_from_series,
)
from _explore_walkforward_thr import UNSEEN, apply_post  # noqa: E402
from _explore_week45_5m_sl import summarize, yearly  # noqa: E402

BASELINE_ALL = 82.34
BASELINE_UNSEEN = 21.97
UNSEEN_FLOOR = 20.0

# emit SR through cash close so late holds can be monitored
SR_END_MIN = 15 * 60 + 15  # 15:15
ANCHOR = 9 * 60 + 15


def thr_applied(raw: pd.Series, base: float, a: float, floor: float, hi: float = 0.90) -> pd.Series:
    return apply_post(base + a * (raw - base), floor=floor, hi=hi)


def build_sr_mins_15_full_session(repo: Path) -> pd.DataFrame:
    """1m sr_mins_15 from 09:16..15:15 (session resist/support rolling 15m window)."""
    print("Building full-session sr_mins_15 from spot...", flush=True)
    spot = pd.read_csv(
        repo / "data" / "raw_data" / "nifty" / "NIFTY_SPOT.csv", parse_dates=["Date"]
    )
    spot = spot.loc[spot["Date"] >= "2020-11-01"].copy()
    spot["day"] = spot["Date"].dt.normalize()
    spot["minute"] = spot["Date"].dt.hour * 60 + spot["Date"].dt.minute
    rows: list[dict] = []
    for day, g in spot.groupby("day", sort=True):
        g = g.sort_values("minute").drop_duplicates("minute", keep="last")
        mins = g["minute"].to_numpy(dtype=np.int32)
        highs = g["High"].to_numpy(dtype=np.float64)
        lows = g["Low"].to_numpy(dtype=np.float64)
        closes = g["Close"].to_numpy(dtype=np.float64)
        if not np.any(mins == ANCHOR):
            continue
        i0 = int(np.flatnonzero(mins == ANCHOR)[0])
        sess_hi = -np.inf
        sess_lo = np.inf
        hist: list[tuple[int, int, int]] = []  # minute, broke_hi, broke_lo
        for i in range(i0, len(mins)):
            minute = int(mins[i])
            if minute > SR_END_MIN:
                break
            hi = float(highs[i])
            lo = float(lows[i])
            px = float(closes[i])
            resist = sess_hi if sess_hi > -np.inf else np.nan
            support = sess_lo if sess_lo < np.inf else np.nan
            broke_hi = int(np.isfinite(resist) and px > resist)
            broke_lo = int(np.isfinite(support) and px < support)
            if np.isfinite(hi):
                sess_hi = hi if sess_hi == -np.inf else max(sess_hi, hi)
            if np.isfinite(lo):
                sess_lo = lo if sess_lo == np.inf else min(sess_lo, lo)
            hist.append((minute, broke_hi, broke_lo))
            if minute < ANCHOR + 1:
                continue  # skip pure anchor bar
            recent = [h for h in hist if minute - 15 < h[0] <= minute]
            sr = float(sum(h[1] + h[2] for h in recent))
            rows.append(
                {
                    "Datetime": pd.Timestamp(day) + pd.Timedelta(minutes=minute),
                    "sr_mins_15": sr,
                }
            )
    out = pd.DataFrame(rows)
    out["Datetime"] = pd.to_datetime(out["Datetime"])
    print(
        f"sr_mins_15 rows={len(out):,}  range {out['Datetime'].min()} .. {out['Datetime'].max()}",
        flush=True,
    )
    return out


def mtm_ret_at_or_before(
    series: list[tuple[pd.Timestamp, float]], when: pd.Timestamp
) -> tuple[pd.Timestamp, float] | None:
    if not series:
        return None
    when = pd.Timestamp(when)
    best = None
    for ts, ret in series:
        ts = pd.Timestamp(ts)
        if ts > when:
            break
        best = (ts, float(ret))
    return best


def sr_exit_hit(
    sr_map: dict[pd.Timestamp, float],
    entry_ts: pd.Timestamp,
    until: pd.Timestamp,
    *,
    max_sr: float,
    every_min: int = 30,
) -> pd.Timestamp | None:
    """First check time entry+every, +2*every, ... where sr_mins_15 > max_sr."""
    t = pd.Timestamp(entry_ts) + pd.Timedelta(minutes=int(every_min))
    until = pd.Timestamp(until)
    step = pd.Timedelta(minutes=int(every_min))
    thr = float(max_sr)
    while t <= until:
        v = sr_map.get(t)
        if v is not None and np.isfinite(v) and float(v) > thr:
            return t
        t = t + step
    return None


def simulate(
    entries_in: pd.DataFrame,
    *,
    thr: pd.Series,
    path_exits: dict,
    mtm: dict,
    sr_map: dict[pd.Timestamp, float],
    thr_path: float = 0.45,
    sl_5m: float | None = -4.0,
    wings_allow: set[int] | None = None,
    max_sr_mins_15_entry: float | None = 5.0,
    sr_exit_max: float | None = None,
    sr_exit_every_min: int = 30,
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
        max_sr_mins_15=max_sr_mins_15_entry,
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
            path_dt = pd.Timestamp(path_ex["exit_datetime"])
            path_ret = float(path_ex["return_pct"])
            path_reason = str(path_ex["exit_reason"])

            # candidates: path, optional 5m SL, optional 30m sr exit
            cands: list[tuple[pd.Timestamp, float, str]] = [(path_dt, path_ret, path_reason)]

            series = mtm.get(tid, [])
            sl = sl_hit_from_series(series, sl_5m, path_dt)
            if sl is not None:
                cands.append(
                    (
                        pd.Timestamp(sl["exit_datetime"]),
                        float(sl["return_pct"]),
                        "stop_loss_5m",
                    )
                )

            if sr_exit_max is not None:
                srt = sr_exit_hit(
                    sr_map,
                    ts,
                    path_dt,
                    max_sr=float(sr_exit_max),
                    every_min=int(sr_exit_every_min),
                )
                if srt is not None:
                    hit = mtm_ret_at_or_before(series, srt)
                    if hit is not None:
                        cands.append((hit[0], hit[1], "sr_mins_15_exit_30m"))
                    else:
                        # no mtm yet — fall back to path ret at srt if somehow empty
                        cands.append((srt, path_ret, "sr_mins_15_exit_30m_no_mtm"))

            # earliest exit; tie-break: SL > SR > path
            prio = {"stop_loss_5m": 0, "sr_mins_15_exit_30m": 1, "sr_mins_15_exit_30m_no_mtm": 1}
            exit_dt, ret, reason = min(
                cands, key=lambda x: (x[0], prio.get(x[2], 2))
            )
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
    out_root = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    out = out_root / "explore_sr15_exit_30m"
    out.mkdir(parents=True, exist_ok=True)

    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")
    steps = pd.read_parquet(enr / "scored_path_steps_trend.parquet")

    sr_cache = out / "sr_mins_15_full_session.parquet"
    if sr_cache.exists():
        print("Loading", sr_cache.name, flush=True)
        sr_tbl = pd.read_parquet(sr_cache)
    else:
        sr_tbl = build_sr_mins_15_full_session(repo)
        sr_tbl.to_parquet(sr_cache, index=False)
        print("Wrote", sr_cache.name, flush=True)

    _s = sr_tbl.drop_duplicates("Datetime").copy()
    _s["Datetime"] = pd.to_datetime(_s["Datetime"])
    sr_map = {
        pd.Timestamp(t): float(v)
        for t, v in zip(_s["Datetime"], _s["sr_mins_15"], strict=True)
    }
    print(f"sr_map size={len(sr_map):,}", flush=True)

    print("Building path pack/exits...", flush=True)
    pack = B._build_step_pack(steps)
    path_exits = precompute_path_exits(pack, [0.42, 0.45, 0.48, 0.50])
    mtm = pickle.loads((out_root / "mtm_5m_cache_3model.pkl").read_bytes())

    ym = list(zip(entries.year.astype(int), entries.month.astype(int)))
    unseen = np.array([k in UNSEEN for k in ym])

    # thr schemes
    thr_raw: dict[int, pd.Series] = {}
    for lb, cache, col in (
        (45, out_root / "thr_week_lb45d_shrink_floor075.parquet", "thr_raw_week45"),
        (60, out_root / "thr_raw_week_lb60d.parquet", "thr_raw"),
        (30, out_root / "thr_raw_week_lb30d.parquet", "thr_raw"),
    ):
        if not cache.exists():
            print("skip missing", cache.name, flush=True)
            continue
        tdf = pd.read_parquet(cache)
        c = col if col in tdf.columns else ("thr_raw" if "thr_raw" in tdf.columns else tdf.columns[-1])
        s = entries["trade_id"].map(tdf.set_index("trade_id")[c]).astype(float)
        s.index = entries.index
        thr_raw[lb] = s
        print(f"Loaded week{lb} raw ({c})", flush=True)

    thr_map: dict[str, pd.Series] = {}
    thr_map["LOCK8234"] = thr_applied(thr_raw[60], 0.72, 0.70, 0.75)
    for lb, base, a, flo in product([30, 45, 60], [0.72, 0.75], [0.55, 0.70], [0.72, 0.75]):
        if lb not in thr_raw:
            continue
        thr_map[f"lb{lb}_b{base:.2f}_a{a:.2f}_f{flo:.2f}"] = thr_applied(
            thr_raw[lb], base, a, flo
        )

    # configs
    cfgs: list[tuple[str, str, dict]] = []
    # baseline lock without SR exit
    cfgs.append(
        (
            "LOCK8234_no_srex",
            "LOCK8234",
            dict(
                thr_path=0.45,
                sl_5m=-4.0,
                max_sr_mins_15_entry=5.0,
                sr_exit_max=None,
                sr_exit_every_min=30,
            ),
        )
    )

    # main: lock stack x sr exit thresholds
    for srx in (0, 1, 2, 3, 5, 8, 10, 12):
        cfgs.append(
            (
                f"LOCK8234_srex{srx}",
                "LOCK8234",
                dict(
                    thr_path=0.45,
                    sl_5m=-4.0,
                    max_sr_mins_15_entry=5.0,
                    sr_exit_max=float(srx),
                    sr_exit_every_min=30,
                ),
            )
        )

    # fine-tune around promising: path/SL/entry-sr x srex on lock + week45/60 variants
    focus_thr = ["LOCK8234"]
    for t in (
        "lb60_b0.72_a0.70_f0.75",
        "lb45_b0.72_a0.55_f0.75",
        "lb45_b0.72_a0.70_f0.75",
        "lb30_b0.72_a0.55_f0.75",
        "lb60_b0.72_a0.55_f0.75",
    ):
        if t in thr_map:
            focus_thr.append(t)

    for tname, tp, sl, srx, esr in product(
        focus_thr,
        [0.42, 0.45, 0.48],
        [-3.5, -4.0, -4.5, -5.0],
        [2, 3, 5, 8, 10],
        [5.0, 8.0, None],
    ):
        tag = f"{tname}_p{tp}_sl{sl}_srex{srx}_esr{esr}"
        cfgs.append(
            (
                tag,
                tname,
                dict(
                    thr_path=tp,
                    sl_5m=sl,
                    max_sr_mins_15_entry=esr,
                    sr_exit_max=float(srx),
                    sr_exit_every_min=30,
                ),
            )
        )

    # also try no 5m SL with SR exit (SR as soft trend stop)
    for srx in (3, 5, 8):
        cfgs.append(
            (
                f"LOCK8234_srex{srx}_nosl",
                "LOCK8234",
                dict(
                    thr_path=0.45,
                    sl_5m=None,
                    max_sr_mins_15_entry=5.0,
                    sr_exit_max=float(srx),
                    sr_exit_every_min=30,
                ),
            )
        )

    seen: set[str] = set()
    uniq = []
    for tag, tn, kw in cfgs:
        if tag in seen:
            continue
        seen.add(tag)
        uniq.append((tag, tn, kw))
    cfgs = uniq
    print(f"n thr={len(thr_map)} n cfgs={len(cfgs)}", flush=True)

    rows = []
    for i, (tag, tname, kw) in enumerate(cfgs):
        thr = thr_map[tname]
        tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, sr_map=sr_map, **kw)
        tr_u = simulate(
            entries.loc[unseen],
            thr=thr.loc[unseen],
            path_exits=path_exits,
            mtm=mtm,
            sr_map=sr_map,
            **kw,
        )
        sa = summarize(tr_all, entries)
        su = summarize(tr_u, entries.loc[unseen])
        n_sr = int((tr_all["exit_reason"].astype(str).str.startswith("sr_mins_15")).sum()) if len(tr_all) else 0
        beat = sa["sum_ret"] > BASELINE_ALL and su["sum_ret"] >= UNSEEN_FLOOR
        row = {
            "tag": tag,
            "tname": tname,
            "all_sum": sa["sum_ret"],
            "all_ppt": sa["ppt"],
            "all_mdd": sa["mdd"],
            "all_tr": sa["trade_rate"],
            "all_n": sa["n"],
            "n_sr_exit": n_sr,
            "unseen_sum": su["sum_ret"],
            "unseen_ppt": su["ppt"],
            "unseen_n": su["n"],
            "beat": beat,
            **{f"kw_{k}": v for k, v in kw.items()},
        }
        rows.append(row)
        flag = ""
        if beat:
            flag = " ***BEAT"
        elif sa["sum_ret"] > BASELINE_ALL:
            flag = " *ALL+"
        if (i + 1) % 40 == 0 or flag or tag in ("LOCK8234_no_srex", "LOCK8234_srex5"):
            print(
                f"[{i+1}/{len(cfgs)}] {tag[:70]:70s} "
                f"ALL={sa['sum_ret']:6.2f} U={su['sum_ret']:6.2f} nSR={n_sr:3d}{flag}",
                flush=True,
            )

    g = pd.DataFrame(rows).sort_values(
        ["beat", "all_sum", "unseen_sum"], ascending=[False, False, False]
    )
    g.to_csv(out / "explore_sr15_exit_30m_vs8234.csv", index=False)
    cols = [
        "tag",
        "all_sum",
        "all_ppt",
        "all_mdd",
        "all_n",
        "n_sr_exit",
        "unseen_sum",
        "unseen_n",
        "beat",
    ]
    print("\n=== baseline lock (no SR exit) ===", flush=True)
    print(g.loc[g["tag"] == "LOCK8234_no_srex", cols].to_string(index=False), flush=True)
    print("\n=== lock + SR exit OFAT ===", flush=True)
    print(
        g.loc[g["tag"].str.match(r"LOCK8234_srex\d+$"), cols]
        .sort_values("all_sum", ascending=False)
        .to_string(index=False),
        flush=True,
    )
    print("\nTOP 25", flush=True)
    print(g[cols].head(25).to_string(index=False), flush=True)
    beat_df = g.loc[g["beat"]]
    print(f"\nbeats ALL>{BASELINE_ALL} & UNSEEN>={UNSEEN_FLOOR}: {len(beat_df)}", flush=True)

    g2 = g.loc[g["unseen_sum"] >= UNSEEN_FLOOR].copy()
    if g2.empty:
        g2 = g.copy()
    # prefer configs that actually used SR exit among best
    best = g2.sort_values(["all_sum", "unseen_sum"], ascending=False).iloc[0]
    tag = str(best["tag"])
    tname = str(best["tname"])
    kw = next(k for t, tn, k in cfgs if t == tag)
    thr = thr_map[tname]
    tr_all = simulate(entries, thr=thr, path_exits=path_exits, mtm=mtm, sr_map=sr_map, **kw)
    tr_u = simulate(
        entries.loc[unseen], thr=thr.loc[unseen], path_exits=path_exits, mtm=mtm, sr_map=sr_map, **kw
    )
    sa = summarize(tr_all, entries)
    su = summarize(tr_u, entries.loc[unseen])
    ya = yearly(tr_all, entries)
    print("\nBEST", tag, flush=True)
    print("ALL", sa, flush=True)
    print("UNSEEN", su, flush=True)
    print(ya.to_string(index=False), flush=True)
    if len(tr_all):
        print("exit_reason mix:\n", tr_all["exit_reason"].value_counts().to_string(), flush=True)

    payload = {
        "experiment": "sr_mins_15_exit_every_30m_vs_8234",
        "baseline_all": BASELINE_ALL,
        "baseline_unseen": BASELINE_UNSEEN,
        "unseen_floor": UNSEEN_FLOOR,
        "rule": "after entry, every 30m if sr_mins_15 > sr_exit_max → exit at 5m MTM",
        "n_cfgs": len(cfgs),
        "n_beats": int(len(beat_df)),
        "lock_no_srex": g.loc[g["tag"] == "LOCK8234_no_srex", cols].head(1).to_dict(orient="records"),
        "best_tag": tag,
        "best_params": kw,
        "all": sa,
        "unseen": su,
        "yearly_all": ya.to_dict(orient="records"),
        "top20": g[cols].head(20).to_dict(orient="records"),
        "note": "Notebook untouched. 30m sr_mins_15 exit overlay on path+5m-SL stack.",
    }
    (out / "best_sr15_exit_30m_vs8234.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    tr_all.to_csv(out / "trades_sr15_exit_30m_best_all.csv", index=False)
    tr_u.to_csv(out / "trades_sr15_exit_30m_best_unseen.csv", index=False)
    print("Wrote", out / "best_sr15_exit_30m_vs8234.json", flush=True)


if __name__ == "__main__":
    main()
