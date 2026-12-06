"""Compare MAIN vs test_pipeline models on same Jun-Jul balanced BT."""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "backtest"))

import config as C  # noqa: E402
import finetune_andgate_buy_next_cprime_seen_unseen as F  # noqa: E402
import run_06_backtest_balanced as R  # noqa: E402


def main() -> None:
    cache = C.MODEL_DIR / C.JOINED_CACHE_NAME
    raw = pd.read_parquet(cache)
    raw["Datetime"] = pd.to_datetime(raw["Datetime"])
    raw["TradeDate"] = (
        pd.to_datetime(raw["TradeDate"]).dt.normalize()
        if "TradeDate" in raw.columns
        else raw["Datetime"].dt.normalize()
    )
    raw = raw.loc[
        (raw["TradeDate"] >= C.STRATEGY_START) & (raw["TradeDate"] <= C.DATA_THROUGH)
    ].copy()
    cfg = dict(C.BALANCED)

    _orig = C.MODEL_DIR
    C.MODEL_DIR = C.MAIN_MODEL_DIR
    print("scoring with MAIN", C.MODEL_DIR, flush=True)
    scored = R.score_strategy_window(raw)
    C.MODEL_DIR = _orig

    day_packs = F.build_day_packs(scored)
    days = set(scored["TradeDate"].unique())
    log = F.run_andgate(
        day_packs,
        thr_by_h=cfg["thr"],
        force_dsp=cfg["force_dsp"],
        max_entries=cfg["max_entries"],
        cooldown=cfg["cooldown"],
        use_tape=True,
        take_profit_pct=cfg["tp"],
        rev_spot_pct=cfg["rev"],
        clock_times=F.CLOCK_TIMES_1M,
    )
    taken = log.dropna(subset=["entry_clock"]).copy()
    stats = R.summarize(taken, days)
    print(
        f"MAIN Jun-Jul: sum={stats['sum_ret_pct']:.4f} dd={stats['max_dd']:.4f} "
        f"n={stats['n_trades']} tr={stats['trade_rate']:.3f} wr={stats['winrate']:.3f}",
        flush=True,
    )
    if stats["by_week"]:
        print(pd.DataFrame(stats["by_week"]).to_string(index=False), flush=True)

    ts_path = C.BT_DIR / "scored_preds_10_15_20_30m_jun_jul2026.parquet"
    if ts_path.exists():
        ts = pd.read_parquet(ts_path)
        cols = ["Datetime", "side", "wing_k", *[f"pred_p_{h}" for h in C.HORIZONS]]
        m = scored.merge(ts[cols], on=["Datetime", "side", "wing_k"], suffixes=("_main", "_test"))
        for h in C.HORIZONS:
            a, b = m[f"pred_p_{h}_main"], m[f"pred_p_{h}_test"]
            diff = (a - b).abs()
            print(
                f"pred_p_{h}: exact={(diff < 1e-12).mean():.4f} "
                f"max_abs={float(diff.max()):.6g} mean_abs={float(diff.mean()):.6g}",
                flush=True,
            )
    print("NEW was: sum=6.5309 dd=-7.6841 n=5", flush=True)


if __name__ == "__main__":
    main()
