"""Build a detailed trade sheet for the locked month-adaptive 5m-SL backtest.

Writes:
  - trade_sheet_all.csv / trade_sheet_unseen.csv / trade_sheet_tune.csv
  - trade_sheet.xlsx  (Parameters + Trades_ALL / UNSEEN / TUNE) when openpyxl available
  - trade_sheet_meta.json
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

ENTRY_FEATS = [
    "ExpiryDate",
    "entry_hm",
    "p90",
    "score",
    "return_120m_pct",
    "path_eff",
    "path_eff_30m",
    "path_eff_1h",
    "move_vs_r5",
    "broke_sess_high",
    "broke_sess_low",
    "broke_roll15_high",
    "broke_roll15_low",
    "mins_below_support_15",
    "mins_above_resist_15",
    "break_up_age_min",
    "break_dn_age_min",
    "oot_monday",
    "val_thr120",
    "val_thr_path",
]


def points_from_return_pct(ret: float) -> float:
    return float(ret) / 100.0 * CAP / LOT


def pnl_rupees_from_return_pct(ret: float) -> float:
    return float(ret) / 100.0 * CAP


def build_trade_sheet(
    trades: pd.DataFrame,
    entries: pd.DataFrame,
    *,
    thr: pd.Series | None = None,
    thr_by_trade_id: pd.Series | None = None,
    params: dict | None = None,
) -> pd.DataFrame:
    if trades is None or trades.empty:
        return pd.DataFrame()

    t = trades.copy()
    t["entry_datetime"] = pd.to_datetime(t["entry_datetime"])
    t["exit_datetime"] = pd.to_datetime(t["exit_datetime"])
    t["TradeDate"] = pd.to_datetime(t["TradeDate"])
    t["return_pct"] = pd.to_numeric(t["return_pct"], errors="coerce")

    e = entries.copy()
    e["trade_id"] = e["trade_id"].astype(int)
    keep = ["trade_id"] + [c for c in ENTRY_FEATS if c in e.columns]
    # avoid duplicate cols already on trades
    for c in ("wing_k", "p120", "pe_strike", "ce_strike", "entry_datetime", "TradeDate", "year", "month"):
        if c in keep and c != "trade_id":
            # still useful from entries if missing on trades
            pass
    feat = e[keep].drop_duplicates("trade_id", keep="last")
    out = t.merge(feat, on="trade_id", how="left", suffixes=("", "_entry"))

    # thr applied at entry
    if thr_by_trade_id is not None:
        out["thr_entry"] = out["trade_id"].map(thr_by_trade_id).astype(float)
    elif thr is not None and "trade_id" in entries.columns:
        # thr aligned to entries index
        tmp = pd.DataFrame({"trade_id": entries["trade_id"].astype(int), "thr_entry": thr.reindex(entries.index).astype(float)})
        out["thr_entry"] = out["trade_id"].map(tmp.drop_duplicates("trade_id").set_index("trade_id")["thr_entry"])
    else:
        out["thr_entry"] = np.nan

    out["p120_minus_thr"] = pd.to_numeric(out.get("p120"), errors="coerce") - pd.to_numeric(
        out["thr_entry"], errors="coerce"
    )
    out["sr_mins_15"] = (
        pd.to_numeric(out.get("mins_below_support_15"), errors="coerce").fillna(0)
        + pd.to_numeric(out.get("mins_above_resist_15"), errors="coerce").fillna(0)
    )
    out["hold_minutes"] = (
        (out["exit_datetime"] - out["entry_datetime"]).dt.total_seconds() / 60.0
    )
    out["entry_clock"] = out["entry_datetime"].dt.strftime("%H:%M")
    out["exit_clock"] = out["exit_datetime"].dt.strftime("%H:%M")
    out["premium_points"] = out["return_pct"].map(points_from_return_pct)
    out["pnl_rupees"] = out["return_pct"].map(pnl_rupees_from_return_pct)
    out["win"] = (out["return_pct"] > 0).astype(int)
    out["is_sl"] = (out["exit_reason"].astype(str) == "stop_loss_5m").astype(int)
    out["split"] = [
        "UNSEEN" if (int(y), int(m)) in UNSEEN_YM else "TUNE"
        for y, m in zip(out["year"].astype(int), out["month"].astype(int))
    ]

    # stamp locked strategy params (repeated for filterability in Excel)
    p = params or {}
    out["strat_tag"] = p.get("tag", "")
    out["strat_thr_mode"] = p.get("thr_mode", "")
    out["strat_thr_lookback_days"] = p.get("thr_lookback_days", np.nan)
    out["strat_thr_base"] = p.get("thr_base", np.nan)
    out["strat_thr_shrink_a"] = p.get("thr_shrink_a", np.nan)
    out["strat_thr_floor"] = p.get("thr_floor", np.nan)
    out["strat_thr_path"] = p.get("thr_path", np.nan)
    out["strat_sl_5m"] = p.get("sl_5m", np.nan)
    out["strat_max_sr_mins_15"] = p.get("max_sr_mins_15", np.nan)
    out["strat_max_n"] = p.get("max_n", np.nan)
    out["strat_cd_min"] = p.get("cd", np.nan)
    out["strat_wings_allow"] = str(p.get("wings_allow", ""))
    out["lot_size"] = LOT
    out["capital_base"] = CAP
    out["slippage_entry_pct"] = 0.5
    out["slippage_exit_pct"] = 0.5

    col_order = [
        "trade_id",
        "split",
        "TradeDate",
        "year",
        "month",
        "entry_i",
        "entry_datetime",
        "entry_clock",
        "exit_datetime",
        "exit_clock",
        "hold_minutes",
        "exit_reason",
        "is_sl",
        "wing_k",
        "pe_strike",
        "ce_strike",
        "ExpiryDate",
        "p90",
        "p120",
        "thr_entry",
        "p120_minus_thr",
        "return_pct",
        "premium_points",
        "pnl_rupees",
        "win",
        "return_120m_pct",
        "sr_mins_15",
        "mins_below_support_15",
        "mins_above_resist_15",
        "broke_sess_high",
        "broke_sess_low",
        "broke_roll15_high",
        "broke_roll15_low",
        "path_eff",
        "path_eff_30m",
        "path_eff_1h",
        "move_vs_r5",
        "oot_monday",
        "val_thr120",
        "val_thr_path",
        "strat_tag",
        "strat_thr_mode",
        "strat_thr_lookback_days",
        "strat_thr_base",
        "strat_thr_shrink_a",
        "strat_thr_floor",
        "strat_thr_path",
        "strat_sl_5m",
        "strat_max_sr_mins_15",
        "strat_max_n",
        "strat_cd_min",
        "strat_wings_allow",
        "lot_size",
        "capital_base",
        "slippage_entry_pct",
        "slippage_exit_pct",
    ]
    cols = [c for c in col_order if c in out.columns] + [
        c for c in out.columns if c not in col_order
    ]
    return out[cols].sort_values(["entry_datetime", "entry_i", "trade_id"]).reset_index(drop=True)


def params_table(params: dict) -> pd.DataFrame:
    rows = [{"parameter": k, "value": json.dumps(v) if isinstance(v, (dict, list)) else v} for k, v in params.items()]
    return pd.DataFrame(rows)


def save_trade_sheet(
    out_dir: Path,
    *,
    sheet_all: pd.DataFrame,
    params: dict,
    sheet_unseen: pd.DataFrame | None = None,
    sheet_tune: pd.DataFrame | None = None,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}

    p_all = out_dir / "trade_sheet_all.csv"
    sheet_all.to_csv(p_all, index=False)
    written["trade_sheet_all.csv"] = p_all

    if sheet_unseen is None:
        sheet_unseen = sheet_all.loc[sheet_all["split"] == "UNSEEN"].copy() if len(sheet_all) else pd.DataFrame()
    if sheet_tune is None:
        sheet_tune = sheet_all.loc[sheet_all["split"] == "TUNE"].copy() if len(sheet_all) else pd.DataFrame()

    p_u = out_dir / "trade_sheet_unseen.csv"
    p_t = out_dir / "trade_sheet_tune.csv"
    sheet_unseen.to_csv(p_u, index=False)
    sheet_tune.to_csv(p_t, index=False)
    written["trade_sheet_unseen.csv"] = p_u
    written["trade_sheet_tune.csv"] = p_t

    meta = {
        "n_all": int(len(sheet_all)),
        "n_unseen": int(len(sheet_unseen)),
        "n_tune": int(len(sheet_tune)),
        "sum_ret_all": float(pd.to_numeric(sheet_all["return_pct"], errors="coerce").sum()) if len(sheet_all) else 0.0,
        "sum_ret_unseen": float(pd.to_numeric(sheet_unseen["return_pct"], errors="coerce").sum()) if len(sheet_unseen) else 0.0,
        "params": params,
        "columns": list(sheet_all.columns),
        "note": "Detailed trade sheet for locked week60 a=0.70 stack; returns include 0.5%/0.5% slippage.",
    }
    p_meta = out_dir / "trade_sheet_meta.json"
    p_meta.write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    written["trade_sheet_meta.json"] = p_meta

    xlsx = out_dir / "trade_sheet.xlsx"
    try:
        with pd.ExcelWriter(xlsx, engine="openpyxl") as xw:
            params_table(params).to_excel(xw, sheet_name="Parameters", index=False)
            sheet_all.to_excel(xw, sheet_name="Trades_ALL", index=False)
            sheet_tune.to_excel(xw, sheet_name="Trades_TUNE", index=False)
            sheet_unseen.to_excel(xw, sheet_name="Trades_UNSEEN", index=False)
        written["trade_sheet.xlsx"] = xlsx
    except Exception as exc:  # noqa: BLE001
        print("Excel export skipped:", exc, flush=True)

    return written


def main() -> None:
    repo = B.find_repo_dir()
    out = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl"
    )
    enr = (
        repo
        / "data"
        / "backtests"
        / "v1"
        / "nifty"
        / "strangle_fwd_path_3model_rolling_6m_sl_finetune_trend"
        / "scored_book_trend"
    )
    params_path = out / "best_params.json"
    trades_path = out / "trades_all.csv"
    thr_path = out / "thr_week_lb60d_a070_floor075.parquet"

    if not trades_path.exists():
        raise SystemExit(f"Missing {trades_path}; run lock/backtest first")

    params = json.loads(params_path.read_text(encoding="utf-8")) if params_path.exists() else {}
    trades = pd.read_csv(trades_path)
    entries = pd.read_parquet(enr / "scored_entries_trend.parquet")

    thr_by_id = None
    if thr_path.exists():
        tdf = pd.read_parquet(thr_path)
        col = "thr_applied" if "thr_applied" in tdf.columns else "thr"
        thr_by_id = tdf.set_index("trade_id")[col].astype(float)

    sheet = build_trade_sheet(trades, entries, thr_by_trade_id=thr_by_id, params=params)
    written = save_trade_sheet(out, sheet_all=sheet, params=params)
    print("Wrote trade sheet:", flush=True)
    for k, p in written.items():
        print(" ", k, "->", p, flush=True)
    print(
        f"n={len(sheet)} sum_ret={sheet['return_pct'].sum():.2f} "
        f"UNSEEN={int((sheet['split']=='UNSEEN').sum())}",
        flush=True,
    )


if __name__ == "__main__":
    main()
