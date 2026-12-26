"""
Weekly training job for the one-leg buy-next API (run after the Friday close).

Flow (idempotent — running it twice never duplicates data or models):
  1) Compact live day-parquet shards (housekeeping).
  2) Catch up data through the Friday before the prediction Monday:
       raw NIFTY_OPTION_{year} -> NIFTY_OPTION_PROCESSED_{year}  (only minutes newer than PROCESSED)
       target   (only trade days / minutes not already labelled — normally the daily
                 EOD job has done this already, so this is a no-op)
       combine  (only target minutes not already featured; existing combine rows reused)
  3) Verify the last week is present in PROCESSED, target and combine.
  4) Train the prediction week's 4 horizon models from the existing target + combine
     files (TRAIN_MONTHS rolling window, same code/params as the pipeline notebook)
     and publish them to MODEL_DIR/<OOT Monday>/{10m,15m,20m,30m}/ for POST /models/load.

Nothing is rebuilt from scratch. A week that already has all horizon models is skipped
unless force=True.

Logs (append-only) under data/api_logs/v1/nifty/directional_buy/weekly_train/:
  weekly_train.log    readable step lines for every run (START / step results / SUCCESS|FAILED)
  runs.jsonl          one JSON summary per finished run
  last_status.json    latest run status (running / success / failed) — quick health check
  runs/<run_id>.log   full console output of that run (incl. joined-load + per-horizon progress)
A `weekly_train` event is also appended to the API events.jsonl / events.log.

CLI:
  python weekly_train_job.py --plan-only
  python weekly_train_job.py
  python weekly_train_job.py --oot-monday 2026-12-28 --force
  python weekly_train_job.py --status
"""
from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import pickle
import re
import shutil
import subprocess
import sys
import threading
import traceback
from datetime import datetime
from datetime import time as dt_time
from pathlib import Path
from time import perf_counter
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from config import (
    DATA_SOURCE_MODE,
    HORIZONS,
    LIVE_CUTOVER_DATE,
    LIVE_PARQUET_DIR,
    MODEL_DIR,
    REPO_DIR,
    WEEKLY_PIPELINE_NOTEBOOK,
)

IST = ZoneInfo("Asia/Kolkata")
MARKET_CLOSE_IST = dt_time(15, 30)
API_DIR = Path(__file__).resolve().parent
FEATURES_LIB_DIR = API_DIR.parent / "features"
TRAIN_RUNS_DIR = Path(LIVE_PARQUET_DIR) / "train_runs"
LOCK_PATH = TRAIN_RUNS_DIR / "weekly_train.lock"

LOG_DIR = REPO_DIR / "data" / "api_logs" / "v1" / "nifty" / "directional_buy" / "weekly_train"
RUN_LOG_DIR = LOG_DIR / "runs"
STATUS_PATH = LOG_DIR / "last_status.json"

# A week counts as published only when every horizon has these files.
MODEL_FILES = ("lgbm_binary_pos.pkl", "features.csv", "summary.json")

_job_lock = threading.Lock()
_last_run: dict[str, Any] = {"status": "never_run"}

log = logging.getLogger("weekly_train")


def last_run() -> dict[str, Any]:
    return dict(_last_run)


# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
class _ISTFormatter(logging.Formatter):
    def formatTime(self, record, datefmt=None):  # noqa: N802 (logging API name)
        return datetime.fromtimestamp(record.created, IST).strftime("%Y-%m-%d %H:%M:%S")


class _Tee:
    """Mirror stdout into the per-run log so library prints are captured too."""

    def __init__(self, *streams):
        self._streams = streams

    def write(self, data):
        for s in self._streams:
            s.write(data)
        return len(data)

    def flush(self):
        for s in self._streams:
            s.flush()


def _setup_logging(run_id: str) -> tuple[Path, Any]:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    RUN_LOG_DIR.mkdir(parents=True, exist_ok=True)
    run_log = RUN_LOG_DIR / f"{run_id}.log"
    run_fh = run_log.open("a", encoding="utf-8")
    sys.stdout = _Tee(sys.__stdout__, run_fh)

    fmt = _ISTFormatter("%(asctime)s | %(levelname)s | %(message)s")
    log.handlers.clear()
    log.setLevel(logging.INFO)
    log.propagate = False
    main_fh = logging.FileHandler(LOG_DIR / "weekly_train.log", encoding="utf-8")
    console = logging.StreamHandler(sys.stdout)
    for h in (main_fh, console):
        h.setFormatter(fmt)
        log.addHandler(h)
    return run_log, run_fh


def _write_status(status: dict[str, Any]) -> None:
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        tmp = STATUS_PATH.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(status, indent=2, default=str), encoding="utf-8")
        os.replace(tmp, STATUS_PATH)
    except Exception:
        pass


def read_last_status() -> dict[str, Any]:
    try:
        return json.loads(STATUS_PATH.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {"status": "never_run"}
    except Exception as e:
        return {"status": "unknown", "error": f"cannot read {STATUS_PATH}: {e}"}


def _run_summary(result: dict[str, Any]) -> dict[str, Any]:
    steps = {s.get("step"): s.get("result") or {} for s in result.get("steps") or []}
    refresh = steps.get("refresh_processed_target_combine") or {}
    trained = steps.get("train_oot_week") or {}
    return {
        "run_id": result.get("run_id"),
        "status": "success" if result.get("ok") else "failed",
        "ok": bool(result.get("ok")),
        "oot_monday": result.get("oot_monday"),
        "train_end": result.get("train_end"),
        "started_at": result.get("started_at"),
        "finished_at": result.get("finished_at"),
        "seconds": result.get("seconds"),
        "train": result.get("train"),
        "force": result.get("force"),
        "processed_appended_rows": (refresh.get("processed") or {}).get("appended_rows"),
        "target_days_written": (refresh.get("target") or {}).get("n_wrote"),
        "combine_rows_appended": (refresh.get("combine") or {}).get("n_missing_rows"),
        "training_skipped": trained.get("skipped"),
        "published_week_dir": result.get("published_week_dir"),
        "horizons": trained.get("horizons"),
        "error": result.get("error"),
        "run_log": result.get("run_log"),
        "manifest": result.get("manifest"),
        "pid": result.get("pid"),
    }


def _record_finished_run(result: dict[str, Any]) -> dict[str, Any]:
    """Append runs.jsonl, refresh last_status.json, and log a `weekly_train` API event."""
    summary = _run_summary(result)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with (LOG_DIR / "runs.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(summary, default=str) + "\n")
    except Exception:
        pass
    _write_status(summary)
    try:
        from api_event_log import log_event

        log_event("weekly_train", ok=summary["ok"], detail={k: v for k, v in summary.items() if k != "horizons"})
    except Exception:
        pass
    return summary


def _replace_assign(src: str, name: str, value_expr: str) -> str:
    """Replace `NAME = ...` or annotated `NAME: T = ...` assignment lines."""
    pat = re.compile(
        rf"^(\s*{re.escape(name)}(?:\s*:\s*[^=]+)?\s*=\s*).*$",
        re.M,
    )
    if not pat.search(src):
        return src
    return pat.sub(rf"\g<1>{value_expr}", src, count=1)


# ---------------------------------------------------------------------------
# Calendar
# ---------------------------------------------------------------------------
def monday_of(ts: pd.Timestamp | str) -> pd.Timestamp:
    d = pd.Timestamp(ts).normalize()
    return d - pd.Timedelta(days=int(d.weekday()))


def _asof_now(asof: str | None) -> datetime:
    if asof is None:
        return datetime.now(IST)
    # An explicit as-of date is treated as end of that day (market closed).
    return datetime.combine(pd.Timestamp(asof).date(), dt_time(23, 59), IST)


def last_completed_friday(asof: str | None = None) -> pd.Timestamp:
    """Most recent Friday whose session has closed (Friday before 15:30 IST → previous Friday)."""
    now = _asof_now(asof)
    d = pd.Timestamp(now.date())
    back = (int(d.weekday()) - 4) % 7
    if back == 0 and now.time() < MARKET_CLOSE_IST:
        back = 7
    return d - pd.Timedelta(days=back)


def next_prediction_oot_monday(asof: str | None = None) -> pd.Timestamp:
    """Prediction week = Monday after the last completed Friday."""
    return last_completed_friday(asof) + pd.Timedelta(days=3)


def training_end_for(oot_monday: pd.Timestamp) -> pd.Timestamp:
    """Rolling train_end = Friday before the OOT Monday (same as the notebook)."""
    return monday_of(oot_monday) - pd.Timedelta(days=3)


def week_is_complete(week_dir: Path, horizons: tuple[str, ...] = HORIZONS) -> bool:
    if not week_dir.is_dir():
        return False
    return all((week_dir / h / name).is_file() for h in horizons for name in MODEL_FILES)


# ---------------------------------------------------------------------------
# Data catch-up (append-only, no duplicates)
# ---------------------------------------------------------------------------
def _combine_lib():
    if str(FEATURES_LIB_DIR) not in sys.path:
        sys.path.insert(0, str(FEATURES_LIB_DIR))
    import combine_one_leg_0945_1400_next_nearest_lib as one_leg

    return one_leg


def refresh_data_through(through: pd.Timestamp) -> dict[str, Any]:
    """PROCESSED from raw, then missing target minutes, then missing combine minutes."""
    from processed_options_lib import update_processed_latest_year
    from target_one_leg_lib import catch_up_target_through

    through = pd.Timestamp(through).normalize()
    out: dict[str, Any] = {"through": str(through.date())}

    log.info("PROCESSED: appending raw minutes newer than PROCESSED ...")
    proc = update_processed_latest_year()
    out["processed"] = proc
    log.info(
        "PROCESSED: ok=%s appended_rows=%s note=%s",
        proc.get("ok", True), proc.get("appended_rows"), proc.get("note"),
    )
    if not proc.get("ok", True):
        out["ok"] = False
        out["error"] = "PROCESSED update failed"
        return out

    log.info("TARGET: labelling missing days through %s ...", through.date())
    tgt = catch_up_target_through(through)
    out["target"] = tgt
    log.info(
        "TARGET: ok=%s wrote_days=%s skipped_days=%s failed_days=%s latest=%s",
        tgt.get("ok", True),
        [d["trade_date"] for d in tgt.get("wrote_days", [])],
        tgt.get("n_skipped"),
        [d["trade_date"] for d in tgt.get("failed_days", [])],
        tgt.get("latest_labelled_after") or tgt.get("latest_labelled_before"),
    )
    if not tgt.get("ok", True):
        out["ok"] = False
        out["error"] = "target catch-up failed"
        return out

    log.info("COMBINE: appending missing combine minutes through %s ...", through.date())
    comb = _combine_lib().catch_up_combine_through(through, repo=REPO_DIR)
    out["combine"] = comb
    out["ok"] = bool(comb.get("ok", True))
    log.info(
        "COMBINE: ok=%s appended_rows=%s files=%s latest=%s",
        comb.get("ok", True),
        comb.get("n_missing_rows"),
        [Path(f["path"]).name for f in comb.get("wrote_files", [])],
        comb.get("latest_combine_after") or comb.get("latest_combine_before"),
    )
    if not out["ok"]:
        out["error"] = "combine catch-up failed"
    return out


def check_week_coverage(train_end: pd.Timestamp) -> dict[str, Any]:
    """The week ending at train_end must be in PROCESSED, target and combine."""
    from target_one_leg_lib import latest_labelled_trade_date, processed_trade_dates_between

    train_end = pd.Timestamp(train_end).normalize()
    week_mon = monday_of(train_end)
    days = processed_trade_dates_between(week_mon, train_end)
    last_session = days[-1] if days else None
    tgt_latest = latest_labelled_trade_date()
    comb_latest = _combine_lib().latest_combine_datetime(REPO_DIR)
    comb_day = None if comb_latest is None else pd.Timestamp(comb_latest).normalize()

    out: dict[str, Any] = {
        "week": f"{week_mon.date()}..{train_end.date()}",
        "processed_sessions": [str(d.date()) for d in days],
        "last_session": None if last_session is None else str(last_session.date()),
        "target_latest": None if tgt_latest is None else str(tgt_latest.date()),
        "combine_latest": None if comb_latest is None else str(comb_latest),
    }
    if last_session is None:
        out["ok"] = False
        out["error"] = (
            f"no PROCESSED option sessions in {out['week']} — promote raw options "
            "(promote_algotrading_daily_to_raw.py) before the weekly train"
        )
        return out
    missing = []
    if tgt_latest is None or tgt_latest < last_session:
        missing.append(f"target (latest {out['target_latest']})")
    if comb_day is None or comb_day < last_session:
        missing.append(f"combine (latest {out['combine_latest']})")
    out["ok"] = not missing
    if missing:
        out["error"] = f"not through last session {last_session.date()}: " + ", ".join(missing)
    if last_session != train_end:
        out["note"] = (
            f"last session {last_session.date()} is before {train_end.date()} "
            "(Friday holiday or Friday data not promoted yet)"
        )
    return out


# ---------------------------------------------------------------------------
# Training (code + params taken from the pipeline notebook for parity)
# ---------------------------------------------------------------------------
def _cell_with(cells: list[str], marker: str) -> str:
    for src in cells:
        if marker in src:
            return src
    raise RuntimeError(f"pipeline notebook cell with {marker!r} not found: {WEEKLY_PIPELINE_NOTEBOOK}")


def _notebook_namespace(model_dir: Path) -> dict[str, Any]:
    """Exec the notebook's Part C config, joined loader and train helpers (no training loop)."""
    import lightgbm as lgb

    nb = json.loads(Path(WEEKLY_PIPELINE_NOTEBOOK).read_text(encoding="utf-8"))
    cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]

    config_src = _replace_assign(
        _cell_with(cells, "LGBM_PARAMS = {"), "MODEL_GROUP", repr(model_dir.name)
    )
    loader_src = _cell_with(cells, "def load_joined(")
    cut = loader_src.find("\nREBUILD_JOINED_CACHE")
    if cut < 0:
        raise RuntimeError("could not isolate load_joined helpers from pipeline notebook")
    loader_src = loader_src[:cut]
    helpers_src = _cell_with(cells, "def train_binary(")

    g: dict[str, Any] = {
        "__name__": "weekly_train_notebook",
        "gc": gc,
        "json": json,
        "pickle": pickle,
        "sys": sys,
        "dt_time": dt_time,
        "Path": Path,
        "perf_counter": perf_counter,
        "lgb": lgb,
        "np": np,
        "pd": pd,
        "REPO_DIR": REPO_DIR,
        "NIFTY_DIR": REPO_DIR / "data" / "features" / "v1" / "nifty",
    }
    for src in (config_src, loader_src, helpers_src):
        exec(compile(src, str(WEEKLY_PIPELINE_NOTEBOOK), "exec"), g)
    if Path(g["MODEL_DIR"]).resolve() != Path(model_dir).resolve():
        raise RuntimeError(f"notebook MODEL_DIR {g['MODEL_DIR']} != API MODEL_DIR {model_dir}")
    return g


def train_oot_week(
    oot_monday: pd.Timestamp | str,
    *,
    model_dir: Path = MODEL_DIR,
    force: bool = False,
) -> dict[str, Any]:
    """Train + publish MODEL_DIR/<oot_monday>/{10m,15m,20m,30m} from existing target + combine."""
    model_dir = Path(model_dir)
    oot = monday_of(oot_monday)
    tag = oot.strftime("%Y-%m-%d")
    final_dir = model_dir / tag
    out: dict[str, Any] = {"oot_monday": tag, "model_week_dir": str(final_dir)}

    if week_is_complete(final_dir) and not force:
        out.update(ok=True, skipped=True, note=f"models already published for {tag} (use force to retrain)")
        log.info("TRAIN %s: SKIPPED — all horizons already published in %s", tag, final_dir)
        return out

    t_all = perf_counter()
    g = _notebook_namespace(model_dir)
    train_end = oot - pd.Timedelta(days=3)
    train_start = train_end - pd.DateOffset(months=int(g["TRAIN_MONTHS"]))
    out.update(train_start=str(pd.Timestamp(train_start).date()), train_end=str(train_end.date()))
    log.info(
        "TRAIN %s: loading joined target+combine %s .. %s (%s features)",
        tag, out["train_start"], out["train_end"], len(g["FEATURE_COLS"]),
    )

    # Join only the quarters covering the train window; cache in a scratch dir, not MODEL_DIR.
    scratch = TRAIN_RUNS_DIR / f"_joined_cache_{tag}"
    scratch.mkdir(parents=True, exist_ok=True)
    g["MODEL_DIR"] = scratch
    g["REBUILD_JOINED_CACHE"] = True
    try:
        raw = g["load_joined"](train_start, train_end)
    finally:
        g["MODEL_DIR"] = model_dir
        shutil.rmtree(scratch, ignore_errors=True)

    feature_cols = g["FEATURE_COLS"]
    missing_feats = [c for c in feature_cols if c not in raw.columns]
    if missing_feats:
        raise KeyError(f"combine missing model features: {missing_feats[:20]}")

    train_df = raw.loc[
        (raw["TradeDate"] >= pd.Timestamp(train_start).normalize())
        & (raw["TradeDate"] <= train_end.normalize())
    ].copy()
    del raw
    gc.collect()
    n_days = int(train_df["TradeDate"].nunique())
    if n_days < 2:
        raise ValueError(f"not enough train days for {tag}: {n_days}")
    out.update(
        n_train_days=n_days,
        data_first_day=str(pd.Timestamp(train_df["TradeDate"].min()).date()),
        data_last_day=str(pd.Timestamp(train_df["TradeDate"].max()).date()),
    )
    log.info(
        "TRAIN %s: rows=%s days=%s (%s .. %s)",
        tag, len(train_df), n_days, out["data_first_day"], out["data_last_day"],
    )

    fit_df, val_df, n_fit_days, n_val_days = g["split_fit_val"](train_df)
    tdays = pd.to_datetime(train_df["TradeDate"]).dt.normalize()
    train_mondays = (tdays - pd.to_timedelta(tdays.dt.dayofweek, unit="D")).drop_duplicates().sort_values()

    tmp_dir = model_dir / f"_weekly_tmp_{tag}"
    shutil.rmtree(tmp_dir, ignore_errors=True)
    horizons_out: list[dict[str, Any]] = []
    try:
        for h in g["HORIZON_SPECS"]:
            t0 = perf_counter()
            key, tr, lc = h["key"], h["target_return"], h["label_col"]
            thr_h = float(h.get("pos_threshold", g["POS_THRESHOLD"]))

            X_fit, y_fit, w_fit = g["xy_w"](fit_df, lc, anchor=train_end)
            X_val, y_val, w_val = g["xy_w"](val_df, lc, anchor=train_end)
            if len(y_fit) == 0 or len(y_val) == 0:
                raise ValueError(f"{tag}/{key}: empty labelled set fit={len(y_fit)} val={len(y_val)}")
            n_pos_fit = int((y_fit == 1).sum())
            n_neg_fit = int((y_fit == 0).sum())
            spw = (
                float(n_neg_fit) / float(n_pos_fit)
                if (g["USE_SCALE_POS_WEIGHT"] and n_pos_fit > 0)
                else None
            )
            model = g["train_binary"](X_fit, y_fit, X_val, y_val, w_fit, w_val, scale_pos_weight=spw)

            scored_val = (
                val_df.loc[pd.to_numeric(val_df[lc], errors="coerce").notna()].copy().reset_index(drop=True)
            )
            scored_val[g["PRED_COL"]] = g["predict_proba"](model, X_val)
            sweep_val = g["threshold_sweep"](scored_val, g["PRED_COL"], lc, tr)
            pick = g["pick_threshold"](sweep_val)
            chosen = float(pick.get("thr", g["DECISION_THRESHOLD"]))

            hd = tmp_dir / key
            hd.mkdir(parents=True, exist_ok=True)
            sweep_val.to_csv(hd / "threshold_sweep_val.csv", index=False)
            with open(hd / "lgbm_binary_pos.pkl", "wb") as f:
                pickle.dump(
                    {
                        "model": model,
                        "features": feature_cols,
                        "categorical_features": g["CAT_FEATURES"],
                        "label": lc,
                        "target_return": tr,
                        "pos_threshold": thr_h,
                        "decision_threshold": float(g["DECISION_THRESHOLD"]),
                        "best_iteration": int(model.best_iteration or 0),
                        "lgbm_params": g["LGBM_PARAMS"],
                        "horizon": key,
                        "oot_monday": tag,
                        "train_start": str(pd.Timestamp(train_df["TradeDate"].min()).date()),
                        "train_end": str(train_end.date()),
                        "val_split_mode": g["VAL_SPLIT_MODE"],
                        "fit_frac": g["FIT_FRAC"],
                        "next_nearest_only": g["NEXT_NEAREST_ONLY"],
                        "scale_pos_weight": spw,
                        "side": "BUY",
                    },
                    f,
                )
            pd.Series(feature_cols, name="feature").to_csv(hd / "features.csv", index=False)
            imp = g["feature_importance"](model)
            imp.to_csv(hd / "importance_binary.csv", index=False)
            top20 = imp.head(20).copy()
            top20.to_csv(hd / "top20_features.csv", index=False)
            (hd / "chosen_threshold.json").write_text(
                json.dumps(
                    {"chosen_thr": chosen, "rule": pick.get("rule"), "pos_threshold": thr_h, "horizon": key},
                    indent=2,
                ),
                encoding="utf-8",
            )
            pd.DataFrame(
                [{"oot_monday": tag, "horizon": key, **g["thr_for_winrate"](sweep_val, t)} for t in g["WINRATE_TARGETS"]]
            ).to_csv(hd / "val_thr_for_target_winrate.csv", index=False)

            summary = {
                "oot_monday": tag,
                "oot_friday": str((oot + pd.Timedelta(days=4)).date()),
                "horizon": key,
                "target_return": tr,
                "pos_threshold": thr_h,
                "train_start": str(pd.Timestamp(train_df["TradeDate"].min()).date()),
                "train_end": str(train_end.date()),
                "train_week_start": str(pd.Timestamp(train_mondays.iloc[0]).date()),
                "train_week_end": str(pd.Timestamp(train_mondays.iloc[-1]).date()),
                "n_train_weeks": int(len(train_mondays)),
                "pos_rate_train": float(pd.to_numeric(train_df[lc], errors="coerce").mean()),
                "pos_rate_fit": float(pd.to_numeric(fit_df[lc], errors="coerce").mean()),
                "pos_rate_val": float(pd.to_numeric(val_df[lc], errors="coerce").mean()),
                "pos_rate_oot": None,
                "n_fit_rows": int(len(X_fit)),
                "n_val_rows": int(len(X_val)),
                "n_oot_rows": 0,
                "n_fit_days": int(n_fit_days),
                "n_val_days": int(n_val_days),
                "best_iteration": int(model.best_iteration or 0),
                "scale_pos_weight": float(spw) if spw is not None else None,
                "chosen_thr": chosen,
                "chosen_rule": pick.get("rule"),
                "val_winrate": float(pick.get("winrate", np.nan)),
                "val_trade_rate": float(pick.get("trade_rate", np.nan)),
                "val_mean_ret": float(pick.get("mean_ret", np.nan)),
                "oot_winrate_at_chosen": None,
                "oot_trade_rate_at_chosen": None,
                "oot_mean_ret_at_chosen": None,
                "top_feature": str(top20.iloc[0]["feature"]) if len(top20) else None,
                "top1_gain_share": float(top20.iloc[0]["gain_share"]) if len(top20) else None,
                "trained_by": "weekly_train_job",
                "seconds": round(perf_counter() - t0, 1),
            }
            (hd / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            horizons_out.append(
                {k: summary[k] for k in ("horizon", "best_iteration", "chosen_thr", "val_winrate", "val_trade_rate", "seconds")}
            )
            log.info(
                "TRAIN %s/%s: trees=%s thr=%.2f val_winrate=%.3f val_trade_rate=%.3f fit_rows=%s val_rows=%s (%ss)",
                tag, key, summary["best_iteration"], chosen, summary["val_winrate"],
                summary["val_trade_rate"], summary["n_fit_rows"], summary["n_val_rows"], summary["seconds"],
            )
            del model, X_fit, X_val, scored_val, sweep_val
            gc.collect()

        if not week_is_complete(tmp_dir):
            raise RuntimeError(f"incomplete horizon files under {tmp_dir}")

        # Publish only a complete week; keep any replaced week for audit.
        if final_dir.exists():
            backup = model_dir / "_replaced_weeks" / f"{tag}_{datetime.now(IST):%Y%m%d_%H%M%S}"
            backup.parent.mkdir(parents=True, exist_ok=True)
            os.replace(final_dir, backup)
            out["replaced_backup"] = str(backup)
            log.info("PUBLISH %s: previous week folder moved to %s", tag, backup)
        os.replace(tmp_dir, final_dir)
        log.info("PUBLISH %s: models saved to %s", tag, final_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    out.update(
        ok=week_is_complete(final_dir),
        skipped=False,
        horizons=horizons_out,
        seconds=round(perf_counter() - t_all, 1),
    )
    return out


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _resolve_oot(oot_monday: str | None, asof: str | None) -> pd.Timestamp:
    return monday_of(oot_monday) if oot_monday else next_prediction_oot_monday(asof)


def plan_weekly_train(*, oot_monday: str | None = None, asof: str | None = None) -> dict[str, Any]:
    """Read-only: what the job would train and whether data is ready."""
    from target_one_leg_lib import latest_labelled_trade_date, latest_processed_trade_date

    oot = _resolve_oot(oot_monday, asof)
    train_end = training_end_for(oot)
    week_dir = Path(MODEL_DIR) / oot.strftime("%Y-%m-%d")
    comb_latest = _combine_lib().latest_combine_datetime(REPO_DIR)
    proc_latest = latest_processed_trade_date()
    tgt_latest = latest_labelled_trade_date()
    return {
        "oot_monday": str(oot.date()),
        "train_end": str(train_end.date()),
        "model_week_dir": str(week_dir),
        "already_published": week_is_complete(week_dir),
        "processed_latest": None if proc_latest is None else str(proc_latest.date()),
        "target_latest": None if tgt_latest is None else str(tgt_latest.date()),
        "combine_latest": None if comb_latest is None else str(comb_latest),
        "coverage_after_catchup_needed": check_week_coverage(train_end),
    }


def _run_inline(
    *,
    oot_monday: str | None,
    asof: str | None,
    train: bool,
    force: bool,
) -> dict[str, Any]:
    from live_parquet_store import compact_live_parquets, status as live_parquet_status

    started = datetime.now(IST).isoformat()
    oot = _resolve_oot(oot_monday, asof)
    train_end = training_end_for(oot)
    steps: list[dict[str, Any]] = []
    result: dict[str, Any] = {
        "ok": False,
        "started_at": started,
        "oot_monday": str(oot.date()),
        "train_end": str(train_end.date()),
        "model_dir": str(MODEL_DIR),
        "steps": steps,
    }

    log.info(
        "PLAN: prediction OOT week %s | train_end %s | train=%s force=%s | MODEL_DIR=%s",
        oot.date(), train_end.date(), train, force, MODEL_DIR,
    )

    try:
        compact = compact_live_parquets()
        steps.append({"step": "compact_live_parquets", "result": compact})
        log.info("COMPACT: ok=%s", compact.get("ok", True) if isinstance(compact, dict) else True)
    except Exception as e:
        steps.append({"step": "compact_live_parquets", "result": {"ok": False, "error": str(e)}})
        log.warning("COMPACT: failed (continuing): %s", e)

    refresh = refresh_data_through(train_end)
    steps.append({"step": "refresh_processed_target_combine", "result": refresh})
    if not refresh.get("ok"):
        result["error"] = refresh.get("error") or "data catch-up failed"
        log.error("DATA: %s", result["error"])
        return result

    coverage = check_week_coverage(train_end)
    steps.append({"step": "check_week_coverage", "result": coverage})
    log.info(
        "COVERAGE: ok=%s week=%s sessions=%s target_latest=%s combine_latest=%s%s",
        coverage.get("ok"), coverage.get("week"), coverage.get("processed_sessions"),
        coverage.get("target_latest"), coverage.get("combine_latest"),
        f" | {coverage['note']}" if coverage.get("note") else "",
    )
    if not coverage.get("ok"):
        result["error"] = coverage.get("error")
        log.error("COVERAGE: %s", result["error"])
        return result

    if train:
        trained = train_oot_week(oot, model_dir=Path(MODEL_DIR), force=force)
        steps.append({"step": "train_oot_week", "result": trained})
        result["ok"] = bool(trained.get("ok"))
        result["published_week_dir"] = trained.get("model_week_dir")
        if not result["ok"]:
            result["error"] = "training did not publish a complete week"
            log.error("TRAIN: %s", result["error"])
    else:
        result["ok"] = True
        result["note"] = "train=False: data catch-up + coverage check only"
        log.info("TRAIN: not requested (train=False)")

    result["finished_at"] = datetime.now(IST).isoformat()
    result["data_source_mode"] = DATA_SOURCE_MODE
    result["live_cutover_date"] = LIVE_CUTOVER_DATE
    try:
        result["live_parquet"] = live_parquet_status()
    except Exception:
        pass
    return result


def _write_manifest(result: dict[str, Any]) -> str:
    TRAIN_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    fp = TRAIN_RUNS_DIR / f"manifest_{result.get('oot_monday', 'unknown')}.json"
    fp.write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
    return str(fp)


def _run_with_file_lock(*, run_id: str, run_log: Path, **kwargs) -> dict[str, Any]:
    """Cross-process guard so a cron CLI run and a Flask trigger never overlap."""
    import fcntl

    TRAIN_RUNS_DIR.mkdir(parents=True, exist_ok=True)
    with open(LOCK_PATH, "w") as lock_fh:
        try:
            fcntl.flock(lock_fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log.warning("START %s: skipped — another weekly train holds the lock", run_id)
            return {"ok": False, "run_id": run_id, "error": "weekly train already running (lock held)"}

        t0 = perf_counter()
        started = datetime.now(IST).isoformat()
        log.info("=" * 80)
        log.info("START %s | pid=%s | args=%s | run_log=%s", run_id, os.getpid(), kwargs, run_log)
        _write_status(
            {
                "run_id": run_id,
                "status": "running",
                "ok": None,
                "started_at": started,
                "pid": os.getpid(),
                "run_log": str(run_log),
                **kwargs,
            }
        )
        try:
            result = _run_inline(**kwargs)
        except Exception as e:
            oot = _resolve_oot(kwargs.get("oot_monday"), kwargs.get("asof"))
            result = {
                "ok": False,
                "started_at": started,
                "oot_monday": str(oot.date()),
                "train_end": str(training_end_for(oot).date()),
                "error": str(e),
                "traceback": traceback.format_exc(),
            }
            log.exception("FAILED %s: unhandled error", run_id)
        result.update(
            run_id=run_id,
            run_log=str(run_log),
            pid=os.getpid(),
            seconds=round(perf_counter() - t0, 1),
            finished_at=result.get("finished_at") or datetime.now(IST).isoformat(),
            **{k: v for k, v in kwargs.items() if k in ("train", "force")},
        )
        result["manifest"] = _write_manifest({**kwargs, **result})
        summary = _record_finished_run(result)
        if result.get("ok"):
            log.info(
                "SUCCESS %s | OOT %s | published=%s | training_skipped=%s | %.1f min",
                run_id, summary["oot_monday"], summary["published_week_dir"],
                summary["training_skipped"], result["seconds"] / 60,
            )
        else:
            log.error(
                "FAILED %s | OOT %s | error=%s | %.1f min",
                run_id, summary["oot_monday"], summary["error"], result["seconds"] / 60,
            )
        return result


def run_weekly_train(
    *,
    oot_monday: str | None = None,
    asof: str | None = None,
    train: bool = True,
    force: bool = False,
    execute_notebook: bool | None = None,
    timeout_sec: int = 60 * 60 * 6,
) -> dict[str, Any]:
    """
    Entry point for the Flask scheduler and POST /train/weekly.

    Runs the job in a child process so training memory never lands in the API worker.
    `execute_notebook` is accepted as a legacy alias for `train`.
    """
    if execute_notebook is not None:
        train = bool(execute_notebook)
    if not _job_lock.acquire(blocking=False):
        return {"ok": False, "error": "weekly train already running", "last_run": last_run()}

    global _last_run
    _last_run = {"status": "running", "started_at": datetime.now(IST).isoformat()}
    try:
        TRAIN_RUNS_DIR.mkdir(parents=True, exist_ok=True)
        result_fp = TRAIN_RUNS_DIR / f"_result_{os.getpid()}_{threading.get_ident()}.json"
        cmd = [sys.executable, str(Path(__file__).resolve()), "--result-json", str(result_fp)]
        if oot_monday:
            cmd += ["--oot-monday", str(oot_monday)]
        if asof:
            cmd += ["--asof", str(asof)]
        if not train:
            cmd.append("--no-train")
        if force:
            cmd.append("--force")
        try:
            proc = subprocess.run(
                cmd, cwd=str(API_DIR), capture_output=True, text=True, timeout=timeout_sec, check=False
            )
            if result_fp.is_file():
                result = json.loads(result_fp.read_text(encoding="utf-8"))
            else:
                # Child died before recording (e.g. OOM kill) — record the failure here.
                result = {"ok": False, "error": f"weekly train exited {proc.returncode} without a result"}
                result["stderr_tail"] = (proc.stderr or "")[-4000:]
                _record_finished_run({**read_last_status(), **result, "finished_at": datetime.now(IST).isoformat()})
            result["returncode"] = proc.returncode
            result["stdout_tail"] = (proc.stdout or "")[-4000:]
            result["stderr_tail"] = (proc.stderr or "")[-4000:]
        except subprocess.TimeoutExpired:
            result = {"ok": False, "error": f"weekly train timed out after {timeout_sec}s"}
            _record_finished_run({**read_last_status(), **result, "finished_at": datetime.now(IST).isoformat()})
        finally:
            result_fp.unlink(missing_ok=True)
        _last_run = {"status": "ok" if result.get("ok") else "error", **result}
        return result
    except Exception as e:
        _last_run = {"status": "error", "error": str(e), "traceback": traceback.format_exc()}
        return {"ok": False, **_last_run}
    finally:
        _job_lock.release()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Weekly one-leg buy-next train for the API MODEL_DIR.")
    ap.add_argument("--oot-monday", default=None, help="Prediction week Monday (default: Monday after last completed Friday)")
    ap.add_argument("--asof", default=None, help="As-of date YYYY-MM-DD (default: now, IST)")
    ap.add_argument("--plan-only", action="store_true", help="Print plan + data status; write nothing")
    ap.add_argument("--no-train", action="store_true", help="Only catch up PROCESSED/target/combine")
    ap.add_argument("--force", action="store_true", help="Retrain even if the week is already published")
    ap.add_argument("--status", action="store_true", help="Print last run status + recent log lines; write nothing")
    ap.add_argument("--result-json", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.status:
        print(json.dumps(read_last_status(), indent=2, default=str))
        main_log = LOG_DIR / "weekly_train.log"
        if main_log.is_file():
            print(f"\n--- last lines of {main_log} ---")
            print("".join(main_log.read_text(encoding="utf-8").splitlines(keepends=True)[-25:]), end="")
        return 0

    if args.plan_only:
        print(json.dumps(plan_weekly_train(oot_monday=args.oot_monday, asof=args.asof), indent=2, default=str))
        return 0

    run_id = datetime.now(IST).strftime("%Y%m%d_%H%M%S")
    run_log, run_fh = _setup_logging(run_id)
    try:
        result = _run_with_file_lock(
            run_id=run_id,
            run_log=run_log,
            oot_monday=args.oot_monday,
            asof=args.asof,
            train=not args.no_train,
            force=bool(args.force),
        )
        if args.result_json:
            Path(args.result_json).write_text(json.dumps(result, indent=2, default=str), encoding="utf-8")
        print(json.dumps(_run_summary(result), indent=2, default=str))
    finally:
        sys.stdout.flush()
        sys.stdout = sys.__stdout__
        run_fh.close()
    return 0 if result.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
