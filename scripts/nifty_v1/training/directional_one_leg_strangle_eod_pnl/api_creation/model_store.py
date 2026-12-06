"""In-memory LightGBM store: one OOT-week model from the single rolling tree."""
from __future__ import annotations

import calendar
import pickle
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import FEATURE_COLS, HORIZONS, MODEL_DIR

_MONTH_ALIASES = {
    **{calendar.month_name[i].lower(): i for i in range(1, 13)},
    **{calendar.month_abbr[i].lower(): i for i in range(1, 13)},
}


@dataclass
class WeekModels:
    monday: str
    boosters: dict[str, lgb.Booster] = field(default_factory=dict)
    feature_names: dict[str, list[str]] = field(default_factory=dict)
    train_end: str | None = None  # last train date (usually Fri before OOT)
    oot_start: str | None = None  # OOT week Monday (= folder name)
    train_start: str | None = None


class ModelStore:
    """
    Folder layout: MODEL_DIR / <OOT-Monday> / {10m,15m,20m,30m} / lgbm_binary_pos.pkl
    Loading OOT week W = model trained through week W-1 (4 boosters only).
    No model-group switch — one tree only.
    """

    def __init__(self) -> None:
        self.model_dir = MODEL_DIR
        self._week_index: list[str] = []
        self.active: WeekModels | None = None
        self.loaded: bool = False
        self.meta: dict[str, Any] = {}
        self._refresh_index()

    def _refresh_index(self) -> None:
        if not self.model_dir.is_dir():
            self._week_index = []
            return
        self._week_index = sorted(
            d.name for d in self.model_dir.iterdir() if d.is_dir() and d.name[:4].isdigit()
        )

    def available_weeks(self) -> list[str]:
        self._refresh_index()
        return list(self._week_index)

    @staticmethod
    def monday_of(d: date | pd.Timestamp | str) -> date:
        ts = pd.Timestamp(d).normalize()
        return (ts - pd.Timedelta(days=int(ts.weekday()))).date()

    @staticmethod
    def parse_month(month: int | str) -> int:
        if isinstance(month, int):
            if 1 <= month <= 12:
                return month
            raise ValueError(f"month must be 1..12, got {month}")
        s = str(month).strip().lower()
        if s.isdigit():
            return ModelStore.parse_month(int(s))
        if s in _MONTH_ALIASES:
            return _MONTH_ALIASES[s]
        raise ValueError(f"unknown month '{month}'")

    @classmethod
    def nth_monday_of_month(cls, year: int, month: int | str, week: int) -> date:
        """Week-of-month = Nth Monday (1-based). Oct 2026 week=2 → 2026-10-12."""
        m = cls.parse_month(month)
        w = int(week)
        if w < 1 or w > 5:
            raise ValueError(f"week must be 1..5 (Nth Monday of month), got {w}")
        first = date(int(year), m, 1)
        first_monday = first + timedelta(days=(0 - first.weekday()) % 7)
        oot_monday = first_monday + timedelta(days=7 * (w - 1))
        if oot_monday.month != m:
            raise ValueError(
                f"no {w}-th Monday in {calendar.month_abbr[m]} {year} "
                f"(computed {oot_monday.isoformat()})"
            )
        return oot_monday

    def require_exact_folder(self, oot_monday: date | str) -> str:
        """Require the exact OOT Monday folder; do not silently fall back."""
        self._refresh_index()
        if not self._week_index:
            raise FileNotFoundError(f"no week folders under {self.model_dir}")
        mon = self.monday_of(oot_monday).isoformat()
        if mon in self._week_index:
            return mon
        last = self._week_index[-1]
        raise FileNotFoundError(
            f"OOT week folder '{mon}' not found under {self.model_dir}. "
            f"Latest trained model on disk is OOT={last} "
            f"(trained_through={(pd.Timestamp(last) - pd.Timedelta(days=7)).date().isoformat()}). "
            f"Train/publish that week first, or pass model_upload with no year/month/week for latest."
        )

    def resolve_oot(
        self,
        *,
        year: int | None = None,
        month: int | str | None = None,
        week: int | None = None,
        asof: date | pd.Timestamp | str | None = None,
        monday: str | None = None,
        latest: bool = False,
    ) -> dict[str, Any]:
        """
        Pick OOT week folder.

        - default → newest folder on disk (currently last published week; may be Aug if later weeks not trained)
        - year+month+week / asof / monday → that week must exist exactly (no silent fallback)
        """
        self._refresh_index()
        if not self._week_index:
            raise FileNotFoundError(f"no week folders under {self.model_dir}")

        def _pack(mode: str, oot_requested: date, folder: str, **extra) -> dict[str, Any]:
            return {
                "mode": mode,
                "oot_monday_requested": oot_requested.isoformat(),
                "oot_week": folder,
                "trained_through_week": (pd.Timestamp(folder) - pd.Timedelta(days=7)).date().isoformat(),
                "matched_exact": folder == oot_requested.isoformat(),
                **extra,
            }

        if year is not None and month is not None and week is not None:
            oot = self.nth_monday_of_month(int(year), month, int(week))
            folder = self.require_exact_folder(oot)
            return _pack(
                "year_month_week",
                oot,
                folder,
                year=int(year),
                month=self.parse_month(month),
                month_name=calendar.month_abbr[self.parse_month(month)],
                week_of_month=int(week),
            )

        if monday is not None:
            oot = self.monday_of(monday)
            folder = self.require_exact_folder(oot)
            return _pack("monday", oot, folder)

        if asof is not None:
            oot = self.monday_of(asof)
            folder = self.require_exact_folder(oot)
            return _pack("asof", oot, folder, asof=str(asof))

        # default: latest week on disk
        folder = self._week_index[-1]
        oot = self.monday_of(folder)
        return {
            **_pack("latest_on_disk", oot, folder),
            "note": (
                "no year/month/week passed → load newest OOT folder on disk "
                f"(last published={folder}; later weeks not trained yet if this looks old)"
            ),
        }

    def load_week(
        self,
        *,
        week: str | int | None = None,
        asof: date | pd.Timestamp | str | None = None,
        year: int | None = None,
        month: int | str | None = None,
        week_of_month: int | None = None,
    ) -> dict[str, Any]:
        """
        Load exactly one OOT week (4 horizon boosters).

          load_week()  → latest folder on disk
          load_week(year=2026, month=\"Oct\", week_of_month=2)  → that week is OOT
          load_week(asof=\"2026-10-15\") / load_week(week=\"2026-10-12\")
        """
        if not self.model_dir.is_dir():
            raise FileNotFoundError(self.model_dir)

        monday_arg = None
        wom = week_of_month
        if year is not None and month is not None and (wom is not None or week is not None):
            wom = int(wom if wom is not None else week)
            week = None
        elif isinstance(week, int):
            raise ValueError("integer week requires year= and month=")
        elif week is not None:
            monday_arg = str(week)

        resolved = self.resolve_oot(
            year=year,
            month=month,
            week=wom,
            asof=asof,
            monday=monday_arg,
        )
        folder = resolved["oot_week"]
        wm = self._read_week(folder)
        self.active = wm
        self.loaded = True
        # prefer pickle train_end; else Friday before OOT Monday
        train_end = wm.train_end or (
            pd.Timestamp(folder) - pd.Timedelta(days=3)
        ).date().isoformat()  # Mon-3d = Fri prior week
        oot_start = wm.oot_start or wm.monday
        resolved = {
            **resolved,
            "train_end": train_end,
            "oot_start": oot_start,
            "train_start": wm.train_start,
        }
        self.meta = resolved
        # OOT prediction calendar window = Mon..Fri of this week folder
        oot_mon = self.monday_of(wm.monday)
        predict_from = oot_mon.isoformat()
        predict_to = (oot_mon + timedelta(days=4)).isoformat()
        pred_win = {
            "oot_week": predict_from,
            "predict_from": predict_from,
            "predict_to": predict_to,
            "prediction_start": predict_from,
            "prediction_end": predict_to,
            "train_end": train_end,
            "oot_start": oot_start,
        }
        # keep on meta for later assert_trade_date_in_window / prediction_window()
        self.meta = {**resolved, **pred_win}
        return {
            "model_dir": str(self.model_dir),
            "train_end": train_end,
            "oot_start": oot_start,
            "oot_week": wm.monday,
            "trained_through_week": resolved.get("trained_through_week"),
            "train_start": wm.train_start,
            "prediction_start": predict_from,
            "prediction_end": predict_to,
            "predict_from": predict_from,
            "predict_to": predict_to,
            "prediction_window": pred_win,
            "note": (
                f"This model scores trade dates {predict_from} .. {predict_to} (OOT Mon–Fri). "
                "POST /session/prepare outside this range returns 400."
            ),
            "horizons": sorted(wm.boosters.keys()),
            "n_boosters": len(wm.boosters),
            "resolve": resolved,
        }

    def preload(self, **kwargs) -> dict[str, Any]:
        return self.load_week(**{k: v for k, v in kwargs.items() if k != "group_key"})

    def _read_week(self, monday: str) -> WeekModels:
        week_dir = self.model_dir / monday
        if not week_dir.is_dir():
            raise FileNotFoundError(week_dir)
        wm = WeekModels(monday=monday, oot_start=monday)
        for h in HORIZONS:
            pkl = week_dir / h / "lgbm_binary_pos.pkl"
            if not pkl.exists():
                continue
            obj = pickle.loads(pkl.read_bytes())
            if isinstance(obj, dict):
                bst = obj.get("model") or obj.get("booster") or obj.get("bst")
                feats = list(obj.get("features") or FEATURE_COLS)
                if wm.train_end is None and obj.get("train_end") is not None:
                    wm.train_end = str(obj["train_end"])[:10]
                if wm.train_start is None and obj.get("train_start") is not None:
                    wm.train_start = str(obj["train_start"])[:10]
                if obj.get("oot_monday") is not None:
                    wm.oot_start = str(obj["oot_monday"])[:10]
            else:
                bst = obj
                try:
                    feats = list(bst.feature_name())
                except Exception:
                    feats = list(FEATURE_COLS)
            if bst is None:
                continue
            wm.boosters[h] = bst
            wm.feature_names[h] = feats
        if not wm.boosters:
            raise FileNotFoundError(f"no horizon pickles under {week_dir}")
        if wm.train_end is None:
            # Friday before OOT Monday
            wm.train_end = (pd.Timestamp(monday) - pd.Timedelta(days=3)).date().isoformat()
        return wm

    def active_week(self) -> str:
        if not self.loaded or self.active is None:
            raise RuntimeError("no week loaded; call /models/load first")
        return self.active.monday

    def prediction_window(self) -> dict[str, Any]:
        """
        Calendar window this OOT-week model is meant to score.
        OOT Monday folder → Mon..Fri of that week (inclusive).
        """
        if not self.loaded or self.active is None:
            raise RuntimeError("no week loaded; call /models/load first")
        mon = self.monday_of(self.active.monday)
        fri = mon + timedelta(days=4)
        return {
            "oot_week": mon.isoformat(),
            "predict_from": mon.isoformat(),
            "predict_to": fri.isoformat(),
            "train_end": self.meta.get("train_end") if self.meta else self.active.train_end,
            "oot_start": self.meta.get("oot_start") if self.meta else self.active.oot_start,
        }

    def assert_trade_date_in_window(self, trade_date: date | str) -> dict[str, Any]:
        """Raise ValueError if trade_date's week Monday != loaded OOT week."""
        win = self.prediction_window()
        td = pd.Timestamp(trade_date).date()
        td_monday = self.monday_of(td)
        oot = self.monday_of(win["oot_week"])
        if td_monday != oot:
            raise ValueError(
                f"trade_date {td.isoformat()} is outside loaded model OOT week "
                f"{oot.isoformat()} (valid {win['predict_from']} .. {win['predict_to']}). "
                f"POST /models/load with model_upload=true and week=\"{td_monday.isoformat()}\" "
                f"(or asof=\"{td.isoformat()}\") then re-run /session/prepare."
            )
        if td < oot or td > (oot + timedelta(days=4)):
            # weekend / outside Mon-Fri of OOT week
            raise ValueError(
                f"trade_date {td.isoformat()} is outside Mon–Fri prediction window "
                f"{win['predict_from']} .. {win['predict_to']} for OOT week {oot.isoformat()}. "
                f"Load the matching week via POST /models/load."
            )
        return win

    def predict_sides(
        self, feature_rows: list[dict[str, float]], monday: str | None = None
    ) -> list[dict[str, float]]:
        if not self.loaded or self.active is None:
            raise RuntimeError("no week loaded")
        if monday is not None and monday != self.active.monday:
            raise ValueError(
                f"active OOT week is {self.active.monday}, requested {monday}; POST /models/load to switch"
            )
        wm = self.active
        n = len(feature_rows)
        out: list[dict[str, float]] = [{} for _ in range(n)]
        if n == 0:
            return out
        for h, bst in wm.boosters.items():
            feats = wm.feature_names[h]
            x = np.empty((n, len(feats)), dtype=np.float64)
            for i, row in enumerate(feature_rows):
                for j, c in enumerate(feats):
                    v = row.get(c, np.nan)
                    x[i, j] = float(v) if v is not None else np.nan
            preds = bst.predict(x)
            key = f"pred_p_{h}"
            for i, p in enumerate(preds):
                out[i][key] = float(p)
        return out


STORE = ModelStore()
