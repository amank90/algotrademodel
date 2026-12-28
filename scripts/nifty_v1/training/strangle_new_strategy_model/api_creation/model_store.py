"""Load one OOT week: entry90 + entry120 + path LightGBM boosters."""
from __future__ import annotations

import calendar
import pickle
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from config import ENTRY90_MODEL_DIR, ENTRY_MODEL_DIR, PATH_MODEL_DIR

_MONTH_ALIASES = {
    **{calendar.month_name[i].lower(): i for i in range(1, 13)},
    **{calendar.month_abbr[i].lower(): i for i in range(1, 13)},
}


@dataclass
class WeekModels:
    monday: str
    entry: lgb.Booster | None = None
    path: lgb.Booster | None = None
    entry_features: list[str] = field(default_factory=list)
    path_features: list[str] = field(default_factory=list)
    entry90: lgb.Booster | None = None
    entry90_features: list[str] = field(default_factory=list)


class ModelStore:
    def __init__(self) -> None:
        self.entry90_dir = ENTRY90_MODEL_DIR
        self.entry_dir = ENTRY_MODEL_DIR
        self.path_dir = PATH_MODEL_DIR
        self.active: WeekModels | None = None
        self.loaded = False
        self.meta: dict[str, Any] = {}
        self._week_index: list[str] = []
        self._refresh_index()

    @staticmethod
    def _week_names(root) -> set[str]:
        if not root.is_dir():
            return set()
        return {d.name for d in root.iterdir() if d.is_dir() and d.name[:4].isdigit()}

    def _refresh_index(self) -> None:
        self._week_index = sorted(
            self._week_names(self.entry90_dir)
            & self._week_names(self.entry_dir)
            & self._week_names(self.path_dir)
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
        m = cls.parse_month(month)
        w = int(week)
        if w < 1 or w > 5:
            raise ValueError(f"week must be 1..5, got {w}")
        first = date(int(year), m, 1)
        first_monday = first + timedelta(days=(0 - first.weekday()) % 7)
        oot = first_monday + timedelta(days=7 * (w - 1))
        if oot.month != m:
            raise ValueError(f"no {w}-th Monday in {calendar.month_abbr[m]} {year}")
        return oot

    def require_exact_folder(self, oot_monday: date | str) -> str:
        self._refresh_index()
        if not self._week_index:
            raise FileNotFoundError(
                f"no common weeks under {self.entry90_dir}, {self.entry_dir} and {self.path_dir}"
            )
        mon = self.monday_of(oot_monday).isoformat()
        if mon in self._week_index:
            return mon
        raise FileNotFoundError(
            f"OOT week '{mon}' missing (need entry90+entry120+path). Latest={self._week_index[-1]}"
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
        self._refresh_index()
        if not self._week_index:
            raise FileNotFoundError("no model weeks on disk")
        if latest or (
            year is None and month is None and week is None and asof is None and monday is None
        ):
            mon = self._week_index[-1]
            return {"oot_monday": mon, "source": "latest"}
        if monday is not None:
            mon = self.require_exact_folder(monday)
            return {"oot_monday": mon, "source": "week"}
        if year is not None and month is not None and week is not None:
            oot = self.nth_monday_of_month(int(year), month, int(week))
            mon = self.require_exact_folder(oot)
            return {"oot_monday": mon, "source": "year_month_week"}
        if asof is not None:
            mon = self.require_exact_folder(self.monday_of(asof))
            return {"oot_monday": mon, "source": "asof"}
        raise ValueError("pass latest, week=, asof=, or year/month/week")

    @staticmethod
    def _load_booster(pkl: Path) -> tuple[lgb.Booster, list[str]]:
        obj = pickle.loads(pkl.read_bytes())
        feats: list[str] = []
        if isinstance(obj, dict):
            model = obj.get("model") or obj.get("booster") or obj.get("lgbm")
            feats = list(obj.get("features") or [])
        else:
            model = obj
        if model is None:
            raise RuntimeError(f"no booster in {pkl}")
        if not feats:
            feat_csv = pkl.parent / "features.csv"
            if feat_csv.is_file():
                raw = pd.read_csv(feat_csv)
                feats = raw[raw.columns[0]].astype(str).tolist()
        if isinstance(model, lgb.Booster):
            bst = model
        else:
            # sklearn wrapper
            bst = model.booster_ if hasattr(model, "booster_") else model
        return bst, feats

    def load_week(
        self,
        *,
        year: int | None = None,
        month: int | str | None = None,
        week_of_month: int | None = None,
        week: str | int | None = None,
        asof: str | None = None,
    ) -> dict[str, Any]:
        monday_arg = None
        week_n = week_of_month
        if isinstance(week, str) and "-" in week:
            monday_arg = week
        elif week is not None and week_n is None and not isinstance(week, str):
            week_n = int(week)
        elif isinstance(week, int) and week_n is None:
            week_n = week

        resolved = self.resolve_oot(
            year=year,
            month=month,
            week=week_n,
            asof=asof,
            monday=monday_arg,
            latest=year is None
            and month is None
            and week_n is None
            and asof is None
            and monday_arg is None,
        )
        mon = resolved["oot_monday"]
        e90_pkl = self.entry90_dir / mon / "lgbm_binary_pos.pkl"
        e_pkl = self.entry_dir / mon / "lgbm_binary_pos.pkl"
        p_pkl = self.path_dir / mon / "lgbm_binary_pos.pkl"
        if not e90_pkl.is_file() or not e_pkl.is_file() or not p_pkl.is_file():
            raise FileNotFoundError(f"missing entry90/entry120/path pkl for {mon}")

        entry90_bst, entry90_feats = self._load_booster(e90_pkl)
        entry_bst, entry_feats = self._load_booster(e_pkl)
        path_bst, path_feats = self._load_booster(p_pkl)
        if not entry90_feats:
            raise RuntimeError(f"entry90 features missing for {mon}")
        if not entry_feats:
            raise RuntimeError(f"entry features missing for {mon}")
        if not path_feats:
            raise RuntimeError(f"path features missing for {mon}")

        oot = pd.Timestamp(mon)
        self.active = WeekModels(
            monday=mon,
            entry=entry_bst,
            path=path_bst,
            entry_features=entry_feats,
            path_features=path_feats,
            entry90=entry90_bst,
            entry90_features=entry90_feats,
        )
        self.loaded = True
        fri = (oot + pd.Timedelta(days=4)).date().isoformat()
        pred_win = {
            "predict_from": oot.date().isoformat(),
            "predict_to": fri,
            "prediction_start": oot.date().isoformat(),
            "prediction_end": fri,
        }
        self.meta = {
            "oot_week": mon,
            "oot_start": mon,
            "train_end": (oot - pd.Timedelta(days=3)).date().isoformat(),
            "n_entry90_features": len(entry90_feats),
            "n_entry_features": len(entry_feats),
            "n_path_features": len(path_feats),
            "entry90_model_dir": str(self.entry90_dir / mon),
            "entry_model_dir": str(self.entry_dir / mon),
            "path_model_dir": str(self.path_dir / mon),
            **pred_win,
            "resolve": resolved,
        }
        return {"ok": True, **self.meta, "available_weeks_tail": self.available_weeks()[-5:]}

    def active_week(self) -> str | None:
        return self.active.monday if self.active else None

    def prediction_window(self) -> dict[str, Any]:
        if not self.active:
            raise RuntimeError("no week loaded; call /models/load first")
        oot = pd.Timestamp(self.active.monday)
        fri = (oot + pd.Timedelta(days=4)).date().isoformat()
        return {
            "oot_week": self.active.monday,
            "predict_from": oot.date().isoformat(),
            "predict_to": fri,
        }

    def assert_trade_date_in_window(self, trade_date: date) -> dict[str, Any]:
        win = self.prediction_window()
        td = pd.Timestamp(trade_date).date()
        lo = pd.Timestamp(win["predict_from"]).date()
        hi = pd.Timestamp(win["predict_to"]).date()
        if td < lo or td > hi:
            raise ValueError(
                f"trade_date {td} outside loaded OOT week {win['oot_week']} "
                f"(valid {lo} .. {hi}). POST /models/load with matching week."
            )
        return win

    def predict_entry(self, feature_row: dict[str, Any]) -> float:
        if not self.active or self.active.entry is None:
            raise RuntimeError("entry model not loaded")
        x = np.array(
            [[float(feature_row.get(c, np.nan)) for c in self.active.entry_features]],
            dtype=float,
        )
        return float(self.active.entry.predict(x)[0])

    def predict_entry90(self, feature_row: dict[str, Any]) -> float:
        if not self.active or self.active.entry90 is None:
            raise RuntimeError("entry90 model not loaded")
        x = np.array(
            [[float(feature_row.get(c, np.nan)) for c in self.active.entry90_features]],
            dtype=float,
        )
        return float(self.active.entry90.predict(x)[0])

    def predict_path(self, feature_row: dict[str, Any]) -> float:
        if not self.active or self.active.path is None:
            raise RuntimeError("path model not loaded")
        x = np.array(
            [[float(feature_row.get(c, np.nan)) for c in self.active.path_features]],
            dtype=float,
        )
        return float(self.active.path.predict(x)[0])


STORE = ModelStore()
