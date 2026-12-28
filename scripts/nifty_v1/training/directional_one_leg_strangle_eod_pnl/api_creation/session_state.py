"""In-memory session: day-static (precomputed) + minute rings for on-the-fly features."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, time as dt_time
from typing import Any

import numpy as np
import pandas as pd


ANCHOR_0915 = dt_time(9, 15)
ANCHOR_0916 = dt_time(9, 16)


def _f(v: Any) -> float:
    return float("nan") if v is None else float(v)


@dataclass
class SpotBar:
    ts: pd.Timestamp
    high: float
    low: float
    close: float


@dataclass
class WingSnap:
    ts: pd.Timestamp
    side: str
    wing_k: int
    strike: float
    option_close: float
    iv: float
    abs_delta: float
    vega: float
    gamma: float
    oi: float = np.nan
    volume: float = np.nan


@dataclass
class OpenTrade:
    side: str
    wing_k: int
    strike: float
    expiry: str
    entry_ts: pd.Timestamp
    entry_premium: float
    entry_spot: float
    entry_i: int = 1


@dataclass
class SessionState:
    trade_date: date | None = None
    expiry: str | None = None
    # ---- precomputed day template (filled by prepare_day) ----
    day_feats: dict[str, float] = field(default_factory=dict)
    prepared: bool = False
    # ---- live rings ----
    spot_bars: list[SpotBar] = field(default_factory=list)
    vix_by_min: dict[pd.Timestamp, float] = field(default_factory=dict)
    wing_hist: dict[tuple[str, int], list[WingSnap]] = field(default_factory=dict)
    # anchors (may be injected at prepare without streaming 09:15–09:44)
    spot_0915: float = np.nan
    spot_0916: float = np.nan
    vix_0916: float = np.nan
    prior_eod_spot: float = np.nan
    prior_eod_vix: float = np.nan
    prior_day_range: float = np.nan
    r5_norm: float = np.nan
    prior_eod_wing: dict[tuple[str, int], dict[str, float]] = field(default_factory=dict)
    wing_winrate: dict[tuple[str, int], dict[str, float]] = field(default_factory=dict)
    # strategy runtime
    open_trade: OpenTrade | None = None
    n_entries_today: int = 0
    free_at: pd.Timestamp | None = None
    # running SR state
    _path_acc: float = 0.0
    _prev_close: float = np.nan
    _sess_hi: float = -np.inf
    _sess_lo: float = np.inf
    _tp_sum: float = 0.0
    _tp_n: int = 0
    _up_break_min: int | None = None
    _dn_break_min: int | None = None
    _up_break_px: float = np.nan
    _dn_break_px: float = np.nan
    _false_up_until: int = -1
    _false_dn_until: int = -1
    _false_up_level: float = np.nan
    _false_dn_level: float = np.nan
    _hist: list[tuple[int, float, float, float, int, int]] = field(default_factory=list)

    def reset_day(
        self,
        trade_date: date,
        *,
        expiry: str | None = None,
        preserve_entries: bool = False,
    ) -> None:
        """
        Reset session buffers for a trade date.
        Entry counter resets automatically when trade_date changes.
        If preserve_entries=True and same trade_date, keep n_entries_today / free_at / open_trade.
        """
        same_day = self.trade_date == trade_date
        # Spot/VIX level priors may carry across same-day re-prepare; per-wing
        # maps must NOT — stale wing_winrate/prior_eod_wing from another
        # trade_date changes andgate ranking (parity pollution).
        keep_prior = {
            "prior_eod_spot": self.prior_eod_spot,
            "prior_eod_vix": self.prior_eod_vix,
            "prior_day_range": self.prior_day_range,
            "r5_norm": self.r5_norm,
        }
        if same_day:
            keep_prior["prior_eod_wing"] = dict(self.prior_eod_wing)
            keep_prior["wing_winrate"] = dict(self.wing_winrate)
        keep_entries = None
        if preserve_entries and same_day:
            keep_entries = {
                "n_entries_today": self.n_entries_today,
                "free_at": self.free_at,
                "open_trade": self.open_trade,
            }
        self.__dict__.update(SessionState().__dict__)
        self.trade_date = trade_date
        self.expiry = expiry
        for k, v in keep_prior.items():
            setattr(self, k, v)
        if keep_entries is not None:
            for k, v in keep_entries.items():
                setattr(self, k, v)
        # new calendar day → entry budget always starts at 0 (already true after blank SessionState)
        # explicit for clarity when date changed:
        if not same_day:
            self.n_entries_today = 0
            self.free_at = None
            self.open_trade = None

    def entries_status(self) -> dict[str, Any]:
        from config import STRATEGY

        mx = int(STRATEGY["max_entries_per_day"])
        n = int(self.n_entries_today)
        return {
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "entries_today": n,
            "max_entries_per_day": mx,
            "entries_remaining": max(0, mx - n),
        }

    def set_priors(
        self,
        *,
        prior_eod_spot: float | None = None,
        prior_eod_vix: float | None = None,
        prior_day_range: float | None = None,
        r5_norm: float | None = None,
        spot_0915: float | None = None,
        spot_0916: float | None = None,
        vix_0916: float | None = None,
        prior_eod_wings: list[dict[str, Any]] | None = None,
        wing_winrates: list[dict[str, Any]] | None = None,
    ) -> None:
        if prior_eod_spot is not None:
            self.prior_eod_spot = float(prior_eod_spot)
        if prior_eod_vix is not None:
            self.prior_eod_vix = float(prior_eod_vix)
        if prior_day_range is not None:
            self.prior_day_range = float(prior_day_range)
        if r5_norm is not None:
            self.r5_norm = float(r5_norm)
        if spot_0915 is not None:
            self.spot_0915 = float(spot_0915)
        if spot_0916 is not None:
            self.spot_0916 = float(spot_0916)
        if vix_0916 is not None:
            self.vix_0916 = float(vix_0916)
        if prior_eod_wings:
            for w in prior_eod_wings:
                key = (str(w["side"]).upper(), int(w["wing_k"]))
                self.prior_eod_wing[key] = {
                    c: _f(w.get(c))
                    for c in ("iv", "abs_delta", "vega", "gamma", "credit_pct_spot", "vix_close", "spot")
                }
        if wing_winrates:
            self.wing_winrate = {}
            for w in wing_winrates:
                key = (str(w["side"]).upper(), int(w["wing_k"]))
                self.wing_winrate[key] = {
                    "wing_winrate_3d": _f(w.get("wing_winrate_3d")),
                    "wing_winrate_7d": _f(w.get("wing_winrate_7d")),
                }

    def hydrate_from_cache(self, cache, *, up_to: pd.Timestamp | None = None) -> dict[str, Any]:
        """
        Load anchors + history from DayCache (09:15/09:16 etc.).
        Live client does NOT pass these — cache owns them.
        """
        anchors = cache.anchors_0915_0916()
        self.spot_0915 = float(anchors["spot_0915"])
        self.spot_0916 = float(anchors["spot_0916"])
        self.vix_0916 = float(anchors["vix_0916"])
        self.prior_eod_spot = float(cache.prior_eod_spot)
        self.prior_eod_vix = float(cache.prior_eod_vix)
        self.prior_day_range = float(cache.prior_day_range)
        self.r5_norm = float(cache.r5_norm)
        self.set_priors(
            prior_eod_wings=cache.prior_eod_wings or None,
            wing_winrates=cache.wing_winrates or None,
        )
        # replay cached bars before live window into ring buffers
        cutoff = pd.Timestamp(up_to).floor("min") if up_to is not None else None
        replayed = 0
        for bar in cache.bars_before(cutoff, include_equal=False) if cutoff is not None else [
            cache.bars[t] for t in sorted(cache.bars)
        ]:
            self.update_spot_vix(
                bar.ts,
                spot_close=bar.spot_close,
                spot_high=bar.spot_high,
                spot_low=bar.spot_low,
                vix_close=bar.vix_close if np.isfinite(bar.vix_close) else None,
            )
            if bar.wings:
                self.update_wings(bar.ts, bar.wings)
            replayed += 1
        # if no bars replayed but anchors exist, seed path from 0915→0916
        if replayed == 0 and np.isfinite(self.spot_0915) and np.isfinite(self.spot_0916):
            self._path_acc = abs(float(self.spot_0916) - float(self.spot_0915))
            self._prev_close = float(self.spot_0916)
            self._sess_hi = max(float(self.spot_0915), float(self.spot_0916))
            self._sess_lo = min(float(self.spot_0915), float(self.spot_0916))
        return {
            "anchors": anchors,
            "replayed_bars": replayed,
            "spot_0916_ok": bool(np.isfinite(self.spot_0916)),
        }

    def prepare_day(
        self,
        trade_date: date,
        *,
        expiry: str | date | None = None,
        priors: dict[str, Any] | None = None,
        cache=None,
        hydrate_up_to: pd.Timestamp | None = None,
        reset_entries: bool = False,
    ) -> dict[str, Any]:
        """
        One-shot morning prepare:
          - reset day buffers
          - pull 09:15/09:16 + priors from cache (preferred)
          - optional priors override only for EOD/winrate fields (not live 0916)
          - materialize day-static feature template

        Entry budget: preserved on same-day re-prepare so Postman re-runs of
        /session/prepare do not wipe entries_today (needed for max_entries_reached).
        Pass reset_entries=True (or new trade_date) to start a clean day budget.
        """
        same_day = self.trade_date == trade_date and self.prepared
        preserve = same_day and not reset_entries
        self.reset_day(
            trade_date,
            expiry=str(expiry) if expiry is not None else None,
            preserve_entries=preserve,
        )
        if not preserve:
            self.n_entries_today = 0
            self.free_at = None
            self.open_trade = None
        hydrate_info: dict[str, Any] = {}
        if cache is not None:
            if cache.trade_date is None:
                cache.set_day(trade_date, expiry=str(expiry) if expiry else None)
            if cache.trade_date == trade_date:
                if priors:
                    # only non-anchor priors from caller; anchors stay cache-owned
                    cache.set_priors(
                        {
                            k: priors[k]
                            for k in (
                                "prior_eod_spot",
                                "prior_eod_vix",
                                "prior_day_range",
                                "r5_norm",
                                "prior_eod_wings",
                                "wing_winrates",
                                "expiry",
                            )
                            if k in priors
                        }
                    )
                hydrate_info = self.hydrate_from_cache(cache, up_to=hydrate_up_to)
        else:
            p = priors or {}
            self.set_priors(
                prior_eod_spot=p.get("prior_eod_spot"),
                prior_eod_vix=p.get("prior_eod_vix"),
                prior_day_range=p.get("prior_day_range"),
                r5_norm=p.get("r5_norm"),
                prior_eod_wings=p.get("prior_eod_wings"),
                wing_winrates=p.get("wing_winrates"),
            )
        exp = pd.Timestamp(expiry or self.expiry or trade_date).normalize()
        self.expiry = str(exp.date())
        tte = (exp.date() - trade_date).days
        dow = int(pd.Timestamp(trade_date).weekday())
        is_exp = int(pd.Timestamp(trade_date).normalize() == exp)
        self.day_feats = {
            "tte_days": float(tte),
            "day_of_week": float(dow),
            "is_expiry_day": float(is_exp),
            "spot_0915": float(self.spot_0915),
            "spot_0916": float(self.spot_0916),
            "vix_0916": float(self.vix_0916),
            "prior_eod_spot": float(self.prior_eod_spot),
            "prior_eod_vix": float(self.prior_eod_vix),
            "prior_day_range": float(self.prior_day_range),
            "r5_norm": float(self.r5_norm),
        }
        self.prepared = True
        return {
            "trade_date": str(trade_date),
            "expiry": self.expiry,
            "day_feats": dict(self.day_feats),
            "n_wing_winrates": len(self.wing_winrate),
            "n_prior_eod_wings": len(self.prior_eod_wing),
            "feed_may_start_at": "09:15",
            "from_cache": hydrate_info,
            "entries_preserved": bool(preserve),
            **self.entries_status(),
            "note": "Call /decide every minute from 09:15; spot_0916/vix_0916 are taken from those minutes.",
        }

    def reset_rings(self) -> None:
        """Clear intraday spot/VIX/wing rings and SR state, keeping priors and trades."""
        blank = SessionState()
        for k in (
            "spot_bars", "vix_by_min", "wing_hist", "spot_0915", "spot_0916", "vix_0916",
            "_path_acc", "_prev_close", "_sess_hi", "_sess_lo", "_tp_sum", "_tp_n",
            "_up_break_min", "_dn_break_min", "_up_break_px", "_dn_break_px",
            "_false_up_until", "_false_dn_until", "_false_up_level", "_false_dn_level", "_hist",
        ):
            setattr(self, k, getattr(blank, k))

    def _minute_of(self, ts: pd.Timestamp) -> int:
        return int(ts.hour * 60 + ts.minute)

    def update_spot_vix(
        self,
        ts: pd.Timestamp,
        *,
        spot_close: float,
        spot_high: float | None = None,
        spot_low: float | None = None,
        vix_close: float | None = None,
    ) -> None:
        ts = pd.Timestamp(ts).floor("min")
        px = float(spot_close)
        hi = float(spot_high) if spot_high is not None and np.isfinite(spot_high) else px
        lo = float(spot_low) if spot_low is not None and np.isfinite(spot_low) else px
        if self.spot_bars and self.spot_bars[-1].ts == ts:
            self.spot_bars[-1] = SpotBar(ts, hi, lo, px)
        else:
            if self.spot_bars:
                prev = self.spot_bars[-1].close
                if np.isfinite(prev):
                    self._path_acc += abs(px - prev)
                self._prev_close = px
            else:
                # first live bar (often 09:45): continue path from seeded 0916 if present
                if np.isfinite(self._prev_close):
                    self._path_acc += abs(px - float(self._prev_close))
                self._prev_close = px
            self.spot_bars.append(SpotBar(ts, hi, lo, px))

        t = ts.time()
        if not np.isfinite(self.spot_0915) and t <= ANCHOR_0915:
            self.spot_0915 = px
        if t == ANCHOR_0915:
            self.spot_0915 = px
        if t == ANCHOR_0916:
            self.spot_0916 = px
            if vix_close is not None:
                self.vix_0916 = float(vix_close)
        if vix_close is not None and np.isfinite(vix_close):
            self.vix_by_min[ts] = float(vix_close)

        minute = self._minute_of(ts)
        resist = self._sess_hi if self._sess_hi > -np.inf else np.nan
        support = self._sess_lo if self._sess_lo < np.inf else np.nan
        roll_hi = np.nan
        roll_lo = np.nan
        for b in reversed(self.spot_bars[:-1]):
            if self._minute_of(b.ts) <= minute - 30:
                break
            roll_hi = b.high if not np.isfinite(roll_hi) else max(roll_hi, b.high)
            roll_lo = b.low if not np.isfinite(roll_lo) else min(roll_lo, b.low)

        broke_hi = float(px > resist) if np.isfinite(resist) else 0.0
        broke_lo = float(px < support) if np.isfinite(support) else 0.0

        self._sess_hi = max(self._sess_hi, hi)
        self._sess_lo = min(self._sess_lo, lo)
        tp = (hi + lo + px) / 3.0
        self._tp_sum += tp
        self._tp_n += 1

        if broke_hi > 0 and self._up_break_min is None and np.isfinite(resist):
            self._up_break_min = minute
            self._up_break_px = float(resist)
            self._false_up_until = minute + 15
            self._false_up_level = float(resist)
        if not (self._up_break_min is not None and np.isfinite(self._up_break_px) and px >= self._up_break_px):
            if broke_hi <= 0:
                self._up_break_min = None
                self._up_break_px = np.nan

        if broke_lo > 0 and self._dn_break_min is None and np.isfinite(support):
            self._dn_break_min = minute
            self._dn_break_px = float(support)
            self._false_dn_until = minute + 15
            self._false_dn_level = float(support)
        if not (self._dn_break_min is not None and np.isfinite(self._dn_break_px) and px <= self._dn_break_px):
            if broke_lo <= 0:
                self._dn_break_min = None
                self._dn_break_px = np.nan

        self._hist.append(
            (
                minute,
                px,
                float(resist) if np.isfinite(resist) else np.nan,
                float(support) if np.isfinite(support) else np.nan,
                int(broke_hi),
                int(broke_lo),
            )
        )
        if len(self._hist) > 400:
            self._hist = self._hist[-400:]

        # keep day_feats anchors fresh if discovered from ticks
        if self.day_feats:
            self.day_feats["spot_0915"] = float(self.spot_0915)
            self.day_feats["spot_0916"] = float(self.spot_0916)
            self.day_feats["vix_0916"] = float(self.vix_0916)

    def update_wings(self, ts: pd.Timestamp, wings: list[dict[str, Any]]) -> None:
        ts = pd.Timestamp(ts).floor("min")
        for w in wings:
            side = str(w["side"]).upper()
            wing_k = int(w["wing_k"])
            snap = WingSnap(
                ts=ts,
                side=side,
                wing_k=wing_k,
                strike=float(w["strike"]),
                option_close=float(w["option_close"]),
                iv=float(w.get("iv", np.nan)),
                abs_delta=float(
                    w.get(
                        "abs_delta",
                        abs(float(w["delta"])) if w.get("delta") is not None else np.nan,
                    )
                ),
                vega=float(w.get("vega", np.nan)),
                gamma=float(w.get("gamma", np.nan)),
                oi=float(w.get("oi", np.nan)),
                volume=float(w.get("volume", np.nan)),
            )
            key = (side, wing_k)
            hist = self.wing_hist.setdefault(key, [])
            if hist and hist[-1].ts == ts:
                hist[-1] = snap
            elif not hist or hist[-1].ts < ts:
                hist.append(snap)
            else:
                # Backfill older minutes (e.g. morning lookback after feed bars exist)
                replaced = False
                for i, old in enumerate(hist):
                    if old.ts == ts:
                        hist[i] = snap
                        replaced = True
                        break
                    if old.ts > ts:
                        hist.insert(i, snap)
                        replaced = True
                        break
                if not replaced:
                    hist.append(snap)
            # Keep full cash session (09:15→15:30 ≈ 376m) so d_*_0916 survives midday.
            if len(hist) > 400:
                self.wing_hist[key] = hist[-400:]

    def latest_spot(self) -> float:
        return float(self.spot_bars[-1].close) if self.spot_bars else float("nan")

    def latest_vix(self) -> float:
        if not self.vix_by_min:
            return float("nan")
        return float(self.vix_by_min[max(self.vix_by_min)])

    def snapshot_status(self) -> dict[str, Any]:
        return {
            "trade_date": str(self.trade_date) if self.trade_date else None,
            "expiry": self.expiry,
            "prepared": self.prepared,
            "n_spot_bars": len(self.spot_bars),
            "n_wing_series": len(self.wing_hist),
            "spot": self.latest_spot(),
            "vix": self.latest_vix(),
            "spot_0916": self.spot_0916,
            "open_trade": None
            if self.open_trade is None
            else {
                "side": self.open_trade.side,
                "wing_k": self.open_trade.wing_k,
                "strike": self.open_trade.strike,
                "entry_ts": str(self.open_trade.entry_ts),
                "entry_premium": self.open_trade.entry_premium,
                "entry_spot": self.open_trade.entry_spot,
                "entry_i": self.open_trade.entry_i,
            },
            "n_entries_today": self.n_entries_today,
            **self.entries_status(),
            "free_at": str(self.free_at) if self.free_at else None,
        }


STATE = SessionState()
