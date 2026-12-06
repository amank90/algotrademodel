"""Load precomputed join features for a minute (historical Postman / replay)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from config import FEATURE_COLS, MODEL_DIR, REPO_DIR

JOINED_CACHE = MODEL_DIR / "_cache_joined_buy_next_0945_1400_f32.parquet"


def joined_cache_path() -> Path:
    return JOINED_CACHE if JOINED_CACHE.is_file() else REPO_DIR / "data" / "models" / "v1" / "nifty" / "one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling" / "_cache_joined_buy_next_0945_1400_f32.parquet"


def load_joined_feature_rows(
    ts: pd.Timestamp,
    *,
    wings: list[dict[str, Any]] | None = None,
    expiry: str | None = None,
) -> list[dict[str, Any]] | None:
    """
    Return 22 feature rows for Datetime==ts from the training joined cache.
    Overlay option_close (and strike if present) from request wings.
    """
    fp = joined_cache_path()
    if not fp.is_file():
        return None
    ts = pd.Timestamp(ts).floor("min")
    base_cols = ["Datetime", "side", "wing_k", "strike", "ExpiryDate", "option_close", "d_spot_pct_0916"]
    cols = list(dict.fromkeys(base_cols + list(FEATURE_COLS)))
    try:
        import pyarrow.parquet as pq

        schema = set(pq.read_schema(fp).names)
        use = [c for c in cols if c in schema]
        df = pd.read_parquet(fp, columns=use, filters=[("Datetime", "=", ts)])
    except Exception:
        return None
    if df is None or df.empty:
        return None
    if expiry is not None and "ExpiryDate" in df.columns:
        exp = pd.Timestamp(expiry).normalize()
        df = df.loc[pd.to_datetime(df["ExpiryDate"]).dt.normalize() == exp]
        if df.empty:
            return None

    wing_map: dict[tuple[str, int], dict[str, Any]] = {}
    for w in wings or []:
        wing_map[(str(w["side"]).upper(), int(w["wing_k"]))] = w

    rows: list[dict[str, Any]] = []
    for rec in df.to_dict("records"):
        side = str(rec.get("side", "")).upper()
        wk = int(rec.get("wing_k", -1))
        w = wing_map.get((side, wk))
        if w is not None:
            if w.get("option_close") is not None:
                rec["option_close"] = float(w["option_close"])
            if w.get("strike") is not None:
                rec["strike"] = float(w["strike"])
        rec["side"] = side
        rec["wing_k"] = wk
        if "ExpiryDate" in rec and rec["ExpiryDate"] is not None:
            rec["ExpiryDate"] = str(pd.Timestamp(rec["ExpiryDate"]).date())
        rows.append(rec)
    return rows if rows else None
