def year_quarter(ts: pd.Timestamp) -> tuple[int, int]:
    ts = pd.Timestamp(ts)
    return int(ts.year), int((ts.month - 1) // 3 + 1)


def quarters_spanning(start, end) -> list[tuple[int, int]]:
    start, end = pd.Timestamp(start).normalize(), pd.Timestamp(end).normalize()
    out = []
    y, q = year_quarter(start)
    ye, qe = year_quarter(end)
    while (y < ye) or (y == ye and q <= qe):
        out.append((y, q))
        q += 1
        if q == 5:
            q, y = 1, y + 1
    return out


def _names(path: Path) -> set[str]:
    return set(pq.read_schema(path).names)


def _as_keys(df: pd.DataFrame) -> pd.DataFrame:
    df["Datetime"] = pd.to_datetime(df["Datetime"])
    df["ExpiryDate"] = pd.to_datetime(df["ExpiryDate"]).dt.normalize()
    df["pe_strike"] = df["pe_strike"].astype("float64")
    df["ce_strike"] = df["ce_strike"].astype("float64")
    return df


def _target_parquet(year: int, quarter: int) -> Path | None:
    """Resolve EOD maxloss target parquet for either classic or 0945_1400 stem."""
    interval = int(TARGET_INTERVAL_MIN)
    classic = TARGET_DIR / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_{year}_Q{quarter}_{interval}m.parquet"
    tagged = (
        TARGET_DIR
        / f"NIFTY_TARGET_STRANGLE_PNL_EOD_MAXLOSS_0945_1400_{year}_Q{quarter}_{interval}m.parquet"
    )
    # Prefer the stem that matches the target folder name.
    if "0945_1400" in Path(TARGET_DIR).name:
        candidates = [tagged, classic]
    else:
        candidates = [classic, tagged]
    for path in candidates:
        if path.exists():
            return path
    return None


def _read_target(year: int, quarter: int) -> pd.DataFrame:
    path = _target_parquet(year, quarter)
    if path is None:
        raise FileNotFoundError(
            f"missing target parquet in {TARGET_DIR} for {year} Q{quarter}"
        )
    tgt = pd.read_parquet(path, columns=["Datetime", "pe_strike", "ce_strike", "ExpiryDate", "eod_return_pct"])
    return _as_keys(tgt).drop_duplicates(["Datetime", "pe_strike", "ce_strike", "ExpiryDate"], keep="last")


def load_entry_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame | None:
    cp = ENTRY_COMBINE / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{ENTRY_INTERVAL_MIN}m.parquet"
    tp = _target_parquet(year, quarter)
    if not cp.exists() or tp is None:
        print(f"  skip entry {year} Q{quarter}")
        return None
    names = _names(cp)
    cols = [c for c in dict.fromkeys(["Datetime", "pe_strike", "ce_strike", "ExpiryDate", "wing_k", "is_nearest_expiry", *features]) if c in names]
    feat = _as_keys(pd.read_parquet(cp, columns=cols))
    if NEAREST_ONLY:
        feat = feat.loc[feat["is_nearest_expiry"].fillna(0).astype(int) == 1]
    if "is_nearest_expiry" in feat.columns:
        feat = feat.drop(columns=["is_nearest_expiry"])
    tgt = _read_target(year, quarter)
    m = feat.merge(tgt, on=["Datetime", "pe_strike", "ce_strike", "ExpiryDate"], how="inner")
    del feat, tgt
    m = m.dropna(subset=["eod_return_pct"])
    m["TradeDate"] = m["Datetime"].dt.normalize()
    num = [c for c in features if c != "day_of_week" and c in m.columns]
    if num:
        m[num] = m[num].apply(pd.to_numeric, errors="coerce").astype("float32")
    print(f"  entry {year} Q{quarter}: {len(m):,} rows")
    gc.collect()
    return m.reset_index(drop=True)


def load_recovery_quarter(year: int, quarter: int, features: list[str]) -> pd.DataFrame | None:
    cp = RECOVERY_COMBINE / f"NIFTY_COMBINED_STRANGLE_EXPLAINABLE_{year}_Q{quarter}_{RECOVERY_INTERVAL_MIN}m.parquet"
    tp = _target_parquet(year, quarter)
    if not cp.exists() or tp is None:
        print(f"  skip recovery {year} Q{quarter}")
        return None
    names = _names(cp)
    extra = [
        "Datetime", "entry_datetime", "pe_strike", "ce_strike", "ExpiryDate", "wing_k",
        "is_nearest_expiry", "pair_credit", "pair_credit_pct_spot", "d_pair_credit_pct_entry",
        "entry_spot", "Spot_Close",
    ]
    cols = [c for c in dict.fromkeys(extra + list(features)) if c in names]
    feat = pd.read_parquet(cp, columns=cols)
    feat = _as_keys(feat)
    feat["entry_datetime"] = pd.to_datetime(feat["entry_datetime"])
    if NEAREST_ONLY:
        feat = feat.loc[feat["is_nearest_expiry"].fillna(0).astype(int) == 1]
    if "is_nearest_expiry" in feat.columns:
        feat = feat.drop(columns=["is_nearest_expiry"])
    tgt = _read_target(year, quarter).rename(columns={"Datetime": "entry_datetime"})
    m = feat.merge(tgt, on=["entry_datetime", "pe_strike", "ce_strike", "ExpiryDate"], how="inner")
    del feat, tgt
    m = m.dropna(subset=["eod_return_pct"])
    m["TradeDate"] = m["Datetime"].dt.normalize()
    num = [c for c in features if c != "day_of_week" and c in m.columns]
    if num:
        m[num] = m[num].apply(pd.to_numeric, errors="coerce").astype("float32")
    print(f"  recovery {year} Q{quarter}: {len(m):,} rows")
    gc.collect()
    return m.reset_index(drop=True)


class QuarterCache:
    def __init__(self, loader):
        self.loader = loader
        self.cache: dict[tuple[int, int], pd.DataFrame] = {}
        self.features: list[str] | None = None

    def clear(self) -> None:
        self.cache.clear()
        gc.collect()

    def rows_between(self, start, end) -> pd.DataFrame:
        start = pd.Timestamp(start).normalize()
        end = pd.Timestamp(end).normalize()
        need = quarters_spanning(start, end)
        need_set = set(need)
        for key in list(self.cache):
            if key not in need_set:
                del self.cache[key]
        gc.collect()
        parts = []
        for y, q in need:
            if (y, q) not in self.cache:
                loaded = self.loader(y, q, self.features)
                if loaded is None:
                    continue
                self.cache[(y, q)] = loaded
            part = self.cache[(y, q)]
            mask = (part["TradeDate"] >= start) & (part["TradeDate"] <= end)
            if bool(mask.any()):
                parts.append(part.loc[mask])
        if not parts:
            return pd.DataFrame()
        return pd.concat(parts, ignore_index=True)


entry_cache = QuarterCache(load_entry_quarter)
recovery_cache = QuarterCache(load_recovery_quarter)
