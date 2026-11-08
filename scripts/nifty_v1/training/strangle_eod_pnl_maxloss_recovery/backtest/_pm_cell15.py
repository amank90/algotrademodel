def print_trade(row: pd.Series) -> None:
    if row.get("exit_reason") == "no_entry":
        print(f"{row['TradeDate']} {row['weekday'][:3]} no entry")
        return
    ret = row.get("return_pct")
    ret_s = f"{float(ret):+.3f}" if pd.notna(ret) else "nan"
    print(
        f"{row['TradeDate']} {str(row['weekday'])[:3]} wing={row.get('wing_k')} "
        f"PE {row.get('pe_strike')} CE {row.get('ce_strike')} exp={row.get('ExpiryDate')} "
        f"entry {row.get('entry_clock')} price {row.get('entry_price_time')} (signal {row.get('signal_bar')}) "
        f"p={row.get('entry_prob')} thr={row.get('entry_thr')} "
        f"spot={row.get('entry_spot')} pe={row.get('entry_pe')} ce={row.get('entry_ce')} | "
        f"exit {row.get('exit_clock')} price {row.get('exit_price_time')} {row.get('exit_reason')} "
        f"exit_thr={row.get('exit_thr')} exit_p={row.get('exit_pred')} "
        f"spot={row.get('exit_spot')} pe={row.get('exit_pe')} ce={row.get('exit_ce')} "
        f"ret={ret_s}"
    )


def _taken_trades(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "exit_reason" not in frame.columns:
        return frame.iloc[0:0]
    taken = frame.loc[frame["exit_reason"].isin(["stop_pred", "stop_loss", "hold_to_eod", "trend_exit"])].copy()
    if "return_pct" in taken.columns:
        taken = taken.dropna(subset=["return_pct"])
    return taken


def print_week_block(rows: list[dict], cum_ret: float) -> float:
    """Print each day, then the week stats. cum_ret is the running sum of trade returns."""
    if not rows:
        print(f"  WEEK: no session days | cum_ret={cum_ret:+.3f}", flush=True)
        return cum_ret
    frame = pd.DataFrame(rows)
    for _, row in frame.iterrows():
        print_trade(row)
    n_days = int(len(frame))
    taken_mask = frame["exit_reason"].isin(["stop_pred", "stop_loss", "hold_to_eod", "trend_exit"]) if "exit_reason" in frame.columns else pd.Series(False, index=frame.index)
    taken = _taken_trades(frame)
    n_tr = int(len(taken))
    skipped = n_days - int(taken_mask.sum())
    week_sum = float(taken["return_pct"].sum()) if n_tr else 0.0
    cum_ret = cum_ret + week_sum
    if n_tr == 0:
        print(
            f"  WEEK: trade_rate=0.0% (0/{n_days}, {n_days} skip) | winrate=n/a | "
            f"sum_ret=+0.000 cum_ret={cum_ret:+.3f}",
            flush=True,
        )
        return cum_ret
    wins = int((taken["return_pct"] > 0).sum())
    losses = n_tr - wins
    wings = ",".join(str(int(w)) for w in sorted(pd.to_numeric(taken["wing_k"], errors="coerce").dropna().unique()))
    print(
        f"  WEEK: trade_rate={100.0 * n_tr / n_days:.1f}% ({n_tr}/{n_days}, {skipped} skip) | "
        f"winrate={100.0 * wins / n_tr:.1f}% ({wins}W/{losses}L) | "
        f"wings={wings} | "
        f"sum_ret={week_sum:+.3f} mean_ret={taken['return_pct'].mean():+.3f} cum_ret={cum_ret:+.3f} | "
        f"stop_pred={int((taken['exit_reason'] == 'stop_pred').sum())} "
        f"stop_loss={int((taken['exit_reason'] == 'stop_loss').sum())} "
        f"trend_exit={int((taken['exit_reason'] == 'trend_exit').sum())} "
        f"hold_eod={int((taken['exit_reason'] == 'hold_to_eod').sum())}",
        flush=True,
    )
    return cum_ret


def print_closed_months(rows: list[dict], printed: set[tuple[int, int]], final: bool = False) -> None:
    """Print a month once a later month has started. cum_ret is the sum of trade returns through that month."""
    if not rows:
        return
    frame = pd.DataFrame(rows)
    if "TradeDate" not in frame.columns:
        return
    frame["TradeDate"] = pd.to_datetime(frame["TradeDate"])
    latest = frame["TradeDate"].max()
    cutoff = (int(latest.year), int(latest.month))
    months = sorted({(int(d.year), int(d.month)) for d in frame["TradeDate"]})
    taken = _taken_trades(frame)
    if len(taken):
        taken = taken.copy()
        taken["TradeDate"] = pd.to_datetime(taken["TradeDate"])
    for ym in months:
        if ym in printed:
            continue
        if not final and ym >= cutoff:
            continue
        month_end = pd.Timestamp(year=ym[0], month=ym[1], day=1) + pd.offsets.MonthEnd(0)
        if len(taken):
            in_m = taken.loc[(taken["TradeDate"].dt.year == ym[0]) & (taken["TradeDate"].dt.month == ym[1])]
            through = taken.loc[taken["TradeDate"] <= month_end]
        else:
            in_m = taken
            through = taken
        n_tr = int(len(in_m))
        month_sum = float(in_m["return_pct"].sum()) if n_tr else 0.0
        cum_m = float(through["return_pct"].sum()) if len(through) else 0.0
        wr_s = f"{100.0 * float((in_m['return_pct'] > 0).mean()):.1f}%" if n_tr else "n/a"
        print(
            f"  MONTH {ym[0]}-{ym[1]:02d}: trades={n_tr} winrate={wr_s} "
            f"sum_ret={month_sum:+.3f} cum_ret={cum_m:+.3f}",
            flush=True,
        )
        printed.add(ym)


def max_drawdown_pct(returns: pd.Series) -> float:
    """Largest peak-to-trough drop of the cumulative return. The path starts at 0."""
    values = pd.to_numeric(returns, errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan")
    equity = np.concatenate([[0.0], np.cumsum(values)])
    peak = np.maximum.accumulate(equity)
    return float((equity - peak).min())


def aggregate(trades: pd.DataFrame, freq: str) -> pd.DataFrame:
    taken = trades.loc[trades["exit_reason"].isin(["stop_pred", "stop_loss", "hold_to_eod", "trend_exit"])].copy()
    taken = taken.dropna(subset=["return_pct"])
    if taken.empty:
        return pd.DataFrame()
    taken["TradeDate"] = pd.to_datetime(taken["TradeDate"])
    if freq == "week":
        taken["bucket"] = (taken["TradeDate"] - pd.to_timedelta(taken["TradeDate"].dt.dayofweek, unit="D")).dt.date
    elif freq == "month":
        taken["bucket"] = taken["TradeDate"].dt.to_period("M").astype(str)
    else:
        taken["bucket"] = taken["TradeDate"].dt.year
    rows = []
    for bucket, g in taken.groupby("bucket", sort=True):
        g = g.sort_values("TradeDate")
        row = {
            freq: bucket,
            "n_trades": int(len(g)),
            "sum_return_pct": float(g["return_pct"].sum()),
            "mean_return_pct": float(g["return_pct"].mean()),
            "median_return_pct": float(g["return_pct"].median()),
            "winrate": float((g["return_pct"] > 0).mean()),
            "n_stop_pred": int((g["exit_reason"] == "stop_pred").sum()),
            "n_stop_loss": int((g["exit_reason"] == "stop_loss").sum()),
            "n_trend_exit": int((g["exit_reason"] == "trend_exit").sum()),
            "n_hold_eod": int((g["exit_reason"] == "hold_to_eod").sum()),
        }
        if freq == "year":
            row["max_drawdown_pct"] = max_drawdown_pct(g["return_pct"])
        rows.append(row)
    return pd.DataFrame(rows)


all_trades = []
running_rows: list[dict] = []
printed_months: set[tuple[int, int]] = set()
cum_ret = 0.0
t_all = perf_counter()
for year in run_years:
    entry_cache.clear()
    recovery_cache.clear()
    clear_leg_cache()
    year_weeks = weeks.loc[weeks["year"] == year]
    print(f"\n==== {year} | {len(year_weeks)} OOT weeks ====")
    year_rows: list[dict] = []
    for _, w in year_weeks.iterrows():
        print(f"-- OOT {w['oot_monday']} -> {pd.Timestamp(w['friday']).date()}", flush=True)
        week_rows = run_week(w["monday"], w["friday"], w["oot_monday"])
        cum_ret = print_week_block(week_rows, cum_ret)
        running_rows.extend(week_rows)
        print_closed_months(running_rows, printed_months, final=False)
        year_rows.extend(week_rows)
    year_trades = pd.DataFrame(year_rows)
    if year_trades.empty:
        print(f"{year}: no rows")
        continue
    year_trades = attach_leg_prices(year_trades)
    clear_leg_cache()
    taken = year_trades.loc[year_trades["exit_reason"].isin(["stop_pred", "stop_loss", "hold_to_eod", "trend_exit"])]
    taken = taken.sort_values("TradeDate") if len(taken) else taken
    year_dd = max_drawdown_pct(taken["return_pct"]) if len(taken) else float("nan")
    print(
        f"{year} trades={len(taken)} "
        f"sum_ret={taken['return_pct'].sum() if len(taken) else float('nan'):+.2f} "
        f"winrate={(taken['return_pct'] > 0).mean() if len(taken) else float('nan'):.3f} "
        f"max_dd={year_dd:+.2f}"
    )
    year_trades.to_csv(OUT_DIR / f"trades_{year}.csv", index=False)
    all_trades.append(year_trades)
    gc.collect()

print_closed_months(running_rows, printed_months, final=True)
trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
if trades.empty:
    raise RuntimeError("No trades produced")
trades.to_csv(OUT_DIR / "trades_all.csv", index=False)
by_week = aggregate(trades, "week")
by_month = aggregate(trades, "month")
by_year = aggregate(trades, "year")
by_week.to_csv(OUT_DIR / "by_week.csv", index=False)
by_month.to_csv(OUT_DIR / "by_month.csv", index=False)
by_year.to_csv(OUT_DIR / "by_year.csv", index=False)
print(f"\nSaved under {OUT_DIR} in {(perf_counter()-t_all)/60:.1f} min")
n_trend = int((trades["exit_reason"] == "trend_skip").sum())
n_m_skip = int((trades["exit_reason"] == "trend_m_skip").sum())
print(f"trend_skip days={n_trend} trend_m_skip days={n_m_skip}")
display(Markdown("### By year"))
display(by_year.round(4))
display(Markdown("### By month"))
display(by_month.round(4))
display(Markdown("### By week (last 12)"))
display(by_week.tail(12).round(4))
