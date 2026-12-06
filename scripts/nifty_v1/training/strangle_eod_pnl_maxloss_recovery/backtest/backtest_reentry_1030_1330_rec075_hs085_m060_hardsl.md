# Re-entry backtest: first-leg morning book + REC/HS second entries (HARD_SL)

This note describes `backtest_reentry_1030_1330_rec075_hs085_m060_hardsl`.

The notebook is **self-contained**. It builds its own first-leg book under its `OUT_DIR` (via `build_primary_book_for_reentry.py` and the Config in the notebook). It does not read another backtest notebook’s output at runtime. After the first leg exits early, a second short strangle can be opened on the same day using a separate **10:30–13:30** model. Bookkeeping is **additive**: each re-entry is a new trade.

Results below are the current run: 2022 through the week of 17 August 2026. The combined additive book is **+108.26% of capital** across **643** legs (**623** first + **20** second), or about **5.83 points per trade**. First legs alone are **+99.11%** / **5.51 pts**. The 20 second legs add **+9.15%** / **15.84 pts**. Returns are added trade by trade. They are not compounded. Capital base is ₹2,25,000; lot size 65.

---

## 1. What this strategy does

One Nifty short strangle can be sold in the morning (first leg). That book matches the morning entry / recovery exit / trend-skip / afternoon trend-exit design of `backtest_entry_0945_exit_recovery_rolling_trend_er_m_pm_exit`, with one important change for this sleeve: **`TREND_M_SKIP = 0.60`** (instead of 0.75). Only quieter mornings are sold.

If the first leg leaves early on a **recovery model exit** (`stop_pred`) or a **hard stop** (`stop_loss`), and there is still time in the 10:30–13:30 window, a second model can open another short strangle on the **same wing** (same `wing_k`, nearest expiry). That second leg uses the notebook’s hard stop (−0.7 before 10:00, −0.8 after), else marks at 15:15.

```mermaid
flowchart TD
  subgraph first [First leg — morning book]
    E[Entry model 09:45–10:15]
    SK[ER / M skip — M skip 0.60]
    E --> SK
    SK -->|sell| P[Short strangle]
    P --> R[Recovery exit p below 0.20]
    P --> T[From 13:00: afternoon ER and M]
    P --> H[Hard stop −0.7 / −0.8]
    R --> X1[First exit]
    T --> X1
    H --> X1
  end
  subgraph second [Second leg — optional same day]
    X1 -->|stop_pred| REC[REC sleeve: same wing first hit p at least 0.75]
    X1 -->|stop_loss| HS[HS sleeve: same wing first hit p at least 0.85]
    REC --> M2[10:30–13:30 second-entry model]
    HS --> M2
    M2 --> S2[Second hard stop or 15:15]
  end
```

There is at most one first leg per day. There is at most one second leg per day. Second legs are only attempted after early first exits; EOD first legs do not re-enter.

---

## 2. The three models

| | Morning entry | Morning recovery | Second entry |
|---|---|---|---|
| Name | `strangle_eod_binary_lean_0945_1015_15m_rolling` | `strangle_eod_binary_lean_1000_1400_recovery_rolling` | `strangle_eod_binary_lean_1030_1330_15m_rolling` |
| Role here | Choose the wing to sell | Early leave on the first leg | Choose when to sell again after an early leave |
| Window | 09:45–10:15, 1-minute | ~10:15–14:45, 2-minute path | 10:30–13:30, 1-minute |
| Decision | Enter if p ≥ **0.50** (unless trend skip) | Exit if p stays below **0.20** for **2** bars | REC: p ≥ **0.75** after `stop_pred`; HS: p ≥ **0.85** after `stop_loss` |

All three answer a hold-to-15:15 style question about a short strangle (capital return vs a positive threshold). The second-entry trainer and features are separate from the morning pair.

### How the morning entry model was built

Same design as in the pm_exit note:

- **Label:** 1 if holding that wing from the bar’s entry price to the 15:15 close returns more than **+0.2%** of capital (after 0.5% slippage), else 0.
- **Features:** lean morning combine `combine_data_strangle_eod_explainable_0945_1015_lean_15m` (premium/spot, greeks, overnight spot/VIX, wing win-rate style features, etc.). About 60 columns per row.
- **Training:** LightGBM binary, **rolling weekly out-of-time**. Each OOT Monday uses a prior ~6-month train window. One model folder per OOT week under `data/models/v1/nifty/strangle_eod_binary_lean_0945_1015_15m_rolling/{YYYY-MM-DD}/`.
- **Wings:** nearest expiry, wings 0–10. At each fill clock the backtest takes the first minute with some wing p ≥ 0.50 and sells the highest-p qualifying wing.

### How the recovery model was built

- Same label idea on a **fixed** put/call/expiry path after entry.
- Combine: `combine_data_strangle_eod_explainable_1000_1400_lean_recovery` (2-minute bars).
- Models: `strangle_eod_binary_lean_1000_1400_recovery_rolling`, same weekly OOT layout.
- In the book, exit when lag-1 probability stays below **0.20** for **two** recovery bars (four minutes).

### How the second-entry model was built

Documented in `train_strangle_eod_binary_lean_1030_1330_15m_rolling_oot.ipynb`:

| Item | Value |
|---|---|
| Combine | `combine_data_strangle_eod_explainable_1030_1330_lean_15m` |
| Target | `target_variable_strangle_pnl_eod_maxloss_0945_1400` |
| Model group | `strangle_eod_binary_lean_1030_1330_15m_rolling` |
| Signal window | 10:30–13:30 inclusive |
| First OOT week | 2021-07-05 |
| Last primary OOT | second-to-last week through data (through week of 17 Aug 2026) |
| Train window | ~6 months ending the Friday before each OOT Monday |
| Val split | random within train |
| Nearest expiry | yes (`is_nearest_expiry` filtered) |

Each week saves `lgbm_binary_pos.pkl`, importance, and top features under `data/models/v1/nifty/strangle_eod_binary_lean_1030_1330_15m_rolling/{YYYY-MM-DD}/`.

In this backtest the second model is scored on bars **after** the first exit (plus a 1-minute delay), still inside 10:30–13:30, on the **same `wing_k`**. Policy is **first hit**: the first bar that clears the sleeve threshold is taken.

---

## 3. First-leg rules (this notebook’s Config)

These match the pm_exit morning book except `TREND_M_SKIP`.

| Parameter | Value | Role |
|---|---|---|
| `ENTRY_PROB_THR` | 0.50 | Sell only if entry p ≥ 0.50 |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16 | Allowed fill clocks (decision is lag-1) |
| `TREND_ER_MIN` / `TREND_M_MIN` | 0.40 / 0.50 | Skip when both ER and M clear (one-way and already large) |
| `TREND_M_SKIP` | **0.60** | Skip when entry-time M ≥ 0.60 alone |
| `EXIT_PROB_THR` / confirm | 0.20 / 2 bars | Recovery early leave |
| `EXIT_TREND_START_T` | 13:00 | Afternoon ER/M exit watch starts |
| `EXIT_TREND_ER_MIN` / `M_MIN` / confirm | 0.10 / 1.00 / 3 min | Afternoon trend leave |
| Primary hard stop | −0.7 before 10:00, −0.8 after | Open then close each minute |
| Slippage | 0.5% entry and exit | On option prices |

### Path efficiency and move (ER / M)

Same formulae as the pm_exit note:

```text
ER = |P_t − P_09:15| / sum(|ΔP|) from 09:16 through t
R5 = mean of (High−Low)/prior 15:15 over the last 5 sessions
M  = |P_t − C_yday| / (C_yday × R5)
```

- **Entry:** scored once at the entry decision minute → stored as `path_eff` / `move_vs_r5`.
- **Afternoon exit:** re-scored every minute from 13:00; three consecutive minutes with ER ≥ 0.10 and M ≥ 1.00 → fill next minute close (`trend_exit`).
- **`MOVE_VS_R5_MAX = 0.60`:** sleeve filter on the finished first-leg book (entry-time M ≤ 0.60). With `TREND_M_SKIP = 0.60` at build time this is essentially the same quieter-day universe.

---

## 4. Second-leg rules

| Sleeve | First exit that qualifies | Wing / policy | Pred thr | Delay | Second exit |
|---|---|---|---|---|---|
| **REC** | `stop_pred` | `same_wing` · `first_hit` | ≥ 0.75 | exit + 1 minute | Hard stop (−0.7/−0.8) else 15:15 |
| **HS** | `stop_loss` | `same_wing` · `first_hit` | ≥ 0.85 | exit + 1 minute | Hard stop (−0.7/−0.8) else 15:15 |

Shared:

- Signal window **10:30–13:30** after the first exit.
- First exit must be before 13:30 so a re-entry window remains.
- Additive PnL: first return and second return are separate rows in `trades_all.csv`.

---

## 5. Final strategy flow (end to end)

1. **Morning decision (09:45–10:15).** Score wings with the entry model. If some wing has p ≥ 0.50, take the best. Compute ER and M at that decision minute.
2. **Skip.** If M ≥ 0.60, or (ER ≥ 0.40 and M ≥ 0.50), do not sell.
3. **Fill.** Sell the chosen wing at the fill clock (lag-1), 0.5% slippage.
4. **Manage first leg.** Independently watch:
   - recovery model (p &lt; 0.20 for two bars),
   - hard stop (−0.7 / −0.8),
   - from 13:00, afternoon ER/M for 3 minutes.
   Keep the **earliest** fill. Same-minute ties prefer the hard stop. Else mark at 15:15.
5. **Optional second entry.** If first exit is `stop_pred` or `stop_loss` and time remains in 10:30–13:30:
   - score the same wing on the 10:30–13:30 model after exit+1m,
   - REC needs p ≥ 0.75; HS needs p ≥ 0.85,
   - first clearing bar is the second entry.
6. **Manage second leg.** Hard stop then EOD only (no recovery / afternoon trend exit on the second leg in this notebook).
7. **Book.** Sum all first-leg and second-leg capital returns (additive).

---

## 6. How to read the activity numbers

| Metric | Definition |
|---|---|
| `n_entry` | First-leg fills in the sleeve |
| `n_second` / `n_rec` / `n_hs` | Second legs (all / REC / HS) |
| `n_trades` | `n_entry + n_second` (additive) |
| `n_trade_days` | Unique TradeDates with a first leg |
| `n_session_days` | All primary-book session days (sold, skip, or no entry) |
| `trade_rate` | **`n_trade_days / n_session_days`** (always ≤ 1) |
| `second_attempt_rate` | `n_second / n_trade_days` |
| `points_per_trade` | Mean of `return_pct × 225000 / (65 × 100)` over additive legs |
| `points_per_trade_entry` / `_second` | Same, first legs only / second legs only |
| `max_drawdown_pct` | Peak-to-trough of cumulative capital return (path starts at 0; year paths restart) |

Points use capital base ₹2,25,000 and lot 65, so one percentage point of capital return is **3.4615** index points of PnL in this scaling (`225000 / 6500`).

---

## 7. Results (current run)

### Headline

| Book | n | Sum return | Pts / trade | Win rate | 2026 return |
|---|---:|---:|---:|---:|---:|
| First leg only (M≤0.60) | 623 | +99.11% | 5.51 | 58.6% | +15.93% |
| REC second legs | 11 | +5.89% | 18.55 | 72.7% | 0 |
| HS second legs | 9 | +3.26% | 12.52 | 77.8% | 0 |
| All second legs | 20 | +9.15% | 15.84 | 75.0% | 0 |
| **Combined additive** | **643** | **+108.26%** | **5.83** | **59.1%** | **+15.93%** |

Four of the twenty second legs were hard-stopped. Full-sample max drawdown on the additive path is about **−7.03%**.

### Year by year (additive book)

| Year | First | Second (REC/HS) | Legs | Trade days | Session days | Trade rate | 2nd attempt rate | Pts / trade | Pts entry | Pts second | Sum ret | Win rate | Max DD |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 117 | 3 (1/2) | 120 | 117 | 247 | 47.4% | 2.6% | 6.90 | 6.47 | 23.52 | +23.92% | 60.0% | −3.83% |
| 2023 | 120 | 5 (4/1) | 125 | 120 | 245 | 49.0% | 4.2% | 4.41 | 4.43 | 3.92 | +15.92% | 56.8% | −2.86% |
| 2024 | 175 | 8 (5/3) | 183 | 175 | 245 | 71.4% | 4.6% | 4.59 | 3.66 | 25.12 | +24.29% | 57.9% | −5.38% |
| 2025 | 144 | 4 (1/3) | 148 | 144 | 246 | 58.5% | 2.8% | 6.60 | 6.60 | 6.40 | +28.20% | 60.8% | −5.49% |
| 2026 | 67 | 0 | 67 | 67 | 157 | 42.7% | 0.0% | 8.23 | 8.23 | — | +15.93% | 61.2% | −2.43% |
| **All** | **623** | **20 (11/9)** | **643** | **623** | **1140** | **54.6%** | **3.2%** | **5.83** | **5.51** | **15.84** | **+108.26%** | **59.1%** | **−7.03%** |

Trade rate here is first-leg participation vs all session days in the primary calendar, not legs per trade day. Second attempts are rare (~3% of trade days).

Approximate rupee PnL at ₹2,25,000 capital (not compounded): **+108.26% → about ₹2,43,582**.

---

## 8. Outputs

All under:

`data/backtests/v1/nifty/strangle_reentry_1030_1330_rec075_hs085_m060_hardsl/`

| File | Contents |
|---|---|
| `primary_trades_all.csv` | First-leg book built by this notebook |
| `trades_all.csv` | Additive first + second legs |
| `reentries.csv` / `_rec` / `_hs` | Second-leg detail |
| `summary.csv` | Baseline vs sleeves vs combined |
| `activity_overall.csv` / `by_year_activity.csv` | Trade rate, pts/trade, drawdown |
| `by_year.csv` / `by_month.csv` / `by_week.csv` | Return aggregates |
| `by_leg.csv` / `by_sleeve.csv` | First vs reentry; REC vs HS vs baseline |
| `trade_sheet_reentry_rec075_hs085_m060_hardsl.csv` | One row per first-leg day + second columns when taken |
| `…_parameters.json` | Config snapshot |
| `config.json` | Full run config |

The trade sheet carries per-row entry/exit probabilities and thresholds, entry ER/M (`entry_path_eff`, `entry_move_vs_r5`), exit ER/M when the leave was `trend_exit`, and repeated `param_*` Config fields so the CSV stands alone.

---

## 9. Notebook layout

1. **Config** — all first-leg and second-leg knobs; `REBUILD_PRIMARY` rebuilds `primary_trades_all.csv` from models and tape.
2. **Helpers** — scoring, capital return, drawdown, trend maps.
3. **First-leg cascade** — option tape, primary hard stop, afternoon trend exit, earlier-of-three resolution.
4. **Build / load primary** — own CSV only.
5. **Score 10:30–13:30** — second-entry features on eligible days.
6. **Pick REC + HS** — same wing, first hit, hard-stop second exit.
7. **Additive book + activity** — trade rate, points, drawdown.
8. **Trade sheet** — named `trade_sheet_reentry_rec075_hs085_m060_hardsl*.csv`.

Set `REBUILD_PRIMARY = True` only when Config first-leg knobs change; a full rebuild is on the order of ~10 minutes for 2022–2026.

---

## 10. Relation to the baseline morning book

The frozen pm_exit run with `TREND_M_SKIP = 0.75` sold **686** days for about **+93.4%** / **4.71 pts**. Days with entry M between 0.60 and 0.75 were net negative on that sample. This reentry notebook rebuilds the first leg with **`TREND_M_SKIP = 0.60`**, keeps **623** quieter days (**+99.1%** / **5.51 pts**), then adds **20** second legs for a combined **+108.3%** / **5.83 pts**.
