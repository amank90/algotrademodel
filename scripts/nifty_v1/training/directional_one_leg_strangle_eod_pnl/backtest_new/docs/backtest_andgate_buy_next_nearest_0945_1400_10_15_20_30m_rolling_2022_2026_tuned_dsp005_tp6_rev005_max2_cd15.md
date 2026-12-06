# Tuned AND-gate buy-next backtest (dsp0.05 · TP6 · rev0.05 · max2 · cd15)

Documentation for notebook  
`backtest_new/backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb`.

**What this stack does:** **buy one-leg next-nearest** CE/PE entries gated by **four horizon models AND-ed together** on a **lag-1 signal bar**, filtered by morning spot direction (`force_dsp0916`), then exited on a **1m tape path** with **TP +6%** / **rev_spot 0.05%** / else **hold 15m**, with same-day **re-entry** (max 2 / day, 15m cooldown).

**Locked iteration (recommended):** thr **0.60 / 0.60 / 0.60 / 0.70** · `force_dsp0916=0.05` · TP **+6** · rev **0.05** · **max2** · **cd15** · no SL · slope15m off.

| Split | n | sum_ret % | winrate | MDD | trade_rate |
|-------|--:|----------:|--------:|----:|-----------:|
| **ALL** (2022→2026-08) | **396** | **≈ 531.5** | ≈ 0.41 | ≈ −34.0% | ≈ 0.34/day |
| **seen** | 231 | ≈ 420.0 | ≈ 0.45 | ≈ −42.6% | ≈ 0.35 |
| **unseen** (Feb/May/Aug/Nov 2022–2025) | 102 | ≈ 45.3 | ≈ 0.35 | ≈ −39.2% | ≈ 0.31 |
| **fwd2026** | 63 | ≈ 66.3 | ≈ 0.35 | ≈ −21.5% | ≈ 0.39 |

Returns are **premium % on debit** (not capital % / margin). Win booked if `exit_return_pct > 2.0`. Lot **65** used only for ₹ PnL display.

> **How this lock was chosen:** seen/unseen fine-tune on the 1m path AND-gate book (same models). Unseen months = **Feb / May / Aug / Nov** for **2022–2025**; **fwd2026** is report-only (not used to pick knobs).

---

## 1. Models used in this backtest

| Role | Used here? | Model directory |
|------|------------|-----------------|
| Horizon **10m** | **Yes** — AND gate | `data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/{YYYY-MM-DD}/10m/` |
| Horizon **15m** | **Yes** — AND gate (+ primary rank fallback) | `…/{YYYY-MM-DD}/15m/` |
| Horizon **20m** | **Yes** — AND gate | `…/{YYYY-MM-DD}/20m/` |
| Horizon **30m** | **Yes** — AND gate (higher thr 0.70) | `…/{YYYY-MM-DD}/30m/` |

Scored book (precomputed probs + labels + `d_spot_pct_0916`):

`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15/scored_preds_10_15_20_30m_2022_2026.parquet`

Joined BT feature cache:

`…/_cache_joined_buy_next_bt_f32.parquet`

Locked outputs:

`data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15/`

All four heads are **LightGBM binary classifiers**, trained with **rolling weekly OOT** (one week folder per Monday). ~**269** weeks on disk (`2021-07-05` → `2026-08-24`). Each week×horizon saves `lgbm_binary_pos.pkl`, `features.csv`, importance CSVs, and val threshold sweep artifacts. **This backtest does not use weekly Val thr** — it uses the **fixed locked thr map** below.

---

## 2. How the models are trained

### 2.1 Buy-next nearest binary (per horizon)

| Item | Value |
|------|--------|
| Train notebook | `training_buy_next/train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb` (deterministic twin available) |
| Combine | `combine_data_one_leg_directional_eod_0945_1400_next_nearest` |
| Target | `target_variable_directional_buy_one_leg_next_nearest_10_15_20_30m_0945_1400` |
| Row grain | One row per `(Datetime, side, wing_k, strike, ExpiryDate)` in **09:45–14:00**, **next-nearest** expiry only |
| Continuous targets | `return_{10,15,20,30}m_pct` — **premium %** of long one-leg from entry → +h minutes |
| Binary label | `y_pos_{h} = 1` if `return_{h}_pct > 2.0` (POS_THRESHOLD) |
| Features | ~**69** lean cols/week (`features.csv`): wing / TTE / session / VIX / IV / Greeks / path / break / d_spot / d_vix / wing winrates |
| Output score | `pred_p_{h}` = P(premium return > 2% by +h) |

**Feature source:** `features/combine_one_leg_0945_1400_next_nearest_lib.py` (`MODEL_FEATURE_COLS`, ~69 cols after dropping constant expiry flags).  
**Interpretation:** models rank **long CE/PE** candidates that are likely to be **> +2% premium** within 10–30 minutes. The backtest AND-gates all four probs, then manages exit on the **1m option tape** (not by forcing the 15m feature return).

### 2.2 Feature importance — what the model actually uses

Mean **LightGBM gain share** across all week×horizon boosters in the BT window (**2022-01-03 → 2026-08-24**, 4 horizons ≈ **972** models). Top **25** features carry ≈ **82%** of total gain; the other ≈44 share ≈ **18%**.

**Theme:** the book is driven by **vol regime + overnight/open spot context + path/S-R state**, then finer Greek/IV deltas and wing history. Raw level Greeks (`vega`, `gamma`, `abs_delta`) and break *flags* rank low; **ages, VWAP distance, and prior-EOD / since-09:16 deltas** rank high.

#### Top 25 (definition + why useful for buy-next)

| # | Feature | Mean gain | Definition | Why it helps |
|--:|---------|----------:|------------|--------------|
| 1 | `vix_close` | **8.54%** | India VIX at the entry minute | Sets the vol regime for option premium moves; highest single feature. High VIX → larger premium swings / different hit rates for +2% labels. |
| 2 | `d_vix_prior_eod` | **5.84%** | `vix_now − vix` at prior session **15:15** | Overnight / multi-session VIX shift. Rising VIX overnight often means richer premium paths for longs; falling VIX the opposite. |
| 3 | `d_spot_pct_prior_eod` | **5.31%** | Spot % change from prior **15:15** close to now | Gap + continuation vs mean-reversion context for directional longs (CE on strength, PE on weakness). |
| 4 | `move_vs_r5` | **5.26%** | `\|spot_t − yday_15:15\| / (yday_close × r5)` where `r5` = mean of last ~5 prior days’ (H−L)/prior_close | How “stretched” today’s move is vs a normal day. Extreme stretch → premium already expanded or mean-reversion risk. |
| 5 | `path_eff` | **5.11%** | From 09:15 close: `\|spot_t − spot_0915\| / Σ\|Δspot\|` along the minute path | **1** = clean trend; **low** = choppy. Clean trends favor holding directional long premium; chop kills short-horizon buys. |
| 6 | `d_vix_0916` | **4.77%** | `vix_now − vix` at **09:16** | Intraday VIX build since open. Rising intradaily VIX supports long premium; crush hurts. |
| 7 | `d_spot_pct_0916` | **4.75%** | Spot % from **09:16** to now | Morning direction / magnitude. Also the BT **`force_dsp0916`** filter input (CE if ≥+0.05, PE if ≤−0.05). |
| 8 | `dist_vwap_pct` | **3.81%** | `(spot − vwap_t) / spot × 100`; VWAP ≈ equal-weight typical price (H+L+C)/3 from 09:15 | Distance above/below session fair value. Extension vs VWAP informs whether a breakout long still has room or is late. |
| 9 | `break_up_age_min` | **3.46%** | Minutes since current **session-high break** episode started (0 if not above prior session resist) | Fresh vs stale upside break. Fresh breaks often better for CE buys; old extensions more exhausted. |
| 10 | `break_dn_age_min` | **3.41%** | Same for **session-low break** (downside) | Symmetric for PE: age of the downside break episode. |
| 11 | `iv` | **3.34%** | Implied vol of this CE/PE leg at `t` | Level of option richness. Interacts with VIX / deltas to judge whether +2% premium is still reachable. |
| 12 | `day_of_week` | **3.26%** | Mon=0 … Fri=4 | Weekly seasonality in Nifty options (expiry week vs mid-week behaviour). |
| 13 | `d_iv_prior_eod` | **2.98%** | This leg’s IV now minus IV at prior **15:15** (same side/wing join logic) | Overnight IV reprice of the contract family — expansion vs crush into the session. |
| 14 | `d_iv_0916` | **2.89%** | IV now minus IV at **09:16** | Intraday IV path since open for this leg. |
| 15 | `d_abs_delta_prior_eod` | **2.37%** | `\|Δ\|` now minus prior EOD `\|Δ\|` | How much the strike has moved toward/away from ATM overnight → moneyness / sensitivity change. |
| 16 | `range_loc` | **2.31%** | `(close − sess_low) / (sess_high − sess_low)` so far today | Where price sits in the day’s range (0=low, 1=high). Edge longs prefer aligned extremes with path_eff. |
| 17 | `d_abs_delta_0916` | **2.29%** | `\|Δ\|` now minus 09:16 `\|Δ\|` | Intraday moneyness drift since open. |
| 18 | `d_vix_30m` | **2.04%** | VIX now − VIX 30m earlier | Short-horizon vol impulse into the decision minute. |
| 19 | `d_spot_pct_30m` | **2.03%** | Spot % over the last 30 minutes | Recent momentum / pullback into the signal bar (complements open and overnight spot). |
| 20 | `wing_winrate_7d` | **1.48%** | Prior **7** sessions’ hit rate for this `(side, wing_k)` at 09:45-style labels (shifted; no same-day leak) | Persistence of which wings have been paying for buys lately. |
| 21 | `d_credit_pct_prior_eod` | **1.45%** | Change in `option_price/spot` vs prior EOD | Overnight premium-as-%-of-spot reprice (cheap/rich vs spot). |
| 22 | `wing_winrate_3d` | **1.42%** | Same as 7d but **3** sessions | Faster adaptation of wing quality. |
| 23 | `tte_days` | **1.41%** | Calendar days from session date to expiry | Next-nearest TTE controls theta/gamma; short TTE → faster premium % moves. |
| 24 | `d_iv_30m` | **1.32%** | IV now − IV 30m earlier | Near-term IV impulse on the leg. |
| 25 | `d_abs_delta_30m` | **1.29%** | `\|Δ\|` now − `\|Δ\|` 30m earlier | Near-term moneyness / delta drift. |

**Rough clusters inside the top 25**

| Cluster | Features | Role |
|---------|----------|------|
| Vol regime | `vix_close`, `d_vix_*`, `iv`, `d_iv_*` | Is premium likely to expand enough for a +2% long? |
| Spot context | `d_spot_pct_prior_eod`, `d_spot_pct_0916`, `d_spot_pct_30m`, `move_vs_r5`, `path_eff` | Direction, stretch, trend quality |
| Session geometry | `dist_vwap_pct`, `range_loc`, `break_*_age_min` | Where we are in the day’s structure |
| Contract / history | `tte_days`, `day_of_week`, `wing_winrate_*`, `d_abs_delta_*`, `d_credit_pct_prior_eod` | Which wing/day is historically workable |

#### Remaining features (~44 cols, ≈18% combined gain) — brief

Same families, lower average importance:

- **Shorter deltas (5m / 15m):** `d_spot_pct_15m/5m`, `d_vix_15m/5m`, `d_iv_15m/5m`, `d_abs_delta_15m/5m`, `d_credit_pct_*`, `d_vega_*`, `d_gamma_*` — noisier local impulses; useful as tie-breakers, not primary drivers.
- **Level Greeks / premium:** `vega`, `gamma`, `abs_delta`, `credit_pct_spot`, `vega_chg_15m`, `gamma_chg_15m` — absolute sensitivity; mostly dominated by **delta-of-Greek** and VIX/IV context above.
- **Break flags & thrust:** `broke_sess_high/low`, `broke_roll30_*`, `broke_vwap`, `break_up/dn_thrust`, `false_break_*_15m`, `mins_above_resist_15`, `mins_below_support_15`, `extension_from_break_pct`, `break_aligned_with_side` — binary/sparse S-R signals; **ages** and continuous `dist_vwap` / `range_loc` already capture most of the structure.
- **Structure leftovers:** `wing_k`, `is_call`, `is_expiry_day` — needed for identity of the row; individually low gain because side/wing effects are partly absorbed by winrates, deltas, and the BT dsp filter.

Full name list and group tags: `FEATURE_EXPLAINABILITY` / `SIGNAL_GROUPS` in `combine_one_leg_0945_1400_next_nearest_lib.py`. Per-week ranks: each model folder’s `importance_binary.csv` / `top20_features.csv`.

---

## 3. Backtest overview

1. Load joined features (combine + targets) for BT window **2022-01-01 → 2026-08-31**; score each OOT week with that week’s four boosters → `pred_p_*`.
2. Walk **fill clocks** chronologically **09:46–14:00** (1m grid).
3. At each fill clock `T`, read the **lag-1 signal bar** `T−1m` and require **AND** over enabled horizons:  
   `pred_p_h(T−1) ≥ thr_h` for all h ∈ {10m,15m,20m,30m}.
4. Direction head: keep CE only if `d_spot_pct_0916 ≥ +0.05`, PE only if `≤ −0.05` (on the **signal** bar).
5. Rank survivors by **mean** of the four `pred_p_*`; pick best `(side, wing_k)`; **fill** that contract at clock `T` (prices from raw option tape).
6. Exit path on 1m quotes: first hit of **TP +6%** or **rev_spot 0.05%**, else **hold 15m**. Slippage **0.5% / 0.5%** on debit buy / credit sell.
7. After exit, cooldown **15m**; allow up to **2** entries/day.
8. Report **seen / unseen / fwd2026**, yearly tables, full trade sheet.

### 3.1 Lag-1 signal vs fill (critical)

| Event | Clock | What is used |
|-------|-------|----------------|
| Model probs + dsp filter + rank | **signal bar `T−1`** | `pred_p_*`, `d_spot_pct_0916` |
| Option fill (entry debit) | **fill clock `T`** | raw CE/PE close at `T` |
| First fill of day | **09:46** | signal = **09:45** (first train bar) |

So decisions never peek at the fill bar’s own model features; fill is always **+1 minute** after the signal.

**Worked example (from trade sheet):**  
2022-01-06 · `signal_bar=10:04` · `entry_clock=10:05` · PE wing 10 · all four preds ≥ thr · exit `take_profit` at 10:11 · `exit_return_pct ≈ +9.53%`.

### 3.2 AND-gate + direction head

```text
qualify(row) =
    pred_p_10m ≥ 0.60
  ∧ pred_p_15m ≥ 0.60
  ∧ pred_p_20m ≥ 0.60
  ∧ pred_p_30m ≥ 0.70
  ∧ (
        (side == CE ∧ d_spot_pct_0916 ≥ +0.05)
      ∨ (side == PE ∧ d_spot_pct_0916 ≤ −0.05)
    )
```

Among qualified rows at the signal minute, pick:

```text
rank_score = mean(pred_p_10m, pred_p_15m, pred_p_20m, pred_p_30m)   # RANK_MODE=mean_enabled
```

Optional (off in this lock): `FORCE_SLOPE_15M_THR` — same CE/PE sign rule on `d_spot_pct_15m`.

### 3.3 Return % and 0.5% slippage

Booked return is **premium % on the long debit** (not capital/margin):

```text
entry_px = entry_debit × (1 + 0.5/100)     # buy worse
exit_px  = exit_credit × (1 − 0.5/100)     # sell worse
premium_points = exit_px − entry_px
exit_return_pct = (exit_px / entry_px − 1) × 100
pnl_rupees = premium_points × LOT_SIZE     # LOT_SIZE=65 (display only)
```

Constants in notebook: `SLIP_ENTRY = 0.5/100`, `SLIP_EXIT = 0.5/100`, `POS_THRESHOLD = 2.0` (`y_booked = exit_return_pct > 2`).

### 3.4 Exit path (1m tape)

With `LOOKUP_LEG_PRICES=True`, after entry at `T` walk minute quotes until:

| Rule | Condition | `exit_reason` |
|------|-----------|---------------|
| Take-profit | `ret ≥ +6.0%` | `take_profit` |
| Spot reverse | spot moves **0.05%** against the side from entry spot | `rev_spot` |
| Time stop | held **15m** with neither | `hold_15m` |

No hard premium SL in this lock (`STOP_LOSS_BEFORE/AFTER = None`).

Locked mix (ALL, n=396): **rev_spot 173** · **take_profit 130** · **hold_15m 90** (+ 3 `hold_15m_feat` fallback).

### 3.5 Score-cache / VIX note

Models are trained with VIX mostly present. If the **BT joined cache** drops VIX for part of the OOT window, rescored `pred_p_*` diverge even with **unchanged pickles** (LightGBM missing-value defaults). Prefer rebuilding `_cache_joined_buy_next_bt_f32.parquet` + `scored_preds_…` with VIX coverage matching train before trusting OOT prints. See also short-window aug24–nov compares (NaN-VIX score book vs filled).

---

## 4. Flowchart — entry, exit, re-entry

```mermaid
flowchart LR
  S1 ==> S2 ==> S3 ==> S4

  subgraph S1["1. Entry filters"]
    direction TB
    A[Fill clock T<br/>09:46–14:00] --> B[Signal bar T−1]
    B --> C{AND pred_p_h ≥ thr_h<br/>10/15/20:0.60 · 30:0.70?}
    C -->|no| Skip1[Skip]
    C -->|yes| D{force_dsp0916<br/>CE≥+0.05 / PE≤−0.05?}
    D -->|no| Skip1
    D -->|yes| E{time ≥ free_at<br/>and n_today < 2?}
    E -->|no| Skip1
  end

  subgraph S2["2. Enter"]
    direction TB
    F[Rank mean pred_p<br/>BUY best side×wing at T]
  end

  subgraph S3["3. Hold / exit"]
    direction TB
    G[1m tape path] --> H{ret ≥ +6%?}
    H -->|yes| X1[EXIT take_profit]
    H -->|no| I{spot rev ≥ 0.05%?}
    I -->|yes| X2[EXIT rev_spot]
    I -->|no| J{held 15m?}
    J -->|no| G
    J -->|yes| X3[EXIT hold_15m]
  end

  subgraph S4["4. Re-entry"]
    direction TB
    R[free_at = exit + 15m] --> K{n_today < 2<br/>and later clock?}
    K -->|yes| A2[Next fill clock]
    K -->|no| Z[Done for day]
  end

  E -->|yes| F
  F --> G
  X1 --> R
  X2 --> R
  X3 --> R
  A2 -.->|loop| A
```

**Re-entry detail:** after any exit, next fill must be ≥ `exit_datetime + 15m`. At most **2** trades/day (`entry_i` 1 then 2). Locked book: **261** first entries + **135** re-entries.

---

## 5. Full parameter list (locked)

| Parameter | Value | Meaning |
|-----------|--------|---------|
| `MODEL_GROUP` | `one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling` | Rolling weekly LGBM heads |
| Horizons enabled | 10m, 15m, 20m, 30m | All AND-ed |
| `ENTRY_PROB_THR_BY_HORIZON` | 10/15/20=**0.60**, 30=**0.70** | Fixed (not Val weekly thr) |
| `RANK_MODE` | `mean_enabled` | Mean of enabled `pred_p_*` |
| `FORCE_DSP0916_THR` | **0.05** | CE if spot from 09:16 ≥ +0.05%; PE if ≤ −0.05% |
| `FORCE_SLOPE_15M_THR` | `None` | Off in this lock |
| Signal / fill | lag-1 / +0 | Decide at T−1, fill at T |
| `ENTRY_CLOCK_START` / `END` | 09:46 / 14:00 | Fill window |
| Contract | next-nearest CE/PE | From combine flags |
| `HOLD_MINUTES` | 15 | Max hold if no TP/rev |
| `TAKE_PROFIT_PCT` | **6.0** | Premium % TP |
| `REV_SPOT_PCT` | **0.05** | Adverse spot move % |
| SL | off | No premium hard stop |
| `MAX_ENTRIES_PER_DAY` | **2** | Cap including re-entry |
| `REENTRY_COOLDOWN_MIN` | **15** | Minutes after exit |
| `REENTRY_AFTER_REASONS` | `None` | Re-enter after any exit reason |
| `SLIP_ENTRY` / `SLIP_EXIT` | **0.5% / 0.5%** | Debit buy / credit sell |
| `POS_THRESHOLD` | 2.0 | `y_booked` if return > 2% |
| `LOT_SIZE` | 65 | ₹ PnL only |
| BT window | 2022-01-01 → 2026-08-31 | Same as C′ book |
| Unseen months | Feb/May/Aug/Nov 2022–2025 | Fine-tune holdout |

### Diff vs nearby explores

| Knob | This lock | Notes |
|------|-----------|--------|
| thr 30m | **0.70** | Stricter than 10/15/20 |
| force_dsp | **0.05** | Directional morning filter |
| TP / rev | **6 / 0.05** | Path exits |
| max / cd | **2 / 15** | Same-day re-entry |
| slope15m | off | Optional explore under `explore_slope15m_entry/` |
| MDD min explores | separate | `explore_min_mdd_seen_only/` — not this lock |

---

## 6. Results — ALL / seen / unseen / fwd2026

Snapshot from `split_seen_unseen_fwd_latest.csv` + `trade_sheet_all_latest.csv` (baseline `20261125_000618`).

| Split | n_sessions | n_trades | trade_rate | winrate | sum_ret_pct | mean_ret | max_dd | n_re | n_tp | n_rev |
|-------|-----------:|---------:|-----------:|--------:|------------:|---------:|-------:|-----:|-----:|------:|
| **seen** | 662 | 231 | 0.349 | 0.446 | **419.99** | 1.82 | −42.58 | 80 | 84 | 92 |
| **unseen** | 326 | 102 | 0.313 | 0.353 | **45.31** | 0.44 | −39.18 | 35 | 32 | 53 |
| **fwd2026** | 160 | 63 | 0.394 | 0.349 | **66.25** | 1.05 | −21.50 | 20 | 14 | 28 |
| **ALL** | — | **396** | ≈0.345 | **0.407** | **531.55** | — | **−33.99** | 135 | 130 | 173 |

### Side mix (ALL)

| side | n | sum_ret | winrate |
|------|--:|--------:|--------:|
| PE | 205 | 343.9 | 0.424 |
| CE | 191 | 187.7 | 0.387 |

### Yearly — ALL

| year | n | trade_rate | winrate | sum_ret | mean_ret | max_dd | n_tp | n_rev | n_re |
|-----:|--:|-----------:|--------:|--------:|---------:|-------:|-----:|------:|-----:|
| 2022 | 54 | 0.22 | 0.33 | 58.4 | 1.08 | −30.2 | 17 | 26 | 17 |
| 2023 | 76 | 0.31 | 0.41 | 82.1 | 1.08 | −18.1 | 24 | 33 | 26 |
| 2024 | 106 | 0.43 | 0.46 | 210.9 | 1.99 | −18.0 | 41 | 51 | 37 |
| 2025 | 97 | 0.39 | 0.42 | 113.8 | 1.17 | −29.7 | 34 | 35 | 35 |
| 2026 | 63 | 0.39 | 0.35 | 66.3 | 1.05 | −21.5 | 14 | 28 | 20 |

### Yearly × split

| year | split | n | sum_ret | winrate | max_dd |
|-----:|-------|--:|--------:|--------:|-------:|
| 2022 | seen | 37 | 74.6 | 0.38 | −15.4 |
| 2022 | unseen | 17 | −16.2 | 0.24 | −27.2 |
| 2023 | seen | 53 | 86.2 | 0.45 | −9.6 |
| 2023 | unseen | 23 | −4.1 | 0.30 | −19.8 |
| 2024 | seen | 73 | 166.7 | 0.48 | −11.0 |
| 2024 | unseen | 33 | 44.3 | 0.42 | −12.1 |
| 2025 | seen | 68 | 92.5 | 0.44 | −42.6 |
| 2025 | unseen | 29 | 21.3 | 0.38 | −12.2 |
| 2026 | fwd2026 | 63 | 66.3 | 0.35 | −21.5 |

Full detail: `by_year.csv`, `by_year_split.csv`, `trade_sheet_all_latest.csv`.

---

## 7. Artifacts & notebooks

| Artifact | Path |
|----------|------|
| Backtest notebook | `backtest_new/backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15.ipynb` |
| This doc | `backtest_new/docs/backtest_andgate_buy_next_nearest_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15.md` |
| Train (rolling) | `training_buy_next/train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot.ipynb` |
| Train (deterministic) | `training_buy_next/train_one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling_oot_deterministic.ipynb` |
| Model group | `data/models/v1/nifty/one_leg_buy_next_nearest_binary_0945_1400_10_15_20_30m_rolling/` |
| BT outputs | `data/backtests/v1/nifty/one_leg_buy_next_andgate_0945_1400_10_15_20_30m_rolling_2022_2026_tuned_dsp005_tp6_rev005_max2_cd15/` |
| Score cache | `…/scored_preds_10_15_20_30m_2022_2026.parquet` |
| Joined feature cache | `…/_cache_joined_buy_next_bt_f32.parquet` |
| Split summary | `…/split_seen_unseen_fwd_latest.csv` |
| Trade sheet | `…/trade_sheet_all_latest.csv` |
| Per-run baseline | `…/baseline_YYYYMMDD_HHMMSS/` (`andgate_entry_lag1.csv`, `by_year.csv`, `trade_sheet_all.csv`, …) |
| Short-window clones | `test_buy_next/…_jun_jul2026_tuned_…`, `…_aug24_nov2026_tuned_…` |

**Trade sheet columns (summary):** `TradeDate`, split, `entry_i`, `entry_clock` / `signal_bar`, side / wing / strike / expiry, `rank_score`, `pred_p_*` vs `thr_*`, entry/exit premium, `exit_reason`, `exit_return_pct`, premium points / ₹ PnL, `y_booked`, feat 15m return, cumulative return / PnL, `enabled_models`.

---

*Locked tuned AND-gate: ALL ≈ 531.5% premium sum (n=396); unseen ≈ 45.3 (n=102); fwd2026 ≈ 66.3 (n=63). thr 0.60/0.70 · dsp0.05 · TP6 · rev0.05 · max2 · cd15 · lag-1 entry.*
