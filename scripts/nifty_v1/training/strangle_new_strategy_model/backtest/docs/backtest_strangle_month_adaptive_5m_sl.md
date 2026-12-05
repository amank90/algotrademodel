# Strangle leak-safe week60 backtest (p120 + path + 5m SL)

Documentation for notebook  
`backtest/backtest_strangle_month_adaptive_5m_sl.ipynb`.

**What this stack does:** short-strangle entries scored by the **120m forward entry model**, held with **hourly path-model exits**, plus a **5-minute hard stop** and optional same-day re-entry.

**Locked iteration (recommended):** leak-safe **week lookback 60d** entry thr (`a=0.70`).

| Pricing | ALL sum_ret | Unseen | MDD | n / SL |
|---------|-------------|--------|-----|--------|
| **No lag** (fills at decision minute) | ≈ **82.34** | ≈ **21.97** | ≈ −6.30% | 324 / 6 |
| **+1m fill lag** (entry+path only; SL no lag) | ≈ **88.80** | ≈ **21.98** | ≈ −5.04% | 324 / 6 |

Same trade decisions in both columns; only option fill timestamps differ (see §3.3).

> **Prior lock (week45 `a=0.55`):** ALL ≈ 81.8%, UNSEEN ≈ 21.8% — saved as `best_params_week45_818.json`. The only change vs that lock is thr lookback **45→60d** and shrink **`a` 0.55→0.70**.
>
> The older **calendar-month map** (~92 ALL) fits thr on all TUNE months of that calendar month (including future years of the same month). That is **not leak-safe**. Prefer the week60 lock below.

---

## 1. Models used in this backtest

| Role | Used here? | Model directory |
|------|------------|-----------------|
| Entry **120m** | **Yes** — entry gate (`p120`) | `data/models/v1/nifty/strangle_fwd_binary_lean_0945_1315_5m_y120_rolling_6m/{YYYY-MM-DD}/` |
| Path hold / exit | **Yes** — `p_path` at each path checkpoint | `data/models/v1/nifty/strangle_path_binary_lean_0945_1400_5m_y_exit_rolling_6m/{YYYY-MM-DD}/` |

Scored book (precomputed probs + path steps + trend/S-R columns):

`data/backtests/v1/nifty/strangle_fwd_path_3model_rolling_6m_sl_finetune_trend/scored_book_trend/`

Locked outputs:

`data/backtests/v1/nifty/strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl/`

Both live models are **LightGBM binary classifiers**, trained with **rolling 6-month windows**, one week folder per OOT Monday (~232 weeks, 2022-01-03 → 2026-11-02). Each week saves `lgbm_binary_pos.pkl`, `features.csv`, and `chosen_threshold.json` (Val-chosen thr; this backtest **does not** use weekly Val thr for entry — it uses the **week60 walk-forward thr** below).

---

## 2. How the two models are trained

### 2.1 Entry model (120m)

| Item | Value |
|------|--------|
| Config | `cfg_entry_120m` in `train_strangle_new_strategy_lib.py` |
| Combine | `combine_data_strangle_fwd_0945_1315_lean_5m` |
| Row grain | One row per `(Datetime, wing/strike pair)` in 09:45–13:15 (5m) |
| Continuous target | `return_120m_pct` — capital return of short strangle from entry → +120m |
| Binary label | `y_pos_120m = 1` if `return_120m_pct > 0.15` (train rebuild; combine may store thr=0) |
| Time column | `Datetime` |
| Features | Lean spot / IV / Greeks / session / wing winrates (~114 selected per week) |
| Output score | `p120` = P(positive 120m trade) |

**Example rows (FWD combine, 2024-04-05, wing_k=1):**

| Datetime | wing_k | pe | ce | return_120m_pct | y_pos_120m | path_eff_1h | move_vs_r5 | pair_iv_mean | vix_close |
|----------|--------|----|----|-----------------|------------|-------------|------------|--------------|-----------|
| 09:45 | 1 | 22400 | 22500 | 0.379 | 1 | 0.075 | 0.187 | 0.124 | 11.59 |
| 10:00 | 1 | 22400 | 22500 | 0.376 | 1 | 0.065 | 0.185 | 0.123 | 11.61 |

Interpretation: at 09:45 the short strangle later earned ~0.38% of capital by +120m → label **1** under thr 0.15. Features such as `path_eff_1h`, `move_vs_r5`, IV, VIX are inputs (plus many others in `features.csv`).

Sample entry-model feature names (from a week’s `features.csv`):  
`wing_k`, `tte_days`, `day_of_week`, `minutes_left_session`, `vix_close`, `pair_iv_mean`, `pe_IV`, `ce_IV`, `abs_delta_sum`, …

### 2.2 Path model (hourly hold / exit)

| Item | Value |
|------|--------|
| Config | `cfg_path_hold` |
| Combine | `combine_data_strangle_path_hourly_0945_1400_lean_5m` |
| Row grain | One row per `(entry, path horizon step)` |
| Horizons (this scored book) | **180 / 240 / 300 / 360m** (clip to EOD 15:15); first check = entry+120m |
| Prediction clock | `pred_datetime = exit_datetime − 60m` (60m decision lead) |
| Continuous target | `return_to_exit_pct` — capital return **entry → that step’s exit** |
| Binary label | `y_pos_exit = 1` if `return_to_exit_pct > 0.2` (train) |
| Features | `entry__*` + `pred__*` lean features + path state (`return_to_pred_pct`, horizon mins, …) ~237 cols |
| Output score | `p_path` = P(hold to that exit still positive) |

**What `pred_datetime = exit_datetime − 60m` means**

The path model does **not** score at entry. For each hold horizon it scores **60 minutes before** that horizon’s exit, asking whether entry→exit is still likely profitable.

- Features / `p_path` are computed at **`pred_datetime`** (info available then only).
- The label / realized exit PnL for that step is at **`exit_datetime`**.
- In **this backtest’s scored book**, path steps start at **horizon 180m** (no 120m step). So the **first** path prediction is **120m after entry**.

**Timing example — entry at 09:50**

| Step | pred_datetime (model runs) | exit_datetime (horizon being judged) | horizon |
|------|----------------------------|--------------------------------------|---------|
| 1st path check | **11:50** | **12:50** | 180m |
| Next | 12:50 | 13:50 | 240m |
| Next | 13:50 | 14:50 | 300m |
| … | … | … toward EOD 15:15 | … |

So: enter **09:50** → first path prediction at **11:50**, predicting for hold through **12:50** (not 10:50 / 11:50).

Same for **09:45** entry: first path score at **11:45** for exit **12:45** (180m).

**Example path steps (entry 2024-04-05 09:45):**

| entry | pred | exit | horizon_min | return_to_pred_pct | return_to_exit_pct | y_pos_exit | pred__path_eff_1h |
|-------|------|------|-------------|--------------------|--------------------|------------|-------------------|
| 09:45 | 11:45 | 12:45 | 180 | 0.379 | 0.435 | 1 | 0.008 |
| 09:45 | 12:45 | 13:45 | 240 | 0.435 | 0.595 | 1 | 0.007 |
| 09:45 | 13:45 | 14:45 | 300 | 0.595 | 0.756 | 1 | 0.014 |

At each checkpoint the model sees state **at pred**; if live `p_path < thr_path` the backtest exits at that step’s `exit_datetime` using `return_to_exit_pct`.

### 2.3 Feature importance — entry vs path

Mean **LightGBM gain share** across all weekly boosters (~**232** weeks, `2022-01-03` → `2026-11-02`). Definitions from `feature/combine_lean_0945_1315_5m_lib.py` (`FEATURE_EXPLAINABILITY`); path model prefixes those base cols with `entry__` / `pred__` and adds path-state cols (`combine_lean_path_hourly_0945_1400_5m_lib.py`).

| Model | # features | Top-25 gain | Rest |
|-------|----------:|------------:|-----:|
| Entry **p120** | ~114 | ≈ **70.6%** | ≈ 29.4% |
| Path **p_path** | ~237 | ≈ **56.7%** | ≈ 43.3% |

**Contrast:** entry is driven by **strangle structure + premium richness + gamma/vega** at the decision bar. Path is dominated by **already-realized MTM** (`return_to_pred_pct` / `y_pos_to_pred`) plus **how pair credit has moved since open / overnight**, with entry-time structure as context.

---

#### A. Entry model (120m) — top 25

| # | Feature | Mean gain | Definition | Why useful for short-strangle entry |
|--:|---------|----------:|------------|-------------------------------------|
| 1 | `abs_delta_sum` | **8.32%** | `\|Δ_PE\| + \|Δ_CE\|` at bar `t` | Total directional exposure of the pair. Nearer ATM (higher sum) → more gamma risk / different +120m win profile for shorts. |
| 2 | `pair_credit_pct_spot` | **7.04%** | `(PE+CE premium) / spot` at `t` | How rich the credit is vs spot. Higher credit cushions adverse moves; primary “is this wing worth shorting?” signal. |
| 3 | `ce_Gamma` | **5.80%** | CE gamma at `t` | Call-side curvature — size of premium bleed if spot runs up. |
| 4 | `pe_Gamma` | **5.72%** | PE gamma at `t` | Put-side curvature — same for downside runs. Together with CE gamma ≈ convexity tax on the short. |
| 5 | `wing_k` | **4.85%** | ATM steps 0…10 (PE −k / CE +k) | Structural moneyness bucket. Wing 1 dominates fills; deeper wings have different credit/gamma tradeoffs. |
| 6 | `day_of_week` | **4.05%** | Mon=0 … Fri=4 | Weekly / expiry-week seasonality in strangle returns. |
| 7 | `vix_close` | **3.43%** | India VIX at `t` | Vol regime: high VIX → fatter credits but larger adverse paths. |
| 8 | `d_pair_credit_pct_0916` | **3.43%** | Pair credit% now − same at **09:16** | Intraday premium expansion/crush since open. Crush into the bar can favor short entry; expansion may mean late. |
| 9 | `d_pair_credit_pct_prior_eod` | **2.54%** | Pair credit% now − prior session **15:15** | Overnight reprice of the strangle vs spot. |
| 10 | `ce_Vega` | **2.42%** | CE vega at `t` | Call sensitivity to IV — how much CE premium moves if vol changes. |
| 11 | `d_pe_gamma_0916` | **2.33%** | PE gamma now − 09:16 | Intraday put-convexity change (spot/IV path since open). |
| 12 | `d_pe_gamma_prior_eod` | **2.23%** | PE gamma now − prior EOD | Overnight put-gamma reprice. |
| 13 | `pe_Vega` | **2.04%** | PE vega at `t` | Put IV-sensitivity (symmetric to CE vega). |
| 14 | `ce_IV` | **1.85%** | CE implied vol at `t` | Call-side richness level. |
| 15 | `d_pair_credit_pct_30m` | **1.73%** | Pair credit% now − 30m earlier | Recent premium impulse into the decision clock. |
| 16 | `pair_iv_mean` | **1.71%** | Mean of PE IV and CE IV | Overall pair IV level (complements VIX). |
| 17 | `minutes_left_session` | **1.42%** | Minutes from bar clock → **15:15** | Time for theta vs gap risk before EOD; morning vs midday clocks differ. |
| 18 | `d_vix_prior_eod` | **1.36%** | VIX now − prior EOD VIX | Overnight vol regime shift. |
| 19 | `tte_days` | **1.25%** | Calendar days TradeDate → ExpiryDate | Theta/gamma profile of the expiry chosen. |
| 20 | `pe_IV` | **1.25%** | PE implied vol at `t` | Put-side richness (skew vs CE). |
| 21 | `d_vix_0916` | **1.24%** | VIX now − VIX at 09:16 | Intraday VIX build/crush since open. |
| 22 | `move_vs_r5` | **1.21%** | `\|spot_t − yday 15:15\| / (yday × normal-day range)` | How stretched spot is vs a typical day — adverse for shorts when extreme. |
| 23 | `is_expiry_day` | **1.13%** | 1 if TradeDate == ExpiryDate | Expiry-day pin / vol behavior differs sharply. |
| 24 | `d_pair_credit_pct_15m` | **1.12%** | Pair credit% Δ over 15m | Shorter-horizon premium momentum. |
| 25 | `d_pair_iv_prior_eod` | **1.08%** | Pair IV mean now − prior EOD | Overnight IV reprice of the pair. |

**Entry clusters**

| Cluster | Top features | Role for short entry |
|---------|--------------|----------------------|
| Structure / moneyness | `abs_delta_sum`, `wing_k`, `tte_days`, `day_of_week`, `minutes_left_session`, `is_expiry_day` | Which wing/time/day is shortable |
| Premium richness | `pair_credit_pct_spot`, `d_pair_credit_pct_*`, `pair_iv_mean`, `pe_IV`, `ce_IV` | Is credit fat enough vs risk? |
| Convexity / vega | `ce_Gamma`, `pe_Gamma`, `d_pe_gamma_*`, `ce_Vega`, `pe_Vega` | Blow-up risk if spot or IV runs |
| Macro vol / spot stretch | `vix_close`, `d_vix_*`, `move_vs_r5` | Regime filter |

**Entry — remaining ~89 features (≈29% gain), brief**

- **More IV/Greek/spot deltas:** `d_pair_iv_*`, `d_ce/pe_iv_*`, `d_ce/pe_vega_*`, `d_abs_delta_sum_*`, `d_spot_pct_*`, shorter 5m/15m credit & IV moves — local impulses; lower average gain than open/EOD credit & gamma.
- **Path / VWAP / range:** `path_eff`, `path_eff_1h/30m`, `dist_vwap_pct`, `range_loc*`, `break_*_age_min` — trend quality; used more as secondary filters (BT also hard-filters sess/roll15 breaks + `sr_mins_15`).
- **OI:** `pe_OI`, `ce_OI`, `pair_oi_sum`, `d_*_oi_*`, `oi_1h_used_day_open` — positioning; modest gain.
- **Wing winrates:** `wing_winrate_{3,7}d_{90,120,180}m` — historical hit rate at same clock+wing; mild persistence.
- **Break flags / thrust:** `broke_sess_*`, `broke_roll*`, `false_break_*`, `mins_above/below_*`, `extension_from_break_pct`, `break_*_thrust` — sparse binaries; continuous ages/VWAP already dominate.
- **Constants / rare:** `is_next_nearest_expiry` near-zero gain in this book.

---

#### B. Path model (hourly hold) — top 25

Path rows concatenate **entry snapshot** (`entry__*`), **prediction-bar** lean features (`pred__*`, scored 60m before the horizon exit), and **path state**.

| # | Feature | Mean gain | Definition | Why useful for hold / exit |
|--:|---------|----------:|------------|----------------------------|
| 1 | `return_to_pred_pct` | **13.03%** | Capital return already earned **entry → pred clock** (with slip) | Dominant path-state: if MTM is already deep green/red, P(still positive at exit) shifts hard. |
| 2 | `pred__d_pair_credit_pct_0916` | **5.27%** | At pred: pair credit% vs 09:16 | How much short credit has crushed/expanded since open **as of the check**. Crush while short = good; expansion = stress. |
| 3 | `y_pos_to_pred` | **4.04%** | `1` if `return_to_pred_pct > 0` | Binary “am I winning so far?” — coarse companion to #1. |
| 4 | `entry__abs_delta_sum` | **3.40%** | `\|Δ\|` sum **at entry** | Remembers how tight/ATM the original short was. |
| 5 | `entry__ce_Gamma` | **2.76%** | CE gamma at entry | Entry convexity risk carried into the hold. |
| 6 | `pred__d_pair_credit_pct_prior_eod` | **2.55%** | At pred: credit% vs prior EOD | Multi-session premium path into the checkpoint. |
| 7 | `entry__pair_credit_pct_spot` | **2.46%** | Entry credit / spot | Starting cushion of the trade. |
| 8 | `entry__pe_Gamma` | **2.26%** | PE gamma at entry | Entry put convexity. |
| 9 | `pred__d_pair_credit_pct_30m` | **2.05%** | At pred: credit% Δ over last 30m | Recent stress/relief in premium into the decision. |
| 10 | `entry__day_of_week` | **1.81%** | Weekday at entry | Calendar context of the open trade. |
| 11 | `pred__ce_Gamma` | **1.76%** | CE gamma at pred | Live call convexity at the hold check. |
| 12 | `pred__day_of_week` | **1.56%** | Weekday at pred (usually same day) | Same calendar signal at check time. |
| 13 | `pred__abs_delta_sum` | **1.49%** | Live `\|Δ\|` sum at pred | Has the pair become more/less ATM since entry? |
| 14 | `pred__pe_Gamma` | **1.48%** | PE gamma at pred | Live put convexity. |
| 15 | `pred__wing_k` | **1.41%** | Wing at pred (same as entry wing) | Structure id in the pred block. |
| 16 | `entry__wing_k` | **1.36%** | Wing at entry | Structure id in the entry block. |
| 17 | `entry__vix_close` | **1.30%** | VIX at entry | Entry vol regime. |
| 18 | `pred__vix_close` | **0.96%** | VIX at pred | Live vol regime at check. |
| 19 | `minutes_entry_to_pred` | **0.92%** | Minutes from entry → pred | How far into the trade this checkpoint is (first check ≈120m). |
| 20 | `entry__minutes_left_session` | **0.89%** | Minutes to 15:15 at entry | How much session was left when opened. |
| 21 | `minutes_entry_to_exit` | **0.88%** | Minutes entry → labeled exit horizon | Horizon length being judged (180/240/… or EOD clip). |
| 22 | `entry__ce_IV` | **0.84%** | CE IV at entry | Entry call IV level. |
| 23 | `entry__ce_Vega` | **0.79%** | CE vega at entry | Entry call vol sensitivity. |
| 24 | `pred__pair_credit_pct_spot` | **0.72%** | Live credit/spot at pred | Current richness of the still-open short. |
| 25 | `pred__d_pair_credit_pct_15m` | **0.72%** | Credit% Δ over 15m at pred | Very short-horizon premium impulse at check. |

**Path clusters**

| Cluster | Top features | Role for hold/exit |
|---------|--------------|--------------------|
| Path PnL state | `return_to_pred_pct`, `y_pos_to_pred`, timing mins | “Am I ahead, and how far along?” |
| Live premium path | `pred__d_pair_credit_pct_*`, `pred__pair_credit_pct_spot` | Is the short still collecting or under stress? |
| Entry structure | `entry__abs_delta_sum`, `entry__*_Gamma`, `entry__pair_credit_*`, `entry__wing_k`, `entry__vix_close` | What kind of trade was opened? |
| Live Greeks / vol | `pred__*_Gamma`, `pred__abs_delta_sum`, `pred__vix_close` | Risk now vs at entry |

**Path — remaining ~212 features (≈43% gain), brief**

Because the feature space is ~2× lean cols (`entry__` + `pred__`) plus path meta, the tail is long and gain is more dispersed than entry:

- **Other entry__/pred__ lean cols:** IV/vega/OI deltas, spot%, path_eff*, VWAP/range/breaks, wing winrates — same families as entry model, split across entry vs pred timestamps; individually smaller than MTM + credit-path heads.
- **Path meta leftovers:** `horizon_min`, `minutes_pred_to_exit`, `is_eod_horizon` — horizon bookkeeping (partly correlated with `minutes_entry_to_*` already in top 25).
- **Break / false-break / roll flags at pred or entry:** sparse; continuous credit MTM and gamma carry more signal for exit.

In the live BT, path score is only a **soft exit** (`p_path < 0.45`); the **5m hard SL (−4%)** can cut earlier and does not use these features.

---

*Importance recipe: mean of per-model `feature_importance(gain) / sum(gain)` over weekly `lgbm_binary_pos.pkl` folders. Per-week detail: each week’s `importance_binary.csv` / `top20_features.csv` / `features.csv`.*

---

## 3. Backtest overview

1. Load pre-scored entries (`p120`, strikes, wing, trend flags) and path steps (`p_path`, MTM).
2. Apply **leak-safe week60 entry thr** (see §5.1 for how `a` sets the probability gate):  
   `thr = clip(0.72 + 0.70·(thr_raw_week60 − 0.72), 0.75, 0.90)`  
   Enter only if `p120 ≥ thr`. (Parquet: `thr_week_lb60d_a070_floor075.parquet`; raw: `thr_raw_week_lb60d.parquet`.)
3. Filter: wings **{1,2,3,4}** only, `sr_mins_15 ≤ 5` (see §3.1), block session / roll15 breakouts.
4. Walk clocks chronologically; prefer lower wing at the same timestamp; take up to **2** entries/day with **15m** cooldown after exit.
5. For each trade: walk path packs; exit on path thr **or** earlier on **5m hard SL (−4.0% capital return)** (via `mtm_5m_cache_3model.pkl` when available). Returns already include **0.5%/0.5% slippage** (see §3.2).
6. Report ALL / TUNE / UNSEEN (holdout months).

Capital / ppt convention: lot **65**, capital base **₹225,000**.  
`ppt = |sum_ret| / 100 × capital / (lot × n_trades)`.

### 3.1 `sr_mins_15` formula (entry filter)

Built from **1-minute Nifty spot** (session from **09:15**). At each minute `t`:

1. **Session resist / support** (prior bars only):  
   `resist_t = max(High from 09:15 … t−1)`  
   `support_t = min(Low from 09:15 … t−1)`
2. **Break flags at `t`:**  
   `broke_hi_t = 1` if `Close_t > resist_t` else `0`  
   `broke_lo_t = 1` if `Close_t < support_t` else `0`
3. **15m break counts** (window `(t−15, t]` — same rule as combine):  
   `mins_above_resist_15(t) = Σ broke_hi` over bars with `t−15 < minute ≤ t`  
   `mins_below_support_15(t) = Σ broke_lo` over bars with `t−15 < minute ≤ t`
4. **Filter used in this backtest:**  
   `sr_mins_15 = mins_below_support_15 + mins_above_resist_15`  
   keep entry only if `sr_mins_15 ≤ 5`.

Also block if `broke_sess_high` / `broke_sess_low` or `broke_roll15_*` is set at the entry bar.

**Two windows (do not mix them)**

| concept | at clock `t` | range |
|--------|--------------|-------|
| Prior resist / support for a bar’s break flag | session-to-date | `09:15 … (t−1)` |
| Which breaks count in `sr_mins_15` | last 15m only | `(t−15, t]` |

Example at the **first** bar of the 09:45 `sr` window: at **09:31**, prior resist/support = max High / min Low of **09:15 … 09:30**. Later bars in the window use a **growing** session channel (still from 09:15, through that bar’s prior minute).

#### Worked example — 2023-09-12

**At 09:45**

- Prior resist/support for the 09:45 bar: max High / min Low of **09:15 … 09:44**  
  → resist **20110.35** (High @ 09:15), support **20011.50** (Low @ 09:41).  
  Close 20020.40 → no break on the 09:45 bar itself.
- `sr` window: **09:31 … 09:45** (15 bars).
- Breaks in window (all `broke_lo`): 09:35, 09:36, 09:37, 09:39, 09:40, 09:41.
- `mins_above=0`, `mins_below=6` → **`sr_mins_15 = 6`** (fails `≤ 5`).

**At 10:00**

- Prior resist/support for the 10:00 bar: **09:15 … 09:59**  
  → resist **20110.35** (09:15), support **19914.80** (Low @ 09:56).  
  Close 19963.2 → no break on 10:00 itself.
- `sr` window: **09:46 … 10:00**.
- Breaks in window (`broke_lo`): 09:48–09:52, 09:56 (6 bars).

| time | Close | resist (prior) | support (prior) | broke_hi | broke_lo |
|------|------:|---------------:|----------------:|---------:|---------:|
| 09:46 | 20019 | 20110 | 20012 | 0 | 0 |
| 09:47 | 20016 | 20110 | 20012 | 0 | 0 |
| 09:48 | 20005 | 20110 | 20009 | 0 | **1** |
| 09:49 | 19992 | 20110 | 20005 | 0 | **1** |
| 09:50 | 19969 | 20110 | 19992 | 0 | **1** |
| 09:51 | 19951 | 20110 | 19969 | 0 | **1** |
| 09:52 | 19937 | 20110 | 19937 | 0 | **1** |
| 09:53 | 19942 | 20110 | 19937 | 0 | 0 |
| 09:54 | 19942 | 20110 | 19934 | 0 | 0 |
| 09:55 | 19935 | 20110 | 19934 | 0 | 0 |
| 09:56 | 19923 | 20110 | 19933 | 0 | **1** |
| 09:57 | 19924 | 20110 | 19915 | 0 | 0 |
| 09:58 | 19952 | 20110 | 19915 | 0 | 0 |
| 09:59 | 19971 | 20110 | 19915 | 0 | 0 |
| 10:00 | 19963 | 20110 | 19915 | 0 | 0 |

→ **`sr_mins_15 = 6`** (fails `≤ 5`).

**At 10:15**

- Prior resist/support for the 10:15 bar: **09:15 … 10:14**  
  → resist **20110.35**, support **19914.80**.
- `sr` window: **10:01 … 10:15**.
- No breaks in that window → **`sr_mins_15 = 0`** (passes).

Note: the 09:48–09:56 breakdown that drove `sr=6` at 10:00 is **outside** the 10:15 window, so it no longer counts.

### 3.2 Return % and 0.5% slippage (“leakage”)

All labelled / path / 5m-SL returns are **short-strangle capital returns** with **0.5% slippage on each leg at entry and at exit** (target + path MTM stack).

**Prices after slippage**

```text
# short entry: sell worse (lower credit)
pe_entry = Option_Close_PE_raw × (1 − 0.5/100)
ce_entry = Option_Close_CE_raw × (1 − 0.5/100)
entry_credit = pe_entry + ce_entry

# buyback exit / MTM mark: buy worse (higher debit)
pe_exit = Option_Close_PE_raw × (1 + 0.5/100)
ce_exit = Option_Close_CE_raw × (1 + 0.5/100)
```

**Premium points (short PnL in option points)**

```text
points = (pe_entry − pe_exit) + (ce_entry − ce_exit)
```

**Capital return %** (what `return_pct`, `return_to_exit_pct`, `return_120m_pct`, 5m MTM use)

```text
return_pct = points × LOT / CAPITAL × 100
           = points × 65 / 225_000 × 100
```

So each side pays **0.5% of premium** as leakage/slip; round-trip is **0.5% entry + 0.5% exit** on PE and on CE (four 0.5% adjustments total). Constants: `SLIPPAGE_ENTRY_PCT = 0.5`, `SLIPPAGE_EXIT_PCT = 0.5` in `strangle_pnl_60_90_120m_0930_1430_lib.py` (and matching path/hourly MTM helpers).

**Example:** if raw PE=100, CE=100 at entry and exit (flat tape), slipped credit = 99.5+99.5, slipped buyback = 100.5+100.5 → `points = −2`, `return_pct ≈ −2 × 65 / 225000 × 100 ≈ −0.058%` (pure slippage cost with no move).

### 3.3 +1m fill lag (entry + path only)

The notebook reports **both** no-lag and +1m-lag capital returns on the **same** locked trade list (same entries, same path/SL exit decisions, same 6 SL exits).

| Event | Decision clock | Fill / return priced at |
|-------|----------------|-------------------------|
| Entry (entry model) | T (e.g. 09:45) | **T+1m** (09:46) |
| Path / hold exit (path model) | T (e.g. 11:45) | **T+1m** (11:46) |
| SL exit (5m hard stop) | T (e.g. 11:15) | **T** (11:15) — **no lag** |

- Fill timestamps are clipped to session EOD **15:15**.
- Slippage remains **0.5% / 0.5%** on entry sell and exit buyback.
- Helper: `backtest/_run_month_adaptive_1m_fill_lag.py`  
  Outputs: `…/fill_lag_1m/trades_*_fill_lag_1m.csv`, `compare_nolag_vs_fill_lag_1m.csv`, `best_params_fill_lag_1m.json`  
  Also merged into `best_params.json` as `returns_nolag` / `returns_fill_lag_1m`.

**Why SL count stays 6:** decisions are frozen from the no-lag simulate; lag only **reprices** fills. Re-deriving SL with a lagged entry credit would change hit times/count and is **not** used.

---

## 4. Flowchart — entry, exit, re-entry

Horizontal left→right stages: **filters → enter → hold/exit → re-entry**.

```mermaid
flowchart LR
  %% Force stage order: 1 leftmost → 4 rightmost
  S1 ==> S2 ==> S3 ==> S4

  subgraph S1["1. Entry filters"]
    direction TB
    A[Candidate clock<br/>09:45–13:15 / 15m] --> B{wing_k in 1..4?}
    B -->|no| Skip1[Skip]
    B -->|yes| C{p120 ≥ week60 thr?}
    C -->|no| Skip1
    C -->|yes| D{Sess/roll15 break<br/>or sr_mins > 5?}
    D -->|yes| Skip1
    D -->|no| E{time ≥ next_ok<br/>and n_today < 2?}
    E -->|no| Skip1
  end

  subgraph S2["2. Enter"]
    direction TB
    F[ENTER short strangle<br/>prefer lower wing]
  end

  subgraph S3["3. Hold / exit"]
    direction TB
    G[Path checkpoints hourly] --> H{5m ret < −4.0%?}
    H -->|yes| X1[EXIT stop_loss_5m]
    H -->|no| I{p_path < 0.45?}
    I -->|yes| X2[EXIT path_exit]
    I -->|no| J{More path steps?}
    J -->|yes| G
    J -->|no| X3[EXIT hold_to_last]
  end

  subgraph S4["4. Re-entry"]
    direction TB
    R[next_ok = exit + 15m] --> K{n_today < 2<br/>and later clock?}
    K -->|yes| A2[Next candidate same day]
    K -->|no| Z[Done for day]
  end

  E -->|yes| F
  F --> G
  X1 --> R
  X2 --> R
  X3 --> R
  A2 -.->|loop| A
```

**Re-entry detail:** after any exit, the next eligible clock must be ≥ `exit_datetime + 15 minutes`. At most one re-entry (2nd trade) per day.

---

## 5. Full parameter list (locked)

| Parameter | Value | Meaning |
|-----------|--------|---------|
| `TRAIN_MONTHS` | 6 | Rolling train window for week models |
| Entry score | `p120` | Probability from 120m entry model |
| `THR_MODE` | `week_lb60d_shrink_floor` | Leak-safe walk-forward thr |
| `THR_LOOKBACK_DAYS` | 60 | Fit raw thr on prior 60 calendar days only |
| `THR_BASE` | 0.72 | Shrink anchor (`base`) |
| `THR_SHRINK_A` | **0.70** | Shrink weight `a` (see §5.1) |
| `THR_FLOOR` / `THR_HI` | 0.75 / 0.90 | Clip on applied thr |
| `WINGS_ALLOW` | {1,2,3,4} | Skip wing 0 and deep OTM 5+ |
| `MAX_SR_MINS_15` | 5.0 | Cap `sr_mins_15` (see §3.1) |
| `PREFER_LOWER_WING` | True | At same timestamp prefer lower `wing_k` (then higher `p120`) |
| `THR_PATH` | 0.45 | Exit when `p_path < 0.45` |
| `SL_5M` | −4.0 | Hard stop on 5m option-close capital return % |
| Path MTM stop | off | No `return_to_pred` pack SL |
| `MAX_N` | 2 | Max entries per day |
| `CD_MIN` | 15 | Cooldown minutes after exit |
| `BLOCK_SESS_BREAK` | True | Block if broke session high/low |
| `BLOCK_ROLL15_BREAK` | True | Block if broke 15m roll high/low |
| Entry clocks | 15m grid 09:45–13:15 | From scored book |
| `SLIPPAGE_ENTRY_PCT` / `EXIT` | **0.5 / 0.5** | Premium leakage on sell / buyback (see §3.2) |
| LOT / CAP | 65 / 225000 | `return_pct = points × lot / cap × 100` |

### 5.1 How `a` sets the entry probability threshold

Each OOT week gets one **raw** thr from a leak-safe fit on the prior **60 calendar days** only (`thr_raw` / `thr_raw_week60`). That raw value is then **shrunk toward a fixed base** and clipped:

```text
thr_applied = clip( base + a · (thr_raw − base) , floor , hi )

base  = 0.72
a     = 0.70     ← THR_SHRINK_A
floor = 0.75
hi    = 0.90
```

**Entry rule:** take the candidate only if `p120 ≥ thr_applied` (same thr for all wings).

| `a` | meaning |
|-----|---------|
| `0` | ignore raw → thr stays at `base` (then floored to 0.75) |
| `1` | fully trust week lookback raw thr |
| `0.70` (lock) | move **70%** of the way from `0.72` toward raw |
| `0.55` (prior 81.8) | same idea, but weaker pull toward raw |

**Examples** (`base=0.72`, `a=0.70`, floor `0.75`):

| `thr_raw` | before clip | `thr_applied` | note |
|----------:|------------:|--------------:|------|
| 0.72 | 0.720 | **0.75** | floored |
| 0.80 | 0.72 + 0.70×0.08 = 0.776 | **0.776** | |
| 0.90 | 0.72 + 0.70×0.18 = 0.846 | **0.846** | |
| 0.60 | 0.72 + 0.70×(−0.12) = 0.636 | **0.75** | floored |

On locked trades, applied thr is mostly at the floor: mean ≈ **0.754**, median **0.75**, max ≈ **0.811** (8 distinct values).

### Diff vs prior 81.8 lock

| | week45 / 81.8 | **week60 / 82.34 (current)** |
|---|---|---|
| Lookback | 45d | **60d** |
| Shrink `a` | 0.55 | **0.70** |
| Path / SL / SR / wings / sess+roll15 / max2+cd15 | same | same |

**Why not month map?**  
Month-adaptive thr fit on all TUNE occurrences of calendar month *m* can use **future** years of month *m* when scoring an earlier year → leakage. Week60 thr uses only prior days’ fit (no same-week peek).

**Wing-thr / sr30 note:** Per-wing thr schedules and `sr_mins_30` explores did **not** produce a clean beat past ~82.3 with solid UNSEEN. An ad-hoc wing-2-only −0.014 can print ~89 but is treated as overfit — **not** in the lock.

**Prefer lower wing vs max `p120`:** under this flat thr + filters, eligible clocks almost never have 2+ wings at once, so both rules pick the same trades.

**UNSEEN holdout months:**  
2022: Feb, Aug · 2023: Mar, Sep · 2024: Apr, Oct · 2025: May, Nov · 2026: Sep, Oct, Nov  
Everything else is **TUNE (seen)**.

---

## 6. Results — ALL / TUNE / UNSEEN

| Split | n | sum_ret | ppt | winrate | MDD | trade_rate | n SL_5m |
|-------|--:|--------:|----:|--------:|----:|-----------:|--------:|
| **ALL** | 324 | **82.34** | **8.80** | 0.707 | **−6.30%** | **0.29**/day | 6 |
| **TUNE** | 261 | **60.37** | **8.01** | 0.709 | −6.74% | ~0.29/day | 6 |
| **UNSEEN** | 63 | **21.97** | **12.07** | 0.698 | −3.23% | **0.32**/day | 0 |

### Trade mix — wings (ALL, n=324)

| wing_k | n | share |
|-------:|--:|------:|
| 1 | 216 | **66.7%** |
| 2 | 66 | 20.4% |
| 3 | 28 | 8.6% |
| 4 | 14 | 4.3% |

Most fills are nearer-ATM (**wing 1**). Deepest allowed wing (4) is rare.

### Trade mix — entry timestamps (ALL, 15m clocks 09:45–13:15)

| entry HH:MM | n | share |
|-------------|--:|------:|
| 09:45 | 90 | **27.8%** |
| 10:00 | 40 | 12.3% |
| 10:15 | 27 | 8.3% |
| 10:30 | 30 | 9.3% |
| 10:45 | 18 | 5.6% |
| 11:00 | 13 | 4.0% |
| 11:15 | 8 | 2.5% |
| 11:30 | 7 | 2.2% |
| 11:45 | 17 | 5.2% |
| 12:00 | 15 | 4.6% |
| 12:15 | 10 | 3.1% |
| 12:30 | 9 | 2.8% |
| 12:45 | 9 | 2.8% |
| 13:00 | 17 | 5.2% |
| 13:15 | 14 | 4.3% |

Entries cluster in the **morning** (09:45 alone ≈ 28%; 09:45–10:30 ≈ 58%). Afternoon clocks are thinner.

### Yearly — ALL

| year | n | trade_rate | winrate | sum_ret | ppt | mdd_% | unseen months |
|-----:|--:|-----------:|--------:|--------:|----:|------:|---------------|
| 2022 | 79 | 0.33 | 0.70 | 20.61 | 9.03 | −4.71 | 02,08 |
| 2023 | 79 | 0.35 | 0.70 | 12.83 | 5.62 | −4.61 | 03,09 |
| 2024 | 89 | 0.39 | 0.73 | 22.21 | 8.64 | −8.26 | 04,10 |
| 2025 | 40 | 0.17 | 0.73 | 15.62 | 13.52 | −3.30 | 05,11 |
| 2026 | 37 | 0.23 | 0.68 | 11.07 | 10.35 | −5.16 | 09,10,11 |

### Yearly — UNSEEN only

| year | n | sum_ret |
|-----:|--:|--------:|
| 2022 | — | 6.36 |
| 2023 | — | 2.91 |
| 2024 | — | 5.54 |
| 2025 | — | 0.85 |
| 2026 | — | 6.31 |

Full yearly detail: `yearly_all.csv` / `yearly_unseen.csv`.

---

## 7. Artifacts & notebooks

| Artifact | Path |
|----------|------|
| Backtest notebook | `backtest/backtest_strangle_month_adaptive_5m_sl.ipynb` |
| This doc | `backtest/docs/backtest_strangle_month_adaptive_5m_sl.md` |
| Helpers | `backtest/backtest_strangle_fwd_path_lib.py` |
| Lock runner | `backtest/_run_nb_week60_8234.py` |
| Train lib | `training/train_strangle_new_strategy_lib.py` (`cfg_entry_120m`, `cfg_path_hold`) |
| FWD combine | `feature/combine_features_strangle_fwd_0945_1315_lean_5m.ipynb` |
| Path combine | hourly lean path notebook / `combine_lean_path_hourly_0945_1400_5m_lib.py` |
| `best_params.json` / trades CSVs | `data/backtests/v1/nifty/strangle_fwd_path_3model_rolling_6m_month_adaptive_5m_sl/` |
| +1m fill-lag helper | `backtest/_run_month_adaptive_1m_fill_lag.py` |
| +1m fill-lag outputs | `…/fill_lag_1m/` (`trades_*_fill_lag_1m.csv`, `compare_nolag_vs_fill_lag_1m.csv`) |
| Detailed trade sheet | `…/trade_sheet_all.csv`, `trade_sheet_unseen.csv`, `trade_sheet_tune.csv`, `trade_sheet.xlsx` |
| Trade-sheet builder | `backtest/_save_trade_sheet.py` |
| Locked thr parquet | `…/thr_week_lb60d_a070_floor075.parquet` |
| Raw week60 thr | `…/thr_raw_week_lb60d.parquet` |
| Prior 81.8 params | `…/best_params_week45_818.json` |
| 5m MTM cache | `…/mtm_5m_cache_3model.pkl` |

**Trade sheet columns (summary):** trade id, TUNE/UNSEEN split, entry/exit timestamps & clocks, hold minutes, exit reason / SL flag, wing & strikes & expiry, `p120` vs `thr_entry`, `return_pct` / premium points / ₹ PnL, S/R (`sr_mins_15`, sess/roll15 breaks), path_eff features, and locked strategy parameters (lookback, `a`, path thr, SL, max2/cd15, 0.5% slippage).

---

*Locked leak-safe week60 a=0.70: no-lag ALL ≈ 82.34 (unseen ≈ 21.97); +1m fill lag ALL ≈ 88.80 (unseen ≈ 21.98); both n=324 / SL=6.*
