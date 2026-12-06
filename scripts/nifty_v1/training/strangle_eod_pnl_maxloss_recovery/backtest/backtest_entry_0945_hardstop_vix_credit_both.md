# Short strangle backtest: weekly wing, daily model when the close wing is thin

This note describes `backtest_entry_0945_hardstop_vix_credit_both`.

The strategy sells one Nifty strangle per day. The six-month weekly model is the trade on a normal morning. The two-week daily model steps in only when India VIX is low and the weekly model’s close wing is too cheap, or when the weekly model skips and VIX is still low. There is no afternoon recovery model. A hard loss limit can close the position. If it does not, the position is marked at 15:15.

Results below are the current rule: if the daily model is called and has no wing, the day is skipped. The total is **+80.41% of capital**, or **₹1,80,921**, across **928 trades**. Returns are added trade by trade. They are not compounded.

---

## 1. The two models

Both models score each candidate wing at 09:45–10:15. They answer different versions of the same question, because the hurdle in the label is different.

| | Weekly model | Daily model |
|---|---|---|
| Name | `strangle_eod_binary_lean_0945_1015_15m_rolling` | `strangle_eod_binary_lean_0945_1015_15m_2w_daily_rolling` |
| Question | If this wing is held to 15:15, is the capital return above **+0.2%**? | If this wing is held to 15:15, is the capital return above **+0.1%**? |
| History in each model | Previous **6 months** | Previous **14 calendar days**, ending the day before the prediction |
| When it is refreshed | Every Monday, then used for that week | Every trading day |
| Role in this backtest | The default trade. Picks the wing at or above **0.50** | Called only in the two low-VIX steps in section 6 |

A probability of 0.70 means that model assigns a 70% chance that holding to the close beats its own hurdle.

A short strangle sells one put and one call of the same expiry. The seller keeps the premium if the index stays between the two strikes. The seller loses if the index moves far enough that one option becomes expensive.

```mermaid
flowchart TD
  A[Step 1: read VIX at 09:45] --> B[Step 2: weekly model picks its best wing at or above 0.50]
  B --> C{Step 3: is that wing 0 or 1, VIX below 12, and premium under 0.60% of spot?}
  C -->|Yes| D[Ask the daily model]
  D --> E{Daily model has a wing at or above 0.50?}
  E -->|Yes| F[Sell the daily wing]
  E -->|No| Z[Skip the day]
  C -->|No| G{Step 4: weekly model found no wing, and VIX is below 13?}
  G -->|Yes| D2[Ask the daily model]
  D2 --> E2{Daily model has a wing at or above 0.50?}
  E2 -->|Yes| F
  E2 -->|No| Z
  G -->|No| H[Step 5: sell the weekly wing]
  F --> I[Hold until return is below -0.8%, or mark at 15:15]
  H --> I
```

The daily model is asked in step 3 and in step 4. If it has no wing, the day is skipped. The weekly model is not asked for another wing.

While VIX is below 12, the wing that is sold still drops wing 0 and wing 1 unless the premium is at least 0.60% of spot. At a VIX of 12 or higher that credit rule is off.

---

## 2. What a wing is

At each minute the spot is rounded to the nearest listed strike. That strike is at the money. Wing **k** is a symmetric strangle **k strike steps** away from it.

Nifty strikes are usually 50 points apart, so:

| Wing | Put | Call | Meaning |
|---:|---|---|---|
| 0 | At the money | At the money | Both strikes on the spot. This is a straddle. |
| 1 | One step below | One step above | Nearest strangle. Together with wing 0, these are the close wings |
| 3 | Three steps below | Three steps above | Wider, smaller premium |
| 10 | Ten steps below | Ten steps above | Widest wing kept in the data |

Every wing from 0 to 10 is scored. Only the nearest expiry is used. This backtest sells one wing per day. The close-wing rule applies only to wings 0 and 1.

---

## 3. What a training row looks like

Both models read the same morning file: one row per wing at each minute from 09:45 to 10:15. `eod_return_pct` is the capital return of holding that wing to 15:15, after the same 0.5% slippage used in the backtest.

The weekly label is **1** when that return is above **+0.2**. The daily label is **1** when it is above **+0.1**. A day that finishes between +0.1 and +0.2 is a win for the daily model and a loss for the weekly model.

The credit filter uses `pair_credit_pct_spot` on the same row: put premium plus call premium, divided by the spot. A value of 0.006 is 0.60% of spot.

The tables are real rows from 15–16 May 2024. They illustrate the inputs. They are not trades from this backtest. The weekly model sees about 60 features. The daily model sees 16, listed in the next section.

### 15 May 2024, 09:45

Spot was 22,295.55. India VIX was 19.89, so the low-VIX credit filter would have been off. The nearest expiry was 16 May, about 1.2 days away. Overnight, the spot was up 0.33% from the previous 15:15 and VIX was down 0.28 points.

| Wing | Put | Call | Premium / spot | Abs. delta | Call gamma | 7-day wing win rate | Hold-to-15:15 return | Weekly label | Daily label |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22,300 | 22,300 | 0.79% | 1.00 | 0.0019 | 71% | +0.38% | 1 | 1 |
| 1 | 22,250 | 22,350 | 0.59% | 0.82 | 0.0019 | 71% | +0.40% | 1 | 1 |
| 3 | 22,150 | 22,450 | 0.30% | 0.50 | 0.0015 | 71% | +0.37% | 1 | 1 |
| 5 | 22,050 | 22,550 | 0.14% | 0.27 | 0.0009 | 71% | +0.29% | 1 | 1 |

Wing 0 and wing 1 on this morning were both above the 0.60% credit floor. Even if VIX had been below 12, those close wings would have been allowed.

### 16 May 2024, 09:45, expiry day

Spot was 22,244.6 and VIX was 20.37. The tight wings finished below both hurdles. The wider wings finished above both. Wing 0 was exactly on the 0.60% credit floor. Wing 1, at 0.41% of spot, would have been treated as a thin close wing if VIX had been below 12.

| Wing | Put | Call | Premium / spot | Abs. delta | Hold-to-15:15 return | Weekly label | Daily label |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22,250 | 22,250 | 0.60% | 1.00 | −0.70% | 0 | 0 |
| 1 | 22,200 | 22,300 | 0.41% | 0.76 | −0.46% | 0 | 0 |
| 3 | 22,100 | 22,400 | 0.17% | 0.38 | +0.89% | 1 | 1 |
| 5 | 22,000 | 22,500 | 0.06% | 0.16 | +0.38% | 1 | 1 |

---

## 4. Features the models rely on

### Weekly model

Importance is how often a feature sits near the top of the 268 weekly models, measured by split gain. The arrow is a separate check on five out-of-time weeks in 2022, 2023, 2024, 2025, and 2026. Each feature was split into a low range and a high range. The arrow is the average change in predicted probability from the low range to the high range.

- **Raises** means a high value typically lifts the chance that the day finishes above +0.2%.
- **Lowers** means a high value typically reduces that chance.
- **Mixed** means the model uses the feature, but a high value does not point one way across those weeks.

| Feature | Plain meaning | Share of gain | In the top 5 | Typical effect of a high value |
|---|---|---:|---:|---|
| `abs_delta_sum` | How close the two strikes are to the spot. Near 1 is at the money. Near 0 is far away. | 12.5% | 205 of 268 weeks | Raises, about +0.13 |
| `vix_close` | India VIX | 9.0% | 204 | Mixed |
| `ce_Gamma` | Call gamma | 7.1% | 131 | Raises, about +0.24 |
| `pair_credit_pct_spot` | Premium collected, as a fraction of the spot | 6.3% | 115 | Raises, about +0.07 |
| `d_vix_prior_eod` | VIX now, minus VIX at yesterday 15:15 | 5.4% | 93 | Raises, about +0.10 |
| `pe_Gamma` | Put gamma | 5.8% | 89 | Raises, about +0.30 |
| `ce_IV` | Implied volatility of the call | 5.4% | 82 | Raises, about +0.20 |
| `day_of_week` | Monday = 0 … Friday = 4 | 4.4% | 63 | Lowers, about −0.26 |
| `pair_iv_mean` | Average implied volatility of the put and the call | 4.4% | 57 | Raises, about +0.16 |
| `wing_winrate_7d` | How often this wing distance beat the label over the prior 7 sessions | 4.2% | 41 | Lowers, about −0.16 |
| `d_spot_pct_prior_eod` | Spot move from yesterday 15:15 to now | 3.5% | 37 | Lowers, about −0.08 |
| `tte_days` | Calendar days left to expiry | 2.8% | 9 | Lowers, about −0.15 |

Read as a group: the weekly model leans toward strikes that are still close to the spot, richer premium, higher call volatility, and higher gamma. It is more confident earlier in the week and when less time remains to expiry.

The backtest also uses two of these numbers as rules, separate from the trees. India VIX at 09:45 decides whether the daily model is allowed to take over. `pair_credit_pct_spot` decides whether a close wing is rich enough to keep.

### Daily model

The daily model does not use those level features. It uses 16 change and win-rate features. Most of them have a forced direction: as the feature rises, the probability of clearing +0.1% is only allowed to fall, or only allowed to rise. Three features are free.

| Feature | Plain meaning | Forced effect of a high value |
|---|---|---|
| `d_vix_prior_eod` | VIX now, minus yesterday 15:15 | Lowers |
| `d_vix_0916` | VIX now, minus 09:16 | Lowers |
| `d_pair_iv_prior_eod` | Average put/call IV now, minus yesterday 15:15 | Lowers |
| `d_pair_iv_0916` | Average put/call IV now, minus 09:16 | Lowers |
| `d_ce_iv_prior_eod` | Call IV now, minus yesterday 15:15 | Lowers |
| `d_pe_iv_prior_eod` | Put IV now, minus yesterday 15:15 | Lowers |
| `d_pe_gamma_prior_eod` | Put gamma now, minus yesterday 15:15 | Lowers |
| `d_pe_gamma_0916` | Put gamma now, minus 09:16 | Lowers |
| `d_abs_delta_sum_prior_eod` | Abs. delta sum now, minus yesterday 15:15 | Lowers |
| `d_abs_delta_sum_0916` | Abs. delta sum now, minus 09:16 | Lowers |
| `wing_winrate_7d` | Recent hit rate of this wing distance | Raises |
| `winrate_3d` | Share of the prior 3 trading days that cleared +0.1% | Raises |
| `winrate_10d` | Share of the prior 10 trading days that cleared +0.1% | Raises |
| `d_pe_vega_prior_eod` | Put vega now, minus yesterday 15:15 | Free |
| `d_ce_vega_prior_eod` | Call vega now, minus yesterday 15:15 | Free |
| `winrate_yday` | Whether yesterday cleared +0.1% | Free |

Read as a group: an overnight or early-session rise in VIX, implied volatility, put gamma, or how close the strikes sit to the spot lowers the daily model's probability. A wing that has been winning, and a market that has been winning over the last 3 or 10 days, raises it.

---

## 5. Training and out-of-time timeline

```mermaid
flowchart TB
  H1[Weekly history: previous 6 months] --> M1[Weekly model for week W]
  H2[Daily history: the 14 days before date D] --> M2[Daily model for date D]
  M1 --> T[Trade date D inside week W]
  M2 --> T
  T --> N[The next date gets a new daily model]
```

| | Weekly model | Daily model |
|---|---|---|
| First scored week | Monday 5 July 2021 | Week of 1 February 2021 |
| Last scored date in this setup | Monday 17 August 2026 | 25 August 2026 |
| Refresh | One model per week | One model per trading day |
| History | 6 months, ending the Friday before the week | 14 calendar days, ending the day before the prediction. At least 6 trading days |
| Fit / validation | 70% / 30% of trading days, chosen at random | Every training day is used to fit. There is no holdout |
| Label | Hold-to-15:15 return above +0.2% | Hold-to-15:15 return above +0.1% |
| Saved model | `{Monday}/lgbm_binary_pos.pkl` | `{Monday}/{date}/lgbm_binary_pos.pkl` |

The published result starts in **2022**. Models exist for 2021, and this run does not include them. 2026 runs through the week of 17 August, so that year is a partial year.

---

## 6. How the backtest trades

Capital base is **225,000**. One Nifty lot is **65**. A reported return of +1.00 is one percent of that capital base.

**Slippage of 0.5% is applied on every put trade and every call trade.** Selling the strangle receives 0.5% less than the quoted put price and 0.5% less than the quoted call price. Buying it back pays 0.5% more than the quoted put price and 0.5% more than the quoted call price. That charge is in the hard-stop exit and in the 15:15 mark.

Profit on one trade, in rupees, is:

```text
entry credit = put price at entry + call price at entry
exit credit  = put price at exit  + call price at exit
points       = entry credit × 0.995 − exit credit × 1.005
profit       = points × 65
return %     = profit / 2,25,000 × 100
```

Scaling the sum of the two premiums is the same as taking 0.5% off each leg at entry and adding 0.5% to each leg at exit. A return of +1.00 is a profit of ₹2,250.

On 4 January 2022 the book sold the 17,600 put at 67.90 and the 17,700 call at 77.45, and bought them back at 15:15 for 22.85 and 136.25.

```text
entry credit = 67.90 + 77.45 = 145.35
exit credit  = 22.85 + 136.25 = 159.10
points       = 145.35 × 0.995 − 159.10 × 1.005 = −15.27225
profit       = −15.27225 × 65 = −₹992.70
return       = −992.70 / 2,25,000 × 100 = −0.44%
```

### Steps for one morning

**Step 1.** Read India VIX at 09:45.

**Step 2.** Ask the weekly model for its first wing. From 09:46 to 10:16, take the first minute where any wing has probability at least 0.50, and sell the highest one. This first look does not apply the credit rule.

**Step 3.** Is that first wing a cheap close wing? All three must be true:

- the wing is 0 or 1
- VIX is below 12
- put premium plus call premium is under 0.60% of the spot

If yes, ask the daily model. It uses the same 0.50 cutoff and the same 09:46–10:16 window. While VIX is below 12 it also skips wing 0 and wing 1 unless the premium is at least 0.60% of spot. If the daily model has a wing, that wing is sold. If it has none, the day is skipped. Stop here.

**Step 4.** This step runs only when step 3 was no. Did the weekly model find no wing at all, and is VIX below 13? If yes, ask the daily model the same way. If it has a wing, sell it. If it has none, skip the day.

**Step 5.** Otherwise sell the weekly wing. While VIX is below 12, wing 0 and wing 1 still need a premium of at least 0.60% of spot. At a VIX of 12 or higher, the weekly first choice from step 2 is sold as it is.

**Step 6.** After the wing is sold, the daily model is finished. Each minute checks the option open, then the close. The first price that takes the capital return below −0.8% is the exit. If that never happens, the position is marked at the 15:15 close.

```mermaid
flowchart TD
  A[Step 1: VIX at 09:45] --> B[Step 2: weekly first wing at or above 0.50]
  B --> C{Step 3: wing 0 or 1, VIX below 12, premium under 0.60% of spot?}
  C -->|Yes| D[Daily model]
  D --> E{Daily wing found?}
  E -->|Yes| S[Sell that wing]
  E -->|No| Z[Skip the day]
  C -->|No| F{Step 4: no weekly wing, and VIX below 13?}
  F -->|Yes| D
  F -->|No| G[Step 5: sell the weekly wing]
  S --> H[Step 6: hard stop at -0.8%, or 15:15]
  G --> H
```

### Parameters

| Parameter | Value | What it does |
|---|---|---|
| `ENTRY_PROB_THR` | 0.50 | Weekly model sells a wing only at or above 0.50 |
| `DAILY_PROB_THR` | 0.50 | Daily model uses the same 0.50 cutoff when it is called |
| `VIX_CLOSE_WING` | 12 | Below this 09:45 VIX, a thin close wing is handed to the daily model |
| `VIX_SKIP` | 13 | Below this 09:45 VIX, a weekly skip is filled by the daily model |
| `VIX_CREDIT` | 12 | Below this VIX, wings 0 and 1 need the credit floor |
| `CLOSE_WING_MAX` | 1 | Wings 0 and 1 are the close wings |
| `MIN_CLOSE_CREDIT_PCT` | 0.60% of spot | Minimum put-plus-call premium for a close wing when VIX is below 12 |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16 | Minutes at which a fill is allowed |
| `PRICE_LAG_MIN` | 1 minute | The 09:45 bar is the decision. The fill uses 09:46 option prices |
| `STOP_LOSS_BEFORE` | −0.8 | Hard loss limit before 11:00, in capital-return points |
| `STOP_LOSS_AFTER` | −0.8 | Hard loss limit from 11:00 through 15:15 |
| `HARD_STOP_SWITCH_T` | 11:00 | Clock where the limit can change. Both sides are −0.8 in this run |
| Hard-stop prices | Open, then close | Each minute checks the option open first, then the close. The first one below −0.8 is the fill |
| `SLIP_ENTRY` / `SLIP_EXIT` | 0.5% on the put and 0.5% on the call | Charged on both legs at entry, and again on both legs at exit |
| `RUN_YEARS` | 2022–2026 | Years included in this result |
| Recovery model | Not used | No probability exit in the afternoon |

Entry and the 15:15 mark use the option close. The hard stop also looks at the option open.

---

## 7. Results

### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero.

Profit in the table is the year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹1,80,921.

| Year | Trades | Return | Profit | Win rate | Hard stops | Held to 15:15 | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 178 | +20.91 | ₹47,048 | 64.0% | 44 | 134 | −3.20 |
| 2023 | 195 | +14.94 | ₹33,616 | 66.2% | 38 | 157 | −3.67 |
| 2024 | 223 | +16.76 | ₹37,700 | 59.2% | 87 | 136 | −5.84 |
| 2025 | 217 | +18.44 | ₹41,479 | 59.9% | 71 | 146 | −6.97 |
| 2026 | 115 | +9.37 | ₹21,078 | 60.0% | 40 | 75 | −7.57 |
| **All** | **928** | **+80.41** | **₹1,80,921** | **61.9%** | **280** | **648** | |

2026 is partial: the last traded week starts Monday 17 August 2026. About **70%** of trades were held to 15:15. The other **30%** left on the hard stop. There is no recovery exit.

### Who chose the wing

| Path | Trades | Return | What happened |
|---|---:|---:|---|
| Weekly model | 809 | +80.85 | Step 5. Weekly wing kept |
| Daily model, cheap close wing | 24 | −2.97 | Step 3. Wing 0 or 1 was cheap and VIX was below 12 |
| Daily model, weekly skip | 95 | +2.53 | Step 4. Weekly model found nothing and VIX was below 13 |
| **Daily side, together** | **119** | **−0.44** | |

The daily model is the exception path. The summed return sits on the 809 days the weekly model sold.

### Which wing was sold

| Wing | Trades | Return | Win rate | Share of trades |
|---:|---:|---:|---:|---:|
| 0 | 201 | +24.78 | 59.2% | 22% |
| 1 | 122 | +13.17 | 52.5% | 13% |
| 2 | 152 | +0.87 | 58.6% | 16% |
| 3 | 138 | +6.23 | 60.9% | 15% |
| 4 | 104 | +6.68 | 69.2% | 11% |
| 5 | 85 | +16.61 | 74.1% | 9% |
| 6 | 43 | +9.78 | 69.8% | 5% |
| 7 | 33 | +2.63 | 75.8% | 4% |
| 8 | 25 | −1.24 | 52.0% | 3% |
| 9 | 9 | −2.44 | 44.4% | 1% |
| 10 | 16 | +3.34 | 68.8% | 2% |

Wings 0, 1, and 2 are 475 of the 928 trades. Wing 0 is the largest single contributor.

### When the trades happen

**Entry.** The first qualifying minute is usually 09:46.

| Entry time | Trades | Return | Share |
|---|---:|---:|---:|
| 09:46 | 813 | +76.64 | 88% |
| 09:47–10:16 | 115 | +3.76 | 12% |

**Exit.** Of the 280 hard stops, this is the hour of the exit. The other 648 trades are the 15:15 mark and are not in this table.

| Hour | Hard stops |
|---|---:|
| Before 10:00 | 3 |
| 10:00–10:59 | 91 |
| 11:00–11:59 | 56 |
| 12:00–12:59 | 40 |
| 13:00–13:59 | 44 |
| 14:00–14:59 | 29 |
| 15:00–15:15 | 17 |

**Weekday of the trade**

| Day | Trades | Return |
|---|---:|---:|
| Monday | 179 | +10.36 |
| Tuesday | 203 | +47.14 |
| Wednesday | 178 | −4.57 |
| Thursday | 206 | +33.80 |
| Friday | 162 | −6.33 |

Tuesday and Thursday carry most of the summed return. Friday is negative.

**Year and weekday.** Each row is one calendar year and one weekday. Trade days are the days a strangle was sold. Return is the sum of those days, in percent of capital. Days the daily model was called and then skipped are not included.

| Year | Weekday | Trade days | Return % |
|---|---|---:|---:|
| 2022 | Monday | 32 | −1.03 |
| 2022 | Tuesday | 36 | +3.93 |
| 2022 | Wednesday | 35 | +5.81 |
| 2022 | Thursday | 49 | +13.69 |
| 2022 | Friday | 26 | −1.48 |
| 2023 | Monday | 38 | +4.04 |
| 2023 | Tuesday | 37 | +8.49 |
| 2023 | Wednesday | 41 | −3.13 |
| 2023 | Thursday | 43 | +7.46 |
| 2023 | Friday | 36 | −1.92 |
| 2024 | Monday | 39 | +2.88 |
| 2024 | Tuesday | 52 | +9.59 |
| 2024 | Wednesday | 42 | −4.68 |
| 2024 | Thursday | 49 | +11.14 |
| 2024 | Friday | 41 | −2.16 |
| 2025 | Monday | 44 | +4.67 |
| 2025 | Tuesday | 48 | +10.16 |
| 2025 | Wednesday | 39 | −0.84 |
| 2025 | Thursday | 43 | +5.36 |
| 2025 | Friday | 43 | −0.91 |
| 2026 | Monday | 26 | −0.18 |
| 2026 | Tuesday | 30 | +14.97 |
| 2026 | Wednesday | 21 | −1.73 |
| 2026 | Thursday | 22 | −3.84 |
| 2026 | Friday | 16 | +0.15 |
