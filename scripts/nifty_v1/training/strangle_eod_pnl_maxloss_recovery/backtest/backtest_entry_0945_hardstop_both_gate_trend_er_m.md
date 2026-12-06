# Short strangle backtest: weekly wing, daily gate, hard stop, trend skip

This note describes `backtest_entry_0945_hardstop_both_gate_trend_er_m`.

The strategy sells one Nifty strangle per day. Two morning models look at the same candidate wings. The two-week daily model is a gate. The wing that is sold is chosen by the six-month weekly model. Before the sale, two spot measures can skip the day. There is no afternoon recovery model. A hard loss limit can close the position. If it does not, the position is marked at 15:15.

Results below are the current run: 2022 through the week of 17 August 2026. The total is **+80.89% of capital**, or **₹1,81,999**, across **730 trades**. Returns are added trade by trade. They are not compounded.

---

## 1. The two models

Both models score each candidate wing at 09:45–10:15. They answer different versions of the same question, because the hurdle in the label is different.

| | Weekly model | Daily model |
|---|---|---|
| Name | `strangle_eod_binary_lean_0945_1015_15m_rolling` | `strangle_eod_binary_lean_0945_1015_15m_2w_daily_rolling` |
| Question | If this wing is held to 15:15, is the capital return above **+0.2%**? | If this wing is held to 15:15, is the capital return above **+0.1%**? |
| History in each model | Previous **6 months** | Previous **14 calendar days**, ending the day before the prediction |
| When it is refreshed | Every Monday, then used for that week | Every trading day |
| Role in this backtest | Chooses the wing that is sold | Decides whether the morning is allowed to trade |

A probability of 0.70 means that model assigns a 70% chance that holding to the close beats its own hurdle.

A short strangle sells one put and one call of the same expiry. The seller keeps the premium if the index stays between the two strikes. The seller loses if the index moves far enough that one option becomes expensive.

```mermaid
flowchart LR
  subgraph morning [09:46 to 10:16]
    W[Candidate wings]
    WK[Weekly model]
    DY[Daily model]
    W --> WK
    W --> DY
    DY --> G{Some daily wing at or above 0.25?}
    WK --> H{Some weekly wing at or above 0.40?}
    G --> P[Sell the weekly model's best wing at or above 0.40]
    H --> P
  end
  P --> S[Hard loss check every minute, or hold to 15:15]
```

The two models do not have to agree on the same strike. The daily model only has to clear 0.25 on at least one wing at that minute. The sold wing is the weekly model's highest probability among wings at or above 0.40. The sale still has to pass the path-efficiency and move checks in sections 7 and 8.

---

## 2. What a wing is

At each minute the spot is rounded to the nearest listed strike. That strike is at the money. Wing **k** is a symmetric strangle **k strike steps** away from it.

Nifty strikes are usually 50 points apart, so:

| Wing | Put | Call | Meaning |
|---:|---|---|---|
| 0 | At the money | At the money | Both strikes on the spot. This is a straddle. |
| 1 | One step below | One step above | Nearest strangle |
| 3 | Three steps below | Three steps above | Wider, smaller premium |
| 10 | Ten steps below | Ten steps above | Widest wing kept in the data |

Every wing from 0 to 10 is scored. Only the nearest expiry is used. This backtest sells one wing per day.

---

## 3. What a training row looks like

Both models read the same morning file: one row per wing at each minute from 09:45 to 10:15. `eod_return_pct` is the capital return of holding that wing to 15:15, after the same 0.5% slippage used in the backtest.

The weekly label is **1** when that return is above **+0.2**. The daily label is **1** when it is above **+0.1**. A day that finishes between +0.1 and +0.2 is a win for the daily model and a loss for the weekly model.

The tables are real rows from 15–16 May 2024. They illustrate the inputs. They are not trades from this backtest. The weekly model sees about 60 features. The daily model sees 16, listed in the next section.

### 15 May 2024, 09:45

Spot was 22,295.55. India VIX was 19.89. The nearest expiry was 16 May, about 1.2 days away. Overnight, the spot was up 0.33% from the previous 15:15 and VIX was down 0.28 points. Those overnight numbers are the same for every wing.

| Wing | Put | Call | Premium / spot | Abs. delta | Call gamma | 7-day wing win rate | Hold-to-15:15 return | Weekly label | Daily label |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22,300 | 22,300 | 0.79% | 1.00 | 0.0019 | 71% | +0.38% | 1 | 1 |
| 1 | 22,250 | 22,350 | 0.59% | 0.82 | 0.0019 | 71% | +0.40% | 1 | 1 |
| 3 | 22,150 | 22,450 | 0.30% | 0.50 | 0.0015 | 71% | +0.37% | 1 | 1 |
| 5 | 22,050 | 22,550 | 0.14% | 0.27 | 0.0009 | 71% | +0.29% | 1 | 1 |

### 16 May 2024, 09:45, expiry day

Spot was 22,244.6 and VIX was 20.37. The tight wings finished below both hurdles. The wider wings finished above both.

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

Read as a group: the weekly model leans toward strikes that are still close to the spot, richer premium, higher call volatility, and higher gamma, and toward expiries that are only a few days away.

### Partial dependence, weekly model

A partial-dependence curve changes one feature and leaves every other feature on the row as it was, then averages the model's probability. The curves below are the average of five Monday models: 6 June 2022, 5 June 2023, 3 June 2024, 2 June 2025, and 2 March 2026. Each curve uses 2,000 morning rows from that week. The move is smaller than the high-versus-low arrow in the table, because that arrow lets gamma, premium, and delta travel together. Here only one of them moves.

**How close the strikes are.** Probability stays near 29% while absolute delta is 0.25 to 0.41, which is a wide wing. It steps up to about 34% once absolute delta reaches 0.58, and it stays there through a straddle at 0.94. The model wants the wing in from the far strikes. It does not pay extra for being exactly at the money.

| Absolute delta | 0.25 | 0.41 | 0.58 | 0.79 | 0.94 |
|---|---:|---:|---:|---:|---:|
| Probability | 28.9% | 28.8% | 33.7% | 34.1% | 34.1% |

**Premium collected.** Under about 0.6% of spot the score is near 31%. Around 1% of spot it is 33%, and a fatter premium, up to 2% of spot, does not lift it further. The model wants a real credit. It does not keep raising the score as the credit gets very large.

| Premium / spot | 0.22% | 0.55% | 1.02% | 1.55% | 2.05% |
|---|---:|---:|---:|---:|---:|
| Probability | 30.9% | 31.2% | 33.2% | 33.2% | 33.2% |

**Gamma.** Call gamma and put gamma both climb steadily. A low put gamma, about 0.00036, scores 30%. A high put gamma, about 0.00108, scores 34%. Call gamma covers the same four points, from 30% to 34%. Higher gamma is the same business fact as a strike that can still feel the spot.

**Call implied volatility.** From 14% to 19% the score rises from 30% to 32%. From 19% to 32% it only reaches 33%. Most of the lift is leaving a very low call volatility.

**Days to expiry.** With 0.2 to 2.6 days left the score is about 36%. From about 6 days left through 11 days it sits at 31%. The extra confidence is the last few days before expiry. Once a week or more remains, more time does not change the score.

Weekday, the 7-day wing win rate, and the overnight spot move are used in the trees, and on these five weeks moving any one of them alone changes the score by less than a point.

### Daily model

The daily model does not use those level features. It uses 16 change and win-rate features. Most of them have a forced direction: as the feature rises, the probability of clearing +0.1% is only allowed to fall, or only allowed to rise. Three features are free. The tree can use a free feature in either direction.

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

Read as a group: an overnight rise in VIX, implied volatility, or how close the strikes sit to the spot lowers the daily model's probability. A better last three days raises it a little.

### Partial dependence, daily model

Same five Mondays. The model for each date is that morning's own daily model, and the hurdle is +0.1% rather than +0.2%, so the probabilities sit higher, near 55%. The win-rate features are the share of wings that cleared +0.1% on prior days. Several of these features are forced to slope only one way. On these weeks the slope often takes one step and then goes flat.

**Overnight VIX change.** While VIX is still about 1.6 points below yesterday's close, the score stays at 61%. Once that gap has closed, around unchanged on the day, the score steps down to 53% and stays there even if VIX is 1.5 points higher than yesterday. The gate likes a volatility that has eased overnight. A further rise, past "no longer down", does not keep punishing the morning.

| VIX minus yesterday | −1.71 | −1.55 | −0.17 | +0.60 | +1.46 |
|---|---:|---:|---:|---:|---:|
| Probability | 60.7% | 60.7% | 52.8% | 52.8% | 52.8% |

**Overnight implied-volatility change.** If average put and call IV is down, or only slightly up, the score is 56%. A rise of about 3 volatility points takes it to 53%. A rise of about 11 points takes it to 51%. The gate is fine with IV that has not expanded. It marks the morning down once IV has clearly expanded.

**Strikes moving toward the spot.** If absolute delta has fallen by about 0.13 since yesterday, the strikes are farther from the spot than they were and the score is 58%. As that gap shrinks toward zero the score falls to 53%. A wing the spot has walked toward is a less attractive short.

| Change in absolute delta | −0.13 | −0.07 | −0.03 | −0.01 | 0.00 |
|---|---:|---:|---:|---:|---:|
| Probability | 58.0% | 55.8% | 53.0% | 52.8% | 52.8% |

**Last three days.** When about a third of recent wings cleared +0.1%, the score is 54%. When about half did, it is 56%, and it stays there through a 70% hit rate. A market that has been clearing the hurdle gets a small lift, and the lift stops once the recent tape is already decent.

The overnight put-gamma change, the 7-day wing win rate, and the 10-day win rate are in the model, and across the range these five weeks actually see, each one moves the score by less than a point. Yesterday's win rate is free to bend. On these weeks a very weak yesterday scores high, a mildly weak yesterday scores lowest, and a strong yesterday sits in between, so it is not a rule that yesterday's win makes today more likely.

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

## 6. How the day is traded

Capital base is **225,000**. One Nifty lot is **65**. A reported return of +1.00 is one percent of that capital base, a profit of ₹2,250.

**Slippage of 0.5% is applied on every put trade and every call trade.** Selling receives 0.5% less than each quoted leg. Buying back pays 0.5% more than each quoted leg.

```text
entry credit = put price at entry + call price at entry
exit credit  = put price at exit  + call price at exit
points       = entry credit × 0.995 − exit credit × 1.005
profit       = points × 65
return %     = profit / 2,25,000 × 100
```

The weekly model asks whether holding the wing to 15:15 beats **+0.2%** of capital. The daily model asks whether it beats **+0.1%**. The two models do not have to agree on the same strike. At the first minute from 09:46 to 10:16 where some daily wing is at least 0.25 and some weekly wing is at least 0.40, the book sells the weekly model's highest wing among those at or above 0.40.

```mermaid
flowchart TD
  A[09:46 to 10:16] --> B{Daily wing at or above 0.25 and weekly wing at or above 0.40?}
  B -->|No| Z[No trade]
  B -->|Yes| C[Sell the weekly model's best wing at or above 0.40]
  C --> M{M at least 0.75?}
  M -->|Yes| S1[Skip the day]
  M -->|No| E{ER at least 0.40 and M at least 0.50?}
  E -->|Yes| S2[Skip the day]
  E -->|No| D[Sell that wing]
  D --> H[Every minute: open, then close]
  H --> HS{Return through the stop?}
  HS -->|Yes| X[Hard-stop exit]
  HS -->|No| L[15:15 mark if the stop never fires]
```

### Parameters

| Parameter | Value | What it does |
|---|---|---|
| `WEEKLY_PROB_THR` | 0.40 | A weekly wing must reach 0.40 before a minute can qualify. The sold wing is the weekly maximum among those wings |
| `DAILY_PROB_THR` | 0.25 | Some daily wing, not necessarily the same strike, must reach 0.25 at that minute |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16 | Minutes at which a fill is allowed |
| `PRICE_LAG_MIN` | 1 minute | The 09:45 bar is the decision. The fill uses 09:46 option prices |
| `TREND_ER_MIN` | 0.40 | With `TREND_M_MIN`, skips a one-way morning that is already large |
| `TREND_M_MIN` | 0.50 | Both ER and M must clear their cutoffs for this skip |
| `TREND_M_SKIP` | 0.75 | Skips when M alone is at least 0.75. Set to `None` to turn this skip off |
| `STOP_LOSS_BEFORE` | −0.7 | Hard loss limit before 10:00, in capital-return points |
| `STOP_LOSS_AFTER` | −0.8 | Hard loss limit from 10:00 through 15:15 |
| `HARD_STOP_SWITCH_T` | 10:00 | Clock where the limit changes |
| Hard-stop prices | Open, then close | Each minute checks the option open first, then the close |
| `RUN_YEARS` | 2022–2026 | Years included in this result |

The 15:15 mark uses the option close. The hard stop also looks at the option open.

---

## 7. Path efficiency

Path efficiency asks whether the cash session from 09:15 to the decision minute was a one-way walk or a two-way chop. The decision minute is the signal bar of the chosen entry, usually 09:45 for a 09:46 fill.

```text
ER = |P_t − P_09:15| / sum(|P_i − P_{i−1}|)
```

`P_t` is the spot close at the decision minute. `P_09:15` is the 09:15 close. The sum runs over the 1-minute close-to-close changes from 09:16 through `t`. If 09:15 or the decision minute is missing, ER is left empty and the day is not skipped for this reason.

ER is about 1 when almost every minute went the same way. It is near 0 when the ups and downs cancel. In this book a value of **0.40** or more, together with a large M, is treated as a morning the short strangle should not sell.

A four-minute sketch, starting at 100:

| Path | Net change | Sum of absolute changes | ER |
|---|---:|---:|---:|
| 100 → 101 → 102 → 103 | 3 | 3 | 1.00 |
| 100 → 102 → 100 → 102 | 2 | 6 | 0.33 |

**6 June 2024, decision 09:45.** Spot went from 22,697.0 at 09:15 to 22,736.8. The net change was 39.8 points. The minutes traveled 496.9 points to get there.

```text
ER = 39.8 / 496.9 = 0.08
```

The morning chopped. A short strangle is built for that tape.

**9 March 2026, decision 09:45.** Spot went from 23,909.1 at 09:15 to 23,717.0. The net drop was 192.1 points. The path was 476.4 points.

```text
ER = 192.1 / 476.4 = 0.40
```

Forty percent of the walking was in one direction.

The path starts at the 09:15 close, so an overnight gap is not inside ER. A gap that then chops can have a low ER even when the index is already far from yesterday’s close. That is what M is for.

---

## 8. Move versus a normal day

This asks whether the move from yesterday’s close is large, regardless of how choppy the path since 09:15 has been. A high ER on a 20-point drift does not threaten a wing. M is the size check.

For each of the last **5 completed sessions**, take that session’s own high and low from the 1-minute spot file, and divide by the prior session’s 15:15 close. Today is left out, because at the decision minute the day is not finished. R5 is the average of those five ratios. If fewer than three ratios are available, R5 is left empty and the day is not skipped.

```text
R5 = average of (high − low) / prior 15:15 close    over the last 5 completed sessions
M  = |P_t − C_yday| / (C_yday × R5)
```

`C_yday` is the previous session’s 15:15 close. `P_t` is the same decision-minute close used in ER. M is today’s move in units of a normal full-day range. M of 0.50 means half of a normal day is already done, in one direction, by the decision minute. M of 1 means a full normal range is already used. M of 0.75 is three quarters of a normal day.

**9 March 2026.** Yesterday’s 15:15 close was 24,428. The decision spot was 23,717, a move of −711 points, or −2.91%. The five prior session ranges were 1.25%, 1.53%, 1.19%, 1.33%, and 1.10% of spot, so R5 was 1.28%.

```text
M = 711 / (24,428 × 0.0128) = 2.27
```

More than two normal days were already done. ER was also 0.40, so both skip rules apply. The move skip fires first because M is above 0.75.

**6 June 2024.** The move from the prior close was about 100 points and M was 0.14. Together with ER of 0.08, neither skip fires.

### When a day is skipped

At the chosen entry’s decision minute:

1. If `TREND_M_SKIP` is set and M is at least **0.75**, the day is skipped. This fires even when the path from 09:15 chopped.
2. Otherwise, if ER is at least **0.40** and M is at least **0.50**, the day is skipped. Both have to clear their cutoff.
3. If either number is missing, that rule does not skip the day.

Set `TREND_M_SKIP = None` to turn off step 1 and keep only the two-measure skip.

In this run, 1,140 session days were seen. **167** were skipped because M was at least 0.75. **9** more were skipped because ER and M both cleared 0.40 and 0.50 while M stayed below 0.75. **234** had no qualifying minute. **730** were sold.

---

## 9. Results

### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero.

Trade rate is trades sold divided by session days in that year. A session day counts whether the book sold, found no entry, or skipped on either trend rule.

Profit in the year rows is that year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹1,81,999.

| Year | Session days | Trades | Trade rate | Return | Profit | Win rate | Hard stops | Held to 15:15 | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 247 | 149 | 60.3% | +4.33 | ₹9,740 | 57.7% | 43 | 106 | −6.99 |
| 2023 | 245 | 150 | 61.2% | +14.36 | ₹32,306 | 64.7% | 35 | 115 | −4.39 |
| 2024 | 245 | 187 | 76.3% | +24.49 | ₹55,106 | 64.2% | 64 | 123 | −5.83 |
| 2025 | 246 | 161 | 65.4% | +20.83 | ₹46,879 | 62.1% | 53 | 108 | −4.48 |
| 2026 | 157 | 83 | 52.9% | +16.87 | ₹37,968 | 67.5% | 21 | 62 | −2.77 |
| **All** | **1,140** | **730** | **64.0%** | **+80.89** | **₹1,81,999** | **62.9%** | **216** | **514** | |

2026 is partial: the last traded week starts Monday 17 August 2026. The worst yearly drawdown is **−6.99%**, in 2022. About **70%** of trades were held to 15:15 and **30%** left on the hard stop.

### 2026 by month

Max drawdown here is the deepest fall inside that month’s own trades. It restarts at zero on the first trade of the month. July’s drawdown is zero because all ten trades were winners. Month profits are rounded to the nearest rupee, so they add to ₹37,967 against the year’s ₹37,968.

| Month | Session days | Trades | Trade rate | Return | Profit | Win rate | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| January | 20 | 10 | 50.0% | −1.65 | −₹3,723 | 40.0% | −2.77 |
| February | 20 | 11 | 55.0% | +3.61 | ₹8,119 | 63.6% | −1.13 |
| March | 19 | 7 | 36.8% | +1.02 | ₹2,299 | 57.1% | −1.55 |
| April | 20 | 11 | 55.0% | +0.08 | ₹180 | 63.6% | −0.91 |
| May | 19 | 10 | 52.6% | +1.35 | ₹3,043 | 60.0% | −1.04 |
| June | 21 | 13 | 61.9% | +3.03 | ₹6,810 | 69.2% | −1.74 |
| July | 23 | 10 | 43.5% | +5.78 | ₹13,012 | 100% | 0.00 |
| August | 15 | 11 | 73.3% | +3.66 | ₹8,227 | 81.8% | −0.92 |
