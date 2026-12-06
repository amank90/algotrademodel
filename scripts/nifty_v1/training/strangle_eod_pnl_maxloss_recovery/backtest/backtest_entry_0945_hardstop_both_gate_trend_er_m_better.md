# Short strangle backtest: weekly wing, daily gate, hard stop, trend skip, early trend exit

This note describes `backtest_entry_0945_hardstop_both_gate_trend_er_m_better`.

The strategy sells one Nifty strangle per day. Two morning models look at the same candidate wings. The two-week daily model is a gate. The wing that is sold is chosen by the six-month weekly model. Before the sale, path efficiency and the move versus a normal day can skip the day. After the sale, the same two measures can close the trade early. There is no afternoon recovery model. A hard loss limit can also close the position. If neither the early exit nor the hard stop fires, the position is marked at 15:15.

The weekly and daily models are the same models used in `backtest_entry_0945_hardstop_both_gate_trend_er_m`. Sections 1 to 5 below are those models, their training rows, and the features they use. Sections 6 to 10 are this run’s rules and results.

Results below are the current run: 2022 through the week of 17 August 2026. The total is **+93.35% of capital**, or **₹2,10,030**, across **857 trades**. Returns are added trade by trade. They are not compounded. The full-path maximum drawdown is **−6.21%**, and that fall sits inside 2024, so the worst calendar year is the same number.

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
  P --> SK{ER at least 0.40 and M at least 0.35?}
  SK -->|Yes| Z[Skip the day]
  SK -->|No| S[Hold, unless the early trend exit or the hard stop fires]
```

The two models do not have to agree on the same strike. The daily model only has to clear 0.25 on at least one wing at that minute. The sold wing is the weekly model's highest probability among wings at or above 0.40. The sale still has to pass the path-efficiency and move check in sections 7 and 8. After the fill, section 9 can close the trade before 15:15.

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

The weekly model asks whether holding the wing to 15:15 beats **+0.2%** of capital. The daily model asks whether it beats **+0.1%**. The two models do not have to agree on the same strike. At the first minute from 09:46 to 10:16 where some daily wing is at least 0.25 and some weekly wing is at least 0.40, the book sells the weekly model's highest wing among those at or above 0.40, unless the trend skip in section 8 fires.

```mermaid
flowchart TD
  A[09:46 to 10:16] --> B{Daily wing at or above 0.25 and weekly wing at or above 0.40?}
  B -->|No| Z[No trade]
  B -->|Yes| C[Candidate: weekly model's best wing at or above 0.40]
  C --> E{ER at least 0.40 and M at least 0.35?}
  E -->|Yes| S[Skip the day]
  E -->|No| D[Sell that wing]
  D --> L[From 11:30, recompute ER and M each minute]
  L --> TX{ER at least 0.15 and M at least 1.00?}
  TX -->|Yes, and earlier than the hard stop| Y[Early trend exit at the next minute's close]
  TX -->|No| H[Every minute: open, then close]
  H --> HS{Before 10:00, return below -0.6? From 10:00, return below -0.8?}
  HS -->|Yes| X[Hard-stop exit]
  HS -->|No| F[15:15 mark if neither exit fires]
```

### Parameters

| Parameter | Value | What it does |
|---|---|---|
| `WEEKLY_PROB_THR` | 0.40 | A weekly wing must reach 0.40 before a minute can qualify. The sold wing is the weekly maximum among those wings |
| `DAILY_PROB_THR` | 0.25 | Some daily wing, not necessarily the same strike, must reach 0.25 at that minute |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16 | Minutes at which a fill is allowed |
| `PRICE_LAG_MIN` | 1 minute | The 09:45 bar is the decision. The fill uses 09:46 option prices. An exit signal at minute T is filled at the T+1 close |
| `TREND_ER_MIN` | 0.40 | With `TREND_M_MIN`, skips a one-way morning |
| `TREND_M_MIN` | 0.35 | Both ER and M must clear their cutoffs for this skip |
| `TREND_M_SKIP` | off (`None`) | There is no extra skip on M alone |
| `EXIT_TREND_ER_MIN` | 0.15 | After entry, one half of the early-exit rule |
| `EXIT_TREND_M_MIN` | 1.00 | After entry, the move must already be a full normal day |
| `EXIT_TREND_CONFIRM` | 1 minute | One qualifying minute is enough |
| `EXIT_TREND_START_T` | 11:30 | The early exit is not checked before 11:30 |
| `STOP_LOSS_BEFORE` | −0.6 | Used when the minute is strictly before 10:00 |
| `STOP_LOSS_AFTER` | −0.8 | Used from 10:00 through 15:15, including 10:00 |
| `HARD_STOP_SWITCH_T` | 10:00 | `dt_time(10, 0)`. A minute before this clock uses −0.6. This clock and later use −0.8 |
| Hard-stop prices | Open, then close | Each minute checks the option open first, then the close |
| `RUN_YEARS` | 2022–2026 | Years included in this result |

The hard stop is:

```text
STOP_LOSS_BEFORE = -0.6
STOP_LOSS_AFTER = -0.8
HARD_STOP_SWITCH_T = 10:00
```

Each minute after the fill checks the option open first, then the option close. If the clock is before 10:00 and that price is below −0.6, the trade closes at that price. If the clock is 10:00 or later and the price is below −0.8, the trade closes at that price. The 15:15 mark uses the option close. The early trend exit uses the option close of the minute after its signal.

If the early exit and the hard stop land on the same minute, the hard stop wins. The early exit is used only when its fill minute is strictly earlier.

---

## 7. Path efficiency

Path efficiency asks whether the cash session from 09:15 to the minute being scored was a one-way walk or a two-way chop. At entry, that minute is the signal bar of the chosen entry, usually 09:45 for a 09:46 fill. After entry, the same formula is recomputed at each later minute for the early exit.

```text
ER = |P_t − P_09:15| / sum(|P_i − P_{i−1}|)
```

`P_t` is the spot close at the minute being scored. `P_09:15` is the 09:15 close. The sum runs over the 1-minute close-to-close changes from 09:16 through `t`. If 09:15 or that minute is missing, ER is left empty. An empty ER does not skip the entry, and it does not count toward the early-exit streak.

ER is about 1 when almost every minute went the same way. It is near 0 when the ups and downs cancel. At entry, a value of **0.40** or more, together with M of at least **0.35**, skips the sale. After 11:30, a value of **0.15** or more is enough for the early exit, provided M is also at least **1.00**.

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

Forty percent of the walking was in one direction. With M also large, this morning is skipped. The arithmetic is in the next section.

The path starts at the 09:15 close, so an overnight gap is not inside ER. A gap that then chops can have a low ER even when the index is already far from yesterday’s close. That is what M is for.

---

## 8. Move versus a normal day

This asks whether the move from yesterday’s close is large, regardless of how choppy the path since 09:15 has been. A high ER on a 20-point drift does not threaten a wing. M is the size check.

For each of the last **5 completed sessions**, take that session’s own high and low from the 1-minute spot file, and divide by the prior session’s 15:15 close. Today is left out, because the day is not finished. R5 is the average of those five ratios. If fewer than three ratios are available, R5 is left empty. An empty M does not skip the entry, and it does not count toward the early-exit streak.

```text
R5 = average of (high − low) / prior 15:15 close    over the last 5 completed sessions
M  = |P_t − C_yday| / (C_yday × R5)
```

`C_yday` is the previous session’s 15:15 close. `P_t` is the spot close at the minute being scored. M is that move in units of a normal full-day range. M of 0.35 means about a third of a normal day is already done. M of 0.50 is half a normal day. M of 1.00 means a full normal range is already used.

**9 March 2026.** Yesterday’s 15:15 close was 24,428. The 09:45 spot was 23,717, a move of −711 points, or −2.91%. The five prior session ranges were 1.25%, 1.53%, 1.19%, 1.33%, and 1.10% of spot, so R5 was 1.28%.

```text
M = 711 / (24,428 × 0.0128) = 2.27
```

More than two normal days were already done by 09:45, and ER was 0.40. This book skips that morning because both entry cutoffs are cleared.

**6 June 2024.** The move from the prior close was about 100 points and M was 0.14. Together with ER of 0.08, the entry skip does not fire.

### When a day is skipped

At the chosen entry’s decision minute:

1. If ER is at least **0.40** and M is at least **0.35**, the day is skipped. Both have to clear their cutoff. The recorded reason is `trend_skip`.
2. If either number is missing, the day is kept.

`TREND_M_SKIP` is `None`, so a large M with a low ER is still sold. The early exit in the next section is what can leave later if that move grows into a full normal day and the path from 09:15 is at least mildly one-way.

In this run, 1,140 session days were seen. **49** were skipped because ER and M both cleared 0.40 and 0.35. **234** had no qualifying minute. **857** were sold.

---

## 9. Early exit

After the fill, ER and M are recomputed at each later spot minute, with the same formulas. The clock for this check starts at **11:30**. A minute before 11:30 is ignored.

The trade leaves when one minute, at or after 11:30, has both:

- ER at least **0.15**
- M at least **1.00**

The signal is that minute. The fill is the next minute’s option close, with the same 0.5% slippage. The recorded reason is `trend_exit`. A minute that is missing ER, missing M, or missing a finite option close does not count, and it resets the one-minute streak. With `EXIT_TREND_CONFIRM` equal to 1, a single good minute is enough.

The hard stop is still checked every minute, open first and then close: below −0.6 before 10:00, and below −0.8 from 10:00. If both exits would book on the same minute, the hard stop is the one that is kept. The early exit is kept only when its fill is strictly earlier than the hard-stop minute.

M of 1.00 means the distance from yesterday’s close is already a whole normal session range. ER of 0.15 means at least 15% of the walking since 09:15 survived as a net move. Together, from 11:30, the book leaves when the day is already a full-size move and the path has some direction in it. A choppy morning can still be a full-size move if the overnight gap, or the drift since yesterday’s close, is large. That size is in M. The path since 09:15 is in ER.

In this run, **61** of the 857 sales left on this rule. **233** left on the hard stop. **563** were marked at 15:15.

---

## 10. Results

### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero. The full sample, without restarting each January, reaches the same **−6.21%**, inside 2024.

Trade rate is trades sold divided by session days in that year. A session day counts whether the book sold, found no entry, or skipped on the trend rule.

Profit in the year rows is that year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹2,10,030. The five rounded year profits add to ₹2,10,029, which is ₹1 under that exact total. The return column is also rounded, so the five year returns add to +93.34 against the exact total of +93.35.

| Year | Session days | Trades | Trade rate | Return | Profit | Win rate | Hard stops | Trend exits | Held to 15:15 | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 247 | 189 | 76.5% | +12.50 | ₹28,135 | 62.4% | 43 | 19 | 127 | −6.02 |
| 2023 | 245 | 171 | 69.8% | +13.04 | ₹29,346 | 63.7% | 34 | 16 | 121 | −4.40 |
| 2024 | 245 | 211 | 86.1% | +25.48 | ₹57,325 | 62.6% | 73 | 7 | 131 | −6.21 |
| 2025 | 246 | 181 | 73.6% | +25.59 | ₹57,579 | 63.0% | 54 | 14 | 113 | −5.27 |
| 2026 | 157 | 105 | 66.9% | +16.73 | ₹37,644 | 64.8% | 29 | 5 | 71 | −4.90 |
| **All** | **1,140** | **857** | **75.2%** | **+93.35** | **₹2,10,030** | **63.1%** | **233** | **61** | **563** | |

2026 is partial: the last traded week starts Monday 17 August 2026. About **66%** of trades were held to 15:15, **27%** left on the hard stop, and **7%** left on the early trend exit.

### 2026 by month

Max drawdown here is the deepest fall inside that month’s own trades. It restarts at zero on the first trade of the month. Month profits are rounded to the nearest rupee. They add to ₹37,645 against the year’s ₹37,644.

| Month | Session days | Trades | Trade rate | Return | Profit | Win rate | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| January | 20 | 10 | 50.0% | −0.22 | −₹489 | 50.0% | −1.70 |
| February | 20 | 12 | 60.0% | +6.58 | ₹14,811 | 75.0% | −0.96 |
| March | 19 | 6 | 31.6% | +0.56 | ₹1,251 | 50.0% | −1.55 |
| April | 20 | 18 | 90.0% | −2.23 | −₹5,013 | 55.6% | −2.72 |
| May | 19 | 15 | 78.9% | +2.03 | ₹4,572 | 60.0% | −1.12 |
| June | 21 | 14 | 66.7% | +2.08 | ₹4,683 | 64.3% | −1.81 |
| July | 23 | 15 | 65.2% | +5.97 | ₹13,432 | 86.7% | −0.95 |
| August | 15 | 15 | 100% | +1.95 | ₹4,398 | 66.7% | −1.78 |

### By wing

Share is that wing’s fraction of the 857 sales. Max drawdown restarts at zero on the first trade of that wing, across the whole sample. Wing profits are each slice’s return times ₹2,25,000, rounded to the nearest rupee. They add to the book total of ₹2,10,030.

Wing 0 is the at-the-money straddle. It is a quarter of the sales. It is also the slice with the deepest drawdown.

| Wing | Trades | Share | Return | Profit | Win rate | Max drawdown |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 215 | 25.1% | +18.81 | ₹42,327 | 55.8% | −13.25 |
| 1 | 147 | 17.2% | +13.94 | ₹31,368 | 57.1% | −7.40 |
| 2 | 129 | 15.1% | +15.61 | ₹35,117 | 65.9% | −3.75 |
| 3 | 115 | 13.4% | +16.67 | ₹37,513 | 66.1% | −4.92 |
| 4 | 87 | 10.2% | −0.93 | −₹2,103 | 62.1% | −4.65 |
| 5 | 70 | 8.2% | +14.64 | ₹32,947 | 72.9% | −2.01 |
| 6 | 28 | 3.3% | +8.79 | ₹19,785 | 78.6% | −2.48 |
| 7 | 24 | 2.8% | +3.43 | ₹7,725 | 79.2% | −1.16 |
| 8 | 16 | 1.9% | +0.45 | ₹1,023 | 62.5% | −1.89 |
| 9 | 9 | 1.1% | +0.01 | ₹32 | 66.7% | −0.84 |
| 10 | 17 | 2.0% | +1.91 | ₹4,295 | 82.4% | −1.27 |

### Weekday by year

Share is that weekday’s fraction of the sales in that year. Max drawdown restarts at zero on the first trade of that weekday in that year, so it is not the year’s drawdown. A weekday can fall further than the year when the other days are what pull the year back up.

| Year | Weekday | Trades | Share | Return | Profit | Win rate | Max drawdown |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 | Monday | 35 | 18.5% | −1.96 | −₹4,414 | 60.0% | −5.73 |
| 2022 | Tuesday | 37 | 19.6% | +0.00 | ₹9 | 56.8% | −3.72 |
| 2022 | Wednesday | 38 | 20.1% | +4.71 | ₹10,606 | 65.8% | −2.61 |
| 2022 | Thursday | 46 | 24.3% | +9.88 | ₹22,221 | 69.6% | −1.98 |
| 2022 | Friday | 33 | 17.5% | −0.13 | −₹286 | 57.6% | −2.94 |
| 2023 | Monday | 32 | 18.7% | +3.39 | ₹7,630 | 59.4% | −1.62 |
| 2023 | Tuesday | 36 | 21.1% | +8.20 | ₹18,439 | 80.6% | −0.83 |
| 2023 | Wednesday | 40 | 23.4% | −4.35 | −₹9,777 | 50.0% | −5.20 |
| 2023 | Thursday | 38 | 22.2% | +8.41 | ₹18,928 | 73.7% | −2.42 |
| 2023 | Friday | 25 | 14.6% | −2.61 | −₹5,874 | 52.0% | −3.68 |
| 2024 | Monday | 39 | 18.5% | +6.44 | ₹14,488 | 66.7% | −1.95 |
| 2024 | Tuesday | 49 | 23.2% | +10.62 | ₹23,900 | 69.4% | −3.77 |
| 2024 | Wednesday | 41 | 19.4% | +1.79 | ₹4,030 | 58.5% | −3.20 |
| 2024 | Thursday | 45 | 21.3% | +8.01 | ₹18,020 | 64.4% | −3.91 |
| 2024 | Friday | 37 | 17.5% | −1.38 | −₹3,112 | 51.4% | −5.95 |
| 2025 | Monday | 38 | 21.0% | +4.08 | ₹9,173 | 60.5% | −2.34 |
| 2025 | Tuesday | 44 | 24.3% | +6.63 | ₹14,920 | 63.6% | −3.70 |
| 2025 | Wednesday | 29 | 16.0% | +6.91 | ₹15,540 | 65.5% | −1.70 |
| 2025 | Thursday | 37 | 20.4% | +8.67 | ₹19,512 | 70.3% | −2.28 |
| 2025 | Friday | 33 | 18.2% | −0.70 | −₹1,566 | 54.5% | −6.05 |
| 2026 | Monday | 22 | 21.0% | +2.90 | ₹6,525 | 54.5% | −3.66 |
| 2026 | Tuesday | 28 | 26.7% | +13.58 | ₹30,549 | 78.6% | −1.69 |
| 2026 | Wednesday | 22 | 21.0% | −0.23 | −₹516 | 59.1% | −1.93 |
| 2026 | Thursday | 18 | 17.1% | −1.78 | −₹3,995 | 61.1% | −3.00 |
| 2026 | Friday | 15 | 14.3% | +2.26 | ₹5,080 | 66.7% | −1.66 |
