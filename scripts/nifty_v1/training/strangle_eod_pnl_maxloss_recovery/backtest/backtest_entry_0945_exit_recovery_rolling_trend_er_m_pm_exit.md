# Short strangle backtest: morning entry, recovery exit, trend skip, afternoon trend exit

This note describes `backtest_entry_0945_exit_recovery_rolling_trend_er_m_pm_exit`.

It is the morning-trend book in `backtest_entry_0945_exit_recovery_rolling_trend_er_m`, plus one extra leave. From 13:00 the same path-efficiency and move formulae can close the trade before the recovery model or the hard stop. The earlier of the three is kept. The original notebook is unchanged.

The strategy sells one Nifty strangle per day. A morning model chooses the wing. Before the sale, two spot measures can skip the day. A second model watches the position through the afternoon and can close it early. From 13:00, path efficiency and the move can close it as well. A hard loss limit can close it too. If none of those fires, the position is marked at 15:15.

Results below are the current run: 2022 through the week of 17 August 2026. The total is **+93.35% of capital**, or **₹2,10,045**, across **686 trades**. Returns are added trade by trade. They are not compounded. The same trades without this afternoon exit were **+90.04%**, and **+16.14%** in 2026.

---

## 1. The two models

Both models answer the same question about a short strangle:

> If this wing is held to the 15:15 close, is the capital return above **+0.2%**?

The answer is a probability. A value of 0.70 means the model assigns a 70% chance that holding to the close beats +0.2% of capital.

They look at different moments, and the backtest uses them for different decisions.

| | Entry model | Recovery model |
|---|---|---|
| Name | `strangle_eod_binary_lean_0945_1015_15m_rolling` | `strangle_eod_binary_lean_1000_1400_recovery_rolling` |
| Question in the backtest | Which wing is worth selling this morning? | Is the wing we already sold still likely to finish the day well? |
| When it looks | 09:45–10:15, one-minute bars | 10:15–14:45, two-minute bars |
| What is fixed | Each row is one candidate wing | The put strike, call strike, and expiry are frozen at the morning entry |
| Decision | Enter if probability is at least **0.50**, unless a morning trend rule skips the day | Exit if probability stays below **0.20** for two bars in a row. A separate afternoon check, in section 9, can leave earlier. It does not use this model |

A short strangle sells one put and one call of the same expiry. The seller keeps the premium if the index stays between the two strikes. The seller loses if the index moves far enough that one option becomes expensive.

```mermaid
flowchart LR
  subgraph morning [Morning]
    W[Candidate wings at 09:45 to 10:15]
    E[Entry model]
    W --> E
    E --> P[Pick the highest probability at or above 0.50]
  end
  subgraph afternoon [Rest of the day]
    P --> R[Recovery model on that same wing]
    P --> T[From 13:00: path efficiency and move]
    P --> S[Hard loss check every minute]
    R --> X[Earliest close, or hold to 15:15]
    T --> X
    S --> X
  end
```

The sale still has to pass the path-efficiency and move checks in sections 7 and 8. A qualifying wing is not sold when those checks skip the morning.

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

Every wing from 0 to 10 is scored. Only the nearest expiry is used. The backtest sells the qualifying wing with the highest entry probability, and it sells that wing only once that day.

---

## 3. What a training row looks like

The label is the same idea for both models. `eod_return_pct` is the capital return of holding that wing from the entry price to the 15:15 price, after the same slippage used in the backtest. The label is **1** when that return is above **+0.2**, and **0** otherwise.

The tables below are real rows. They are illustrations of the inputs, not trades from the backtest. Only a few features are shown. Each model actually sees about 60 features.

### Entry model — 15 May 2024, 09:45

Spot was 22,295.55. India VIX was 19.89. The nearest expiry was 16 May, about 1.2 days away. Overnight, the spot was up 0.33% from the previous 15:15 and VIX was down 0.28 points. Those two overnight numbers are the same for every wing. The wing changes the strikes, the premium, and how close the options are to the spot.

| Wing | Put | Call | Premium / spot | Abs. delta | Call gamma | 7-day wing win rate | Hold-to-15:15 return | Label |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22,300 | 22,300 | 0.79% | 1.00 | 0.0019 | 71% | +0.38% | 1 |
| 1 | 22,250 | 22,350 | 0.59% | 0.82 | 0.0019 | 71% | +0.40% | 1 |
| 3 | 22,150 | 22,450 | 0.30% | 0.50 | 0.0015 | 71% | +0.37% | 1 |
| 5 | 22,050 | 22,550 | 0.14% | 0.27 | 0.0009 | 71% | +0.29% | 1 |

On this morning every wing shown finished above +0.2%, so every label is 1. The next morning is a useful contrast. On **16 May 2024**, expiry day, spot 22,244.6 and VIX 20.37:

| Wing | Put | Call | Premium / spot | Abs. delta | Hold-to-15:15 return | Label |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 22,250 | 22,250 | 0.60% | 1.00 | −0.70% | 0 |
| 1 | 22,200 | 22,300 | 0.41% | 0.76 | −0.46% | 0 |
| 3 | 22,100 | 22,400 | 0.17% | 0.38 | +0.89% | 1 |
| 5 | 22,000 | 22,500 | 0.06% | 0.16 | +0.38% | 1 |

The wider wings cleared +0.2%. The tight wings did not. The entry model scores each of these rows on its own and the backtest keeps the best qualifying one.

### Recovery model — same wing, later in the day

Take wing 3 from 15 May, entered at 09:45 (put 22,150, call 22,450). The recovery file keeps those strikes fixed and adds a new row every two minutes. The hold-to-15:15 result does not change from bar to bar. It stays **+0.37%**, so the label stays **1**. What changes is the live state of that position.

| Bar | Spot now | Spot at 09:45 | VIX | Premium / spot | Premium vs 09:45 | Spot vs 09:45 | Abs. delta | Label |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 10:15 | 22,174 | 22,296 | 20.51 | 0.48% | +0.19 pts | −0.54% | 0.56 | 1 |
| 12:15 | 22,203 | 22,296 | 20.30 | 0.33% | +0.03 pts | −0.41% | 0.51 | 1 |

At 10:15 the short strangle was marked worse than at entry: the premium had risen. By 12:15 most of that mark had faded. The model’s job at each bar is to say whether the day is still likely to finish above +0.2% if the position is kept to 15:15.

---

## 4. Features the models rely on

Importance is how often a feature sits near the top of the weekly LightGBM models, measured by split gain. There are 268 weekly models for each task, from July 2021 through August 2026.

The arrow is a separate check. On five out-of-time weeks (June 2022, June 2023, June 2024, June 2025, March 2026) each feature was split into a low range and a high range. The arrow is the average change in predicted probability from the low range to the high range.

- **Raises** means a high value typically lifts the chance that the day finishes above +0.2%.
- **Lowers** means a high value typically reduces that chance.
- **Mixed** means the model uses the feature, but a high value does not point one way across those weeks.

Trees can still split a mixed feature in local ways. The arrow is the typical tilt, not a forced rule.

### Entry model

| Feature | Plain meaning | Share of gain | In the top 5 | Typical effect of a high value |
|---|---|---:|---:|---|
| `abs_delta_sum` | How close the two strikes are to the spot. Near 1 is at the money. Near 0 is far away. | 12.5% | 205 of 268 weeks | Raises, about +0.13 |
| `vix_close` | India VIX | 9.0% | 204 | Mixed |
| `ce_Gamma` | Call gamma, how fast the call delta is changing | 7.1% | 131 | Raises, about +0.24 |
| `pair_credit_pct_spot` | Premium collected, as a fraction of the spot | 6.3% | 115 | Raises, about +0.07 |
| `d_vix_prior_eod` | VIX now, minus VIX at yesterday 15:15 | 5.4% | 93 | Raises, about +0.10 |
| `pe_Gamma` | Put gamma | 5.8% | 89 | Raises, about +0.30 |
| `ce_IV` | Implied volatility of the call | 5.4% | 82 | Raises, about +0.20 |
| `day_of_week` | Monday = 0 … Friday = 4 | 4.4% | 63 | Lowers, about −0.26 |
| `pair_iv_mean` | Average implied volatility of the put and the call | 4.4% | 57 | Raises, about +0.16 |
| `wing_winrate_7d` | How often this wing distance beat the label over the prior 7 sessions | 4.2% | 41 | Lowers, about −0.16 |
| `d_spot_pct_prior_eod` | Spot move from yesterday 15:15 to now | 3.5% | 37 | Lowers, about −0.08 |
| `tte_days` | Calendar days left to expiry | 2.8% | 9 | Lowers, about −0.15 |

Read as a group: the entry model leans toward strikes that are still close to the spot, richer premium, higher call volatility, and higher gamma, and toward expiries that are only a few days away.

### Partial dependence, entry model

A partial-dependence curve changes one feature and leaves every other feature on the row as it was, then averages the model's probability. The curves below are the average of five Monday models: 6 June 2022, 5 June 2023, 3 June 2024, 2 June 2025, and 2 March 2026. Each curve uses 2,000 morning rows from that week. The move is smaller than the high-versus-low arrow in the table, because that arrow lets gamma, premium, and delta travel together. Here only one of them moves.

**How close the strikes are.** Probability stays near 29% while absolute delta is 0.25 to 0.41, which is a wide wing. It steps up to about 34% once absolute delta reaches 0.58, and it stays there through a straddle at 0.94. The model wants the wing in from the far strikes. It does not pay extra for being exactly at the money.

| Absolute delta | 0.25 | 0.41 | 0.58 | 0.79 | 0.94 |
|---|---:|---:|---:|---:|---:|
| Probability | 28.9% | 28.8% | 33.7% | 34.1% | 34.1% |

**Premium collected.** Under about 0.6% of spot the score is near 31%. Around 1% of spot it is 33%, and a fatter premium, up to 2% of spot, does not lift it further. The model wants a real credit. It does not keep raising the score as the credit gets very large.

| Premium / spot | 0.22% | 0.55% | 1.02% | 1.55% | 2.05% |
|---|---:|---:|---:|---:|---:|
| Probability | 30.9% | 31.2% | 33.2% | 33.2% | 33.2% |

**Gamma.** Call gamma and put gamma both climb steadily. A low put gamma, about 0.00036, scores 30%. A high put gamma, about 0.00108, scores 34%. Call gamma covers the same four points, from 30% to 34%. Higher gamma is the same business fact as a strike that can still feel the spot: the option is sensitive, and the model treats that as a better chance of clearing +0.2% by the close.

**Call implied volatility.** From 14% to 19% the score rises from 30% to 32%. From 19% to 32% it only reaches 33%. Most of the lift is leaving a very low call volatility. A very high call volatility adds little more.

**Days to expiry.** With 0.2 to 2.6 days left the score is about 36%. From about 6 days left through 11 days it sits at 31%. The extra confidence is the last few days before expiry, when there is less time for the index to travel through a wing. Once a week or more remains, more time does not change the score.

Weekday, the 7-day wing win rate, and the overnight spot move are used in the trees, and on these five weeks moving any one of them alone changes the score by less than a point. Their arrow in the table above comes from the other features that usually travel with them.

### Recovery model

| Feature | Plain meaning | Share of gain | In the top 5 | Typical effect of a high value |
|---|---|---:|---:|---|
| `entry_spot` | Nifty level at the morning entry | 9.1% | 196 of 268 weeks | Raises, about +0.15 |
| `day_of_week` | Monday = 0 … Friday = 4 | 7.6% | 114 | Mixed |
| `vix_close` | India VIX at the current bar | 6.0% | 106 | Lowers, about −0.18 |
| `tte_days` | Days left to expiry | 5.8% | 100 | Raises slightly, about +0.05 |
| `d_pair_credit_pct_0916` | Premium/spot now, minus the 09:16 value | 5.2% | 47 | Lowers, about −0.11 |
| `wing_winrate_7d` | Recent hit rate of this wing distance | 5.1% | 55 | Raises slightly, about +0.04 |
| `d_vix_prior_eod` | VIX now, minus yesterday 15:15 | 4.8% | 61 | Mixed |
| `d_pair_credit_pct_prior_eod` | Premium/spot now, minus yesterday 15:15 | 4.8% | 50 | Lowers, about −0.22 |
| `abs_delta_sum` | How close the frozen strikes now sit to the spot | 4.7% | 65 | Raises, about +0.09 |
| `Spot_Close` | Nifty level at the current bar | 4.4% | 51 | Raises, about +0.12 |
| `pe_Gamma` | Put gamma of the frozen put | 4.4% | 41 | Raises, about +0.29 |
| `d_spot_pct_prior_eod` | Spot move from yesterday 15:15 | 4.2% | 41 | Lowers slightly, about −0.06 |

The cleanest recovery signal is the premium versus yesterday's close. A richer mark lowers the chance that holding to 15:15 still clears +0.2%. The rise since 09:16 points the same way, by a smaller amount. The spot-level features (`entry_spot`, `Spot_Close`) are used often because the market level differs across years. They are context for the trees, not a statement that a higher index is a reason to hold.

### Partial dependence, recovery model

Same five weeks and the same method as the entry curves. The background rows are the afternoon bars of those weeks. The level of the probability is lower here, near 19%, because these rows are positions already on, scored through the day.

**Premium versus yesterday's close.** While the strangle is still cheaper than yesterday, by about 0.3% to 0.5% of spot, the score stays near 20%. As the mark comes back to yesterday's premium the score falls to 18%. Once the strangle is richer than yesterday it settles near 17%. The model is reading a mark that has gone against the short: the option the seller has to buy back has become more expensive than last night.

| Change in premium / spot | −0.48% | −0.34% | −0.04% | +0.09% | +0.39% |
|---|---:|---:|---:|---:|---:|
| Probability | 20.0% | 20.3% | 18.2% | 17.1% | 16.8% |

**Premium versus 09:16.** A premium that is 0.13% of spot below the 09:16 mark scores 19.5%. One that is 0.49% of spot above it scores 18.5%. Same direction as the yesterday comparison, about one point instead of three. The open-to-now move matters, and the overnight move matters more.

**Put gamma of the frozen put.** The score is about 18% across most of the range. It rises to 21% only at the high end, put gamma near 0.00094. A put that has become very sensitive is treated as a slightly better chance that the day still finishes above +0.2%, holding the premium mark fixed.

**How close the frozen strikes now sit.** A far position, absolute delta 0.38 to 0.49, scores about 18%. The score peaks at 20% around 0.65, then eases back to 19% as the strikes approach the spot. The afternoon model likes the short strikes moderately close. It does not like them pinned at the money, and it does not like them so far away that the remaining premium is thin.

| Absolute delta | 0.38 | 0.49 | 0.65 | 0.84 | 0.97 |
|---|---:|---:|---:|---:|---:|
| Probability | 18.2% | 17.9% | 20.1% | 19.6% | 19.4% |

**Weekday.** Tuesday is the high point, at 22.6%. Friday is the low point, at 18.3%. Monday is 19.4%. The curve is not a smooth decline from Monday to Friday. The model is more willing to keep the position on a Tuesday morning's book than on a Friday's.

India VIX, moved on its own, changes the score by less than a point across 16 to 20. The trees still split on VIX, because VIX usually arrives together with the premium and the greeks.

---

## 5. Training and out-of-time timeline

Each week gets its own model. The model for a week is fit only on history that ends the Friday before that Monday, then applied only to that week.

```mermaid
flowchart TB
  H1[Entry history: previous 6 months] --> F1[Fit on 70% of those days]
  H1 --> V1[Validation on the other 30% of days]
  F1 --> M1[Entry model for week W]
  H2[Recovery history: previous 3 months] --> F2[Fit on 70% of those days]
  H2 --> V2[Validation on the other 30% of days]
  F2 --> M2[Recovery model for week W]
  M1 --> W[Week W only, Monday to Friday]
  M2 --> W
  W --> N[Next Monday gets a new pair of models]
```

| | Entry model | Recovery model |
|---|---|---|
| First out-of-time week | Monday 5 July 2021 | Monday 5 July 2021 |
| Last out-of-time week | Monday 17 August 2026 | Monday 17 August 2026 |
| Weekly models | 268 | 268 |
| History in each model | 6 months, ending the Friday before the week | 3 months, ending the Friday before the week |
| Fit / validation | 70% / 30% of trading days, chosen at random | Same |
| Rows kept | Nearest expiry, 09:45–10:15 | Nearest expiry, strikes frozen, 10:15–14:45 |
| Saved model | `lgbm_binary_pos.pkl` for that Monday | `lgbm_binary_pos.pkl` for that Monday |

The validation slice is used while training to study thresholds. This backtest does not use those weekly thresholds. It uses the fixed 0.50 and 0.20 settings in the next section.

The published result starts in **2022**. Out-of-time weeks exist for the second half of 2021, and they are not included in this run. 2026 runs through the week of 17 August, so that year is a partial year.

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

```mermaid
flowchart TD
  A[09:46 to 10:16] --> B{Any wing at or above 0.50?}
  B -->|No| Z[No trade]
  B -->|Yes| C[Highest-probability wing at the first qualifying minute]
  C --> M{M at least 0.75?}
  M -->|Yes| S1[Skip the day]
  M -->|No| E{ER at least 0.40 and M at least 0.50?}
  E -->|Yes| S2[Skip the day]
  E -->|No| D[Sell that wing]
  D --> H[Every minute: open, then close]
  H --> HS{Return through the stop?}
  HS -->|Yes| X1[Hard-stop exit]
  D --> R[From 10:45: recovery probability]
  R --> RX{Below 0.20 for 2 bars?}
  RX -->|Yes| X2[Model exit]
  D --> A[From 13:00: ER and M each minute]
  A --> AX{ER at least 0.10 and M at least 1.00 for 3 minutes?}
  AX -->|Yes| X3[Afternoon exit at the next close]
  X1 --> K[Keep the earlier exit. Same minute: hard stop]
  X2 --> K
  X3 --> K
  HS -->|No| W[Keep watching]
  RX -->|No| W
  AX -->|No| W
  W --> L[15:15 mark if nothing else fired]
```

The hard stop, the recovery model, and the afternoon exit run independently. The earlier timestamp is kept. When two of them land on the same minute, the hard stop wins. There is at most one position a day.

### Parameters

| Parameter | Value | What it does |
|---|---|---|
| `ENTRY_PROB_THR` | 0.50 | Sell a wing only if the entry probability is at least 0.50 |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16 | Minutes at which a fill is allowed |
| `PRICE_LAG_MIN` | 1 minute | The 09:45 bar is the decision. The fill uses 09:46 option prices |
| Wing choice | Highest probability | Among wings at or above 0.50, sell the highest. The first such minute of the day wins |
| `TREND_ER_MIN` | 0.40 | With `TREND_M_MIN`, skips a one-way morning that is already large |
| `TREND_M_MIN` | 0.50 | Both ER and M must clear their cutoffs for this skip |
| `TREND_M_SKIP` | 0.75 | Skips when M alone is at least 0.75. Set to `None` to turn this skip off |
| `EXIT_PROB_THR` | 0.20 | Recovery exit level. Fixed every week |
| `EXIT_CONFIRM_BARS` | 2 | Probability must stay below 0.20 for two bars in a row |
| `RECOVERY_INTERVAL_MIN` | 2 | One bar is two minutes, so two bars are four minutes |
| `MONITOR_START_T` / `END` | 10:45–14:45 | Recovery exits are considered only in this window. The 14:45 bar itself does not exit |
| `EXIT_TREND_START_T` | 13:00 | Afternoon path-efficiency and move checks start here |
| `EXIT_TREND_ER_MIN` | 0.10 | Path efficiency must be at least this. Set to `None` to turn the afternoon exit off |
| `EXIT_TREND_M_MIN` | 1.00 | Move versus a normal day must be at least this, on the same minutes as the path-efficiency check |
| `EXIT_TREND_CONFIRM` | 3 minutes | Both cutoffs must hold for 3 minutes in a row. The fill is the next minute's close |
| `STOP_LOSS_BEFORE` | −0.7 | Hard loss limit before 10:00, in capital-return points |
| `STOP_LOSS_AFTER` | −0.8 | Hard loss limit from 10:00 through 15:15 |
| `HARD_STOP_SWITCH_T` | 10:00 | Clock where the limit changes |
| Hard-stop prices | Open, then close | Each minute checks the option open first, then the close |
| `RUN_YEARS` | 2022–2026 | Years included in this result |

Entry, the recovery exit, and the 15:15 mark use the option close. The hard stop is the only place that also looks at the option open.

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

The morning skip scores ER once, at the entry decision. The afternoon exit in section 9 scores the same formula again at every minute from 13:00, with that minute as `P_t`.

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

The afternoon exit uses this same M, recomputed at each minute from 13:00. `P_t` is that minute's close. R5 and yesterday's close stay fixed for the day.

In this run, 1,140 session days were seen. **151** were skipped because M was at least 0.75. **11** more were skipped because ER and M both cleared 0.40 and 0.50 while M stayed below 0.75. **292** had no wing at or above 0.50. **686** were sold. The afternoon exit does not change which days are sold. It only changes how some of those 686 leave.

---

## 9. Leaving early on path efficiency and move

After the sale, ER and M are scored again every minute from **13:00** through 15:14. The formulae are the ones in sections 7 and 8. `P_t` is the spot close of the minute being scored, not the morning decision.

The trade leaves when both of these hold for **3 minutes in a row**:

- ER is at least **0.10**
- M is at least **1.00**

A missing minute, or a minute that misses either cutoff, resets the count. The third qualifying minute is the signal. The fill is that minute plus one, using the option close, with the same 0.5% slippage. If the next minute has no option close, that signal does not count.

This check runs beside the recovery model and the hard stop. The earliest fill is kept. If the afternoon signal and the hard stop land on the same minute, the hard stop is the fill. Set `EXIT_TREND_ER_MIN` or `EXIT_TREND_M_MIN` to `None` to turn the check off.

The cutoffs were chosen on 2022 through the week of 17 August 2026, on top of the fixed morning book: entry 0.50, recovery exit 0.20 for 2 bars, morning ER 0.40 with M 0.50, move skip 0.75, and the stop at −0.7 before 10:00 and −0.8 after. The grid was ER 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, and 0.50; M 0.50, 0.75, 1.00, 1.25, 1.50, and 2.00; confirmation of 1, 2, 3, or 5 minutes; and start times 10:00, 10:45, 11:00, 11:30, 12:00, 13:00, and 14:00. The score was total return plus the 2026 return, keeping the worst yearly drawdown at or above −9%. The row above is the top of that score. It is also the top row when the same grid is ranked on 2022–2024 only and then read on 2025 and 2026.

Nearby rows, still ER 0.10 and M 1.00 from 13:00, with 1, 2, or 5 confirming minutes, finish between +92.27 and +93.09, and each of them keeps 2026 above +17.80. The 11:30 rule used on the hard-stop book (ER 0.15, M 1.00, one minute) does not transfer here: on this book it finishes at +89.80.

In this run the afternoon exit is the fill on **28** of the 686 sales: 8 in 2022, 3 in 2023, 5 in 2024, 11 in 2025, and 1 in 2026.

---

## 10. Results

### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero. The full-sample path, one curve from the first trade, falls **−6.00%** from its peak.

Trade rate is trades sold divided by session days in that year. A session day counts whether the book sold, found no entry, or skipped on either trend rule. The afternoon exit does not change the trade rate, because the same 686 mornings are sold.

Profit in the year rows is that year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹2,10,045.

| Year | Session days | Trades | Trade rate | Return | Profit | Win rate | Recovery exits | Afternoon exits | Hard stops | Held to 15:15 | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2022 | 247 | 137 | 55.5% | +18.35 | ₹41,299 | 56.9% | 24 | 8 | 24 | 81 | −3.66 |
| 2023 | 245 | 133 | 54.3% | +12.79 | ₹28,783 | 54.9% | 30 | 3 | 20 | 80 | −3.52 |
| 2024 | 245 | 182 | 74.3% | +22.72 | ₹51,120 | 57.1% | 27 | 5 | 49 | 101 | −5.38 |
| 2025 | 246 | 158 | 64.2% | +21.61 | ₹48,630 | 57.6% | 20 | 11 | 44 | 83 | −5.82 |
| 2026 | 157 | 76 | 48.4% | +17.87 | ₹40,214 | 61.8% | 12 | 1 | 15 | 48 | −2.49 |
| **All** | **1,140** | **686** | **60.2%** | **+93.35** | **₹2,10,045** | **57.3%** | **113** | **28** | **152** | **393** | |

2026 is partial: the last traded week starts Monday 17 August 2026. The worst yearly drawdown is **−5.82%**, in 2025. About **57%** of trades were held to 15:15, **22%** left on the hard stop, **16%** left because the recovery probability stayed below 0.20, and **4%** left on the afternoon path-efficiency and move check.

2022, 2023, 2024, and 2026 are above the book without this exit (+16.92, +10.85, +21.85, and +16.14). 2025 is lower, +21.61 against +24.29 on that book. The worst yearly drawdown moves from −5.67 to −5.82.

### 2026 by month

Max drawdown here is the deepest fall inside that month’s own trades. It restarts at zero on the first trade of the month. July’s drawdown is zero because all nine trades were winners. The single 2026 afternoon exit is in January. February through August match the book without this exit.

| Month | Session days | Trades | Trade rate | Return | Profit | Win rate | Max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| January | 20 | 10 | 50.0% | +3.26 | ₹7,331 | 60.0% | −0.92 |
| February | 20 | 12 | 60.0% | +2.69 | ₹6,044 | 58.3% | −2.09 |
| March | 19 | 7 | 36.8% | +1.29 | ₹2,908 | 42.9% | −1.28 |
| April | 20 | 10 | 50.0% | −0.99 | −₹2,219 | 50.0% | −1.70 |
| May | 19 | 7 | 36.8% | +2.39 | ₹5,388 | 71.4% | −0.88 |
| June | 21 | 11 | 52.4% | +2.20 | ₹4,954 | 45.5% | −2.35 |
| July | 23 | 9 | 39.1% | +4.05 | ₹9,104 | 100% | 0.00 |
| August | 15 | 10 | 66.7% | +2.98 | ₹6,703 | 70.0% | −0.92 |

### By wing

Share is that wing’s fraction of the 686 sales. Max drawdown restarts at zero on the first trade of that wing, across the whole sample. Wing profits are each slice’s return times ₹2,25,000, rounded to the nearest rupee. They add to the book total of ₹2,10,045.

Wing 0 is the at-the-money straddle. It is a quarter of the sales and the largest return, and it also has the deepest slice drawdown.

| Wing | Trades | Share | Return | Profit | Win rate | Max drawdown |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 170 | 24.8% | +27.73 | ₹62,396 | 54.1% | −8.54 |
| 1 | 113 | 16.5% | +17.70 | ₹39,816 | 51.3% | −3.59 |
| 2 | 97 | 14.1% | +5.96 | ₹13,400 | 52.6% | −5.08 |
| 3 | 98 | 14.3% | +15.06 | ₹33,875 | 63.3% | −4.11 |
| 4 | 72 | 10.5% | +4.12 | ₹9,260 | 59.7% | −2.75 |
| 5 | 60 | 8.7% | +10.58 | ₹23,810 | 66.7% | −2.10 |
| 6 | 27 | 3.9% | +10.56 | ₹23,756 | 74.1% | −1.30 |
| 7 | 20 | 2.9% | +1.01 | ₹2,265 | 55.0% | −2.71 |
| 8 | 14 | 2.0% | +0.40 | ₹891 | 50.0% | −1.02 |
| 9 | 3 | 0.4% | −0.83 | −₹1,876 | 33.3% | −0.84 |
| 10 | 12 | 1.7% | +1.09 | ₹2,452 | 66.7% | −0.81 |

### Weekday by year

Share is that weekday’s fraction of the sales in that year. Max drawdown restarts at zero on the first trade of that weekday in that year, so it is not the year’s drawdown. A weekday can fall further than the year when the other days are what pull the year back up.

| Year | Weekday | Trades | Share | Return | Profit | Win rate | Max drawdown |
|---|---|---:|---:|---:|---:|---:|---:|
| 2022 | Monday | 20 | 14.6% | −1.12 | −₹2,530 | 45.0% | −2.26 |
| 2022 | Tuesday | 28 | 20.4% | +2.01 | ₹4,522 | 50.0% | −2.13 |
| 2022 | Wednesday | 31 | 22.6% | +5.43 | ₹12,211 | 54.8% | −1.49 |
| 2022 | Thursday | 39 | 28.5% | +10.20 | ₹22,961 | 66.7% | −1.97 |
| 2022 | Friday | 19 | 13.9% | +1.84 | ₹4,134 | 63.2% | −1.21 |
| 2023 | Monday | 21 | 15.8% | +2.76 | ₹6,203 | 52.4% | −1.62 |
| 2023 | Tuesday | 31 | 23.3% | +6.56 | ₹14,760 | 74.2% | −1.47 |
| 2023 | Wednesday | 32 | 24.1% | −2.24 | −₹5,048 | 40.6% | −4.69 |
| 2023 | Thursday | 37 | 27.8% | +6.73 | ₹15,136 | 56.8% | −4.22 |
| 2023 | Friday | 12 | 9.0% | −1.01 | −₹2,268 | 41.7% | −2.08 |
| 2024 | Monday | 26 | 14.3% | +3.71 | ₹8,346 | 61.5% | −2.02 |
| 2024 | Tuesday | 49 | 26.9% | +10.72 | ₹24,111 | 63.3% | −3.69 |
| 2024 | Wednesday | 36 | 19.8% | −3.06 | −₹6,877 | 50.0% | −3.59 |
| 2024 | Thursday | 43 | 23.6% | +9.44 | ₹21,245 | 55.8% | −3.22 |
| 2024 | Friday | 28 | 15.4% | +1.91 | ₹4,294 | 53.6% | −2.83 |
| 2025 | Monday | 31 | 19.6% | +5.45 | ₹12,268 | 64.5% | −1.70 |
| 2025 | Tuesday | 40 | 25.3% | +10.38 | ₹23,360 | 65.0% | −1.98 |
| 2025 | Wednesday | 25 | 15.8% | +5.96 | ₹13,416 | 60.0% | −2.18 |
| 2025 | Thursday | 35 | 22.2% | +4.49 | ₹10,103 | 57.1% | −1.99 |
| 2025 | Friday | 27 | 17.1% | −4.67 | −₹10,517 | 37.0% | −10.69 |
| 2026 | Monday | 17 | 22.4% | +1.51 | ₹3,393 | 47.1% | −3.26 |
| 2026 | Tuesday | 25 | 32.9% | +13.52 | ₹30,415 | 76.0% | −1.69 |
| 2026 | Wednesday | 10 | 13.2% | +1.86 | ₹4,194 | 60.0% | −0.89 |
| 2026 | Thursday | 15 | 19.7% | +0.02 | ₹39 | 60.0% | −1.75 |
| 2026 | Friday | 9 | 11.8% | +0.97 | ₹2,173 | 55.6% | −1.25 |
