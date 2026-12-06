# Short strangle backtest: morning entry, intraday recovery exit

This note describes `backtest_entry_0945_exit_recovery_rolling`.

The strategy sells one Nifty strangle per day. A morning model chooses the wing. A second model watches that same position through the afternoon and can close it early. A hard loss limit can close it as well. If neither fires, the position is marked at 15:15.

Results below are the current run: 2022 through the week of 17 August 2026. The total is **+80.31% of capital**, or **₹1,80,695**, across **848 trades**. Returns are added trade by trade. They are not compounded.

---



## 1. The two models

Both models answer the same question about a short strangle:

> If this wing is held to the 15:15 close, is the capital return above **+0.2%**?

The answer is a probability. A value of 0.70 means the model assigns a 70% chance that holding to the close beats +0.2% of capital.

They look at different moments, and the backtest uses them for different decisions.


|                          | Entry model                                      | Recovery model                                                          |
| ------------------------ | ------------------------------------------------ | ----------------------------------------------------------------------- |
| Name                     | `strangle_eod_binary_lean_0945_1015_15m_rolling` | `strangle_eod_binary_lean_1000_1400_recovery_rolling`                   |
| Question in the backtest | Which wing is worth selling this morning?        | Is the wing we already sold still likely to finish the day well?        |
| When it looks            | 09:45–10:15, one-minute bars                     | 10:15–14:45, two-minute bars                                            |
| What is fixed            | Each row is one candidate wing                   | The put strike, call strike, and expiry are frozen at the morning entry |
| Decision                 | Enter if probability is at least **0.50**        | Exit if probability stays below **0.20** for two bars in a row          |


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
    P --> S[Hard loss check every minute]
    R --> X[Close early, or hold to 15:15]
    S --> X
  end
```



---



## 2. What a wing is

At each minute the spot is rounded to the nearest listed strike. That strike is at the money. Wing **k** is a symmetric strangle **k strike steps** away from it.

Nifty strikes are usually 50 points apart, so:


| Wing | Put               | Call              | Meaning                                       |
| ---- | ----------------- | ----------------- | --------------------------------------------- |
| 0    | At the money      | At the money      | Both strikes on the spot. This is a straddle. |
| 1    | One step below    | One step above    | Nearest strangle                              |
| 3    | Three steps below | Three steps above | Wider, smaller premium                        |
| 10   | Ten steps below   | Ten steps above   | Widest wing kept in the data                  |


Every wing from 0 to 10 is scored. Only the nearest expiry is used. The backtest sells the qualifying wing with the highest entry probability, and it sells that wing only once that day.

---



## 3. What a training row looks like

The label is the same idea for both models. `eod_return_pct` is the capital return of holding that wing from the entry price to the 15:15 price, after the same slippage used in the backtest. The label is **1** when that return is above **+0.2**, and **0** otherwise.

The tables below are real rows. They are illustrations of the inputs, not trades from the backtest. Only a few features are shown. Each model actually sees about 60 features.

### Entry model — 15 May 2024, 09:45

Spot was 22,295.55. India VIX was 19.89. The nearest expiry was 16 May, about 1.2 days away. Overnight, the spot was up 0.33% from the previous 15:15 and VIX was down 0.28 points. Those two overnight numbers are the same for every wing. The wing changes the strikes, the premium, and how close the options are to the spot.


| Wing | Put    | Call   | Premium / spot | Abs. delta | Call gamma | 7-day wing win rate | Hold-to-15:15 return | Label |
| ---- | ------ | ------ | -------------- | ---------- | ---------- | ------------------- | -------------------- | ----- |
| 0    | 22,300 | 22,300 | 0.79%          | 1.00       | 0.0019     | 71%                 | +0.38%               | 1     |
| 1    | 22,250 | 22,350 | 0.59%          | 0.82       | 0.0019     | 71%                 | +0.40%               | 1     |
| 3    | 22,150 | 22,450 | 0.30%          | 0.50       | 0.0015     | 71%                 | +0.37%               | 1     |
| 5    | 22,050 | 22,550 | 0.14%          | 0.27       | 0.0009     | 71%                 | +0.29%               | 1     |


On this morning every wing shown finished above +0.2%, so every label is 1. The next morning is a useful contrast. On **16 May 2024**, expiry day, spot 22,244.6 and VIX 20.37:


| Wing | Put    | Call   | Premium / spot | Abs. delta | Hold-to-15:15 return | Label |
| ---- | ------ | ------ | -------------- | ---------- | -------------------- | ----- |
| 0    | 22,250 | 22,250 | 0.60%          | 1.00       | −0.70%               | 0     |
| 1    | 22,200 | 22,300 | 0.41%          | 0.76       | −0.46%               | 0     |
| 3    | 22,100 | 22,400 | 0.17%          | 0.38       | +0.89%               | 1     |
| 5    | 22,000 | 22,500 | 0.06%          | 0.16       | +0.38%               | 1     |


The wider wings cleared +0.2%. The tight wings did not. The entry model scores each of these rows on its own and the backtest keeps the best qualifying one.

### Recovery model — same wing, later in the day

Take wing 3 from 15 May, entered at 09:45 (put 22,150, call 22,450). The recovery file keeps those strikes fixed and adds a new row every two minutes. The hold-to-15:15 result does not change from bar to bar. It stays **+0.37%**, so the label stays **1**. What changes is the live state of that position.


| Bar   | Spot now | Spot at 09:45 | VIX   | Premium / spot | Premium vs 09:45 | Spot vs 09:45 | Abs. delta | Label |
| ----- | -------- | ------------- | ----- | -------------- | ---------------- | ------------- | ---------- | ----- |
| 10:15 | 22,174   | 22,296        | 20.51 | 0.48%          | +0.19 pts        | −0.54%        | 0.56       | 1     |
| 12:15 | 22,203   | 22,296        | 20.30 | 0.33%          | +0.03 pts        | −0.41%        | 0.51       | 1     |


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


| Feature                | Plain meaning                                                                          | Share of gain | In the top 5     | Typical effect of a high value |
| ---------------------- | -------------------------------------------------------------------------------------- | ------------- | ---------------- | ------------------------------ |
| `abs_delta_sum`        | How close the two strikes are to the spot. Near 1 is at the money. Near 0 is far away. | 12.5%         | 205 of 268 weeks | Raises, about +0.13            |
| `vix_close`            | India VIX                                                                              | 9.0%          | 204              | Mixed                          |
| `ce_Gamma`             | Call gamma, how fast the call delta is changing                                        | 7.1%          | 131              | Raises, about +0.24            |
| `pair_credit_pct_spot` | Premium collected, as a fraction of the spot                                           | 6.3%          | 115              | Raises, about +0.07            |
| `d_vix_prior_eod`      | VIX now, minus VIX at yesterday 15:15                                                  | 5.4%          | 93               | Raises, about +0.10            |
| `pe_Gamma`             | Put gamma                                                                              | 5.8%          | 89               | Raises, about +0.30            |
| `ce_IV`                | Implied volatility of the call                                                         | 5.4%          | 82               | Raises, about +0.20            |
| `day_of_week`          | Monday = 0 … Friday = 4                                                                | 4.4%          | 63               | Lowers, about −0.26            |
| `pair_iv_mean`         | Average implied volatility of the put and the call                                     | 4.4%          | 57               | Raises, about +0.16            |
| `wing_winrate_7d`      | How often this wing distance beat the label over the prior 7 sessions                  | 4.2%          | 41               | Lowers, about −0.16            |
| `d_spot_pct_prior_eod` | Spot move from yesterday 15:15 to now                                                  | 3.5%          | 37               | Lowers, about −0.08            |
| `tte_days`             | Calendar days left to expiry                                                           | 2.8%          | 9                | Lowers, about −0.15            |


Read as a group: the entry model leans toward strikes that are still close to the spot, richer premium, higher call volatility, and higher gamma. It is more confident earlier in the week and when less time remains to expiry. A spot that has already risen overnight slightly reduces the probability.

### Recovery model


| Feature                       | Plain meaning                                    | Share of gain | In the top 5     | Typical effect of a high value |
| ----------------------------- | ------------------------------------------------ | ------------- | ---------------- | ------------------------------ |
| `entry_spot`                  | Nifty level at the morning entry                 | 9.1%          | 196 of 268 weeks | Raises, about +0.15            |
| `day_of_week`                 | Monday = 0 … Friday = 4                          | 7.6%          | 114              | Mixed                          |
| `vix_close`                   | India VIX at the current bar                     | 6.0%          | 106              | Lowers, about −0.18            |
| `tte_days`                    | Days left to expiry                              | 5.8%          | 100              | Raises slightly, about +0.05   |
| `d_pair_credit_pct_0916`      | Premium/spot now, minus the 09:16 value          | 5.2%          | 47               | Lowers, about −0.11            |
| `wing_winrate_7d`             | Recent hit rate of this wing distance            | 5.1%          | 55               | Raises slightly, about +0.04   |
| `d_vix_prior_eod`             | VIX now, minus yesterday 15:15                   | 4.8%          | 61               | Mixed                          |
| `d_pair_credit_pct_prior_eod` | Premium/spot now, minus yesterday 15:15          | 4.8%          | 50               | Lowers, about −0.22            |
| `abs_delta_sum`               | How close the frozen strikes now sit to the spot | 4.7%          | 65               | Raises, about +0.09            |
| `Spot_Close`                  | Nifty level at the current bar                   | 4.4%          | 51               | Raises, about +0.12            |
| `pe_Gamma`                    | Put gamma of the frozen put                      | 4.4%          | 41               | Raises, about +0.29            |
| `d_spot_pct_prior_eod`        | Spot move from yesterday 15:15                   | 4.2%          | 41               | Lowers slightly, about −0.06   |


The cleanest recovery signal is the premium. If the strangle is more expensive than it was at 09:16, or more expensive than yesterday’s close, the model lowers the chance that holding to 15:15 still clears +0.2%. A higher VIX at the current bar does the same. The spot-level features (`entry_spot`, `Spot_Close`) are used often because the market level differs across years. They are context for the trees, not a statement that a higher index is a reason to hold.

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




|                        | Entry model                                 | Recovery model                              |
| ---------------------- | ------------------------------------------- | ------------------------------------------- |
| First out-of-time week | Monday 5 July 2021                          | Monday 5 July 2021                          |
| Last out-of-time week  | Monday 17 August 2026                       | Monday 17 August 2026                       |
| Weekly models          | 268                                         | 268                                         |
| History in each model  | 6 months, ending the Friday before the week | 3 months, ending the Friday before the week |
| Fit / validation       | 70% / 30% of trading days, chosen at random | Same                                        |
| Rows kept              | Nearest expiry, 09:45–10:15                 | Nearest expiry, strikes frozen, 10:15–14:45 |
| Saved model            | `lgbm_binary_pos.pkl` for that Monday       | `lgbm_binary_pos.pkl` for that Monday       |


The validation slice is used while training to study thresholds. This backtest does not use those weekly thresholds. It uses the fixed 0.50 and 0.20 settings in the next section.

The published result starts in **2022**. Out-of-time weeks exist for the second half of 2021, and they are not included in this run. 2026 runs through the week of 17 August, so that year is a partial year.

---



## 6. How the backtest trades

Capital base is **225,000**. One Nifty lot is **65**. A reported return of +1.00 is one percent of that capital base.

**Slippage of 0.5% is applied on every put trade and every call trade.** Selling the strangle receives 0.5% less than the quoted put price and 0.5% less than the quoted call price. Buying it back pays 0.5% more than the quoted put price and 0.5% more than the quoted call price. That charge is in the hard-stop exit, the recovery exit, and the 15:15 mark.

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



### Parameters


| Parameter                   | Value                                | What it does                                                                                                          |
| --------------------------- | ------------------------------------ | --------------------------------------------------------------------------------------------------------------------- |
| `ENTRY_PROB_THR`            | 0.50                                 | Sell a wing only if the entry probability is at least 0.50                                                            |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16                          | Minutes at which a fill is allowed                                                                                    |
| `PRICE_LAG_MIN`             | 1 minute                             | The 09:45 bar is the decision. The fill uses 09:46 option prices                                                      |
| Wing choice                 | Highest probability                  | Among wings at or above 0.50, sell the highest. The first such minute of the day wins                                 |
| `EXIT_PROB_THR`             | 0.20                                 | Recovery exit level. Fixed every week                                                                                 |
| `EXIT_CONFIRM_BARS`         | 2                                    | Probability must stay below 0.20 for two bars in a row                                                                |
| `RECOVERY_INTERVAL_MIN`     | 2                                    | One bar is two minutes, so two bars are four minutes                                                                  |
| `EXIT_USE_LAG1`             | On                                   | The previous bar is the signal. The current bar is the fill, plus one minute for the price                            |
| `MONITOR_START_T` / `END`   | 10:45–14:45                          | Recovery exits are considered only in this window. The 14:45 bar itself does not exit                                 |
| `STOP_LOSS_BEFORE`          | −0.8                                 | Hard loss limit before 11:00, in capital-return points                                                                |
| `STOP_LOSS_AFTER`           | −0.8                                 | Hard loss limit from 11:00 through 15:15                                                                              |
| `HARD_STOP_SWITCH_T`        | 11:00                                | Clock where the limit can change. Both sides are −0.8 in this run                                                     |
| Hard-stop prices            | Open, then close                     | Each minute checks the option open first. If that is through the limit, it fills there. Otherwise it checks the close |
| `SLIP_ENTRY` / `SLIP_EXIT`  | 0.5% on the put and 0.5% on the call | Charged on both legs at entry, and again on both legs at exit                                                         |
| `RUN_YEARS`                 | 2022–2026                            | Years included in this result                                                                                         |


Entry, the recovery exit, and the 15:15 mark use the option close. The hard stop is the only place that also looks at the option open.

### One day

```mermaid
flowchart TD
  A[09:46 to 10:16] --> B{Any wing at or above 0.50?}
  B -->|No| Z[No trade]
  B -->|Yes| C[Sell the highest-probability wing]
  C --> D[Every minute: open, then close]
  D --> E{Return below -0.8?}
  E -->|Yes| H[Hard-stop exit]
  C --> F[From 10:45: recovery probability]
  F --> G{Below 0.20 for 2 bars?}
  G -->|Yes| I[Model exit]
  H --> J[Keep the earlier exit]
  I --> J
  E -->|No| K[Keep watching]
  G -->|No| K
  K --> L[15:15 mark if nothing else fired]
```



The hard stop and the recovery model run independently. If both want to leave, the earlier timestamp is kept. There is at most one position a day.

---



## 7. Results



### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero. A drawdown of −8.84 means the year’s running sum fell 8.84 percentage points from its high.

Profit in the table is the year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹1,80,695.


| Year    | Trades  | Return     | Profit        | Win rate  | Recovery exits | Hard stops | Held to 15:15 | Max drawdown |
| ------- | ------- | ---------- | ------------- | --------- | -------------- | ---------- | ------------- | ------------ |
| 2022    | 177     | +16.98     | ₹38,199       | 55.4%     | 39             | 32         | 106           | −3.54        |
| 2023    | 160     | +8.91      | ₹20,039       | 51.9%     | 39             | 28         | 93            | −7.19        |
| 2024    | 215     | +17.68     | ₹39,775       | 54.9%     | 29             | 68         | 118           | −4.52        |
| 2025    | 191     | +24.07     | ₹54,154       | 57.6%     | 26             | 54         | 111           | −8.84        |
| 2026    | 105     | +12.68     | ₹28,529       | 55.2%     | 15             | 29         | 61            | −6.44        |
| **All** | **848** | **+80.31** | **₹1,80,695** | **55.1%** | **148**        | **211**    | **489**       |              |


2026 is partial: the last traded week starts Monday 17 August 2026. The average trade made **+0.09%** of capital. About **58%** of trades were held to 15:15, **25%** left on the hard stop, and **17%** left because the recovery probability stayed below 0.20.

### Which wing was sold


| Wing | Trades | Return | Win rate | Share of trades |
| ---- | ------ | ------ | -------- | --------------- |
| 0    | 204    | +24.52 | 52.9%    | 24%             |
| 1    | 143    | +16.33 | 49.7%    | 17%             |
| 2    | 126    | −0.33  | 49.2%    | 15%             |
| 3    | 118    | +15.60 | 61.9%    | 14%             |
| 4    | 87     | +2.70  | 57.5%    | 10%             |
| 5    | 72     | +15.24 | 68.1%    | 8%              |
| 6    | 33     | +9.81  | 69.7%    | 4%              |
| 7    | 25     | +0.21  | 52.0%    | 3%              |
| 8    | 20     | −1.53  | 40.0%    | 2%              |
| 9    | 7      | −2.62  | 28.6%    | 1%              |
| 10   | 13     | +0.40  | 61.5%    | 2%              |


Most entries are close to the spot. Wings 0, 1, and 2 are 473 of the 848 trades. Wings 8 to 10 are rare.

### When the trades happen

**Entry.** The first qualifying minute is usually 09:46, the open of the window.


| Entry time  | Trades | Return | Share |
| ----------- | ------ | ------ | ----- |
| 09:46       | 744    | +81.58 | 88%   |
| 09:47–10:16 | 104    | −1.27  | 12%   |


**Exit.** Of the 359 trades that did not wait for 15:15, this is the hour of the exit:


| Hour         | Early exits |
| ------------ | ----------- |
| Before 10:00 | 4           |
| 10:00–10:59  | 156         |
| 11:00–11:59  | 70          |
| 12:00–12:59  | 50          |
| 13:00–13:59  | 41          |
| 14:00–14:59  | 28          |
| 15:00–15:15  | 10          |


The busiest single exit clock is **10:49** (55 trades). That is the first time a two-bar recovery exit can complete after the 10:45 monitor opens. Hard stops can fire earlier, from 09:45 onward, which is why a few exits sit before 10:00.

**Weekday of the trade**


| Day       | Trades | Return |
| --------- | ------ | ------ |
| Monday    | 165    | +11.99 |
| Tuesday   | 198    | +40.41 |
| Wednesday | 159    | −2.04  |
| Thursday  | 199    | +34.02 |
| Friday    | 127    | −4.07  |


Tuesday and Thursday carry most of the summed return. Friday is the lightest day and the only weekday with a clearly negative total.

**Year and weekday.** Each row is one calendar year and one weekday. Trade days are the days a strangle was sold. Return is the sum of those days, in percent of capital.


| Year | Weekday   | Trade days | Return % |
| ---- | --------- | ---------- | -------- |
| 2022 | Monday    | 32         | −2.31    |
| 2022 | Tuesday   | 36         | +0.49    |
| 2022 | Wednesday | 34         | +5.73    |
| 2022 | Thursday  | 49         | +13.31   |
| 2022 | Friday    | 26         | −0.25    |
| 2023 | Monday    | 29         | +3.42    |
| 2023 | Tuesday   | 35         | +6.98    |
| 2023 | Wednesday | 36         | −3.82    |
| 2023 | Thursday  | 42         | +2.97    |
| 2023 | Friday    | 18         | −0.65    |
| 2024 | Monday    | 37         | +4.50    |
| 2024 | Tuesday   | 52         | +7.59    |
| 2024 | Wednesday | 41         | −5.06    |
| 2024 | Thursday  | 49         | +11.87   |
| 2024 | Friday    | 36         | −1.22    |
| 2025 | Monday    | 41         | +5.12    |
| 2025 | Tuesday   | 46         | +11.09   |
| 2025 | Wednesday | 29         | +3.35    |
| 2025 | Thursday  | 40         | +7.56    |
| 2025 | Friday    | 35         | −3.06    |
| 2026 | Monday    | 26         | +1.27    |
| 2026 | Tuesday   | 29         | +14.25   |
| 2026 | Wednesday | 19         | −2.25    |
| 2026 | Thursday  | 19         | −1.69    |
| 2026 | Friday    | 12         | +1.10    |


