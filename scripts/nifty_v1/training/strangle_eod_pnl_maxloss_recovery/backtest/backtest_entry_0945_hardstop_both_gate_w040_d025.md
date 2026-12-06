# Short strangle backtest: weekly wing, daily gate, hard stop

This note describes `backtest_entry_0945_hardstop_both_gate_w040_d025`.

The strategy sells one Nifty strangle per day. Two morning models look at the same candidate wings. The two-week daily model is a gate: the day is traded only if that model is confident about some wing. The wing that is sold is chosen by the six-month weekly model. There is no afternoon recovery model. A hard loss limit can close the position. If it does not, the position is marked at 15:15.

Results below are the current run: 2022 through the week of 17 August 2026. The total is **+73.78% of capital**, or **₹1,66,012**, across **906 trades**. Returns are added trade by trade. They are not compounded.

---



## 1. The two models

Both models score each candidate wing at 09:45–10:15. They answer different versions of the same question, because the hurdle in the label is different.


|                       | Weekly model                                                          | Daily model                                                           |
| --------------------- | --------------------------------------------------------------------- | --------------------------------------------------------------------- |
| Name                  | `strangle_eod_binary_lean_0945_1015_15m_rolling`                      | `strangle_eod_binary_lean_0945_1015_15m_2w_daily_rolling`             |
| Question              | If this wing is held to 15:15, is the capital return above **+0.2%**? | If this wing is held to 15:15, is the capital return above **+0.1%**? |
| History in each model | Previous **6 months**                                                 | Previous **14 calendar days**, ending the day before the prediction   |
| When it is refreshed  | Every Monday, then used for that week                                 | Every trading day                                                     |
| Role in this backtest | Chooses the wing that is sold                                         | Decides whether the morning is allowed to trade                       |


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



The two models do not have to agree on the same strike. The daily model only has to clear 0.25 on at least one wing at that minute. The sold wing is the weekly model's highest probability among wings at or above 0.40.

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


Every wing from 0 to 10 is scored. Only the nearest expiry is used. This backtest sells one wing per day.

---



## 3. What a training row looks like

Both models read the same morning file: one row per wing at each minute from 09:45 to 10:15. `eod_return_pct` is the capital return of holding that wing to 15:15, after the same 0.5% slippage used in the backtest.

The weekly label is **1** when that return is above **+0.2**. The daily label is **1** when it is above **+0.1**. A day that finishes between +0.1 and +0.2 is a win for the daily model and a loss for the weekly model.

The tables are real rows from 15–16 May 2024. They illustrate the inputs. They are not trades from this backtest. The weekly model sees about 60 features. The daily model sees 16, listed in the next section.

### 15 May 2024, 09:45

Spot was 22,295.55. India VIX was 19.89. The nearest expiry was 16 May, about 1.2 days away. Overnight, the spot was up 0.33% from the previous 15:15 and VIX was down 0.28 points. Those overnight numbers are the same for every wing.


| Wing | Put    | Call   | Premium / spot | Abs. delta | Call gamma | 7-day wing win rate | Hold-to-15:15 return | Weekly label | Daily label |
| ---- | ------ | ------ | -------------- | ---------- | ---------- | ------------------- | -------------------- | ------------ | ----------- |
| 0    | 22,300 | 22,300 | 0.79%          | 1.00       | 0.0019     | 71%                 | +0.38%               | 1            | 1           |
| 1    | 22,250 | 22,350 | 0.59%          | 0.82       | 0.0019     | 71%                 | +0.40%               | 1            | 1           |
| 3    | 22,150 | 22,450 | 0.30%          | 0.50       | 0.0015     | 71%                 | +0.37%               | 1            | 1           |
| 5    | 22,050 | 22,550 | 0.14%          | 0.27       | 0.0009     | 71%                 | +0.29%               | 1            | 1           |




### 16 May 2024, 09:45, expiry day

Spot was 22,244.6 and VIX was 20.37. The tight wings finished below both hurdles. The wider wings finished above both.


| Wing | Put    | Call   | Premium / spot | Abs. delta | Hold-to-15:15 return | Weekly label | Daily label |
| ---- | ------ | ------ | -------------- | ---------- | -------------------- | ------------ | ----------- |
| 0    | 22,250 | 22,250 | 0.60%          | 1.00       | −0.70%               | 0            | 0           |
| 1    | 22,200 | 22,300 | 0.41%          | 0.76       | −0.46%               | 0            | 0           |
| 3    | 22,100 | 22,400 | 0.17%          | 0.38       | +0.89%               | 1            | 1           |
| 5    | 22,000 | 22,500 | 0.06%          | 0.16       | +0.38%               | 1            | 1           |


---



## 4. Features the models rely on



### Weekly model

Importance is how often a feature sits near the top of the 268 weekly models, measured by split gain. The arrow is a separate check on five out-of-time weeks in 2022, 2023, 2024, 2025, and 2026. Each feature was split into a low range and a high range. The arrow is the average change in predicted probability from the low range to the high range.

- **Raises** means a high value typically lifts the chance that the day finishes above +0.2%.
- **Lowers** means a high value typically reduces that chance.
- **Mixed** means the model uses the feature, but a high value does not point one way across those weeks.


| Feature                | Plain meaning                                                                          | Share of gain | In the top 5     | Typical effect of a high value |
| ---------------------- | -------------------------------------------------------------------------------------- | ------------- | ---------------- | ------------------------------ |
| `abs_delta_sum`        | How close the two strikes are to the spot. Near 1 is at the money. Near 0 is far away. | 12.5%         | 205 of 268 weeks | Raises, about +0.13            |
| `vix_close`            | India VIX                                                                              | 9.0%          | 204              | Mixed                          |
| `ce_Gamma`             | Call gamma                                                                             | 7.1%          | 131              | Raises, about +0.24            |
| `pair_credit_pct_spot` | Premium collected, as a fraction of the spot                                           | 6.3%          | 115              | Raises, about +0.07            |
| `d_vix_prior_eod`      | VIX now, minus VIX at yesterday 15:15                                                  | 5.4%          | 93               | Raises, about +0.10            |
| `pe_Gamma`             | Put gamma                                                                              | 5.8%          | 89               | Raises, about +0.30            |
| `ce_IV`                | Implied volatility of the call                                                         | 5.4%          | 82               | Raises, about +0.20            |
| `day_of_week`          | Monday = 0 … Friday = 4                                                                | 4.4%          | 63               | Lowers, about −0.26            |
| `pair_iv_mean`         | Average implied volatility of the put and the call                                     | 4.4%          | 57               | Raises, about +0.16            |
| `wing_winrate_7d`      | How often this wing distance beat the label over the prior 7 sessions                  | 4.2%          | 41               | Lowers, about −0.16            |
| `d_spot_pct_prior_eod` | Spot move from yesterday 15:15 to now                                                  | 3.5%          | 37               | Lowers, about −0.08            |
| `tte_days`             | Calendar days left to expiry                                                           | 2.8%          | 9                | Lowers, about −0.15            |


Read as a group: the weekly model leans toward strikes that are still close to the spot, richer premium, higher call volatility, and higher gamma. It is more confident earlier in the week and when less time remains to expiry.

### Daily model

The daily model does not use those level features. It uses 16 change and win-rate features. Most of them have a forced direction: as the feature rises, the probability of clearing +0.1% is only allowed to fall, or only allowed to rise. Three features are free. The tree can use a free feature in either direction.


| Feature                     | Plain meaning                                         | Forced effect of a high value |
| --------------------------- | ----------------------------------------------------- | ----------------------------- |
| `d_vix_prior_eod`           | VIX now, minus yesterday 15:15                        | Lowers                        |
| `d_vix_0916`                | VIX now, minus 09:16                                  | Lowers                        |
| `d_pair_iv_prior_eod`       | Average put/call IV now, minus yesterday 15:15        | Lowers                        |
| `d_pair_iv_0916`            | Average put/call IV now, minus 09:16                  | Lowers                        |
| `d_ce_iv_prior_eod`         | Call IV now, minus yesterday 15:15                    | Lowers                        |
| `d_pe_iv_prior_eod`         | Put IV now, minus yesterday 15:15                     | Lowers                        |
| `d_pe_gamma_prior_eod`      | Put gamma now, minus yesterday 15:15                  | Lowers                        |
| `d_pe_gamma_0916`           | Put gamma now, minus 09:16                            | Lowers                        |
| `d_abs_delta_sum_prior_eod` | Abs. delta sum now, minus yesterday 15:15             | Lowers                        |
| `d_abs_delta_sum_0916`      | Abs. delta sum now, minus 09:16                       | Lowers                        |
| `wing_winrate_7d`           | Recent hit rate of this wing distance                 | Raises                        |
| `winrate_3d`                | Share of the prior 3 trading days that cleared +0.1%  | Raises                        |
| `winrate_10d`               | Share of the prior 10 trading days that cleared +0.1% | Raises                        |
| `d_pe_vega_prior_eod`       | Put vega now, minus yesterday 15:15                   | Free                          |
| `d_ce_vega_prior_eod`       | Call vega now, minus yesterday 15:15                  | Free                          |
| `winrate_yday`              | Whether yesterday cleared +0.1%                       | Free                          |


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




|                                | Weekly model                                | Daily model                                                                     |
| ------------------------------ | ------------------------------------------- | ------------------------------------------------------------------------------- |
| First scored week              | Monday 5 July 2021                          | Week of 1 February 2021                                                         |
| Last scored date in this setup | Monday 17 August 2026                       | 25 August 2026                                                                  |
| Refresh                        | One model per week                          | One model per trading day                                                       |
| History                        | 6 months, ending the Friday before the week | 14 calendar days, ending the day before the prediction. At least 6 trading days |
| Fit / validation               | 70% / 30% of trading days, chosen at random | Every training day is used to fit. There is no holdout                          |
| Label                          | Hold-to-15:15 return above +0.2%            | Hold-to-15:15 return above +0.1%                                                |
| Saved model                    | `{Monday}/lgbm_binary_pos.pkl`              | `{Monday}/{date}/lgbm_binary_pos.pkl`                                           |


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



### Parameters


| Parameter                   | Value                                | What it does                                                                                     |
| --------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------ |
| `WEEKLY_PROB_THR`           | 0.40                                 | A minute can trade only if some weekly wing is at least 0.40. The sold wing is the best of those |
| `DAILY_PROB_THR`            | 0.25                                 | The same minute also needs some daily wing at least 0.25. That wing can be a different strike    |
| `COMBINE_MODE`              | `gate_weekly`                        | Daily probability is a gate. Weekly probability chooses the strike                               |
| `ENTRY_CLOCK_START` / `END` | 09:46–10:16                          | Minutes at which a fill is allowed                                                               |
| `PRICE_LAG_MIN`             | 1 minute                             | The 09:45 bar is the decision. The fill uses 09:46 option prices                                 |
| `STOP_LOSS_BEFORE`          | −0.8                                 | Hard loss limit before 11:00, in capital-return points                                           |
| `STOP_LOSS_AFTER`           | −0.8                                 | Hard loss limit from 11:00 through 15:15                                                         |
| `HARD_STOP_SWITCH_T`        | 11:00                                | Clock where the limit can change. Both sides are −0.8 in this run                                |
| Hard-stop prices            | Open, then close                     | Each minute checks the option open first, then the close. The first one below −0.8 is the fill   |
| `SLIP_ENTRY` / `SLIP_EXIT`  | 0.5% on the put and 0.5% on the call | Charged on both legs at entry, and again on both legs at exit                                    |
| `RUN_YEARS`                 | 2022–2026                            | Years included in this result                                                                    |
| Recovery model              | Not used                             | No probability exit in the afternoon                                                             |


Entry and the 15:15 mark use the option close. The hard stop also looks at the option open.

### One day

```mermaid
flowchart TD
  A[Each minute from 09:46 to 10:16] --> B{A weekly wing is at or above 0.40 and a daily wing is at or above 0.25?}
  B -->|No| Z[Keep looking. No trade if the window ends]
  B -->|Yes| C[Sell the weekly model's highest wing at or above 0.40]
  C --> D[Every minute: option open, then option close]
  D --> E{Capital return below -0.8?}
  E -->|Yes| H[Hard-stop exit]
  E -->|No| L[Mark at 15:15 if the stop never fires]
```



On 6 January 2022 the sold wing had a weekly probability of 0.74 and a daily probability of 0.22. The trade was still taken. The 0.25 daily gate was cleared by another wing at that same minute. The recorded daily probability is the daily score of the wing that was sold, not the wing that opened the gate.

---



## 7. Results



### Year by year

Max drawdown is the deepest peak-to-trough fall in that year’s cumulative capital return. Each year starts again at zero.

Profit in the table is the year’s return percent times ₹2,25,000, rounded to the nearest rupee. The all-years profit is the exact sum of the trades, ₹1,66,012.


| Year    | Trades  | Return     | Profit        | Win rate  | Hard stops | Held to 15:15 | Max drawdown |
| ------- | ------- | ---------- | ------------- | --------- | ---------- | ------------- | ------------ |
| 2022    | 196     | +9.41      | ₹21,162       | 62.2%     | 53         | 143           | −5.38        |
| 2023    | 180     | +12.39     | ₹27,873       | 63.3%     | 44         | 136           | −4.66        |
| 2024    | 220     | +20.22     | ₹45,499       | 60.9%     | 82         | 138           | −4.50        |
| 2025    | 197     | +19.00     | ₹42,755       | 60.9%     | 67         | 130           | −7.13        |
| 2026    | 113     | +12.77     | ₹28,722       | 62.8%     | 36         | 77            | −5.25        |
| **All** | **906** | **+73.78** | **₹1,66,012** | **61.9%** | **282**    | **624**       |              |


2026 is partial: the last traded week starts Monday 17 August 2026. About **69%** of trades were held to 15:15. The other **31%** left on the hard stop. There is no recovery exit.

### Which wing was sold


| Wing | Trades | Return | Win rate | Share of trades |
| ---- | ------ | ------ | -------- | --------------- |
| 0    | 222    | +14.29 | 55.9%    | 24%             |
| 1    | 162    | +9.48  | 55.6%    | 18%             |
| 2    | 136    | +9.57  | 62.5%    | 15%             |
| 3    | 119    | +11.49 | 63.9%    | 13%             |
| 4    | 92     | −1.04  | 62.0%    | 10%             |
| 5    | 73     | +14.60 | 72.6%    | 8%              |
| 6    | 31     | +9.02  | 77.4%    | 3%              |
| 7    | 25     | +4.03  | 80.0%    | 3%              |
| 8    | 19     | +1.34  | 57.9%    | 2%              |
| 9    | 10     | −0.80  | 60.0%    | 1%              |
| 10   | 17     | +1.80  | 82.4%    | 2%              |


Wings 0, 1, and 2 are 520 of the 906 trades.

### When the trades happen

**Entry.** The first qualifying minute is usually 09:46.


| Entry time  | Trades | Return | Share |
| ----------- | ------ | ------ | ----- |
| 09:46       | 799    | +75.47 | 88%   |
| 09:47–10:16 | 107    | −1.68  | 12%   |


**Exit.** Of the 282 hard stops, this is the hour of the exit. The other 624 trades are the 15:15 mark and are not in this table.


| Hour         | Hard stops |
| ------------ | ---------- |
| Before 10:00 | 7          |
| 10:00–10:59  | 81         |
| 11:00–11:59  | 55         |
| 12:00–12:59  | 49         |
| 13:00–13:59  | 40         |
| 14:00–14:59  | 31         |
| 15:00–15:15  | 19         |


**Weekday of the trade**


| Day       | Trades | Return |
| --------- | ------ | ------ |
| Monday    | 178    | +12.64 |
| Tuesday   | 202    | +33.59 |
| Wednesday | 179    | −0.57  |
| Thursday  | 195    | +35.98 |
| Friday    | 152    | −7.86  |


Tuesday and Thursday carry most of the summed return. Friday is the lightest day and the only weekday with a clearly negative total.

**Year and weekday.** Each row is one calendar year and one weekday. Trade days are the days a strangle was sold. Return is the sum of those days, in percent of capital.


| Year | Weekday   | Trade days | Return % |
| ---- | --------- | ---------- | -------- |
| 2022 | Monday    | 37         | −2.86    |
| 2022 | Tuesday   | 39         | −1.89    |
| 2022 | Wednesday | 38         | +4.09    |
| 2022 | Thursday  | 48         | +11.05   |
| 2022 | Friday    | 34         | −0.99    |
| 2023 | Monday    | 33         | +4.30    |
| 2023 | Tuesday   | 38         | +8.37    |
| 2023 | Wednesday | 43         | −4.72    |
| 2023 | Thursday  | 41         | +7.72    |
| 2023 | Friday    | 25         | −3.29    |
| 2024 | Monday    | 43         | +4.40    |
| 2024 | Tuesday   | 50         | +9.27    |
| 2024 | Wednesday | 41         | +1.38    |
| 2024 | Thursday  | 47         | +8.30    |
| 2024 | Friday    | 39         | −3.13    |
| 2025 | Monday    | 41         | +3.46    |
| 2025 | Tuesday   | 47         | +7.83    |
| 2025 | Wednesday | 33         | +0.72    |
| 2025 | Thursday  | 39         | +8.90    |
| 2025 | Friday    | 37         | −1.90    |
| 2026 | Monday    | 24         | +3.34    |
| 2026 | Tuesday   | 28         | +9.99    |
| 2026 | Wednesday | 24         | −2.03    |
| 2026 | Thursday  | 20         | +0.01    |
| 2026 | Friday    | 17         | +1.45    |


