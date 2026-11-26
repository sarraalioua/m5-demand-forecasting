# Demand forecasting & stock simulation - Walmart M5 data (store CA_1)

Forecasting daily sales of 3,049 products in one Walmart store, 28 days ahead, and then checking what a better forecast actually changes for inventory (stock held vs. shelves running empty).

Data: [M5 Forecasting competition](https://www.kaggle.com/competitions/m5-forecasting-accuracy) (Walmart, 2011-2016). I only use one store (CA_1) and the last ~2.6 years, because the full dataset (30k series) is too heavy for my laptop.

## TL;DR

- 7 approaches compared on **3 backtest windows** of 28 days: naive, seasonal naive, moving average, AutoETS, Croston (SBA), LightGBM (2 versions), and an average of LightGBM + AutoETS.
- **LightGBM (one model per forecast week)** gets a WRMSSE of **0.794** vs 1.060 for seasonal naive (-25%) and 0.813 for AutoETS (-2%). It is the best single model on all 3 windows. The LightGBM + AutoETS average is slightly better again (0.789).
- Summing the item forecasts up to department / category / store (bottom-up) with LightGBM is **more accurate than forecasting the aggregates directly** with AutoETS, at every level.
- In a weekly replenishment simulation, LightGBM forecasts reach a 95% fill rate with **~18% less stock than seasonal naive and ~11% less than AutoETS**, and the total cost (holding + lost sales) is ~13% lower than with AutoETS.
- Surprise: the ensemble has the best accuracy score but is *not* the best for stock. Accuracy metric ≠ business result (see below).

## Project structure

```
data/raw/            M5 csv files go here (not committed, see data/raw/README.md)
data/processed/      outputs of the scripts (parquet)
notebooks/01_eda.ipynb   exploration, the reasons behind the modelling choices
src/
  config.py                    store, dates, folds
  01_prepare_data.py           wide -> long table, join calendar and prices
  02_baselines_and_stats.py    naive, seasonal naive, ma28, AutoETS, CrostonSBA
  03_lightgbm.py               global LightGBM models + feature importance
  04_evaluate.py               metrics on all folds + figures
  05_hierarchy.py              bottom-up vs direct forecasts at dept/category/store level
  06_inventory_simulation.py   stock policy simulation
  metrics.py, plot_style.py    helpers
app/app.py           Streamlit app to explore the results
reports/             csv results + figures
```

## How to run

```bash
pip install -r requirements.txt
# put the M5 csv files in data/raw/
cd src
python 01_prepare_data.py          # ~10 s
python 02_baselines_and_stats.py   # ~10 min (AutoETS on 3049 series x 3 folds)
python 03_lightgbm.py              # ~15 min on 2 cores
python 04_evaluate.py
python 05_hierarchy.py
python 06_inventory_simulation.py
cd ..
streamlit run app/app.py
```

## 1. What the data looks like (notebook 01)

- Clear **weekly pattern**: weekends ~20-30% above average, Tuesday-Thursday below. Small upward trend, store closed on Christmas.
- Very **intermittent** demand: the median item sells 0 units on 58% of days, and ~73% of items are "intermittent" in the Syntetos-Boylan classification. This drives most of the choices:
  - no MAPE (division by zero) -> scaled errors (RMSSE) and WAPE
  - Croston added as a baseline (made for this kind of demand)
  - Tweedie loss for LightGBM (count data, lots of zeros)
- **SNAP days** (food stamps, first 10 days of the month in CA): +11% for FOODS.

## 2. Validation

Time series -> no random split. I use 3 rolling windows ("folds"), each one trained only on the past:

| fold | train on days | forecast days |
|---|---|---|
| 1 | < d_1858 | d_1858 - d_1885 |
| 2 | < d_1886 | d_1886 - d_1913 |
| 3 | < d_1914 | d_1914 - d_1941 |

Hyperparameters / number of trees were chosen on the 28 days *before* fold 1, so the folds were never used for tuning.

Main metric: **WRMSSE** (the M5 competition metric, here only at item level). For each item, RMSE divided by the error of a "yesterday's value" forecast on its own history -> 1.0 means "as bad as naive in-sample". Then the average is weighted by each item's revenue over the last 28 days.

## 3. Models

| model | idea |
|---|---|
| naive | last day repeated |
| snaive | last week repeated (same weekday) |
| ma28 | mean of the last 28 days |
| autoets | exponential smoothing, weekly seasonality, one model per item (statsforecast) |
| crostonsba | Croston with SBA correction, for intermittent demand |
| lgbm_lag28 | one global LightGBM, all lags >= 28 days |
| lgbm | 4 global LightGBM models, one per week of the horizon |
| ensemble | (lgbm + autoets) / 2 |

**Why 2 LightGBM versions.** To forecast 28 days ahead without leakage, a feature like "sales 7 days ago" can't be used for day 20 (it would be in the future). My first version only used lags >= 28 days, so it worked for the whole horizon, but it ignored the most recent 4 weeks. It was barely better than AutoETS. In the second version I train one model per week: the week-1 model can use lags >= 7 days, the week-2 model lags >= 14, etc. ("direct" multi-horizon strategy).

Features: lags (5 values, same weekday), rolling means 7/28/56 days, rolling std, share of zero days, mean of the same weekday over 4 weeks, calendar (weekday, month, day of month, week of year), SNAP, events, price, price relative to the item's usual price, price change vs last week, item/dept/category ids.

The rolling means carry most of the signal (see `reports/figures/lgbm_feature_importance.png`), the price features help much less than I expected.

## 4. Results

Average over the 3 folds (`reports/metrics_summary.csv`):

| model | WRMSSE | WAPE | RMSE | Bias |
|---|---|---|---|---|
| ensemble | **0.789** | **0.720** | **2.148** | -2.4% |
| lgbm | 0.794 | 0.725 | 2.156 | -2.6% |
| lgbm_lag28 | 0.805 | 0.738 | 2.189 | -3.6% |
| autoets | 0.813 | 0.733 | 2.247 | -2.2% |
| ma28 | 0.840 | 0.749 | 2.295 | -2.8% |
| crostonsba | 0.842 | 0.784 | 2.369 | -1.1% |
| snaive | 1.060 | 0.875 | 2.787 | -3.9% |
| naive | 1.178 | 1.014 | 3.277 | +22.8% |

![](reports/figures/wrmsse_by_model.png)

Comments:
- The gap between LightGBM and AutoETS is smaller than I expected. At item level, with this much noise, a good exponential smoothing is a strong baseline. The ranking is stable though (lgbm wins on all 3 folds, AutoETS varies more: 0.800 / 0.830 / 0.809).
- Seasonal naive is bad because one week is a very noisy estimate for an intermittent item. Averaging (ma28) already removes most of that.
- Croston is not better than a simple moving average here, even though most items are intermittent. Its forecast is flat, so it misses the weekly pattern.
- All models are slightly **under**-forecasting (negative bias), probably the upward trend.
- For the items with >75% zero days nothing works well (WAPE > 1.3 for every model), and there AutoETS is actually the best. See `reports/figures/wape_by_intermittency.png`.

![](reports/figures/example_items.png)

### Hierarchy (`05_hierarchy.py`)

Average RMSSE of the aggregated series (lower = better):

| level | bottom-up LightGBM | bottom-up AutoETS | direct AutoETS |
|---|---|---|---|
| store (1 series) | **0.346** | 0.420 | 0.408 |
| category (3) | **0.453** | 0.533 | 0.508 |
| department (7) | **0.550** | 0.658 | 0.676 |

Summing the LightGBM item forecasts gives better department/store forecasts than fitting a model on the totals directly. And bottom-up is coherent by construction: with direct forecasts, the 7 department forecasts don't add up to the store forecast (0.4-1.4% gap depending on the fold). Small, but it means purchasing and finance would get different numbers.

## 5. Does it matter for stock? (`06_inventory_simulation.py`)

Simulation on the last window (4 weeks, all 3,049 items):
- every week, order up to **S = forecast of next week + z × σ**, where σ = the typical weekly error of that model for that item (measured on folds 1-2, not on the test window)
- overnight delivery, unmet demand is lost
- holding cost = 25% of the price per year, a lost sale costs the margin (30% of the price)
- I try z from 0 to 5 for each model

![](reports/figures/inventory_tradeoff.png)

| model | avg stock needed for 95% fill rate | vs snaive | total cost at best z (4 weeks) |
|---|---|---|---|
| snaive | $148.7k | - | $7,559 |
| ma28 | $144.9k | -2.6% | $7,377 |
| autoets | $137.7k | -7.4% | $7,328 |
| **lgbm** | **$122.6k** | **-17.6%** | **$6,342** |
| ensemble | $126.6k | -14.8% | $6,725 |

The difference between models is much bigger here than in the accuracy table. A better forecast means a smaller σ, so less safety stock for the same service level.

The ensemble has the best WRMSSE but needs more stock than LightGBM alone. My first guess was that its weekly errors are bigger, but no: they are actually a bit smaller. What differs is how **predictable** the errors are. The safety stock of an item is based on its σ from folds 1-2, so it only works if an item that was hard to forecast before is still hard to forecast in the test window. The correlation between an item's σ and its actual weekly error on the test window is:

| snaive | ma28 | autoets | lgbm | ensemble |
|---|---|---|---|---|
| 0.547 | 0.550 | 0.546 | **0.607** | 0.565 |

With LightGBM, the safety stock goes more to the items that really need it. So the model you pick should depend on how the forecast is used, not only on the accuracy leaderboard.

## Limitations (honest list)

- **Sales ≠ demand.** If a product was out of stock, M5 shows 0 sales, not the real demand. The simulation uses sales as demand, so it underestimates lost sales.
- Lead time 0, no minimum order quantity, no pack sizes, no shelf capacity, no perishability. Real replenishment is more complicated.
- σ is estimated from only 8 weeks of errors per item. That's noisy, and a normal-distribution safety stock is not great for very intermittent items.
- The cost parameters (25%, 30%) are assumptions, not Walmart numbers, so the $ amounts don't mean much in absolute terms. I tested margin 15/30/50% × holding 10/25/40% (`reports/inventory_cost_sensitivity.csv`): LightGBM is the cheapest and the ensemble second in all 9 cases, only autoets and ma28 swap places sometimes.
- Only 1 store out of 10, and only 3 test windows (all in spring 2016).
- Hyperparameters were not really tuned (one set of reasonable values + early stopping).

## What I would do next

- Prediction intervals / quantile forecasts directly (LightGBM quantile loss or conformal prediction) instead of z × σ
- Different policy for very intermittent items (e.g. min/max stock), since none of the forecasts works for them
- Run on all 10 stores and use store-level features
- Recursive forecast or more horizon-specific models (one per day instead of per week)
- Tune the Tweedie variance power and the tree parameters properly (Optuna)
- Deploy the app (Streamlit Community Cloud)

## Tools

Python, pandas, LightGBM, statsforecast (Nixtla), matplotlib, Streamlit.
