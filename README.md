# E-Commerce Sales Forecasting: SARIMAX vs. XGBoost, Bi-LSTM and Stacking

Bachelor's thesis project, Statistics and Computer Science, Bilecik Şeyh Edebali University, 2026.

**Question:** can a hybrid machine learning ensemble forecast the next day's revenue of an online retailer better than a classical time series model?

**Answer:** not on this dataset. With every model evaluated under the same conditions, one-day-ahead SARIMAX had the lowest error. The stacking ensemble came second and beat both of its base models.

## Results

One-day-ahead forecasts on the last 60 days (11 Oct to 9 Dec 2011):

| Model | MAE (£) | RMSE (£) | R² |
| :--- | ---: | ---: | ---: |
| **SARIMAX (1,1,1)(1,0,1,7)** | **6,191** | **7,940** | **0.689** |
| Stacking (XGBoost + Bi-LSTM + Ridge) | 6,442 | 8,489 | 0.644 |
| Log-XGBoost | 6,486 | 8,923 | 0.607 |
| Naive (same day last week) | 6,570 | 9,084 | 0.593 |
| Multivariate Bi-LSTM | 9,878 | 12,730 | 0.200 |

![Forecasts of each model on the test period](figures/grafik10_model_karsilastirma.png)

SARIMAX reduced RMSE by about 13% against the naive forecast. With only 651 training days, the more complex models had little data to learn from.

## Correction (December 2026)

An earlier version of this repository reported R² = 0.736 for the stacking ensemble and said it outperformed SARIMAX. That comparison was not valid, for three reasons:

1. XGBoost used the test set for early stopping.
2. The Ridge meta-model was trained on predictions the base models made for their own training data.
3. SARIMAX forecast all 60 days at once, while the other models saw the previous day's actual revenue.

All three are fixed in the current notebook. The thesis presentation (`.pptx`) is kept as it was submitted, so **its model results are the old ones**. Its cleaned row count (~397,000) is also wrong; the correct count is 805,549.

## Data

- Online Retail II (UCI): 1,067,371 rows, 8 columns, December 2009 to December 2011
- 805,549 rows remain after removing cancellations, missing customer IDs and non-positive prices
- Outliers in quantity and unit price are capped (3×IQR winsorization), so revenue figures are based on capped values
- Aggregated into a continuous 739-day daily revenue series

## Product analysis

- **ABC analysis:** 1,043 A-class products (22.5% of the range) bring in 80% of revenue
- **Volatility:** the average coefficient of variation of monthly sales per product is 86.2%. This describes individual products, not the daily revenue series

## Method

- **Features:** 38, from lags, rolling statistics, exponential averages, momentum, calendar and Fourier terms. XGBoost and Bi-LSTM use them; SARIMAX uses only the revenue series
- **Split:** 651 training days and 60 test days. The last 98 training days serve as validation for choosing the number of trees and epochs and for fitting Ridge. The base models are then refitted on all training days
- **Stacking:** Ridge combines the log-scale predictions of XGBoost (weight 0.602) and Bi-LSTM (weight 0.425)

## Limitations

- One 60-day test period and one random seed, so small differences between models may not hold elsewhere
- The winsorization limits are computed on the full dataset
- The models forecast total daily revenue, not demand per product

## Run it

```bash
pip install -r requirements.txt
jupyter notebook hibrit_model.ipynb
```

The notebook is in Turkish and reads `data/online_retail.csv`. It ran in under two minutes on a laptop CPU.

```text
data/online_retail.csv    raw dataset
hibrit_model.ipynb        full pipeline
Veriyi tanımak.ipynb      early data exploration
figures/                  model comparison chart and results table
```

**Author:** Edanur Demirel. **Advisor:** Prof. Serpil Türkyılmaz
