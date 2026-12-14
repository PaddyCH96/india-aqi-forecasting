# AQI forecast evaluation

The reported figures come from the [checked-in backtest](../data/backtest_results.json). The benchmark compares direct per-horizon XGBoost, persistence, and seasonal climatology across six cities. Each expanding-window fold fits on data before its 90-day test block. The three methods are scored on the same forecast-origin and horizon pairs.

## Mean absolute percentage error

Each cell shows XGBoost MAPE / persistence MAPE in percent. Lower is better.

| City | 1 day | 3 days | 7 days | 14 days |
|---|---:|---:|---:|---:|
| Delhi | 15.07 / 16.25 | 30.61 / 31.30 | 37.02 / 36.27 | 47.14 / 39.79 |
| Mumbai | 13.28 / 13.12 | 36.27 / 24.66 | 33.24 / 26.78 | 46.30 / 31.13 |
| Bengaluru | 11.22 / 10.03 | 17.08 / 15.40 | 18.61 / 17.52 | 21.37 / 19.21 |
| Chennai | 22.86 / 17.77 | 41.46 / 26.55 | 47.62 / 30.66 | 49.02 / 32.64 |
| Hyderabad | 14.44 / 12.66 | 32.02 / 24.41 | 35.32 / 30.45 | 41.28 / 31.95 |
| Kolkata | 17.33 / 17.47 | 39.01 / 27.49 | 36.39 / 30.67 | 36.93 / 38.27 |

Persistence had lower MAPE in 20 of 24 city–horizon comparisons. XGBoost had lower MAPE for Delhi at 1 and 3 days and Kolkata at 1 and 14 days. These are point estimates from historical backtests. The largest one-day improvement was in Delhi, where XGBoost reduced MAPE from 16.25% to 15.07% (1.18 percentage points across 360 scored forecasts).

The saved JSON also reports RMSE, climatology MAPE, and the number of scored forecasts for each comparison. The previous evaluation used features with target leakage. Its error figures are superseded by this benchmark.

The bundled forecasts are historical demonstrations anchored to observed CPCB data through July 2020. Synthetic data through 2024 can be enabled separately.
