# Delhi weather forecast benchmark

Adding the tested weather features increased mean absolute error by **2.04% at one day** and **2.09% at three days** versus the AQI-only XGBoost benchmark. The weather-aware model stays experimental.

| Horizon | Scored forecasts | Persistence MAE | AQI-only XGBoost MAE | Weather-aware XGBoost MAE | Weather beat both |
|---|---:|---:|---:|---:|---:|
| 1 day | 360 | 31.52 | 24.68 | 25.18 | 1/4 |
| 3 days | 360 | 57.40 | 51.52 | 52.59 | 1/4 |

MAE is measured in AQI points. The paired forecast origins ran from 5 July 2019 to 28 June 2020. All scored rows had all four weather inputs. The two XGBoost variants used the same training schedule and model settings. AQI-only means the existing CPCB pollutant and engineered AQI features, including AQI observed at the forecast origin. Both models share those inputs.

## Method

- Evaluate one and three calendar days ahead on observed Delhi CPCB data from the bundled SQLite database. A missing date stays missing, and a pair is scored only when the origin and target AQI are observed.
- Use four consecutive 90-day held-out blocks. Train on pairs whose target dates precede each block and fit imputation on the training slice.
- Use daily mean temperature, relative humidity, wind speed, and total precipitation from [Open-Meteo ERA5](https://open-meteo.com/en/docs/historical-weather-api), at 28.6139°N, 77.2090°E, with local dates in Asia/Kolkata. Lag weather by seven calendar days to allow for ERA5's reported five-day publication delay. The archived reanalysis can contain revisions, so this is a retrospective test of lagged features. Archived operational weather forecasts remain untested.
- Treat a horizon as an integration candidate only when the weather variant beats both comparators in all four blocks. The weather variant beat both in one block at each horizon.

## Reproduce

From the repo root, install the pinned requirements in a Python 3.12 environment and leave `AQI_DB_URL` unset to use the bundled CPCB data.

```bash
python -m scripts.benchmark_delhi_weather \
  --weather-file benchmark/delhi-era5.json \
  --output-dir benchmark
```

The script reuses the saved weather JSON if the file exists. The [reference CI run](https://github.com/PaddyCH96/india-aqi-forecasting/actions/runs/49288358050) publishes the downloaded weather snapshot, metrics by fold, and paired predictions under `delhi-weather-benchmark`. The reference weather JSON has SHA-256 `7df9e72831b692d95cce2b07900625a5b96de61e19819844dee58a239ea3c384`.
