# India Air Quality Forecasting

An end-to-end analytics project that explores air quality across **26 Indian cities** and tests whether XGBoost can improve daily AQI forecasts. **A simple persistence baseline had lower error in 20 of 24 city–horizon comparisons.**

[Open the dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app) · [Read the case study](CASE_STUDY.md) · [See the weather experiment](docs/delhi_weather_benchmark.md)

[![CI](https://github.com/PaddyCH96/india-aqi-forecasting/actions/workflows/test.yml/badge.svg?branch=main)](https://github.com/PaddyCH96/india-aqi-forecasting/actions/workflows/test.yml) [![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)

## Explore the demo

1. Open the [dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app) and scroll to **AQI Forecasting**.
2. Select **Delhi** and **3 days** to compare XGBoost with the baseline, which carries the most recent AQI reading forward.
3. Check the **Historical forecast demo** callout and the backtest table below the chart. The default demo is anchored to CPCB observations through July 2020.

The dashboard also includes historical and seasonal trends, pollutant comparisons, city profiles, and missing-data views. See the [two-minute walkthrough](DEMO_WALKTHROUGH.md) for a guided tour.

## What I built

| Component | What it does |
|---|---|
| Data pipeline | Loads CPCB data, tracks each row’s source, and excludes synthetic data from default queries. [Database access](lib/db.py) · [Data quality audit](docs/data_quality_report.md) |
| Analytics | Six Streamlit sections cover city comparisons, seasonality, pollutant distributions, data coverage, and forecasting. [Dashboard code](scripts/dashboard.py) · [Exploratory findings](INSIGHTS.md) |
| Forecasting | Direct XGBoost models and a persistence baseline serve both Streamlit and FastAPI through the same forecast service. [Forecast service](lib/forecasting_service.py) · [API code](scripts/api.py) |
| Verification | GitHub Actions runs pytest, builds Docker, checks that API values match the bundled demo for all four horizons, and renders the historical callout after simulating a stale forecast import. [CI workflow](.github/workflows/test.yml) |

## What the benchmark showed

The rolling backtest compares XGBoost with persistence and seasonal climatology on held-out observations. The table shows **XGBoost / persistence MAPE (%)**. Lower is better.

| City | 1 day | 3 days | 7 days | 14 days |
|---|---:|---:|---:|---:|
| Delhi | 15.07 / 16.25 | 30.61 / 31.30 | 37.02 / 36.27 | 47.14 / 39.79 |
| Mumbai | 13.28 / 13.12 | 36.27 / 24.66 | 33.24 / 26.78 | 46.30 / 31.13 |
| Bengaluru | 11.22 / 10.03 | 17.08 / 15.40 | 18.61 / 17.52 | 21.37 / 19.21 |
| Chennai | 22.86 / 17.77 | 41.46 / 26.55 | 47.62 / 30.66 | 49.02 / 32.64 |
| Hyderabad | 14.44 / 12.66 | 32.02 / 24.41 | 35.32 / 30.45 | 41.28 / 31.95 |
| Kolkata | 17.33 / 17.47 | 39.01 / 27.49 | 36.39 / 30.67 | 36.93 / 38.27 |

XGBoost had lower MAPE for Delhi at 1 and 3 days and Kolkata at 1 and 14 days. The other 20 comparisons favored persistence. See the [evaluation methodology](docs/ml_evaluation_report.md) and [saved scores and sample counts](data/backtest_results.json).

**What changed after auditing the model.** The first evaluation leaked target information through same-day AQI normalization and rolling windows. I rebuilt those features around prior observations, trained separate models for each horizon, and added [regression tests](tests/test_backtesting.py). The corrected backtest is the source for the figures above.

**Did weather help?** In a separate experiment with 360 paired Delhi forecasts per horizon, adding seven-day-lagged ERA5 inputs increased mean absolute error from **24.68 to 25.18 AQI points** at 1 day and from **51.52 to 52.59** at 3 days versus AQI-only XGBoost. The dashboard and API use the existing forecast service. The [experiment report](docs/delhi_weather_benchmark.md) includes the reproduction command, fold-level evidence, and the scope of the weather test.

## Run locally

Clone the repo and run the dashboard with Python 3.12:

```bash
git clone https://github.com/PaddyCH96/india-aqi-forecasting.git
cd india-aqi-forecasting
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run scripts/dashboard.py
```

Open [the local dashboard](http://localhost:8501). Leave `AQI_DB_URL` unset to use the bundled SQLite demo.

To try the API, activate the same environment in a second terminal and start it:

```bash
uvicorn scripts.api:app --host 127.0.0.1 --port 8000
```

```bash
curl -fsS 'http://127.0.0.1:8000/v2/forecast/Delhi?days=3'
```

The [API docs](http://localhost:8000/docs) describe the 1-, 3-, 7-, and 14-day horizons. The response includes the last observed AQI date, model predictions, and baseline values. The legacy `/forecast/{city}` route is deprecated and preserves its original response.

### Use Docker with the bundled demo

```bash
docker build -t india-aqi .
docker run --rm -p 127.0.0.1:8501:8501 \
  -e AQI_DB_URL=sqlite:////app/data/aqi_demo.db india-aqi
```

For a PostgreSQL-backed setup, see [Docker Compose](docker-compose.yml) and the [architecture notes](docs/architecture.md). Compose initializes its own database from available input files or synthetic data. Use the bundled SQLite commands above to reproduce the hosted demo.

## Data scope

- **Bundled SQLite demo:** 29,531 observed CPCB daily records across 26 cities from 2015 to July 2020, plus 78,774 hourly readings. Synthetic records extending through 2024 are explicitly labeled and opt-in.
- **Full source data:** The larger CPCB hourly and station-level files are external to the repo. The full city-hour file contains 707,875 rows.
- **Attribution:** Central Pollution Control Board (CPCB), Government of India. The weather experiment uses Open-Meteo ERA5.

**Stack:** Python, pandas, SQLAlchemy, SQLite, PostgreSQL, XGBoost, Streamlit, FastAPI, Docker, GitHub Actions.
