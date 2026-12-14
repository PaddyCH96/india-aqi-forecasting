<p align="center">
  <h1 align="center">India Air Quality Forecasting</h1>
  <p align="center">
    <strong>700K+ records · 26 cities · 12 pollutants · 5.5 years</strong><br>
    <em>An honest forecasting benchmark: what daily AQI prediction can and cannot do</em>
  </p>
  <p align="center">
    <a href="https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app">
      <img alt="Live demo" src="https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white"></a>
    <a href="https://github.com/PaddyCH96/india-aqi-forecasting/actions/workflows/test.yml">
      <img alt="Tests" src="https://github.com/PaddyCH96/india-aqi-forecasting/actions/workflows/test.yml/badge.svg"></a>
    <img alt="Tests count" src="https://img.shields.io/badge/tests-159%20passing-brightgreen">
    <img alt="Python" src="https://img.shields.io/badge/python-3.12%2B-blue?logo=python&logoColor=white">
    <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-yellow"></a>
  </p>
  <p align="center">
    <a href="https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app"><strong>Open the live dashboard</strong></a> ·
    <a href="CASE_STUDY.md">Case Study</a> ·
    <a href="INSIGHTS.md">Key Insights</a> ·
    <a href="DEMO_WALKTHROUGH.md">Walkthrough</a>
  </p>
</p>

---

> **Try it first:** the [live dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app) runs on the bundled demo database —
> 29,531 real CPCB daily records across 26 cities and 78,774 hourly readings, with
> precomputed XGBoost forecasts for the historical demo. No signup or setup.

---

## Key Results

Forecast error (MAPE, lower is better) from a rolling backtest on held-out
periods — never on data the models trained on. **Persistence** means simply
assuming tomorrow looks like today.

| City | 1 day | 3 days | 7 days | 14 days |
|---|---:|---:|---:|---:|
| Delhi | 15.07 / 16.25 | 30.61 / 31.30 | 37.02 / 36.27 | 47.14 / 39.79 |
| Mumbai | 13.28 / 13.12 | 36.27 / 24.66 | 33.24 / 26.78 | 46.30 / 31.13 |
| Bengaluru | 11.22 / 10.03 | 17.08 / 15.40 | 18.61 / 17.52 | 21.37 / 19.21 |
| Chennai | 22.86 / 17.77 | 41.46 / 26.55 | 47.62 / 30.66 | 49.02 / 32.64 |
| Hyderabad | 14.44 / 12.66 | 32.02 / 24.41 | 35.32 / 30.45 | 41.28 / 31.95 |
| Kolkata | 17.33 / 17.47 | 39.01 / 27.49 | 36.39 / 30.67 | 36.93 / 38.27 |

Each cell shows XGBoost MAPE / persistence MAPE in percent. Persistence had lower MAPE in 20 of 24 city–horizon comparisons. XGBoost had lower MAPE for Delhi at 1 and 3 days and Kolkata at 1 and 14 days. These are point estimates from historical backtests. See the [evaluation report](docs/ml_evaluation_report.md) for methodology and the [saved values](data/backtest_results.json) for sample counts.

The bundled forecasts are historical demonstrations anchored to observed CPCB data through July 2020. Synthetic data through 2024 can be enabled separately.

### Delhi weather experiment

A separate paired test added lagged ERA5 weather to the AQI-only XGBoost benchmark. Weather-aware MAE was about 2% higher at both horizons, so the dashboard and API continue to use the existing model. See the [Delhi weather benchmark](docs/delhi_weather_benchmark.md) for the comparison, data, and reproduction command.

### Why an earlier version claimed 0.8–3.2%

Two engineered features leaked the target into the inputs:

- `aqi_city_zscore` was *(today's AQI − city mean) ÷ city std* — an invertible
  function of the value being predicted, correlating **1.000** with it.
- Rolling means such as `aqi_roll3_mean` used windows that **included the
  current day**.

The forecast also held every feature at its last observed value, returning the
same number for every future day. Both are fixed, and
[`tests/test_backtesting.py`](tests/test_backtesting.py) fails if either
regresses.

---

## Features

- **6-page analytics dashboard** — Executive summary, trends, pollutant drill-down, city deep-dive, data quality, ML forecasting
- **Direct per-horizon XGBoost models** — 66 leakage-checked features per city, one model per forecast horizon, benchmarked against persistence and climatology
- **Data provenance** — Every row tagged as real/synthetic with source tracking
- **REST API** — FastAPI with `/v2/forecast/{city}?days=7` for the dashboard’s XGBoost forecast and persistence baseline. Supported horizons are 1, 3, 7, and 14 days. The response includes the last observed AQI date. The legacy `/forecast/{city}` endpoint is deprecated and retains its original response.
- **159 tests** across 10 files, including regression tests that fail if target leakage returns
- **Runs three ways** — hosted on Streamlit Cloud with zero setup, `docker compose up` for the full PostgreSQL stack, or a bare clone against the bundled SQLite database

---

## Architecture

```
┌──────────────┐    ┌─────────────┐    ┌──────────────────┐
│  CPCB CSVs   │    │  OpenAQ API │    │  Synthetic Data  │
│  250MB, 5 f. │    │  (real-time)│    │  (fallback)      │
└──────┬───────┘    └──────┬──────┘    └────────┬─────────┘
       │                   │                    │
       └───────────────────┼────────────────────┘
                           ▼
              ┌────────────────────────┐
              │   PostgreSQL (5 tables) │
              │  city_measurements      │
              │  city_hourly           │    ← 700k+ rows, provenance-tracked
              │  station_day, stations │
              └───┬────────────────┬───┘
                  │                │
         ┌────────▼───┐    ┌──────▼────────┐
         │  Dashboards │    │  FastAPI API  │
         │  Streamlit  │    │  /v2/forecast │
         │  :8501      │    │  /validate    │
         └──────┬──────┘    └──────┬────────┘
                │                  │
         ┌──────▼──────────────────▼──────────┐
         │         ML Forecasting Layer        │
         │                                     │
         │   feature_engineering (66 feats)    │
         │   → ml_pipeline (time split)        │
         │   → model_training (XGB, RF, MA)    │
         │   → forecasting_service (inference) │
         └─────────────────────────────────────┘
```

**Data flow:** Raw CSVs/APIs → `seed_data.py` → PostgreSQL → `lib/` processing → Dashboard/API/Forecast

---

## Tech Stack

| Layer | Technology |
|-------|-----------|
| Models | XGBoost, scikit-learn (Random Forest), Prophet |
| Dashboard | Streamlit + matplotlib |
| API | FastAPI + uvicorn |
| Database | PostgreSQL in Docker; bundled SQLite for the hosted demo (SQLAlchemy) |
| Data | pandas, numpy |
| Infrastructure | Docker, Docker Compose |
| CI/CD | GitHub Actions (pytest, ruff) |
| Testing | pytest, pytest-cov (159 tests) |

---

## Quick Start

```bash
# Docker (easiest — no local PostgreSQL needed)
git clone https://github.com/PaddyCH96/india-aqi-forecasting.git
cd india-aqi-forecasting
docker compose up --build
# Dashboard at http://localhost:8501

# Or with API:
docker compose --profile api up --build
# API docs at http://localhost:8000/docs
```

### Data in a fresh clone

A read-only SQLite database ships with the repo at `data/aqi_demo.db` (9.8 MB):

| Rows | Source | Cities |
|------|--------|--------|
| 29,531 | CPCB daily city aggregates (real) | 26 |
| 9,870 | synthetic fallback, tagged `is_synthetic` | 6 |

With no `AQI_DB_URL` set the app uses that file, so `streamlit run scripts/dashboard.py`
works on a fresh clone with no database server. Set `AQI_DB_URL` to point at PostgreSQL
instead — Docker and the Render blueprint both do.

Real rows are shown by default; synthetic rows are excluded until you tick
*"Include synthetic data"* in the sidebar, or pass `?use_synthetic=true` to the API.
That separation is enforced in SQL, not assumed.

The larger hourly and station-level extracts (`city_hour.csv` at 707,875 rows,
`station_hour.csv` at ~4M) are not committed — they are too large for the repo. The headline record count comes from the full extracts.

**Data attribution:** air quality measurements are published by the Central Pollution
Control Board (CPCB), Government of India.

### Deploy your own (free)

**Streamlit Community Cloud** — free, no card, no expiry:

1. [share.streamlit.io](https://share.streamlit.io) -> sign in with GitHub
2. **New app** -> this repo -> branch `main`
3. Main file path: `scripts/dashboard.py`
4. **Deploy**

No database or secrets to configure — the bundled `data/aqi_demo.db` is used
automatically. Apps sleep after ~7 days idle and wake on the next visit.

**Render** — if you want PostgreSQL and the REST API, `render.yaml` is a Blueprint:
Render dashboard -> New -> Blueprint -> this repo -> Apply. Note that Render's free
PostgreSQL instances expire after 30 days.

### Local Setup

```bash
# From the repository root, using Python 3.12
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run scripts/dashboard.py
```

For the API, activate the same environment in another terminal and run:

```bash
uvicorn scripts.api:app --host 127.0.0.1 --port 8000
```

With the API running, fetch the three-day historical demo for Delhi:

```bash
curl -fsS 'http://127.0.0.1:8000/v2/forecast/Delhi?days=3'
```

The SQLite demo is selected automatically when `AQI_DB_URL` is unset.

---

## Dashboard Pages

| # | Page | What It Shows |
|---|------|-------------|
| 1 | Executive Summary | National snapshot, KPI cards, city ranking |
| 2 | Historical Trends | Multi-city trends, seasonal decomposition, monthly averages |
| 3 | Pollutant Drill-Down | Per-pollutant distributions, 9×9 correlation matrix, diurnal patterns |
| 4 | City Deep-Dive | Single-city history, year-over-year bars, pollutant summary table |
| 5 | Data Quality | Missing data heatmap, completeness warnings by city |
| 6 | Forecasting | 1-, 3-, 7-, and 14-day XGBoost forecasts, persistence baseline, and measured backtest errors |

---

## Key Insights

- **Delhi is an extreme outlier** — mean AQI 259.5 is about 1.85× Kolkata’s 140.6 in the exploratory dataset
- **PM2.5 and AQI have a same-day correlation of 0.97** in the exploratory analysis
- **Mumbai has a monitoring crisis** — 61% of daily AQI records missing, worst of 26 cities
- **Winter pollution penalty varies by geography** — 2.5× in the north, 1.3× in the south

---

## Project Structure

```
├── lib/                 # Shared library (12 modules)
│   ├── config.py        #   Constants
│   ├── db.py            #   Parameterized SQL queries
│   ├── feature_engineering.py  # 66 features per city
│   ├── model_training.py       # 5 model trainers
│   ├── forecasting_service.py  # Inference for dashboard
│   ├── charts.py, analysis.py  # Visualization + EDA
│   └── ...                     # metrics, aqi, models, utils, logging
├── scripts/             # Runnable applications
│   ├── dashboard.py     #   6-page unified dashboard
│   ├── api.py           #   FastAPI REST API
│   ├── seed_data.py     #   Database bootstrap
│   └── ingest_hourly.py #   Hourly data pipeline
├── tests/               # 159 tests
├── docs/                # Architecture, EDA, deployment, ML eval
├── models/              # (generated) legacy single-model artefacts, not used by the forecast
├── CASE_STUDY.md        # Portfolio narrative
├── INSIGHTS.md          # Top 5 findings with evidence
└── Dockerfile + docker-compose.yml
```

---

## Reading Order for Recruiters

1. **[Case Study](CASE_STUDY.md)** — Narrative overview of the project (10 min read)
2. **[Key Insights](INSIGHTS.md)** — Five defensible findings with evidence (5 min read)
3. **[Live dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app)** — the running system, no setup required
4. **Code** — `lib/` for core logic, `tests/` for test coverage

---

*Bundled demo database: CPCB daily records 2015-01 to 2020-07 across 26 cities, hourly readings 2019-01 to 2020-07 for six cities, plus a synthetic 2020-07 to 2024-12 series tagged `is_synthetic`. Headline figures (700K+ records, 12 pollutants, 5.5 years) come from the full CPCB extract, which is not committed. Built with open data and open source.*
