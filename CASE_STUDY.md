# India Air Quality: From Sparse Data to City-Level Forecasting

*An end-to-end data engineering and ML case study across 26 Indian cities, 12 pollutants, and 5.5 years of measurements.*

---

## Problem

India is home to 22 of the world's 30 most polluted cities. Yet public air quality data is fragmented across agencies, inconsistent in quality, and almost never used for forward-looking analysis.

Urban planners, real estate developers, and policymakers need to answer:
- Which cities are getting worse — and how fast?
- When will pollution spike next season?
- Can we predict AQI accurately enough to act on it?

The data exists. But it's messy, incomplete, and locked in government CSV files.

---

## Why It Matters

Air pollution in India is not just a health crisis — it's an economic one:
- **Real estate:** Premium housing in polluted cities faces depreciation pressure
- **Workforce:** Poor AQI reduces productivity and drives talent to cleaner cities
- **Policy:** Cities spend billions on mitigation but lack tools to measure effectiveness
- **Planning:** Urban expansion decisions rarely consider air quality trajectories

A system that can ingest, clean, analyze, and forecast air quality data turns a public dataset into a decision-support tool.

---

## The Data System

**Source:** CPCB (Central Pollution Control Board) — 5 files, 250 MB compressed, publicly available

| Dataset | Rows | Coverage | Quality |
|---------|------|----------|---------|
| `city_day.csv` | 29,531 | 26 cities, 2015–2020 | Clean (0 duplicates, 0 timestamp errors) |
| `city_hour.csv` | 707,875 | 26 cities, hourly | Medium coverage, 992 gaps >2h detected |
| `station_day.csv` | 108,035 | 110 stations | High quality |
| `station_hour.csv` | ~4M | 110 stations, hourly | Largest, but 209 MB |
| `stations.csv` | 230 | Station metadata | Static reference |

**Data quality realities:**

- **Mumbai** has only 38.6% AQI coverage — worst of any city. 61% of days have no reading.
- **Xylene** is 61% missing across all cities — dropped from modeling.
- **AQI bucket labels** perfectly match computed values — zero errors.
- **PM2.5** had a same-day correlation of 0.97 with AQI in the exploratory analysis. That statistic measures association in the observed data.
- After feature engineering (lags, rolling windows), Mumbai goes from 2,009 daily rows to only 227 usable training samples.

**Data provenance:** Every row is flagged `is_synthetic` (True/False) with a `data_source` column. All queries default to real data only — synthetic must be explicitly opted into.

**Quote from the data quality audit:**
> "Mumbai has critically low coverage. Only CO is well-measured. All other pollutants have ~40% or less coverage. This is the single largest data quality issue in the system."

---

## The Analytics System

Built a 6-page interactive dashboard covering:

1. **Executive Summary** — National snapshot, KPI cards, city ranking
2. **Historical Trends** — Multi-city trends over time, seasonal decomposition
3. **Pollutant Drill-Down** — Per-pollutant distributions, correlation matrices
4. **City Deep-Dive** — Single-city analysis with year-over-year comparisons
5. **Data Quality** — Missing data heatmaps, completeness warnings
6. **Forecasting** — historical XGBoost forecasts compared with persistence

**Key analytical findings from EDA:**

- **Delhi is an outlier** — mean AQI 259.5, which is about 1.85× as high than the next city (Kolkata, 140.6). Its winter AQI averages ~350.
- **70% of days** across all cities fall in "Moderate" or worse category. Only 16.4% of days are "Satisfactory" or better.
- **Winter is 1.5–2.5× worse** than summer for northern cities, but only ~1.3× for southern cities — a geographically determined pattern.
- **Weekend AQI is 5–10% lower** across most cities, strongest in traffic-dominated Delhi and Mumbai.
- **PM2.5 ↔ AQI: r = 0.97.** PM2.5 ↔ O3: r = 0.08. These pollutants operate independently.

---

## Forecasting benchmark

Each forecast horizon has its own XGBoost model. The evaluation uses expanding training windows and 90-day held-out blocks. For every forecast origin, XGBoost, persistence (carry forward the last AQI), and seasonal climatology are scored on the same observations. The earlier evaluation leaked the target through same-day normalization and rolling features. The corrected benchmark uses information available at the forecast origin.

Persistence had lower MAPE in 20 of 24 city–horizon comparisons. XGBoost had lower MAPE for Delhi at 1 and 3 days and Kolkata at 1 and 14 days. These are point estimates from historical backtests.

Delhi had the largest one-day improvement, with 15.07% model MAPE versus 16.25% for persistence. At 14 days the Delhi model reached 47.14%, versus 39.79% for persistence. See the [evaluation report](docs/ml_evaluation_report.md) and [saved results](data/backtest_results.json).

The bundled forecasts are historical demonstrations anchored to observed CPCB data through July 2020. Synthetic data through 2024 can be enabled separately.

---

## System Architecture

```
CPCB CSVs ──► seed_data.py ──► PostgreSQL ──┬──► Dashboard (Streamlit :8501)
                                          ├──► REST API (FastAPI :8000)
                                                   └──► ML Pipeline ──► Forecast
                                                        │
                                                    lib/feature_engineering.py
                                                    lib/ml_pipeline.py
                                                    lib/model_training.py
                                                    lib/model_evaluation.py
                                                    lib/forecasting_service.py
```

**Tech stack:** Python (+ Prophet, XGBoost, scikit-learn) · PostgreSQL · Streamlit · FastAPI · Docker · GitHub Actions · pytest

[CI](https://github.com/PaddyCH96/india-aqi-forecasting/actions/workflows/test.yml) runs pytest, builds Docker, and checks API output against the dashboard’s bundled forecast values.

---

## Limitations

- **No real data beyond 2020** — CPCB dataset ends July 2020. Synthetic data extends to 2024 for demo purposes but is AQI-only (no multi-pollutant).
- **Missing observations** reduce usable training and evaluation data.
- **Weather variables** are absent from the current model. Their effect on forecast skill remains unmeasured.
- **No hyperparameter tuning** — default XGBoost parameters were used for consistency.

---

## Future Improvements

1. **OpenAQ extension** — fetch 2020–2024 real data to replace synthetic and extend test sets
2. **Hyperparameter tuning** per city (Optuna/Ray Tune)
3. **Forecast uncertainty** — evaluate interval coverage on held-out blocks
4. **SHAP explanations** — explain individual high-AQI predictions
5. **Weather integration** — add temperature/humidity/wind from Open-Meteo
6. **Station-level models** — leverage 108K station-day records for finer-grained predictions
7. **Anomaly detection** — flag Diwali, stubble burning, and other extreme events
8. **CI/CD deployment** — auto-retrain on new data

---

*Built with CPCB open data, Prophet, XGBoost, Streamlit, and PostgreSQL.*
*All code, analysis, and documentation at [github.com/PaddyCH96/india-aqi-forecasting](https://github.com/PaddyCH96/india-aqi-forecasting)*
