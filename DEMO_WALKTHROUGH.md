# 2-Minute Demo Walkthrough

A scripted flow to show the system to recruiters, interviewers, or stakeholders.

---

## Setup

Open the [hosted dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app) or follow the [local setup](README.md#local-setup) with the bundled SQLite database.

---

## Flow (:00–:10) — Start → Dashboard Loads

> "This dashboard analyzes air quality across 26 Indian cities using 5.5 years of CPCB data. I built the full pipeline — from raw CSV files to ML forecasting — as an end-to-end portfolio project."

**Action:** The dashboard loads showing Page 1 (Executive Summary). Six cities are pre-selected in the sidebar. KPI cards show city count, date range, total rows, and highest/lowest averages.

---

## Flow (:15–:45) — City Comparison Insight

> "The first thing you notice: **Delhi is in a different league**. Its average AQI in this data is about 260 versus about 141 for Kolkata."

**Action:** Scroll down to the city ranking bar chart. Point to Delhi's bar vs Kolkata/Bengaluru. Then click Page 2 (Historical Trends).

---

## Flow (:50–1:10) — Seasonal Trend

> "The seasonal pattern is striking. Northern cities like Delhi see winter AQI spike to 2.5× summer levels — temperature inversions trap pollutants. Southern cities like Bengaluru have much milder variation — about 1.3×. **Pollution in India is geographically determined, and national policies miss this.**"

**Action:** On Page 2, show the seasonal box plots for Delhi vs Bengaluru. Point to the winter/summer ratio chart.

---

## Flow (1:15–1:40) — ML Forecast

> "This is a historical forecast demonstration using CPCB data through July 2020. In Delhi, XGBoost posted 15.07% one-day backtest error against 16.25% for persistence. At 14 days the baseline performed better. Across the full benchmark, persistence led in 20 of 24 comparisons."

**Action:** Scroll to AQI Forecasting, select Delhi, and set the horizon to 3 days. Show the observed readings, model forecast, and persistence line. Use the backtest table to compare model and baseline errors.

---

## Flow (1:45–2:00) — Key Insight + Close

> "The PM2.5 and AQI correlation is a same-day relationship. I evaluated forecast performance separately using held-out observations and a simple baseline."

**Action:** Click Page 3 (Pollutant Drill-Down). Show the correlation heatmap — point to PM2.5 ↔ AQI at 0.97. Then stop.

---

## Summary for Interviewer

> "I built this as a complete data project: ingestion from government CSVs and APIs, data quality auditing with provenance tracking, 15-function EDA library, 5-model ML pipeline with feature engineering, an interactive dashboard, and a REST API — with Docker and automated checks. The code, case study, and insights are all on GitHub."

---

## Quick Reference — Where to Find Things

| Need This | Go Here |
|-----------|---------|
| Narrative overview | `CASE_STUDY.md` |
| Top 5 insights | `INSIGHTS.md` |
| ML performance | `docs/ml_evaluation_report.md` |
| Architecture | `docs/architecture.md` |
| Data quality audit | `docs/data_quality_report.md` |
| EDA findings | `docs/eda_report.md` |
| Run live demo | [Hosted dashboard](https://india-aqi-forecasting-ujpesuvlw7zjgysapt8ff8.streamlit.app) |
