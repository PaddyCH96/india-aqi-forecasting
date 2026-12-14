# Key Insights: India Air Quality

---

## 1. Delhi is an extreme outlier — highest mean AQI in the dataset

**Evidence:**
- Mean AQI: Delhi 259.5 (next: Kolkata 140.6, Lucknow 137.7)
- Delhi winter AQI averages ~350 (Very Poor), summer ~180 (Moderate)
- 99.5% AQI coverage across 5.5 years — the most complete record of any city
- Highest recorded AQI: 716 (Well beyond CPCB "Severe" threshold of 500)

**Why it matters:** Delhi's pollution is not incremental — it operates in a different regime from every other Indian city. Urban planning interventions that work in Bengaluru or Chennai have no analog for Delhi. Any national policy must treat Delhi as a separate case requiring disproportionate resources.

---

## 2. PM2.5 and AQI are strongly associated on the same day

The exploratory correlation between PM2.5 and AQI was **0.97**. This measures a same-day relationship. Forecasting value would need to be measured using lagged PM2.5 on held-out observations.

---

## 3. Mumbai has critically broken air quality monitoring — 61.4% missing AQI data, worst of 26 cities

**Evidence:**
- Mumbai AQI coverage: 38.6% (vs Delhi 99.5%, Bengaluru 95.1%)
- Mumbai hourly AQI coverage: 37.7%
- Only CO is well-measured (98.8%) — all other pollutants have ~40% or less

**Why it matters:** India's financial capital has the worst air quality monitoring of any major city. Policy decisions about Mumbai's air quality are being made with 60% less data than comparable cities. The gap isn't just about sensors — it's about the ability to make evidence-based decisions. This is a monitoring infrastructure failure, not a data collection oversight.

---

## 4. Pollution is 1.5–2.5× worse in winter — but the ratio varies predictably by geography

**Evidence:**
- Northern cities (Delhi, Lucknow, Patna): Winter/summer ratio 1.8–2.5×
- Southern cities (Bengaluru, Chennai, Hyderabad): Winter/summer ratio ~1.3×
- Coastal cities show muted seasonal variation
- Winter peak driven by: temperature inversion trapping pollutants, increased biomass burning, lower mixing height
- Monsoon (Jun-Sep) provides temporary relief across all cities

**Why it matters:** This is not uniform — the winter penalty is geographically determined. Northern cities need aggressive pre-winter mitigation (crop stubble management, construction bans, traffic restrictions). Southern cities need year-round strategies. Blanket national policies miss this distinction.

---

## 5. Persistence led the XGBoost benchmark

Persistence had lower MAPE in 20 of 24 city–horizon comparisons. XGBoost had lower MAPE for Delhi at 1 and 3 days and Kolkata at 1 and 14 days. These are point estimates from historical backtests.

See the [evaluation report](docs/ml_evaluation_report.md) for the full comparison and the [saved backtest](data/backtest_results.json) for per-cell sample counts.
