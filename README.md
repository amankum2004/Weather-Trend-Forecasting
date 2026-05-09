# 🌦️ Global Weather Repository – Trend Forecasting & Analysis

> **PM Accelerator – Advanced Data Science Technical Assessment**

---

## 🚀 PM Accelerator Mission

> *PM Accelerator is on a mission to empower the next generation of product leaders.
> We bridge the gap between aspiring and experienced product managers by providing
> immersive, real-world training, mentorship from industry veterans, and direct
> pathways into top-tier product roles. We also run a non-profit initiative — PMA KIDS —
> committed to offering free Product Management education to teenagers from underserved
> families, with the goal of establishing 200 schools worldwide over the next 20 years
> to foster a diverse landscape in the tech industry.*
>
> — [pmaccelerator.io](https://www.pmaccelerator.io/)

---

## 📋 Overview

End-to-end weather trend forecasting and analysis on the
[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
dataset — 128,638 records across 41 features covering worldwide cities.

The project covers the full data science pipeline: cleaning → EDA → anomaly detection →
time-series forecasting → climate analysis → air quality → feature importance → spatial analysis.

---

## 🗂️ Repository Structure

```
weather-forecasting-assessment/
├── README.md                        ← This file
├── requirements.txt                 ← Python dependencies
├── weather_analysis.py              ← Main analysis script (all tasks)
├── GlobalWeatherRepository.csv      ← Raw dataset (download from Kaggle)
└── outputs/
    ├── index.html                   ← Full HTML report/dashboard (open in browser)
    ├── figures/                     ← 20 publication-quality plots + 1 interactive HTML
    │   ├── 01_temperature_distribution.png
    │   ├── 02_precipitation_analysis.png
    │   ├── 03_correlation_heatmap.png
    │   ├── 04_weather_conditions.png
    │   ├── 05_wind_direction_polar.png
    │   ├── 06_humidity_vs_temp.png
    │   ├── 07_temp_by_country.png
    │   ├── 08_anomaly_detection.png
    │   ├── 09_acf_pacf.png
    │   ├── 10_forecast_comparison.png
    │   ├── 11_model_metrics.png
    │   ├── 12_climate_by_country.png
    │   ├── 13_annual_temp_anomaly.png
    │   ├── 14_air_quality_correlations.png
    │   ├── 15_pm25_by_country.png
    │   ├── 16_feature_importance.png
    │   ├── 17_latitude_vs_temperature.png
    │   ├── 18_world_temperature_map.png
    │   ├── 19_choropleth_temperature.html  ← Interactive map
    │   └── 20_geographical_patterns.png
    └── data/
        ├── cleaned_data.csv
        ├── model_metrics.csv
        ├── feature_importance.csv
        └── summary_statistics.csv
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/<your-username>/weather-forecasting-assessment.git
cd weather-forecasting-assessment
```

### 2. Download the dataset
Download `GlobalWeatherRepository.csv` from
[Kaggle](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
and place it in the project root.

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

> **Note:** TensorFlow (LSTM) and Prophet are optional. The script runs without them
> and skips only those model sections.

### 4. Run the full analysis
```bash
python weather_analysis.py
```

All figures → `outputs/figures/` · Data artifacts → `outputs/data/`

### 5. View the report
Open `index.html` in any browser, or visit your GitHub Pages URL once deployed.

---

## 📊 Methodology

### 1. Data Cleaning & Preprocessing
- Parse `last_updated` into year, month, hour, dayofyear
- Drop rows with missing `temperature_celsius` (target variable)
- Impute numeric NaNs with column median; categorical NaNs with mode
- Remove outliers via IQR (1st–99th percentile) on temperature
- Normalize 8 numeric features with `StandardScaler` (scaled copies added with `_scaled` suffix)

### 2. Exploratory Data Analysis
7 visualizations covering:
- Temperature distribution (histogram + monthly averages)
- Precipitation distribution and monthly totals
- Pearson correlation heatmap (11 features)
- Top 15 weather condition labels
- Wind rose (16 compass directions)
- Humidity vs temperature scatter (colored by precipitation)
- Country-level temperature box plots (top 20 countries)

### 3. Anomaly Detection
- **Isolation Forest** (multivariate, 5 features, contamination=0.02) — flags ~2% of records
- **Z-score** (univariate on temperature, |z| > 3 threshold)
- Anomalies visualized in feature space and score distribution

### 4. Time-Series Preparation
- Resample to hourly then daily mean; linear interpolation for gaps
- ADF stationarity test to determine differencing order
- ACF/PACF plots for ARIMA order selection → ARIMA(2,1,2)
- Train/test split: last 30 days held out

### 5. Forecasting Models

| Model | Type | Notes |
|-------|------|-------|
| Rolling Mean | Baseline | 7-day window |
| ARIMA(2,1,2) | Statistical | Order from ACF/PACF |
| Prophet | Statistical+ML | Daily + yearly seasonality |
| Random Forest | ML | 200 trees, 14 lag features + rolling stats |
| Gradient Boosting | ML | 200 trees, max_depth=4 |
| LSTM | Deep Learning | 2 layers, 30-step input window |
| **Ensemble** | **Combined** | **Inverse-RMSE weighted average** |

Metrics: MAE, RMSE, R² — saved to `outputs/data/model_metrics.csv`

### 6. Climate Analysis
- Monthly climatology per country (top 5 by record count)
- Annual temperature anomaly relative to dataset mean

### 7. Environmental Impact – Air Quality
- PM2.5 vs 6 weather variables (scatter + Pearson r + p-value)
- Country-level PM2.5 ranking (top 15)
- Pollutants analyzed: PM2.5, PM10, CO, Ozone, NO₂, SO₂

### 8. Feature Importance
- Random Forest MDI (Mean Decrease in Impurity)
- Pearson correlation with temperature
- Month and hour are top predictors (seasonal + diurnal cycles)

### 9. Spatial & Geographical Analysis
- Latitude vs temperature regression (colored by PM2.5)
- World bubble map (lon/lat, color = avg temp)
- Interactive Plotly choropleth (`19_choropleth_temperature.html`)
- Continental box plots for temperature, humidity, precipitation, PM2.5

---

## 📈 Key Findings

- **Temperature** follows a near-normal distribution (~18°C global mean) with strong seasonal cycles
- **Ensemble model** consistently outperforms individual models by combining ARIMA's linear autocorrelation capture with ML non-linear pattern recognition
- **Latitude** has a strong negative correlation with temperature (~−0.5°C per degree)
- **PM2.5** increases with temperature/UV and decreases with humidity/precipitation (wet deposition)
- **~2% of records** are anomalous — clustering at extreme temperature + low humidity (heat-wave/desert conditions)
- **Asia** shows the widest temperature variance; **Africa** has the highest median temperature

---

## 🛠️ Dependencies

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
statsmodels>=0.14
scipy>=1.11
prophet>=1.1          # optional – Prophet forecasting
tensorflow>=2.13      # optional – LSTM model
plotly>=5.15          # optional – interactive choropleth map
```

---

## 📬 Submission

Submitted as part of the PM Accelerator Advanced Data Science Technical Assessment.
Repository set to **public** for evaluation.

**Report:** Open `index.html` in a browser (or via GitHub Pages) for the full dashboard
with all analyses, visualizations, model evaluations, and insights.
