# 🌦️ Global Weather Repository – Trend Forecasting & Analysis

> **PM Accelerator – Advanced Data Science Technical Assessment**

---

## 📋 Overview

This project performs end-to-end weather trend forecasting and analysis on the
[Global Weather Repository](https://www.kaggle.com/datasets/nelgiriyewithana/global-weather-repository)
dataset (128,638 records across 41 features covering worldwide cities).

### PM Accelerator Mission
> *PM Accelerator is on a mission to empower the next generation of product leaders. We bridge the gap between aspiring and experienced product managers by providing immersive, real-world training, mentorship from industry veterans, and direct pathways into top-tier product roles.*

---

## 🗂️ Repository Structure

```
weather-forecasting-assessment/
├── README.md
├── requirements.txt
├── weather_analysis.py          ← Main analysis script (all tasks)
├── report.tex                   ← LaTeX source for the full report
├── GlobalWeatherRepository.csv  ← Raw dataset (download from Kaggle)
└── outputs/
    ├── figures/                 ← 20 publication-quality plots (auto-generated)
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

> **Note:** TensorFlow (LSTM) and Prophet are optional. The script will run
> without them and skip only those model sections.

### 4. Run the full analysis
```bash
python weather_analysis.py
```

All figures are saved to `outputs/figures/` and data artifacts to `outputs/data/`.

### 5. Compile the LaTeX report (optional)
```bash
pdflatex report.tex
pdflatex report.tex   # run twice for correct references
```

---

## 📊 What the Script Does

| Section | Task |
|---------|------|
| **1. Data Cleaning** | Parse datetimes, impute missing values, remove outliers, scale features |
| **2. EDA** | Temperature/precipitation distributions, correlation heatmap, wind rose, scatter plots |
| **3. Anomaly Detection** | Isolation Forest (multivariate) + Z-score (univariate) |
| **4. Time-Series Prep** | Resample to daily, ADF stationarity test, ACF/PACF |
| **5. Forecasting** | Baseline, ARIMA, Prophet, Random Forest, Gradient Boosting, LSTM, **Ensemble** |
| **6. Climate Analysis** | Monthly climatology per country, annual temperature anomaly |
| **7. Environmental Impact** | PM2.5 vs weather parameters, country-level air quality ranking |
| **8. Feature Importance** | RF MDI + Pearson correlation |
| **9. Spatial Analysis** | Latitude-temperature regression, world temperature bubble map |
| **10. Geographical Patterns** | Continental box plots (temp, humidity, precip, PM2.5) |

---

## 🤖 Models Built

| Model | Type | Notes |
|-------|------|-------|
| Rolling Mean | Baseline | 7-day window |
| ARIMA(2,1,2) | Statistical | Order from ACF/PACF |
| Prophet | Statistical + ML | Yearly + daily seasonality |
| Random Forest | ML | 14 lag features + rolling stats |
| Gradient Boosting | ML | Same feature set as RF |
| LSTM | Deep Learning | 30-day input window, 2 layers |
| **Ensemble** | **Combined** | **Inverse-RMSE weighted average** |

---

## 📈 Key Outputs (20 Figures)

| # | Filename | Description |
|---|----------|-------------|
| 01 | `01_temperature_distribution.png` | Global temp histogram + monthly averages |
| 02 | `02_precipitation_analysis.png` | Precipitation distribution + monthly totals |
| 03 | `03_correlation_heatmap.png` | Pearson correlation matrix |
| 04 | `04_weather_conditions.png` | Top 15 condition labels |
| 05 | `05_wind_direction_polar.png` | Wind rose |
| 06 | `06_humidity_vs_temp.png` | Humidity vs temperature scatter |
| 07 | `07_temp_by_country.png` | Country-level temperature box plots |
| 08 | `08_anomaly_detection.png` | Isolation Forest anomaly visualization |
| 09 | `09_acf_pacf.png` | Autocorrelation / partial autocorrelation |
| 10 | `10_forecast_comparison.png` | All model forecasts vs actuals |
| 11 | `11_model_metrics.png` | MAE / RMSE / R² comparison bar chart |
| 12 | `12_climate_by_country.png` | Monthly climatology (top 5 countries) |
| 13 | `13_annual_temp_anomaly.png` | Year-by-year temperature anomaly |
| 14 | `14_air_quality_correlations.png` | PM2.5 vs 6 weather variables |
| 15 | `15_pm25_by_country.png` | Country-level PM2.5 ranking |
| 16 | `16_feature_importance.png` | RF MDI + Pearson importance |
| 17 | `17_latitude_vs_temperature.png` | Latitude-temperature regression |
| 18 | `18_world_temperature_map.png` | World bubble map |
| 19 | `19_choropleth_temperature.html` | Interactive choropleth (Plotly) |
| 20 | `20_geographical_patterns.png` | Continental weather patterns |

---

## 🛠️ Dependencies

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
seaborn>=0.12
scikit-learn>=1.3
statsmodels>=0.14
prophet>=1.1          # optional
tensorflow>=2.13      # optional (LSTM)
plotly>=5.15          # optional (interactive map)
scipy>=1.11
```

---

## 📝 Report

The full analysis, methodology, and results are documented in `report.tex`.
Compile it with `pdflatex` to generate `report.pdf`.

---

## 📬 Contact

Submitted as part of the PM Accelerator Data Science Technical Assessment.
Repository set to **public** for evaluation. Please reach out via the submission
form with any questions.