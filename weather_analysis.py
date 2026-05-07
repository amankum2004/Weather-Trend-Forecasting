"""
=============================================================
 Global Weather Repository – Complete Tech Assessment
 PM Accelerator | Advanced Data Science Assessment
=============================================================
 Covers:
   • Data Cleaning & Preprocessing
   • Exploratory Data Analysis (EDA) + Anomaly Detection
   • Time-Series Forecasting (ARIMA, Prophet, LSTM, Ensemble)
   • Climate Analysis, Environmental Impact, Feature Importance
   • Spatial / Geographical Analysis
   • All plots saved to ./outputs/figures/
=============================================================
"""

import os, warnings, logging
warnings.filterwarnings("ignore")
logging.getLogger("prophet").setLevel(logging.WARNING)
logging.getLogger("cmdstanpy").setLevel(logging.WARNING)

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm
import seaborn as sns

from scipy import stats
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import IsolationForest, RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance

import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf

# ── Optional heavy imports ──────────────────────────────────
try:
    from prophet import Prophet
    PROPHET_OK = True
except ImportError:
    PROPHET_OK = False
    print("[WARN] Prophet not installed – skipping Prophet model.")

try:
    import tensorflow as tf
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import LSTM, Dense, Dropout
    LSTM_OK = True
except ImportError:
    LSTM_OK = False
    print("[WARN] TensorFlow not installed – skipping LSTM model.")

try:
    import plotly.express as px
    import plotly.graph_objects as go
    PLOTLY_OK = True
except ImportError:
    PLOTLY_OK = False
    print("[WARN] Plotly not installed – skipping interactive maps.")

# ── Output directories ──────────────────────────────────────
os.makedirs("outputs/figures", exist_ok=True)
os.makedirs("outputs/models",  exist_ok=True)
os.makedirs("outputs/data",    exist_ok=True)

PALETTE   = "husl"
FIG_DPI   = 150
DATA_PATH = "GlobalWeatherRepository.csv"

# ==============================================================
# 0.  LOAD DATA
# ==============================================================
print("\n" + "="*60)
print("  LOADING DATA")
print("="*60)

df = pd.read_csv(DATA_PATH)
print(f"Shape  : {df.shape}")
print(f"Columns: {list(df.columns)}\n")

# ==============================================================
# 1.  DATA CLEANING & PREPROCESSING
# ==============================================================
print("="*60)
print("  1. DATA CLEANING & PREPROCESSING")
print("="*60)

# --- 1a. Parse datetime ---
df["last_updated"] = pd.to_datetime(df["last_updated"], errors="coerce")
df["date"]   = df["last_updated"].dt.date
df["year"]   = df["last_updated"].dt.year
df["month"]  = df["last_updated"].dt.month
df["hour"]   = df["last_updated"].dt.hour
df["dayofyear"] = df["last_updated"].dt.dayofyear

# --- 1b. Missing values ---
miss = df.isnull().sum()
miss_pct = (miss / len(df) * 100).round(2)
miss_df = pd.DataFrame({"missing": miss, "pct": miss_pct}).query("missing > 0")
print("Missing values:\n", miss_df)

# Drop rows where the target (temperature) is missing
df.dropna(subset=["temperature_celsius", "last_updated"], inplace=True)

# Fill numeric NaNs with column median
num_cols = df.select_dtypes(include=np.number).columns
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

# Fill categorical NaNs with mode
cat_cols = df.select_dtypes(include="object").columns
for c in cat_cols:
    df[c].fillna(df[c].mode()[0], inplace=True)

print(f"\nAfter cleaning – shape: {df.shape}")

# --- 1c. Outlier removal via IQR on temperature ---
Q1 = df["temperature_celsius"].quantile(0.01)
Q3 = df["temperature_celsius"].quantile(0.99)
before = len(df)
df = df[(df["temperature_celsius"] >= Q1) & (df["temperature_celsius"] <= Q3)]
print(f"Outliers removed (IQR 1–99%): {before - len(df)} rows")

# --- 1d. Normalization (keep original; add scaled copy) ---
scaler = StandardScaler()
scale_features = ["temperature_celsius", "humidity", "wind_kph",
                  "pressure_mb", "precip_mm", "uv_index",
                  "air_quality_PM2.5", "air_quality_PM10"]
scale_features = [f for f in scale_features if f in df.columns]
df[[f + "_scaled" for f in scale_features]] = scaler.fit_transform(df[scale_features])

df.to_csv("outputs/data/cleaned_data.csv", index=False)
print("Cleaned data saved → outputs/data/cleaned_data.csv")

# ==============================================================
# 2.  EXPLORATORY DATA ANALYSIS
# ==============================================================
print("\n" + "="*60)
print("  2. EXPLORATORY DATA ANALYSIS")
print("="*60)

# ── 2a. Temperature distribution ───────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["temperature_celsius"], bins=60, kde=True, ax=axes[0], color="#4c72b0")
axes[0].set_title("Temperature Distribution (°C)", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Temperature (°C)")

monthly_temp = df.groupby("month")["temperature_celsius"].mean()
axes[1].bar(monthly_temp.index, monthly_temp.values,
            color=cm.coolwarm(np.linspace(0, 1, 12)))
axes[1].set_title("Average Temperature by Month", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Month"); axes[1].set_ylabel("Avg Temp (°C)")
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                           "Jul","Aug","Sep","Oct","Nov","Dec"])
plt.tight_layout()
plt.savefig("outputs/figures/01_temperature_distribution.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 01 saved")

# ── 2b. Precipitation analysis ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
sns.histplot(df["precip_mm"].clip(upper=20), bins=50, kde=True,
             ax=axes[0], color="#2ca02c")
axes[0].set_title("Precipitation Distribution (mm)", fontsize=13, fontweight="bold")

monthly_precip = df.groupby("month")["precip_mm"].mean()
axes[1].bar(monthly_precip.index, monthly_precip.values, color="#2ca02c", alpha=0.8)
axes[1].set_title("Average Monthly Precipitation", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Month"); axes[1].set_ylabel("Avg Precip (mm)")
axes[1].set_xticks(range(1, 13))
axes[1].set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                           "Jul","Aug","Sep","Oct","Nov","Dec"])
plt.tight_layout()
plt.savefig("outputs/figures/02_precipitation_analysis.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 02 saved")

# ── 2c. Correlation heatmap ─────────────────────────────────
corr_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb",
             "precip_mm", "uv_index", "visibility_km",
             "air_quality_PM2.5", "air_quality_PM10",
             "air_quality_Carbon_Monoxide", "air_quality_Ozone"]
corr_cols = [c for c in corr_cols if c in df.columns]

fig, ax = plt.subplots(figsize=(13, 10))
corr = df[corr_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdYlBu_r",
            center=0, square=True, ax=ax, cbar_kws={"shrink": 0.8})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/03_correlation_heatmap.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 03 saved")

# ── 2d. Weather condition frequency ────────────────────────
top_cond = df["condition_text"].value_counts().head(15)
fig, ax = plt.subplots(figsize=(12, 6))
sns.barplot(x=top_cond.values, y=top_cond.index, palette="viridis", ax=ax)
ax.set_title("Top 15 Weather Conditions", fontsize=13, fontweight="bold")
ax.set_xlabel("Count")
plt.tight_layout()
plt.savefig("outputs/figures/04_weather_conditions.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 04 saved")

# ── 2e. Wind direction polar chart ──────────────────────────
dirs = ["N","NNE","NE","ENE","E","ESE","SE","SSE",
        "S","SSW","SW","WSW","W","WNW","NW","NNW"]
if "wind_direction" in df.columns:
    wd_counts = df["wind_direction"].value_counts().reindex(dirs, fill_value=0)
    angles = np.linspace(0, 2*np.pi, len(dirs), endpoint=False)
    values = wd_counts.values.tolist(); values.append(values[0])
    angles = np.append(angles, angles[0])
    fig, ax = plt.subplots(figsize=(7, 7), subplot_kw=dict(polar=True))
    ax.fill(angles, values, alpha=0.3, color="steelblue")
    ax.plot(angles, values, color="steelblue", linewidth=2)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(dirs, fontsize=9)
    ax.set_title("Wind Direction Distribution", fontsize=13, fontweight="bold", pad=20)
    plt.tight_layout()
    plt.savefig("outputs/figures/05_wind_direction_polar.png", dpi=FIG_DPI)
    plt.close()
    print("  ✓  Figure 05 saved")

# ── 2f. Humidity vs Temperature scatter ────────────────────
fig, ax = plt.subplots(figsize=(9, 6))
sc = ax.scatter(df["humidity"].sample(min(5000, len(df)), random_state=42),
                df["temperature_celsius"].sample(min(5000, len(df)), random_state=42),
                c=df["precip_mm"].sample(min(5000, len(df)), random_state=42),
                cmap="YlGnBu", alpha=0.5, s=10)
plt.colorbar(sc, ax=ax, label="Precipitation (mm)")
ax.set_xlabel("Humidity (%)")
ax.set_ylabel("Temperature (°C)")
ax.set_title("Humidity vs Temperature (colored by Precipitation)",
             fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("outputs/figures/06_humidity_vs_temp.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 06 saved")

# ── 2g. Temperature by continent proxy (top countries) ─────
top_countries = df["country"].value_counts().head(20).index
df_top = df[df["country"].isin(top_countries)]
fig, ax = plt.subplots(figsize=(14, 6))
order = df_top.groupby("country")["temperature_celsius"].median().sort_values().index
sns.boxplot(data=df_top, x="country", y="temperature_celsius",
            order=order, palette="coolwarm", ax=ax)
ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
ax.set_title("Temperature Distribution – Top 20 Countries",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Country"); ax.set_ylabel("Temperature (°C)")
plt.tight_layout()
plt.savefig("outputs/figures/07_temp_by_country.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 07 saved")

# ==============================================================
# 3.  ANOMALY DETECTION
# ==============================================================
print("\n" + "="*60)
print("  3. ANOMALY DETECTION")
print("="*60)

anomaly_features = ["temperature_celsius", "humidity", "wind_kph",
                    "pressure_mb", "precip_mm"]
anomaly_features = [f for f in anomaly_features if f in df.columns]

iso = IsolationForest(contamination=0.02, random_state=42, n_jobs=-1)
df["anomaly"] = iso.fit_predict(df[anomaly_features])
df["anomaly_score"] = iso.score_samples(df[anomaly_features])
n_anom = (df["anomaly"] == -1).sum()
print(f"  Isolation Forest detected {n_anom} anomalies ({n_anom/len(df)*100:.2f}%)")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
colors = np.where(df["anomaly"] == -1, "red", "steelblue")
sample_idx = np.random.choice(len(df), min(8000, len(df)), replace=False)
axes[0].scatter(df["temperature_celsius"].iloc[sample_idx],
                df["humidity"].iloc[sample_idx],
                c=colors[sample_idx], alpha=0.4, s=8)
axes[0].set_xlabel("Temperature (°C)"); axes[0].set_ylabel("Humidity (%)")
axes[0].set_title("Anomaly Detection – Temp vs Humidity", fontweight="bold")
from matplotlib.patches import Patch
axes[0].legend(handles=[Patch(color="red", label="Anomaly"),
                         Patch(color="steelblue", label="Normal")])

axes[1].hist(df["anomaly_score"], bins=60, color="purple", alpha=0.7)
axes[1].axvline(df.loc[df["anomaly"]==-1,"anomaly_score"].max(),
                color="red", linestyle="--", label="Anomaly threshold")
axes[1].set_xlabel("Anomaly Score"); axes[1].set_ylabel("Count")
axes[1].set_title("Anomaly Score Distribution", fontweight="bold")
axes[1].legend()
plt.tight_layout()
plt.savefig("outputs/figures/08_anomaly_detection.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 08 saved")

# Z-score based anomalies
df["z_temp"] = np.abs(stats.zscore(df["temperature_celsius"]))
zscore_anom = (df["z_temp"] > 3).sum()
print(f"  Z-score (|z|>3) temperature anomalies: {zscore_anom}")

# ==============================================================
# 4.  TIME-SERIES PREPARATION
# ==============================================================
print("\n" + "="*60)
print("  4. TIME-SERIES PREPARATION")
print("="*60)

ts = (df.groupby("last_updated")["temperature_celsius"]
        .mean()
        .resample("h")
        .mean()
        .interpolate("linear")
        .rename("temp"))
ts_daily = ts.resample("D").mean().dropna()
print(f"  Daily time-series length: {len(ts_daily)} days")

# ADF test
adf_result = adfuller(ts_daily.dropna())
print(f"  ADF stat={adf_result[0]:.4f}, p={adf_result[1]:.4f}",
      "→ Stationary" if adf_result[1] < 0.05 else "→ Non-stationary")

# ACF / PACF
fig, axes = plt.subplots(2, 1, figsize=(12, 7))
plot_acf(ts_daily.dropna(), ax=axes[0], lags=40, title="ACF – Daily Avg Temperature")
plot_pacf(ts_daily.dropna(), ax=axes[1], lags=40,
          title="PACF – Daily Avg Temperature", method="ywm")
plt.tight_layout()
plt.savefig("outputs/figures/09_acf_pacf.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 09 saved")

# Train / test split (last 30 days = test)
FORECAST_HORIZON = 30
train_ts = ts_daily.iloc[:-FORECAST_HORIZON]
test_ts  = ts_daily.iloc[-FORECAST_HORIZON:]

# ==============================================================
# 5.  FORECASTING MODELS
# ==============================================================
print("\n" + "="*60)
print("  5. FORECASTING MODELS")
print("="*60)

forecasts = {}
metrics   = {}

# ── Baseline: Rolling Mean ──────────────────────────────────
def rolling_baseline(train, n_steps, window=7):
    preds = []
    history = list(train.values)
    for _ in range(n_steps):
        pred = np.mean(history[-window:])
        preds.append(pred)
        history.append(pred)
    return np.array(preds)

bl_preds = rolling_baseline(train_ts, FORECAST_HORIZON)
forecasts["Baseline"] = bl_preds
metrics["Baseline"] = {
    "MAE":  mean_absolute_error(test_ts, bl_preds),
    "RMSE": np.sqrt(mean_squared_error(test_ts, bl_preds)),
    "R2":   r2_score(test_ts, bl_preds)
}
print(f"  Baseline  MAE={metrics['Baseline']['MAE']:.3f}  RMSE={metrics['Baseline']['RMSE']:.3f}")

# ── ARIMA ──────────────────────────────────────────────────
try:
    arima = ARIMA(train_ts, order=(2, 1, 2))
    arima_fit = arima.fit()
    arima_pred = arima_fit.forecast(steps=FORECAST_HORIZON)
    arima_pred = np.array(arima_pred)
    forecasts["ARIMA"] = arima_pred
    metrics["ARIMA"] = {
        "MAE":  mean_absolute_error(test_ts, arima_pred),
        "RMSE": np.sqrt(mean_squared_error(test_ts, arima_pred)),
        "R2":   r2_score(test_ts, arima_pred)
    }
    print(f"  ARIMA     MAE={metrics['ARIMA']['MAE']:.3f}  RMSE={metrics['ARIMA']['RMSE']:.3f}")
except Exception as e:
    print(f"  [WARN] ARIMA failed: {e}")

# ── Prophet ────────────────────────────────────────────────
if PROPHET_OK:
    try:
        prophet_df = pd.DataFrame({"ds": train_ts.index, "y": train_ts.values})
        m = Prophet(daily_seasonality=True, yearly_seasonality=True,
                    uncertainty_samples=0)
        m.fit(prophet_df)
        future = m.make_future_dataframe(periods=FORECAST_HORIZON)
        forecast_p = m.predict(future)
        prophet_pred = forecast_p["yhat"].values[-FORECAST_HORIZON:]
        forecasts["Prophet"] = prophet_pred
        metrics["Prophet"] = {
            "MAE":  mean_absolute_error(test_ts, prophet_pred),
            "RMSE": np.sqrt(mean_squared_error(test_ts, prophet_pred)),
            "R2":   r2_score(test_ts, prophet_pred)
        }
        print(f"  Prophet   MAE={metrics['Prophet']['MAE']:.3f}  RMSE={metrics['Prophet']['RMSE']:.3f}")
    except Exception as e:
        print(f"  [WARN] Prophet failed: {e}")

# ── Random Forest (feature-based) ──────────────────────────
def make_lag_features(series, lags=14):
    df_lag = pd.DataFrame({"y": series})
    for lag in range(1, lags + 1):
        df_lag[f"lag_{lag}"] = df_lag["y"].shift(lag)
    df_lag["rolling_mean_7"]  = df_lag["y"].shift(1).rolling(7).mean()
    df_lag["rolling_std_7"]   = df_lag["y"].shift(1).rolling(7).std()
    return df_lag.dropna()

lag_df    = make_lag_features(ts_daily)
feat_cols = [c for c in lag_df.columns if c != "y"]
X, y      = lag_df[feat_cols].values, lag_df["y"].values
split_idx = len(X) - FORECAST_HORIZON
X_tr, X_te = X[:split_idx], X[split_idx:]
y_tr, y_te = y[:split_idx], y[split_idx:]

rf = RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)
rf.fit(X_tr, y_tr)
rf_pred = rf.predict(X_te)
forecasts["Random Forest"] = rf_pred
metrics["Random Forest"] = {
    "MAE":  mean_absolute_error(y_te, rf_pred),
    "RMSE": np.sqrt(mean_squared_error(y_te, rf_pred)),
    "R2":   r2_score(y_te, rf_pred)
}
print(f"  RF        MAE={metrics['Random Forest']['MAE']:.3f}  RMSE={metrics['Random Forest']['RMSE']:.3f}")

# ── Gradient Boosting ──────────────────────────────────────
gb = GradientBoostingRegressor(n_estimators=200, random_state=42, max_depth=4)
gb.fit(X_tr, y_tr)
gb_pred = gb.predict(X_te)
forecasts["Gradient Boosting"] = gb_pred
metrics["Gradient Boosting"] = {
    "MAE":  mean_absolute_error(y_te, gb_pred),
    "RMSE": np.sqrt(mean_squared_error(y_te, gb_pred)),
    "R2":   r2_score(y_te, gb_pred)
}
print(f"  GB        MAE={metrics['Gradient Boosting']['MAE']:.3f}  RMSE={metrics['Gradient Boosting']['RMSE']:.3f}")

# ── LSTM ────────────────────────────────────────────────────
if LSTM_OK:
    try:
        def create_sequences(data, n_steps=30):
            X_, y_ = [], []
            for i in range(len(data) - n_steps):
                X_.append(data[i:i+n_steps])
                y_.append(data[i+n_steps])
            return np.array(X_), np.array(y_)

        lstm_scaler = StandardScaler()
        scaled_ts = lstm_scaler.fit_transform(ts_daily.values.reshape(-1, 1)).flatten()
        N_STEPS = 30
        X_lstm, y_lstm = create_sequences(scaled_ts, N_STEPS)
        split = len(X_lstm) - FORECAST_HORIZON
        X_tr_l, X_te_l = X_lstm[:split], X_lstm[split:]
        y_tr_l, y_te_l = y_lstm[:split], y_lstm[split:]
        X_tr_l = X_tr_l.reshape(*X_tr_l.shape, 1)
        X_te_l = X_te_l.reshape(*X_te_l.shape, 1)

        lstm_model = Sequential([
            LSTM(64, return_sequences=True, input_shape=(N_STEPS, 1)),
            Dropout(0.2),
            LSTM(32),
            Dropout(0.2),
            Dense(1)
        ])
        lstm_model.compile(optimizer="adam", loss="mse")
        lstm_model.fit(X_tr_l, y_tr_l, epochs=30, batch_size=32, verbose=0,
                       validation_split=0.1)
        lstm_raw = lstm_model.predict(X_te_l, verbose=0).flatten()
        lstm_pred = lstm_scaler.inverse_transform(lstm_raw.reshape(-1, 1)).flatten()
        y_te_inv  = lstm_scaler.inverse_transform(y_te_l.reshape(-1, 1)).flatten()
        forecasts["LSTM"] = lstm_pred
        metrics["LSTM"] = {
            "MAE":  mean_absolute_error(y_te_inv, lstm_pred),
            "RMSE": np.sqrt(mean_squared_error(y_te_inv, lstm_pred)),
            "R2":   r2_score(y_te_inv, lstm_pred)
        }
        print(f"  LSTM      MAE={metrics['LSTM']['MAE']:.3f}  RMSE={metrics['LSTM']['RMSE']:.3f}")
    except Exception as e:
        print(f"  [WARN] LSTM failed: {e}")

# ── Ensemble (mean of best models) ─────────────────────────
ensemble_keys = [k for k in ["ARIMA", "Prophet", "Random Forest", "Gradient Boosting"]
                 if k in forecasts]
if len(ensemble_keys) >= 2:
    ens_preds = np.column_stack([forecasts[k][:FORECAST_HORIZON]
                                  for k in ensemble_keys])
    ens_weights = np.array([1/metrics[k]["RMSE"] for k in ensemble_keys])
    ens_weights /= ens_weights.sum()
    ens_pred = ens_preds @ ens_weights
    forecasts["Ensemble"] = ens_pred
    metrics["Ensemble"] = {
        "MAE":  mean_absolute_error(test_ts[:len(ens_pred)], ens_pred),
        "RMSE": np.sqrt(mean_squared_error(test_ts[:len(ens_pred)], ens_pred)),
        "R2":   r2_score(test_ts[:len(ens_pred)], ens_pred)
    }
    print(f"  Ensemble  MAE={metrics['Ensemble']['MAE']:.3f}  RMSE={metrics['Ensemble']['RMSE']:.3f}")

# ── Forecast comparison plot ────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(train_ts.index[-60:], train_ts.values[-60:],
        color="black", label="Train (last 60 days)", linewidth=2)
ax.plot(test_ts.index, test_ts.values,
        color="black", linestyle="--", label="Actual", linewidth=2)
colors_map = ["steelblue", "tomato", "green", "purple", "orange", "brown"]
for i, (name, pred) in enumerate(forecasts.items()):
    ax.plot(test_ts.index[:len(pred)], pred[:len(test_ts)],
            label=name, alpha=0.85, color=colors_map[i % len(colors_map)])
ax.set_title("Forecast Comparison – Daily Average Temperature",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Date"); ax.set_ylabel("Temperature (°C)")
ax.legend(); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/figures/10_forecast_comparison.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 10 saved")

# ── Metrics comparison bar chart ────────────────────────────
metrics_df = pd.DataFrame(metrics).T
metrics_df.to_csv("outputs/data/model_metrics.csv")
print("\n  Model Metrics:\n", metrics_df.round(3))

fig, axes = plt.subplots(1, 3, figsize=(15, 5))
for i, metric in enumerate(["MAE", "RMSE", "R2"]):
    axes[i].bar(metrics_df.index, metrics_df[metric],
                color=sns.color_palette("Set2", len(metrics_df)))
    axes[i].set_title(f"Model Comparison – {metric}", fontweight="bold")
    axes[i].set_ylabel(metric)
    axes[i].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig("outputs/figures/11_model_metrics.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 11 saved")

# ==============================================================
# 6.  CLIMATE ANALYSIS
# ==============================================================
print("\n" + "="*60)
print("  6. CLIMATE ANALYSIS")
print("="*60)

# ── Monthly climatology for top 5 countries ─────────────────
top5 = df["country"].value_counts().head(5).index
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for country in top5:
    sub = df[df["country"] == country].groupby("month")
    axes[0].plot(sub["temperature_celsius"].mean().index,
                 sub["temperature_celsius"].mean().values, marker="o", label=country)
    axes[1].plot(sub["precip_mm"].mean().index,
                 sub["precip_mm"].mean().values, marker="o", label=country)

for ax, title, ylabel in zip(axes,
    ["Monthly Avg Temperature by Country", "Monthly Avg Precipitation by Country"],
    ["Temperature (°C)", "Precipitation (mm)"]):
    ax.set_title(title, fontweight="bold")
    ax.set_xlabel("Month"); ax.set_ylabel(ylabel)
    ax.set_xticks(range(1,13))
    ax.set_xticklabels(["J","F","M","A","M","J","J","A","S","O","N","D"])
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("outputs/figures/12_climate_by_country.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 12 saved")

# ── Temperature anomaly trend (yearly) ──────────────────────
yearly = df.groupby("year")["temperature_celsius"].mean()
if len(yearly) > 1:
    baseline = yearly.mean()
    anomaly_yr = yearly - baseline
    fig, ax = plt.subplots(figsize=(10, 5))
    colors_yr = ["tomato" if v >= 0 else "steelblue" for v in anomaly_yr]
    ax.bar(anomaly_yr.index, anomaly_yr.values, color=colors_yr)
    ax.axhline(0, color="black", linewidth=1)
    ax.set_title("Annual Temperature Anomaly vs Dataset Mean",
                 fontsize=13, fontweight="bold")
    ax.set_xlabel("Year"); ax.set_ylabel("Temperature Anomaly (°C)")
    plt.tight_layout()
    plt.savefig("outputs/figures/13_annual_temp_anomaly.png", dpi=FIG_DPI)
    plt.close()
    print("  ✓  Figure 13 saved")

# ==============================================================
# 7.  ENVIRONMENTAL IMPACT (Air Quality)
# ==============================================================
print("\n" + "="*60)
print("  7. ENVIRONMENTAL IMPACT – AIR QUALITY")
print("="*60)

aq_cols = ["air_quality_PM2.5", "air_quality_PM10",
           "air_quality_Carbon_Monoxide", "air_quality_Ozone",
           "air_quality_Nitrogen_dioxide", "air_quality_Sulphur_dioxide"]
aq_cols = [c for c in aq_cols if c in df.columns]

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
axes = axes.flatten()
weather_vars = ["temperature_celsius", "humidity", "wind_kph",
                "pressure_mb", "precip_mm", "uv_index"]
weather_vars = [w for w in weather_vars if w in df.columns]

for i, wv in enumerate(weather_vars[:6]):
    sample = df[[wv, "air_quality_PM2.5"]].dropna().sample(min(3000, len(df)), random_state=42)
    axes[i].scatter(sample[wv], sample["air_quality_PM2.5"], alpha=0.3, s=6, color="darkorange")
    m, b = np.polyfit(sample[wv], sample["air_quality_PM2.5"], 1)
    xs = np.linspace(sample[wv].min(), sample[wv].max(), 100)
    axes[i].plot(xs, m*xs + b, color="red", linewidth=1.5)
    r, p = stats.pearsonr(sample[wv], sample["air_quality_PM2.5"])
    axes[i].set_title(f"PM2.5 vs {wv}\n(r={r:.2f}, p={p:.2e})", fontsize=9)
    axes[i].set_xlabel(wv, fontsize=8); axes[i].set_ylabel("PM2.5", fontsize=8)

plt.suptitle("Air Quality (PM2.5) vs Weather Parameters",
             fontsize=13, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("outputs/figures/14_air_quality_correlations.png", dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("  ✓  Figure 14 saved")

# ── AQI by country (top 15) ─────────────────────────────────
country_pm = df.groupby("country")["air_quality_PM2.5"].mean().sort_values(ascending=False).head(15)
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.barh(country_pm.index[::-1], country_pm.values[::-1],
               color=cm.Reds(np.linspace(0.4, 0.9, 15)))
ax.set_title("Average PM2.5 by Country (Top 15)", fontsize=13, fontweight="bold")
ax.set_xlabel("PM2.5 (μg/m³)")
plt.tight_layout()
plt.savefig("outputs/figures/15_pm25_by_country.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 15 saved")

# ==============================================================
# 8.  FEATURE IMPORTANCE
# ==============================================================
print("\n" + "="*60)
print("  8. FEATURE IMPORTANCE")
print("="*60)

feat_targets = ["temperature_celsius", "humidity", "wind_kph",
                "pressure_mb", "precip_mm", "uv_index",
                "air_quality_PM2.5", "air_quality_PM10",
                "air_quality_Carbon_Monoxide", "air_quality_Ozone",
                "month", "hour"]
feat_targets = [f for f in feat_targets if f in df.columns]
target_col = "temperature_celsius"
feat_cols_fi = [f for f in feat_targets if f != target_col]

df_fi = df[feat_targets].dropna()
X_fi = df_fi[feat_cols_fi].values
y_fi = df_fi[target_col].values

rf_fi = RandomForestRegressor(n_estimators=150, random_state=42, n_jobs=-1)
rf_fi.fit(X_fi, y_fi)
importances = rf_fi.feature_importances_
feat_imp_df = pd.DataFrame({"feature": feat_cols_fi, "importance": importances})
feat_imp_df.sort_values("importance", ascending=False, inplace=True)

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
# RF importance
axes[0].barh(feat_imp_df["feature"][::-1], feat_imp_df["importance"][::-1],
             color="teal", alpha=0.8)
axes[0].set_title("RF Feature Importance (MDI)", fontweight="bold")
axes[0].set_xlabel("Importance")

# Correlation with target
corr_target = df_fi.corr()[target_col].drop(target_col).sort_values(key=abs, ascending=False)
axes[1].barh(corr_target.index[::-1], corr_target.values[::-1],
             color=["tomato" if v < 0 else "steelblue" for v in corr_target.values[::-1]])
axes[1].set_title("Pearson Correlation with Temperature", fontweight="bold")
axes[1].set_xlabel("Correlation Coefficient")
axes[1].axvline(0, color="black", linewidth=0.8)

plt.tight_layout()
plt.savefig("outputs/figures/16_feature_importance.png", dpi=FIG_DPI)
plt.close()
feat_imp_df.to_csv("outputs/data/feature_importance.csv", index=False)
print("  ✓  Figure 16 saved")
print(feat_imp_df.to_string(index=False))

# ==============================================================
# 9.  SPATIAL / GEOGRAPHICAL ANALYSIS
# ==============================================================
print("\n" + "="*60)
print("  9. SPATIAL ANALYSIS")
print("="*60)

country_stats = df.groupby("country").agg(
    avg_temp=("temperature_celsius", "mean"),
    avg_precip=("precip_mm", "mean"),
    avg_humidity=("humidity", "mean"),
    avg_pm25=("air_quality_PM2.5", "mean"),
    count=("temperature_celsius", "count")
).reset_index()

# ── Scatter – latitude vs temperature ──────────────────────
city_stats = df.groupby("location_name").agg(
    lat=("latitude", "first"),
    lon=("longitude", "first"),
    avg_temp=("temperature_celsius", "mean"),
    avg_pm25=("air_quality_PM2.5", "mean")
).reset_index().dropna()

fig, ax = plt.subplots(figsize=(10, 6))
sc = ax.scatter(city_stats["lat"], city_stats["avg_temp"],
                c=city_stats["avg_pm25"], cmap="YlOrRd",
                alpha=0.7, s=30, edgecolors="none")
plt.colorbar(sc, ax=ax, label="Avg PM2.5 (μg/m³)")
ax.set_xlabel("Latitude"); ax.set_ylabel("Average Temperature (°C)")
ax.set_title("Latitude vs Temperature (colored by PM2.5)",
             fontsize=13, fontweight="bold")
ax.grid(True, alpha=0.3)
# Regression line
m, b = np.polyfit(city_stats["lat"], city_stats["avg_temp"], 1)
xs = np.linspace(city_stats["lat"].min(), city_stats["lat"].max(), 200)
ax.plot(xs, m*xs + b, color="navy", linewidth=2, label=f"Trend (slope={m:.2f})")
ax.legend()
plt.tight_layout()
plt.savefig("outputs/figures/17_latitude_vs_temperature.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 17 saved")

# ── Bubble map – temperature world (matplotlib) ────────────
fig, ax = plt.subplots(figsize=(16, 8))
sc = ax.scatter(city_stats["lon"], city_stats["lat"],
                c=city_stats["avg_temp"], cmap="RdYlBu_r",
                s=city_stats["avg_temp"].clip(lower=0)*2 + 5,
                alpha=0.6, edgecolors="none")
plt.colorbar(sc, ax=ax, label="Avg Temperature (°C)")
ax.set_xlim(-180, 180); ax.set_ylim(-90, 90)
ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
ax.set_title("World Temperature Map (bubble = relative magnitude)",
             fontsize=13, fontweight="bold")
ax.axhline(0, color="gray", linestyle="--", linewidth=0.7)
ax.grid(True, alpha=0.2)
plt.tight_layout()
plt.savefig("outputs/figures/18_world_temperature_map.png", dpi=FIG_DPI)
plt.close()
print("  ✓  Figure 18 saved")

# ── Plotly choropleth (optional) ────────────────────────────
if PLOTLY_OK:
    try:
        fig_px = px.choropleth(
            country_stats, locations="country", locationmode="country names",
            color="avg_temp", color_continuous_scale="RdYlBu_r",
            title="Average Temperature by Country",
            labels={"avg_temp": "Avg Temp (°C)"}
        )
        fig_px.write_html("outputs/figures/19_choropleth_temperature.html")
        print("  ✓  Figure 19 (interactive choropleth) saved")
    except Exception as e:
        print(f"  [WARN] Choropleth skipped: {e}")

# ==============================================================
# 10.  GEOGRAPHICAL PATTERNS – CONTINENT SUMMARY
# ==============================================================
print("\n" + "="*60)
print("  10. GEOGRAPHICAL PATTERNS")
print("="*60)

# Assign approximate continent from latitude / longitude
def assign_continent(row):
    lat, lon = row["latitude"], row["longitude"]
    if lat > 35 and lon > -30 and lon < 60:    return "Europe"
    if lat > 5 and lon >= 60 and lon < 150:     return "Asia"
    if lat < 5 and lon >= 60 and lon < 155:     return "Oceania/SE Asia"
    if lat > -35 and lon >= -20 and lon < 55:   return "Africa"
    if lat > 15 and lon >= -170 and lon < -50:  return "North America"
    if lat <= 15 and lon >= -85 and lon < -30:  return "South America"
    return "Other"

df["continent"] = df.apply(assign_continent, axis=1)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, col, title in zip(axes.flatten(),
    ["temperature_celsius", "humidity", "precip_mm", "air_quality_PM2.5"],
    ["Temperature (°C)", "Humidity (%)", "Precipitation (mm)", "PM2.5 (μg/m³)"]):
    order = df.groupby("continent")[col].median().sort_values().index
    sns.boxplot(data=df, x="continent", y=col, order=order,
                palette="Set3", ax=ax)
    ax.set_title(f"{title} by Continent", fontweight="bold")
    ax.set_xlabel(""); ax.set_ylabel(title)
    ax.tick_params(axis="x", rotation=20)
plt.suptitle("Weather & Air Quality Patterns by Continent",
             fontsize=14, fontweight="bold", y=1.01)
plt.tight_layout()
plt.savefig("outputs/figures/20_geographical_patterns.png", dpi=FIG_DPI, bbox_inches="tight")
plt.close()
print("  ✓  Figure 20 saved")

# ==============================================================
# 11.  SUMMARY STATISTICS TABLE
# ==============================================================
summary_cols = ["temperature_celsius", "humidity", "wind_kph", "pressure_mb",
                "precip_mm", "uv_index", "air_quality_PM2.5", "air_quality_PM10"]
summary_cols = [c for c in summary_cols if c in df.columns]
summary = df[summary_cols].describe().T
summary.to_csv("outputs/data/summary_statistics.csv")
print("\n  Summary statistics saved → outputs/data/summary_statistics.csv")

# ==============================================================
# DONE
# ==============================================================
print("\n" + "="*60)
print("  ALL TASKS COMPLETE")
print("  Figures  → outputs/figures/")
print("  Data     → outputs/data/")
print("="*60 + "\n")