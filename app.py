# app.py
import streamlit as st
import pandas as pd
import numpy as np
from prophet import Prophet
from prophet.diagnostics import performance_metrics
from prophet.diagnostics import cross_validation
from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error
import math
import matplotlib.pyplot as plt
import io
import base64
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="Forecasting Demo", layout="wide")

# ---- Helpers ----
def df_to_csv_bytes(df: pd.DataFrame):
    return df.to_csv(index=False).encode('utf-8')

def get_download_link(df: pd.DataFrame, filename: str = "forecast.csv"):
    csv = df_to_csv_bytes(df)
    b64 = base64.b64encode(csv).decode()
    href = f'<a href="data:file/csv;base64,{b64}" download="{filename}">⬇️ Download forecast CSV</a>'
    return href

def parse_dates(df, date_col):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], errors='coerce')
    df = df.dropna(subset=[date_col])
    return df

def resample_series(df, date_col, value_col, freq):
    s = df[[date_col, value_col]].dropna()
    s = s.set_index(date_col).sort_index()
    # Resample and aggregate by sum (common for workload). Provide option if needed later.
    s = s.resample(freq).sum()
    s = s.reset_index()
    return s

def evaluate_forecast(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    # compute RMSE in a way compatible with all scikit-learn versions
    rmse = math.sqrt(mean_squared_error(y_true, y_pred))
    return mae, rmse

# ---- UI ----
st.title("Forecasting Demo — Prophet & ARIMA")
st.markdown("Upload your historical time-series CSV and preview forecasts using Prophet and ARIMA models.")

with st.sidebar:
    st.header("Upload & Settings")
    uploaded_file = st.file_uploader("Upload CSV (date column + value column)", type=["csv"])
    sample_btn = st.button("Show sample CSV format")
    if sample_btn:
        st.info("CSV must have a date column and numeric value column. Example header: date, workload")
    forecast_periods = st.number_input("Forecast horizon (periods)", min_value=1, max_value=365, value=30, step=1)
    freq_map = {"Daily":"D", "Weekly":"W", "Monthly":"M", "Hourly":"H"}
    freq_choice = st.selectbox("Resample frequency", options=list(freq_map.keys()), index=0)
    resample_freq = freq_map[freq_choice]
    model_choice = st.multiselect("Select model(s) to run", options=["Prophet", "ARIMA"], default=["Prophet"])
    run_cv = st.checkbox("Run Prophet cross-validation (slow)", value=False)
    st.markdown("---")
    st.markdown("Tip: Use daily data and set horizon accordingly.")

if uploaded_file is None:
    st.info("Upload a CSV to get started. Or use the sample dataset format (download from README).")
    st.stop()

# Read CSV
try:
    df_raw = pd.read_csv(uploaded_file)
except Exception as e:
    st.error(f"Error reading CSV: {e}")
    st.stop()

st.subheader("Preview uploaded data")
st.dataframe(df_raw.head(10))

# Select date and value columns
cols = df_raw.columns.tolist()
date_col = st.selectbox("Choose date column", options=cols, index=0)
value_col = st.selectbox("Choose value column", options=cols, index=1 if len(cols)>1 else 0)

# Parse and resample
df_parsed = parse_dates(df_raw, date_col)
if df_parsed.empty:
    st.error("No valid dates found in the selected date column.")
    st.stop()

df_resampled = resample_series(df_parsed, date_col, value_col, resample_freq)
df_resampled = df_resampled.rename(columns={date_col: "ds", value_col: "y"})
st.subheader("Resampled time series (used for modeling)")
st.dataframe(df_resampled.tail(10))

# Split train/test for evaluation (last 20% as test)
split_idx = int(len(df_resampled) * 0.8)
train_df = df_resampled.iloc[:split_idx].reset_index(drop=True)
test_df = df_resampled.iloc[split_idx:].reset_index(drop=True)

st.markdown(f"Training periods: {len(train_df)}, Test periods: {len(test_df)}")

results = {}

# Prophet
if "Prophet" in model_choice:
    st.subheader("Prophet Model")
    try:
        m = Prophet(daily_seasonality=('D' in resample_freq or 'H' in resample_freq), weekly_seasonality=True, yearly_seasonality=True)
        m.fit(train_df)
        future = m.make_future_dataframe(periods=forecast_periods, freq=resample_freq)
        forecast = m.predict(future)
        forecast_df = forecast[['ds','yhat','yhat_lower','yhat_upper']].tail(forecast_periods)
        # Evaluate on test (if available and overlapping)
        # Align test ds to forecasted yhat if possible
        # For simplicity evaluate on the portion of forecast overlapping test dataset by merging on ds
        merged = forecast[['ds','yhat']].merge(test_df[['ds','y']], on='ds', how='inner')
        if not merged.empty:
            mae, rmse = evaluate_forecast(merged['y'], merged['yhat'])
        else:
            mae, rmse = (None, None)
        results['Prophet'] = {
            'model': m,
            'forecast_df': forecast_df,
            'full_forecast': forecast,
            'mae': mae,
            'rmse': rmse
        }
        st.success("Prophet model trained and forecasted.")
        if mae is not None:
            st.write(f"Prophet MAE: {mae:.3f}  |  RMSE: {rmse:.3f}")
        # plot
        fig1 = m.plot(forecast)
        st.pyplot(fig1)
    except Exception as e:
        st.error(f"Prophet error: {e}")

  # ---- Prophet Cross-Validation (Safe Mode — No Parallel Processing) ----
if run_cv:
    # Minimum data length required for CV
    min_days_required = forecast_periods * 4    # rule of thumb
    dataset_days = (train_df['ds'].max() - train_df['ds'].min()).days

    if dataset_days < min_days_required:
        st.warning(
            f"Cross-validation skipped: Dataset has only {dataset_days} days; "
            f"minimum {min_days_required} days required for horizon = {forecast_periods}."
        )

    else:
        try:
            st.info("Running Prophet cross-validation... (single process mode)")

            # Adaptive windows to avoid errors
            initial_window = f'{max(30, min_days_required)} days'
            period_window  = f'{max(10, forecast_periods)} days'
            horizon_window = f'{forecast_periods} days'

            # Run CV in safe mode — NO parallel execution
            df_cv = cross_validation(
                m,
                initial=initial_window,
                period=period_window,
                horizon=horizon_window,
                parallel=None     # <--- FIXED HERE
            )

            perf = performance_metrics(df_cv)
            st.dataframe(perf)

        except Exception as e:
            st.warning(
                "Prophet CV skipped due to environment limits or insufficient data. "
                f"Details: {str(e)}"
            )



# ARIMA
if "ARIMA" in model_choice:
    st.subheader("ARIMA Model")
    try:
        # ARIMA modelling on training series y
        arima_order = (1,1,1)  # default; could provide selection option in UI
        series = train_df.set_index('ds')['y']
        series.index = pd.DatetimeIndex(series.index)
        # Fit ARIMA
        arima_model = ARIMA(series, order=arima_order)
        arima_res = arima_model.fit()
        # Forecast
        arima_forecast = arima_res.get_forecast(steps=forecast_periods)
        arima_pred = arima_forecast.predicted_mean
        arima_ci = arima_forecast.conf_int(alpha=0.05)
        # Build forecast DF aligned with future dates
        last_date = train_df['ds'].max()
        future_dates = pd.date_range(start=last_date, periods=forecast_periods+1, freq=resample_freq)[1:]
        arima_df = pd.DataFrame({
            'ds': future_dates,
            'yhat': arima_pred.values,
            'yhat_lower': arima_ci.iloc[:,0].values,
            'yhat_upper': arima_ci.iloc[:,1].values
        })
        # Evaluate vs test if overlap
        merged_arima = arima_df.merge(test_df[['ds','y']], on='ds', how='inner')
        if not merged_arima.empty:
            mae_a, rmse_a = evaluate_forecast(merged_arima['y'], merged_arima['yhat'])
        else:
            mae_a, rmse_a = (None, None)
        results['ARIMA'] = {
            'model': arima_res,
            'forecast_df': arima_df,
            'mae': mae_a,
            'rmse': rmse_a
        }
        st.success("ARIMA model trained and forecasted.")
        if mae_a is not None:
            st.write(f"ARIMA MAE: {mae_a:.3f}  |  RMSE: {rmse_a:.3f}")
        # Plot ARIMA forecast + history
        fig2, ax = plt.subplots(figsize=(10,4))
        ax.plot(df_resampled['ds'], df_resampled['y'], label='Historical')
        ax.plot(arima_df['ds'], arima_df['yhat'], label='ARIMA Forecast', color='tab:orange')
        ax.fill_between(arima_df['ds'], arima_df['yhat_lower'], arima_df['yhat_upper'], color='orange', alpha=0.2)
        ax.legend()
        st.pyplot(fig2)
    except Exception as e:
        st.error(f"ARIMA error: {e}")

# Compare and download
st.header("Forecast Results & Download")

for k, v in results.items():
    st.subheader(k)
    st.dataframe(v['forecast_df'].reset_index(drop=True).head(10))
    if v['mae'] is not None:
        st.write(f"MAE: {v['mae']:.3f} | RMSE: {v['rmse']:.3f}")
    # download
    df_out = v['forecast_df'].rename(columns={'yhat':'forecast','yhat_lower':'lower','yhat_upper':'upper'})
    st.markdown(get_download_link(df_out.reset_index(drop=True), filename=f"{k}_forecast.csv"), unsafe_allow_html=True)

# If both models selected, show comparison table (optional)
if set(["Prophet","ARIMA"]).issubset(set(results.keys())):
    st.header("Model Comparison (on overlapping test periods)")
    comp_rows = []
    for mname in ['Prophet','ARIMA']:
        r = results[mname]
        comp_rows.append({
            'model': mname,
            'mae': r['mae'] if r['mae'] is not None else np.nan,
            'rmse': r['rmse'] if r['rmse'] is not None else np.nan
        })
    comp_df = pd.DataFrame(comp_rows).set_index('model')
    st.dataframe(comp_df)

st.info("Tip: For reliable results, ensure the historical data is continuous and has consistent frequency.")
