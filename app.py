# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# Optional model imports (wrapped to avoid hard requirement)
try:
    from prophet import Prophet
except Exception:
    Prophet = None

try:
    import pmdarima as pm
except Exception:
    pm = None

try:
    import xgboost as xgb
except Exception:
    xgb = None

st.set_page_config(page_title="Hospital Forecast", layout="wide")
st.title("🏥 Hospital Patient Forecasting")

# -----------------------
# Helper utilities
# -----------------------
def find_date_column(df):
    candidates = ['admission_date', 'admit_date', 'date', 'admission', 'admit', 'Admission_Date']
    for c in df.columns:
        if c.lower() in candidates:
            return c
    for c in df.columns:
        if 'date' in c.lower():
            return c
    return None

def parse_dates(df, date_col):
    df = df.copy()
    df[date_col] = pd.to_datetime(df[date_col], dayfirst=True, errors='coerce')
    df = df.dropna(subset=[date_col]).copy()
    return df

def aggregate_by_frequency(df, date_col, freq):
    """
    freq: 'D' (daily), 'M' (monthly), 'Y' (yearly)
    returns: aggregated dataframe with columns ['ds','y'] where ds is timestamp for period start
    and a label string to use as header ('Date','Month','Year')
    """
    df2 = df.copy()
    if freq == 'D':
        df2['ds'] = df2[date_col].dt.normalize()
        label = 'Date'
    elif freq == 'M':
        df2['ds'] = df2[date_col].dt.to_period('M').dt.to_timestamp()
        label = 'Month'
    elif freq == 'Y':
        df2['ds'] = df2[date_col].dt.to_period('Y').dt.to_timestamp()
        label = 'Year'
    else:
        raise ValueError("Unsupported freq")
    ts = df2.groupby('ds').size().reset_index(name='y').sort_values('ds')
    return ts, label

def rename_forecast_columns(df_forecast, date_label):
    df = df_forecast.copy()
    # standardize date column
    if 'ds' in df.columns:
        df = df.rename(columns={'ds': date_label})
    elif 'Date' in df.columns and date_label != 'Date':
        df = df.rename(columns={'Date': date_label})
    # rename preds
    if 'yhat' in df.columns:
        df = df.rename(columns={
            'yhat': 'Predicted Patients',
            'yhat_lower': 'Minimum Expected Patients',
            'yhat_upper': 'Maximum Expected Patients'
        })
    # if already has Predicted Patients keep it
    # ensure bounds exist
    if 'Predicted Patients' in df.columns:
        if 'Minimum Expected Patients' not in df.columns:
            df['Minimum Expected Patients'] = df['Predicted Patients'] * 0.9
        if 'Maximum Expected Patients' not in df.columns:
            df['Maximum Expected Patients'] = df['Predicted Patients'] * 1.1
    return df

# -----------------------
# Forecast wrappers
# -----------------------
def forecast_prophet(ts, periods, freq):
    if Prophet is None:
        raise ImportError("Prophet is not installed. pip install prophet")
    m = Prophet(yearly_seasonality=True, weekly_seasonality=(freq=='D'))
    m.add_seasonality(name='monthly', period=30.5, fourier_order=5)
    m.fit(ts.rename(columns={'ds':'ds','y':'y'}))
    future = m.make_future_dataframe(periods=periods, freq=freq)
    fc = m.predict(future)
    return fc[['ds','yhat','yhat_lower','yhat_upper']]

def forecast_arima(ts, periods, freq):
    if pm is None:
        raise ImportError("pmdarima not installed. pip install pmdarima")
    series = ts.set_index('ds')['y']
    if freq == 'D':
        m_param = 7  # weekly seasonality
        seasonal = True
    elif freq == 'M':
        m_param = 12
        seasonal = True
    else:
        m_param = 1
        seasonal = False
    model = pm.auto_arima(series, seasonal=seasonal, m=m_param if seasonal else 1, suppress_warnings=True)
    fc, conf_int = model.predict(n_periods=periods, return_conf_int=True, alpha=0.05)
    last = series.index.max()
    if freq == 'D':
        idx = pd.date_range(start=last + pd.Timedelta(days=1), periods=periods, freq='D')
    elif freq == 'M':
        idx = pd.date_range(start=last + pd.offsets.MonthBegin(1), periods=periods, freq='MS')
    else:
        idx = pd.date_range(start=last + pd.offsets.DateOffset(years=1), periods=periods, freq='YS')
    df_fc = pd.DataFrame({
        'Date': idx,
        'Predicted Patients': fc,
        'Minimum Expected Patients': conf_int[:,0],
        'Maximum Expected Patients': conf_int[:,1]
    })
    return df_fc

def forecast_xgboost(ts, periods, freq):
    if xgb is None:
        raise ImportError("xgboost not installed. pip install xgboost")
    # resample to regular frequency for features
    if freq == 'D':
        df = ts.set_index('ds').asfreq('D').fillna(0).reset_index()
    elif freq == 'M':
        df = ts.set_index('ds').asfreq('MS').fillna(0).reset_index()
    else:
        df = ts.set_index('ds').asfreq('YS').fillna(0).reset_index()
    df['t'] = np.arange(len(df))
    # lags depending on freq
    lag_list = [1,2,3,7,14,30] if freq == 'D' else [1,2,3,6,12]
    for lag in lag_list:
        df[f'lag_{lag}'] = df['y'].shift(lag).fillna(0)
    df['roll_3'] = df['y'].rolling(window=3, min_periods=1).mean().fillna(0)
    cols = ['t'] + [c for c in df.columns if c.startswith('lag_')] + ['roll_3']
    train = df.dropna()
    X = train[cols].values
    y = train['y'].values
    model = xgb.XGBRegressor(n_estimators=200, random_state=42, verbosity=0)
    model.fit(X, y)
    # iterative forecast
    preds = []
    last_row = df.iloc[-1:].copy()
    for i in range(periods):
        t = int(last_row['t']) + 1
        row = {'t': t}
        for lag in lag_list:
            if lag == 1:
                row[f'lag_{lag}'] = float(last_row['y'])
            else:
                row[f'lag_{lag}'] = float(last_row.get(f'lag_{lag-1}', 0))
        row['roll_3'] = float(np.mean([last_row['y'], last_row.get('lag_1',0), last_row.get('lag_2',0)]))
        Xpred = np.array([row[c] for c in cols]).reshape(1,-1)
        ypred = float(model.predict(Xpred)[0])
        preds.append(ypred)
        # update last_row
        new = last_row.copy()
        new['t'] = row['t']
        new['y'] = ypred
        for lag in lag_list:
            new[f'lag_{lag}'] = row.get(f'lag_{lag}', 0)
        last_row = new
    last_date = ts['ds'].max()
    if freq == 'D':
        idx = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
    elif freq == 'M':
        idx = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=periods, freq='MS')
    else:
        idx = pd.date_range(start=last_date + pd.offsets.DateOffset(years=1), periods=periods, freq='YS')
    arr = np.array(preds)
    df_fc = pd.DataFrame({
        'Date': idx,
        'Predicted Patients': arr,
        'Minimum Expected Patients': arr * 0.9,
        'Maximum Expected Patients': arr * 1.1
    })
    return df_fc

# -----------------------
# UI controls (Option C)
# -----------------------
st.sidebar.header("Controls")
uploaded = st.sidebar.file_uploader("Upload hospital CSV", type=["csv"])
freq_choice = st.sidebar.selectbox("Forecast granularity", ["Daily", "Monthly", "Yearly"])
model_choice = st.sidebar.selectbox("Model", ["Prophet", "ARIMA (pmdarima)", "XGBoost"])
periods = st.sidebar.number_input("Future periods to predict", min_value=1, max_value=365, value=30, step=1)
scale = st.sidebar.number_input("Scale predictions by (multiply)", min_value=0.1, max_value=1000.0, value=10.0, step=1.0)
condition_mode = st.sidebar.checkbox("Enable condition-wise forecasts (top 6)", value=True)
download_name = st.sidebar.text_input("Download filename", "forecast_results.csv")

if uploaded is None:
    st.info("Upload hospital CSV (must include a date column like 'Admission_Date').")
    st.stop()

# Read dataset
try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Failed to read CSV: {e}")
    st.stop()

date_col = find_date_column(df)
if date_col is None:
    st.error("No date column found. Please include a column named Admission_Date or a column containing 'date'.")
    st.stop()

df = parse_dates(df, date_col)
if df.shape[0] == 0:
    st.error("No valid dates found after parsing. Check your CSV.")
    st.stop()

st.header("Data overview")
col1, col2 = st.columns([3,1])
with col1:
    st.write("Rows, Columns:", df.shape)
    st.dataframe(df.head(50))
with col2:
    st.write("Date column used:", date_col)
    st.write("Date range:", df[date_col].min(), "→", df[date_col].max())

# set freq code
freq_code = {'Daily':'D', 'Monthly':'M', 'Yearly':'Y'}[freq_choice]
ts, date_label = aggregate_by_frequency(df, date_col, freq_code)
if ts.empty:
    st.error("No aggregated time series (check date parsing).")
    st.stop()

st.subheader(f"Aggregated time series ({freq_choice})")
display_ts = ts.rename(columns={'ds': date_label, 'y': 'Count'})
st.dataframe(display_ts.tail(20))

# simple stats
st.subheader("Simple stats")
c1, c2, c3 = st.columns(3)
with c1:
    st.metric("Periods", int(ts.shape[0]))
with c2:
    st.metric("Earliest", str(ts['ds'].min().date()))
with c3:
    st.metric("Latest", str(ts['ds'].max().date()))

# Forecast
st.header("Forecast")
fc = None
try:
    if model_choice == "Prophet":
        raw_fc = forecast_prophet(ts, periods=periods, freq=freq_code)
        fc = rename_forecast_columns(raw_fc, date_label)
    elif model_choice.startswith("ARIMA"):
        raw_fc = forecast_arima(ts, periods=periods, freq=freq_code)
        fc = rename_forecast_columns(raw_fc, date_label)
    else:
        raw_fc = forecast_xgboost(ts, periods=periods, freq=freq_code)
        fc = rename_forecast_columns(raw_fc, date_label)

    # apply scaling to predicted (only future values)
    # ensure predicted columns exist
    if 'Predicted Patients' in fc.columns:
        fc['Predicted Patients'] = fc['Predicted Patients'].astype(float) * float(scale)
        fc['Minimum Expected Patients'] = fc['Minimum Expected Patients'].astype(float) * float(scale)
        fc['Maximum Expected Patients'] = fc['Maximum Expected Patients'].astype(float) * float(scale)
    else:
        st.warning("Could not find 'Predicted Patients' column to scale. Check model outputs.")

    st.success(f"Forecast generated using {model_choice} at {freq_choice} granularity (scale ×{scale}).")

    # show upcoming predictions (only future)
    if date_label in fc.columns:
        fc[date_label] = pd.to_datetime(fc[date_label])
        future_df = fc[fc[date_label] > ts['ds'].max()].copy()
        if future_df.empty:
            # Prophet sometimes returns full history + future; take tail
            future_df = fc.tail(periods).copy()
    else:
        future_df = fc.tail(periods).copy()

    # Format date column for display
    if date_label in future_df.columns:
        future_df[date_label] = pd.to_datetime(future_df[date_label]).dt.date

    st.subheader("Upcoming predictions")
    st.dataframe(future_df.reset_index(drop=True))

    # Observed + forecast chart
    st.subheader("Observed + Forecast chart")
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(ts['ds'], ts['y'], label='Observed', marker='o', linewidth=1)
    if date_label in fc.columns and 'Predicted Patients' in fc.columns:
        ax.plot(pd.to_datetime(fc[date_label]), fc['Predicted Patients'], label='Forecast', marker='o', linewidth=1)
        ax.fill_between(pd.to_datetime(fc[date_label]), fc['Minimum Expected Patients'], fc['Maximum Expected Patients'], alpha=0.15)
    ax.set_xlabel(date_label)
    ax.set_ylabel('Patient Count')
    ax.legend()
    st.pyplot(fig)

    # Download CSV
    download_df = fc.copy()
    if date_label in download_df.columns:
        download_df[date_label] = pd.to_datetime(download_df[date_label]).dt.strftime('%Y-%m-%d')
    csv = download_df.to_csv(index=False).encode('utf-8')
    st.download_button("⬇ Download forecast CSV", data=csv, file_name=download_name, mime='text/csv')

except Exception as e:
    st.error(f"Forecast failed: {e}")

# Condition-wise forecasts
if condition_mode:
    st.header("Condition-wise forecasts (top conditions)")
    cond_counts = None
    if 'Condition' in df.columns:
        cond_counts = df.groupby([df[date_col].dt.to_period('M').dt.to_timestamp(), 'Condition']).size().reset_index(name='y')
        cond_counts.rename(columns={cond_counts.columns[0]:'ds'}, inplace=True)
    else:
        # try to auto-detect column that looks like condition/diagnosis
        candidates = [c for c in df.columns if 'condition' in c.lower() or 'diagnosis' in c.lower() or 'disease' in c.lower()]
        if candidates:
            cond_counts = df.groupby([df[date_col].dt.to_period('M').dt.to_timestamp(), candidates[0]]).size().reset_index(name='y')
            cond_counts.rename(columns={cond_counts.columns[0]:'ds', cond_counts.columns[1]:'Condition'}, inplace=True)
    if cond_counts is None or cond_counts.empty:
        st.info("No condition/diagnosis column found or not enough data for condition-wise forecast.")
    else:
        cond_counts.rename(columns={cond_counts.columns[1]: 'condition'}, inplace=True)
        top_conditions = cond_counts.groupby('condition')['y'].sum().nlargest(6).index.tolist()
        st.write("Top conditions:", top_conditions)
        cols = st.columns(2)
        cond_results = {}
        for i, cond in enumerate(top_conditions):
            sub = cond_counts[cond_counts['condition'] == cond][['ds','y']].sort_values('ds')
            # aggregate to same freq as selected (use ds already monthly - resample if freq != monthly)
            if freq_code == 'D':
                # expand monthly to daily by distributing counts equally (approx) — simple fallback
                expanded = sub.set_index('ds').resample('D').ffill().fillna(0).reset_index()
                sub_agg = expanded.rename(columns={'ds':'ds','y':'y'})
            elif freq_code == 'M':
                sub_agg = sub.copy()
            else:  # yearly
                sub_agg = sub.set_index('ds').resample('YS').sum().reset_index()
            # if too short history, fallback to mean
            if sub_agg['ds'].nunique() < 8:
                mean_val = float(sub_agg['y'].mean()) if len(sub_agg) else 0.0
                last_date = sub_agg['ds'].max() if len(sub_agg) else ts['ds'].max()
                if freq_code == 'D':
                    idx = pd.date_range(start=last_date + pd.Timedelta(days=1), periods=periods, freq='D')
                elif freq_code == 'M':
                    idx = pd.date_range(start=last_date + pd.offsets.MonthBegin(1), periods=periods, freq='MS')
                else:
                    idx = pd.date_range(start=last_date + pd.offsets.DateOffset(years=1), periods=periods, freq='YS')
                fc_sub = pd.DataFrame({
                    'Date': idx,
                    'Predicted Patients': [mean_val]*periods,
                    'Minimum Expected Patients': [0.0]*periods,
                    'Maximum Expected Patients': [mean_val]*periods
                })
            else:
                try:
                    if model_choice == "Prophet":
                        raw_sub_fc = forecast_prophet(sub_agg.rename(columns={'ds':'ds','y':'y'}), periods=periods, freq=freq_code)
                        fc_sub = rename_forecast_columns(raw_sub_fc, date_label)
                    elif model_choice.startswith("ARIMA"):
                        fc_sub = forecast_arima(sub_agg.rename(columns={'ds':'ds','y':'y'}), periods=periods, freq=freq_code)
                        fc_sub = rename_forecast_columns(fc_sub, date_label)
                    else:
                        fc_sub = forecast_xgboost(sub_agg.rename(columns={'ds':'ds','y':'y'}), periods=periods, freq=freq_code)
                        fc_sub = rename_forecast_columns(fc_sub, date_label)
                    # scale
                    if 'Predicted Patients' in fc_sub.columns:
                        fc_sub['Predicted Patients'] = fc_sub['Predicted Patients'].astype(float) * float(scale)
                        fc_sub['Minimum Expected Patients'] = fc_sub['Minimum Expected Patients'].astype(float) * float(scale)
                        fc_sub['Maximum Expected Patients'] = fc_sub['Maximum Expected Patients'].astype(float) * float(scale)
                except Exception as e:
                    fc_sub = None
                    st.warning(f"Condition forecast for {cond} failed: {e}")
            cond_results[cond] = fc_sub
            with cols[i%2]:
                st.subheader(cond)
                if fc_sub is None or fc_sub.shape[0] == 0:
                    st.write("Not enough data for reliable forecast.")
                else:
                    # show upcoming few predictions
                    display_sub = fc_sub.copy()
                    if date_label in display_sub.columns:
                        display_sub[date_label] = pd.to_datetime(display_sub[date_label]).dt.date
                    st.dataframe(display_sub[[date_label,'Predicted Patients','Minimum Expected Patients','Maximum Expected Patients']].head(periods))

        # prepare combined download for conditions
        download_list = []
        for cond, dfd in cond_results.items():
            if dfd is None: continue
            tmp = dfd.copy()
            tmp['Condition'] = cond
            download_list.append(tmp)
        if download_list:
            all_cond = pd.concat(download_list, ignore_index=True)
            if date_label in all_cond.columns:
                all_cond[date_label] = pd.to_datetime(all_cond[date_label]).dt.strftime('%Y-%m-%d')
            csvc = all_cond.to_csv(index=False).encode('utf-8')
            st.download_button("⬇ Download condition-wise forecasts (CSV)", data=csvc, file_name=f"condition_forecasts_{download_name}", mime='text/csv')

st.markdown("---")

