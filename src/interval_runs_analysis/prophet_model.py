from prophet import Prophet
import pandas as pd

def fit_prophet_model(time_sec, hr_values):
    # 1. Prepare Data
    df = pd.DataFrame({
        'ds': pd.to_datetime(time_sec, unit='s', origin='2026-01-01'),
        'y': hr_values
    })

    # 2. Initialize Model with Custom Workout Seasonality
    # period is in days, so 240 seconds is 240 / (24*3600) days
    interval_period = 240 / 86400 
    
    m = Prophet(yearly_seasonality=False, weekly_seasonality=False, daily_seasonality=False)
    m.add_seasonality(name='treadmill_interval', period=interval_period, fourier_order=8)
    
    # 3. Fit Model
    m.fit(df)
    
    # 4. Forecast/Decompose
    forecast = m.predict(df)
    return m, forecast

# --- Usage ---
# model, forecast = fit_prophet_model(time_axis, aligned_data[0])
# model.plot_components(forecast)