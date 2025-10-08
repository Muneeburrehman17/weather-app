import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta
import requests
import json
import time
from geopy.geocoders import Nominatim
import warnings
warnings.filterwarnings('ignore')

# Page config
st.set_page_config(
    page_title="Weather Prediction AI",
    page_icon="🌤️",
    layout="wide"
)

# Title
st.title("🌤️ Weather Prediction AI")
st.markdown("AI-powered weather forecasting system")

# Sidebar
st.sidebar.header("Settings")
city = st.sidebar.text_input("Enter City Name", "Karachi")
days_ahead = st.sidebar.slider("Predict Days Ahead", 1, 7, 3)

# Generate synthetic weather data for training
@st.cache_data
def generate_weather_data():
    np.random.seed(42)
    dates = pd.date_range(start='2020-01-01', end='2023-12-31', freq='D')
    
    data = []
    for i, date in enumerate(dates):
        # Seasonal patterns
        day_of_year = date.timetuple().tm_yday
        temp_base = 25 + 10 * np.sin(2 * np.pi * day_of_year / 365)
        
        temp = temp_base + np.random.normal(0, 5)
        humidity = 50 + 30 * np.sin(2 * np.pi * day_of_year / 365 + np.pi/4) + np.random.normal(0, 10)
        pressure = 1013 + np.random.normal(0, 20)
        wind_speed = abs(np.random.normal(10, 5))
        
        data.append({
            'date': date,
            'temperature': temp,
            'humidity': max(0, min(100, humidity)),
            'pressure': pressure,
            'wind_speed': wind_speed,
            'day_of_year': day_of_year,
            'month': date.month,
            'day': date.day
        })
    
    return pd.DataFrame(data)

# Train model
@st.cache_resource
def train_model():
    df = generate_weather_data()
    
    features = ['day_of_year', 'month', 'day', 'humidity', 'pressure', 'wind_speed']
    X = df[features]
    y = df['temperature']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    
    return model, mae

# Load model
model, mae = train_model()

# Main content
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader(f"Weather Prediction for {city}")
    
    # Generate predictions
    predictions = []
    current_date = datetime.now()
    
    for i in range(days_ahead):
        pred_date = current_date + timedelta(days=i+1)
        day_of_year = pred_date.timetuple().tm_yday
        
        # Base weather conditions (you can make these dynamic)
        base_humidity = 60 + 20 * np.sin(2 * np.pi * day_of_year / 365)
        base_pressure = 1013 + np.random.normal(0, 10)
        base_wind = abs(np.random.normal(8, 3))
        
        features = np.array([[
            day_of_year,
            pred_date.month,
            pred_date.day,
            base_humidity,
            base_pressure,
            base_wind
        ]])
        
        temp_pred = model.predict(features)[0]
        
        predictions.append({
            'Date': pred_date.strftime('%Y-%m-%d'),
            'Temperature (°C)': round(temp_pred, 1),
            'Humidity (%)': round(base_humidity, 1),
            'Pressure (hPa)': round(base_pressure, 1),
            'Wind Speed (km/h)': round(base_wind, 1)
        })
    
    # Display predictions table
    pred_df = pd.DataFrame(predictions)
    st.dataframe(pred_df, use_container_width=True)
    
    # Temperature chart
    fig = px.line(pred_df, x='Date', y='Temperature (°C)', 
                  title='Temperature Forecast',
                  markers=True)
    fig.update_layout(height=400)
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("Model Performance")
    st.metric("Model Accuracy (MAE)", f"{mae:.2f}°C")
    
    # Current weather display (simulated)
    st.subheader("Current Weather")
    current_temp = 25 + np.random.normal(0, 5)
    current_humidity = 60 + np.random.normal(0, 10)
    
    st.metric("Temperature", f"{current_temp:.1f}°C")
    st.metric("Humidity", f"{current_humidity:.1f}%")
    st.metric("Pressure", "1013 hPa")
    
    # Weather icon based on temperature
    if current_temp > 30:
        st.markdown("☀️ **Sunny**")
    elif current_temp > 20:
        st.markdown("⛅ **Partly Cloudy**")
    else:
        st.markdown("☁️ **Cloudy**")

# Historical data section
st.subheader("Historical Weather Data")
historical_data = generate_weather_data()
recent_data = historical_data.tail(30)

fig_hist = px.line(recent_data, x='date', y='temperature', 
                   title='Temperature Trend (Last 30 Days)')
st.plotly_chart(fig_hist, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("**Weather Prediction AI** - Powered by Machine Learning")