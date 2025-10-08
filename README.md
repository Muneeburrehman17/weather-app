# Weather Prediction AI 🌤️

AI-powered weather forecasting system built with Streamlit and Machine Learning.

## Features

- **AI Weather Prediction**: Uses Random Forest algorithm to predict weather
- **Interactive Dashboard**: Real-time weather visualization
- **Multi-day Forecast**: Predict weather up to 7 days ahead
- **Historical Analysis**: View past weather trends
- **City-based Predictions**: Enter any city name for predictions

## Installation

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run the app:
```bash
streamlit run app.py
```

## How it Works

1. **Data Generation**: Creates synthetic weather data with seasonal patterns
2. **Model Training**: Uses Random Forest Regressor for temperature prediction
3. **Prediction**: Forecasts weather based on date and atmospheric conditions
4. **Visualization**: Interactive charts using Plotly

## Usage

1. Enter city name in sidebar
2. Select number of days to predict (1-7)
3. View predictions in table and chart format
4. Check model accuracy and current weather conditions

## Technologies Used

- **Streamlit**: Web app framework
- **Scikit-learn**: Machine learning
- **Plotly**: Interactive visualizations
- **Pandas**: Data manipulation
- **NumPy**: Numerical computations