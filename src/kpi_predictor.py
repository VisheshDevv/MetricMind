"""
KPI Predictor Module
This module uses simple machine learning models to predict future KPI values.
Uses Linear Regression for simplicity (beginner-friendly approach).
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from src.kpi_calculator import calculate_revenue_growth


def create_sequences(data, n_periods=3):
    """
    Create sequences for time series prediction.
    Uses the last n_periods values to predict the next value.
    
    Parameters:
    -----------
    data : pandas.Series or numpy array
        Time series data
    n_periods : int
        Number of previous periods to use for prediction (default: 3)
        
    Returns:
    --------
    X, y : Features and target arrays
    """
    # Convert to numpy array if it's a pandas Series
    if hasattr(data, 'values'):
        data = data.values
    else:
        data = np.array(data)
    
    X = []
    y = []
    
    for i in range(n_periods, len(data)):
        X.append(data[i-n_periods:i])
        y.append(data[i])
    
    return np.array(X), np.array(y)


def _forecast_series(series, periods_ahead=3, min_value=None, max_value=None):
    """Forecast N steps and confidence bounds using rolling predictions."""
    data = np.asarray(series, dtype=float)
    if data.size == 0:
        return [0.0] * periods_ahead, [0.0] * periods_ahead, [0.0] * periods_ahead

    if data.size < 4:
        base = float(data[-1])
        if min_value is not None:
            base = max(min_value, base)
        if max_value is not None:
            base = min(max_value, base)
        preds = [base] * periods_ahead
        return preds, preds.copy(), preds.copy()

    X, y = create_sequences(data, n_periods=3)
    if len(X) == 0:
        base = float(data[-1])
        preds = [base] * periods_ahead
        return preds, preds.copy(), preds.copy()

    model = LinearRegression()
    model.fit(X, y)
    y_fit = model.predict(X)
    residual_std = float(np.std(y - y_fit)) if len(y) > 1 else 0.0

    rolling = data.astype(float).tolist()
    predictions = []
    upper = []
    lower = []

    for _ in range(periods_ahead):
        next_value = float(model.predict(np.array(rolling[-3:]).reshape(1, -1))[0])
        if min_value is not None:
            next_value = max(min_value, next_value)
        if max_value is not None:
            next_value = min(max_value, next_value)

        predictions.append(next_value)
        upper.append(next_value + residual_std)
        lower.append(next_value - residual_std)
        rolling.append(next_value)

    if min_value is not None:
        lower = [max(min_value, v) for v in lower]
        upper = [max(min_value, v) for v in upper]
    if max_value is not None:
        lower = [min(max_value, v) for v in lower]
        upper = [min(max_value, v) for v in upper]

    return predictions, upper, lower


def predict_cash_balance(df, periods_ahead=3):
    return _forecast_series(df["cash_balance"].values, periods_ahead=periods_ahead, min_value=0.0)


def predict_churn_rate(df, periods_ahead=3):
    churn_rates = np.where(
        df["total_customers"].values == 0,
        0.0,
        (df["churned_customers"].values / df["total_customers"].values) * 100.0,
    )
    return _forecast_series(churn_rates, periods_ahead=periods_ahead, min_value=0.0, max_value=100.0)


def predict_revenue_growth(df, periods_ahead=3):
    if len(df) < 2:
        base = 0.0
        return [base] * periods_ahead, [base] * periods_ahead, [base] * periods_ahead

    growth_rates = []
    for i in range(1, len(df)):
        prev_revenue = df["revenue"].iloc[i - 1]
        curr_revenue = df["revenue"].iloc[i]
        if prev_revenue != 0:
            growth_rates.append(((curr_revenue - prev_revenue) / prev_revenue) * 100)
    if not growth_rates:
        base = calculate_revenue_growth(df)
        return [base] * periods_ahead, [base] * periods_ahead, [base] * periods_ahead
    return _forecast_series(growth_rates, periods_ahead=periods_ahead)


def predict_attrition_rate(df, periods_ahead=3):
    attrition_rates = np.where(
        df["total_employees"].values == 0,
        0.0,
        (df["employees_left"].values / df["total_employees"].values) * 100.0,
    )
    return _forecast_series(attrition_rates, periods_ahead=periods_ahead, min_value=0.0, max_value=100.0)


def predict_sentiment_score(df, periods_ahead=3):
    return _forecast_series(df["sentiment_score"].values, periods_ahead=periods_ahead, min_value=1.0, max_value=5.0)


def predict_all_kpis(kpi_data):
    """
    Predict next month's values for all KPIs.
    
    Parameters:
    -----------
    kpi_data : dict
        Dictionary containing DataFrames for each KPI
        
    Returns:
    --------
    tuple : (predictions, forecast_upper, forecast_lower)
    """
    predictions = {}
    forecast_upper = {}
    forecast_lower = {}
    
    # Predict each KPI
    if kpi_data.get('cash_balance') is not None:
        df = kpi_data['cash_balance']
        if not df.empty:
            p, u, l = predict_cash_balance(df, periods_ahead=3)
            predictions['cash_balance'] = p
            forecast_upper['cash_balance'] = u
            forecast_lower['cash_balance'] = l
    
    if kpi_data.get('customer_churn') is not None:
        df = kpi_data['customer_churn']
        if not df.empty:
            p, u, l = predict_churn_rate(df, periods_ahead=3)
            predictions['customer_churn'] = p
            forecast_upper['customer_churn'] = u
            forecast_lower['customer_churn'] = l
    
    if kpi_data.get('revenue') is not None:
        df = kpi_data['revenue']
        if not df.empty:
            p, u, l = predict_revenue_growth(df, periods_ahead=3)
            predictions['revenue_growth'] = p
            forecast_upper['revenue_growth'] = u
            forecast_lower['revenue_growth'] = l
    
    if kpi_data.get('employee_attrition') is not None:
        df = kpi_data['employee_attrition']
        if not df.empty:
            p, u, l = predict_attrition_rate(df, periods_ahead=3)
            predictions['employee_attrition'] = p
            forecast_upper['employee_attrition'] = u
            forecast_lower['employee_attrition'] = l
    
    if kpi_data.get('customer_sentiment') is not None:
        df = kpi_data['customer_sentiment']
        if not df.empty:
            p, u, l = predict_sentiment_score(df, periods_ahead=3)
            predictions['customer_sentiment'] = p
            forecast_upper['customer_sentiment'] = u
            forecast_lower['customer_sentiment'] = l
    
    return predictions, forecast_upper, forecast_lower

