"""
KPI Calculator Module
This module calculates KPIs and determines their status (Green/Yellow/Red).
"""

import pandas as pd
import numpy as np
from src.config import KPI_CONFIG


def calculate_cash_balance_status(cash_balance_value, warning_threshold=None, danger_threshold=None):
    """
    Calculate status for Cash Balance KPI.
    
    Parameters:
    -----------
    cash_balance_value : float
        Current cash balance value
    warning_threshold : float
        Threshold below which status becomes Yellow (default: 400000)
    danger_threshold : float
        Threshold below which status becomes Red (default: 300000)
        
    Returns:
    --------
    str : Status ('Green', 'Yellow', or 'Red')
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["cash_balance"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["cash_balance"]["danger_threshold"]
    if cash_balance_value >= warning_threshold:
        return 'Green'
    elif cash_balance_value >= danger_threshold:
        return 'Yellow'
    else:
        return 'Red'


def calculate_churn_rate(churned_customers, total_customers):
    """
    Calculate Customer Churn Rate as a percentage.
    
    Parameters:
    -----------
    churned_customers : int
        Number of customers who churned
    total_customers : int
        Total number of customers
        
    Returns:
    --------
    float : Churn rate as a percentage
    """
    if total_customers == 0:
        return 0.0
    return (churned_customers / total_customers) * 100


def calculate_churn_status(churn_rate, warning_threshold=None, danger_threshold=None):
    """
    Calculate status for Customer Churn Rate.
    
    Parameters:
    -----------
    churn_rate : float
        Churn rate percentage
    warning_threshold : float
        Threshold above which status becomes Yellow (default: 5%)
    danger_threshold : float
        Threshold above which status becomes Red (default: 8%)
        
    Returns:
    --------
    str : Status ('Green', 'Yellow', or 'Red')
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["customer_churn"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["customer_churn"]["danger_threshold"]
    if churn_rate <= warning_threshold:
        return 'Green'
    elif churn_rate <= danger_threshold:
        return 'Yellow'
    else:
        return 'Red'


def calculate_revenue_growth(revenue_data):
    """
    Calculate Revenue Growth Rate (month-over-month).
    
    Parameters:
    -----------
    revenue_data : pandas.DataFrame
        DataFrame with 'date' and 'revenue' columns
        
    Returns:
    --------
    float : Revenue growth rate as a percentage (latest month)
    """
    if len(revenue_data) < 2:
        return 0.0
    
    # Get last two months
    latest_revenue = revenue_data['revenue'].iloc[-1]
    previous_revenue = revenue_data['revenue'].iloc[-2]
    
    if previous_revenue == 0:
        return 0.0
    
    growth_rate = ((latest_revenue - previous_revenue) / previous_revenue) * 100
    return growth_rate


def calculate_revenue_growth_status(growth_rate, warning_threshold=None, danger_threshold=None):
    """
    Calculate status for Revenue Growth.
    
    Parameters:
    -----------
    growth_rate : float
        Revenue growth percentage
    warning_threshold : float
        Threshold below which status becomes Yellow (default: 0%)
    danger_threshold : float
        Threshold below which status becomes Red (default: -5%)
        
    Returns:
    --------
    str : Status ('Green', 'Yellow', or 'Red')
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["revenue_growth"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["revenue_growth"]["danger_threshold"]
    if growth_rate >= warning_threshold:
        return 'Green'
    elif growth_rate >= danger_threshold:
        return 'Yellow'
    else:
        return 'Red'


def calculate_attrition_rate(employees_left, total_employees):
    """
    Calculate Employee Attrition Rate as a percentage.
    
    Parameters:
    -----------
    employees_left : int
        Number of employees who left
    total_employees : int
        Total number of employees
        
    Returns:
    --------
    float : Attrition rate as a percentage
    """
    if total_employees == 0:
        return 0.0
    return (employees_left / total_employees) * 100


def calculate_attrition_status(attrition_rate, warning_threshold=None, danger_threshold=None):
    """
    Calculate status for Employee Attrition Rate.
    
    Parameters:
    -----------
    attrition_rate : float
        Attrition rate percentage
    warning_threshold : float
        Threshold above which status becomes Yellow (default: 5%)
    danger_threshold : float
        Threshold above which status becomes Red (default: 8%)
        
    Returns:
    --------
    str : Status ('Green', 'Yellow', or 'Red')
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["employee_attrition"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["employee_attrition"]["danger_threshold"]
    if attrition_rate <= warning_threshold:
        return 'Green'
    elif attrition_rate <= danger_threshold:
        return 'Yellow'
    else:
        return 'Red'


def calculate_sentiment_status(sentiment_score, warning_threshold=None, danger_threshold=None):
    """
    Calculate status for Customer Sentiment Score (1-5 scale).
    
    Parameters:
    -----------
    sentiment_score : float
        Sentiment score (typically 1-5)
    warning_threshold : float
        Threshold below which status becomes Yellow (default: 3.0)
    danger_threshold : float
        Threshold below which status becomes Red (default: 2.5)
        
    Returns:
    --------
    str : Status ('Green', 'Yellow', or 'Red')
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["customer_sentiment"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["customer_sentiment"]["danger_threshold"]
    if sentiment_score >= warning_threshold:
        return 'Green'
    elif sentiment_score >= danger_threshold:
        return 'Yellow'
    else:
        return 'Red'


def get_kpi_series(kpi_key: str, df) -> "np.ndarray":
    """
    Extract a numeric KPI series from a DataFrame.

    Single source of truth — used by anomaly_detector, dashboard chart helpers,
    and anywhere else that needs the derived series for a KPI.
    """
    if df is None or df.empty:
        return np.array([], dtype=float)

    if kpi_key == "cash_balance":
        return df["cash_balance"].to_numpy(dtype=float)
    if kpi_key == "customer_churn":
        total = df["total_customers"].to_numpy(dtype=float)
        churned = df["churned_customers"].to_numpy(dtype=float)
        return np.where(total == 0, 0.0, (churned / total) * 100.0)
    if kpi_key == "revenue_growth":
        revenue = df["revenue"].to_numpy(dtype=float)
        if len(revenue) < 2:
            return np.array([], dtype=float)
        growth = []
        for i in range(1, len(revenue)):
            prev = revenue[i - 1]
            growth.append(0.0 if prev == 0 else ((revenue[i] - prev) / prev) * 100.0)
        return np.asarray(growth, dtype=float)
    if kpi_key == "employee_attrition":
        total = df["total_employees"].to_numpy(dtype=float)
        left = df["employees_left"].to_numpy(dtype=float)
        return np.where(total == 0, 0.0, (left / total) * 100.0)
    if kpi_key == "customer_sentiment":
        return df["sentiment_score"].to_numpy(dtype=float)
    return np.array([], dtype=float)


def calculate_all_kpis(kpi_data):
    """
    Calculate all KPIs and their statuses.
    
    Parameters:
    -----------
    kpi_data : dict
        Dictionary containing DataFrames for each KPI
        
    Returns:
    --------
    dict : Dictionary with calculated KPIs and their statuses
    """
    results = {}
    
    # 1. Cash Balance
    if kpi_data.get('cash_balance') is not None:
        df = kpi_data['cash_balance']
        if not df.empty:
            latest_balance = df['cash_balance'].iloc[-1]
            status = calculate_cash_balance_status(latest_balance)
            results['cash_balance'] = {
                'value': latest_balance,
                'status': status,
                'label': KPI_CONFIG["cash_balance"]["label"],
                'unit': KPI_CONFIG["cash_balance"]["unit"]
            }
    
    # 2. Customer Churn Rate
    if kpi_data.get('customer_churn') is not None:
        df = kpi_data['customer_churn']
        if not df.empty:
            latest = df.iloc[-1]
            churn_rate = calculate_churn_rate(latest['churned_customers'], latest['total_customers'])
            status = calculate_churn_status(churn_rate)
            results['customer_churn'] = {
                'value': churn_rate,
                'status': status,
                'label': KPI_CONFIG["customer_churn"]["label"],
                'unit': KPI_CONFIG["customer_churn"]["unit"]
            }
    
    # 3. Revenue Growth
    if kpi_data.get('revenue') is not None:
        df = kpi_data['revenue']
        if not df.empty and len(df) >= 2:
            growth_rate = calculate_revenue_growth(df)
            status = calculate_revenue_growth_status(growth_rate)
            latest_revenue = df['revenue'].iloc[-1]
            results['revenue_growth'] = {
                'value': growth_rate,
                'status': status,
                'label': KPI_CONFIG["revenue_growth"]["label"],
                'unit': KPI_CONFIG["revenue_growth"]["unit"],
                'current_revenue': latest_revenue
            }
    
    # 4. Employee Attrition Rate
    if kpi_data.get('employee_attrition') is not None:
        df = kpi_data['employee_attrition']
        if not df.empty:
            latest = df.iloc[-1]
            attrition_rate = calculate_attrition_rate(latest['employees_left'], latest['total_employees'])
            status = calculate_attrition_status(attrition_rate)
            results['employee_attrition'] = {
                'value': attrition_rate,
                'status': status,
                'label': KPI_CONFIG["employee_attrition"]["label"],
                'unit': KPI_CONFIG["employee_attrition"]["unit"]
            }
    
    # 5. Customer Sentiment Score
    if kpi_data.get('customer_sentiment') is not None:
        df = kpi_data['customer_sentiment']
        if not df.empty:
            latest_sentiment = df['sentiment_score'].iloc[-1]
            status = calculate_sentiment_status(latest_sentiment)
            results['customer_sentiment'] = {
                'value': latest_sentiment,
                'status': status,
                'label': KPI_CONFIG["customer_sentiment"]["label"],
                'unit': KPI_CONFIG["customer_sentiment"]["unit"]
            }
    
    return results






