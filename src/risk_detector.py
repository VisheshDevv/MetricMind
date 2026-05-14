"""
Risk Detector Module
This module detects risks based on KPI thresholds and trends.
"""

import pandas as pd
import numpy as np
from src.config import KPI_CONFIG


def detect_cash_balance_risk(current_value, predicted_value, warning_threshold=None, danger_threshold=None):
    """
    Detect risk for Cash Balance KPI.
    
    Parameters:
    -----------
    current_value : float
        Current cash balance
    predicted_value : float
        Predicted cash balance for next month
    warning_threshold : float
        Warning threshold
    danger_threshold : float
        Danger threshold
        
    Returns:
    --------
    dict : Risk information
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["cash_balance"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["cash_balance"]["danger_threshold"]
    risk_level = 'Low'
    risk_message = ''
    
    # Check current status
    if current_value < danger_threshold:
        risk_level = 'High'
        risk_message = f'Critical: Cash balance (${current_value:,.0f}) is below danger threshold (${danger_threshold:,.0f})'
    elif current_value < warning_threshold:
        risk_level = 'Medium'
        risk_message = f'Warning: Cash balance (${current_value:,.0f}) is below warning threshold (${warning_threshold:,.0f})'
    
    # Check predicted trend
    if predicted_value < current_value:
        decline_pct = ((current_value - predicted_value) / current_value) * 100
        if decline_pct > 5:
            if risk_level == 'Low':
                risk_level = 'Medium'
            risk_message += f' | Predicted decline of {decline_pct:.1f}% next month'
    
    if predicted_value < danger_threshold:
        risk_level = 'High'
        risk_message += f' | Prediction shows cash will drop below danger threshold'
    
    return {
        'risk_level': risk_level,
        'risk_message': risk_message if risk_message else 'Cash balance is stable',
        'kpi_name': KPI_CONFIG["cash_balance"]["label"]
    }


def detect_churn_risk(current_value, predicted_value, warning_threshold=None, danger_threshold=None):
    """
    Detect risk for Customer Churn Rate.
    
    Parameters:
    -----------
    current_value : float
        Current churn rate percentage
    predicted_value : float
        Predicted churn rate for next month
    warning_threshold : float
        Warning threshold percentage
    danger_threshold : float
        Danger threshold percentage
        
    Returns:
    --------
    dict : Risk information
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["customer_churn"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["customer_churn"]["danger_threshold"]
    risk_level = 'Low'
    risk_message = ''
    
    # Check current status
    if current_value > danger_threshold:
        risk_level = 'High'
        risk_message = f'Critical: Churn rate ({current_value:.2f}%) exceeds danger threshold ({danger_threshold}%)'
    elif current_value > warning_threshold:
        risk_level = 'Medium'
        risk_message = f'Warning: Churn rate ({current_value:.2f}%) exceeds warning threshold ({warning_threshold}%)'
    
    # Check predicted trend
    if predicted_value > current_value:
        increase = predicted_value - current_value
        if increase > 1.0:  # More than 1% increase
            if risk_level == 'Low':
                risk_level = 'Medium'
            risk_message += f' | Predicted increase of {increase:.2f}% next month'
    
    if predicted_value > danger_threshold:
        risk_level = 'High'
        risk_message += f' | Prediction shows churn will exceed danger threshold'
    
    return {
        'risk_level': risk_level,
        'risk_message': risk_message if risk_message else 'Churn rate is stable',
        'kpi_name': KPI_CONFIG["customer_churn"]["label"]
    }


def detect_revenue_growth_risk(current_value, predicted_value, warning_threshold=None, danger_threshold=None):
    """
    Detect risk for Revenue Growth.
    
    Parameters:
    -----------
    current_value : float
        Current revenue growth percentage
    predicted_value : float
        Predicted revenue growth for next month
    warning_threshold : float
        Warning threshold percentage
    danger_threshold : float
        Danger threshold percentage (negative)
        
    Returns:
    --------
    dict : Risk information
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["revenue_growth"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["revenue_growth"]["danger_threshold"]
    risk_level = 'Low'
    risk_message = ''
    
    # Check current status
    if current_value < danger_threshold:
        risk_level = 'High'
        risk_message = f'Critical: Revenue growth ({current_value:.2f}%) is below danger threshold ({danger_threshold}%)'
    elif current_value < warning_threshold:
        risk_level = 'Medium'
        risk_message = f'Warning: Revenue growth ({current_value:.2f}%) is negative'
    
    # Check predicted trend
    if predicted_value < current_value:
        decline = current_value - predicted_value
        if decline > 2.0:  # More than 2% decline
            if risk_level == 'Low':
                risk_level = 'Medium'
            risk_message += f' | Predicted decline of {decline:.2f}% next month'
    
    if predicted_value < danger_threshold:
        risk_level = 'High'
        risk_message += f' | Prediction shows revenue will decline significantly'
    
    return {
        'risk_level': risk_level,
        'risk_message': risk_message if risk_message else 'Revenue growth is healthy',
        'kpi_name': KPI_CONFIG["revenue_growth"]["label"]
    }


def detect_attrition_risk(current_value, predicted_value, warning_threshold=None, danger_threshold=None):
    """
    Detect risk for Employee Attrition Rate.
    
    Parameters:
    -----------
    current_value : float
        Current attrition rate percentage
    predicted_value : float
        Predicted attrition rate for next month
    warning_threshold : float
        Warning threshold percentage
    danger_threshold : float
        Danger threshold percentage
        
    Returns:
    --------
    dict : Risk information
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["employee_attrition"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["employee_attrition"]["danger_threshold"]
    risk_level = 'Low'
    risk_message = ''
    
    # Check current status
    if current_value > danger_threshold:
        risk_level = 'High'
        risk_message = f'Critical: Attrition rate ({current_value:.2f}%) exceeds danger threshold ({danger_threshold}%)'
    elif current_value > warning_threshold:
        risk_level = 'Medium'
        risk_message = f'Warning: Attrition rate ({current_value:.2f}%) exceeds warning threshold ({warning_threshold}%)'
    
    # Check predicted trend
    if predicted_value > current_value:
        increase = predicted_value - current_value
        if increase > 1.0:  # More than 1% increase
            if risk_level == 'Low':
                risk_level = 'Medium'
            risk_message += f' | Predicted increase of {increase:.2f}% next month'
    
    if predicted_value > danger_threshold:
        risk_level = 'High'
        risk_message += f' | Prediction shows attrition will exceed danger threshold'
    
    return {
        'risk_level': risk_level,
        'risk_message': risk_message if risk_message else 'Attrition rate is stable',
        'kpi_name': KPI_CONFIG["employee_attrition"]["label"]
    }


def detect_sentiment_risk(current_value, predicted_value, warning_threshold=None, danger_threshold=None):
    """
    Detect risk for Customer Sentiment Score.
    
    Parameters:
    -----------
    current_value : float
        Current sentiment score (1-5)
    predicted_value : float
        Predicted sentiment score for next month
    warning_threshold : float
        Warning threshold
    danger_threshold : float
        Danger threshold
        
    Returns:
    --------
    dict : Risk information
    """
    if warning_threshold is None:
        warning_threshold = KPI_CONFIG["customer_sentiment"]["warning_threshold"]
    if danger_threshold is None:
        danger_threshold = KPI_CONFIG["customer_sentiment"]["danger_threshold"]
    risk_level = 'Low'
    risk_message = ''
    
    # Check current status
    if current_value < danger_threshold:
        risk_level = 'High'
        risk_message = f'Critical: Sentiment score ({current_value:.2f}/5.0) is below danger threshold ({danger_threshold})'
    elif current_value < warning_threshold:
        risk_level = 'Medium'
        risk_message = f'Warning: Sentiment score ({current_value:.2f}/5.0) is below warning threshold ({warning_threshold})'
    
    # Check predicted trend
    if predicted_value < current_value:
        decline = current_value - predicted_value
        if decline > 0.2:  # More than 0.2 point decline
            if risk_level == 'Low':
                risk_level = 'Medium'
            risk_message += f' | Predicted decline of {decline:.2f} points next month'
    
    if predicted_value < danger_threshold:
        risk_level = 'High'
        risk_message += f' | Prediction shows sentiment will drop below danger threshold'
    
    return {
        'risk_level': risk_level,
        'risk_message': risk_message if risk_message else 'Customer sentiment is positive',
        'kpi_name': KPI_CONFIG["customer_sentiment"]["label"]
    }


def detect_all_risks(kpi_results, predictions):
    """
    Detect risks for all KPIs.
    
    Parameters:
    -----------
    kpi_results : dict
        Dictionary with current KPI values and statuses
    predictions : dict
        Dictionary with predicted KPI values
        
    Returns:
    --------
    list : List of risk dictionaries
    """
    risks = []
    
    # Cash Balance
    if 'cash_balance' in kpi_results and 'cash_balance' in predictions:
        next_month_pred = predictions['cash_balance'][0] if isinstance(predictions['cash_balance'], (list, tuple, np.ndarray)) else predictions['cash_balance']
        risk = detect_cash_balance_risk(
            kpi_results['cash_balance']['value'],
            next_month_pred
        )
        risks.append(risk)
    
    # Customer Churn
    if 'customer_churn' in kpi_results and 'customer_churn' in predictions:
        next_month_pred = predictions['customer_churn'][0] if isinstance(predictions['customer_churn'], (list, tuple, np.ndarray)) else predictions['customer_churn']
        risk = detect_churn_risk(
            kpi_results['customer_churn']['value'],
            next_month_pred
        )
        risks.append(risk)
    
    # Revenue Growth
    if 'revenue_growth' in kpi_results and 'revenue_growth' in predictions:
        next_month_pred = predictions['revenue_growth'][0] if isinstance(predictions['revenue_growth'], (list, tuple, np.ndarray)) else predictions['revenue_growth']
        risk = detect_revenue_growth_risk(
            kpi_results['revenue_growth']['value'],
            next_month_pred
        )
        risks.append(risk)
    
    # Employee Attrition
    if 'employee_attrition' in kpi_results and 'employee_attrition' in predictions:
        next_month_pred = predictions['employee_attrition'][0] if isinstance(predictions['employee_attrition'], (list, tuple, np.ndarray)) else predictions['employee_attrition']
        risk = detect_attrition_risk(
            kpi_results['employee_attrition']['value'],
            next_month_pred
        )
        risks.append(risk)
    
    # Customer Sentiment
    if 'customer_sentiment' in kpi_results and 'customer_sentiment' in predictions:
        next_month_pred = predictions['customer_sentiment'][0] if isinstance(predictions['customer_sentiment'], (list, tuple, np.ndarray)) else predictions['customer_sentiment']
        risk = detect_sentiment_risk(
            kpi_results['customer_sentiment']['value'],
            next_month_pred
        )
        risks.append(risk)
    
    return risks






