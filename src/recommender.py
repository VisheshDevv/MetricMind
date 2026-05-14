"""
Recommender Module
This module provides business action recommendations based on KPI risks and trends.
"""

import numpy as np

from src.config import KPI_CONFIG


RISK_NAME_TO_KEY = {
    "Cash Balance": "cash_balance",
    "Customer Churn Rate": "customer_churn",
    "Revenue Growth": "revenue_growth",
    "Employee Attrition Rate": "employee_attrition",
    "Customer Sentiment Score": "customer_sentiment",
}


def get_trend_explanation(kpi_name, current_value, predicted_value, historical_data=None):
    """
    Explain why a KPI is changing based on simple trend analysis.
    
    Parameters:
    -----------
    kpi_name : str
        Name of the KPI
    current_value : float
        Current KPI value
    predicted_value : float
        Predicted KPI value
    historical_data : list, optional
        Historical values for trend analysis
        
    Returns:
    --------
    str : Explanation of the trend
    """
    change = predicted_value - current_value
    change_pct = ((predicted_value - current_value) / current_value * 100) if current_value != 0 else 0
    
    # Determine direction
    if change > 0:
        direction = "increasing"
    elif change < 0:
        direction = "decreasing"
    else:
        direction = "stable"
    
    explanations = {
        'cash_balance': {
            'increasing': f"Cash balance is expected to increase by ${abs(change):,.0f} ({abs(change_pct):.1f}%). This could be due to improved collections, reduced expenses, or successful fundraising.",
            'decreasing': f"Cash balance is expected to decrease by ${abs(change):,.0f} ({abs(change_pct):.1f}%). This could indicate higher operating expenses, slower collections, or reduced revenue.",
            'stable': "Cash balance is expected to remain relatively stable."
        },
        'customer_churn': {
            'increasing': f"Churn rate is expected to increase by {abs(change):.2f} percentage points ({abs(change_pct):.1f}%). This suggests customers may be experiencing dissatisfaction or finding better alternatives.",
            'decreasing': f"Churn rate is expected to decrease by {abs(change):.2f} percentage points ({abs(change_pct):.1f}%). Customer retention efforts may be working effectively.",
            'stable': "Churn rate is expected to remain stable."
        },
        'revenue_growth': {
            'increasing': f"Revenue growth is expected to improve by {abs(change):.2f} percentage points. This indicates stronger sales performance or market expansion.",
            'decreasing': f"Revenue growth is expected to decline by {abs(change):.2f} percentage points. This could be due to market saturation, competitive pressure, or seasonal factors.",
            'stable': "Revenue growth is expected to remain stable."
        },
        'employee_attrition': {
            'increasing': f"Attrition rate is expected to increase by {abs(change):.2f} percentage points ({abs(change_pct):.1f}%). This may indicate workplace dissatisfaction, better opportunities elsewhere, or compensation issues.",
            'decreasing': f"Attrition rate is expected to decrease by {abs(change):.2f} percentage points ({abs(change_pct):.1f}%). Employee satisfaction initiatives may be effective.",
            'stable': "Attrition rate is expected to remain stable."
        },
        'customer_sentiment': {
            'increasing': f"Sentiment score is expected to improve by {abs(change):.2f} points ({abs(change_pct):.1f}%). Customer satisfaction initiatives are likely having positive effects.",
            'decreasing': f"Sentiment score is expected to decline by {abs(change):.2f} points ({abs(change_pct):.1f}%). This may be due to product issues, service quality problems, or unmet customer expectations.",
            'stable': "Sentiment score is expected to remain stable."
        }
    }
    
    kpi_key = RISK_NAME_TO_KEY.get(kpi_name, kpi_name.lower().replace(' ', '_'))
    if kpi_key in explanations:
        return explanations[kpi_key].get(direction, "Trend analysis is not available.")
    return f"KPI is {direction} by {abs(change):.2f} ({abs(change_pct):.1f}%)."


def recommend_actions(kpi_name, risk_level, current_value, predicted_value):
    """
    Suggest business actions based on KPI risk level.
    
    Parameters:
    -----------
    kpi_name : str
        Name of the KPI
    risk_level : str
        Risk level ('Low', 'Medium', 'High')
    current_value : float
        Current KPI value
    predicted_value : float
        Predicted KPI value
        
    Returns:
    --------
    list : List of recommended actions
    """
    recommendations = []
    
    # Define recommendations for each KPI and risk level
    action_library = {
        'Cash Balance': {
            'High': [
                "🚨 URGENT: Secure emergency funding or credit line",
                "Immediately reduce non-essential expenses",
                "Accelerate accounts receivable collection",
                "Negotiate extended payment terms with suppliers",
                "Consider short-term cost reduction measures (temporary salary cuts, reduced hours)",
                "Review and optimize cash flow management processes"
            ],
            'Medium': [
                "Monitor cash flow closely on a weekly basis",
                "Focus on improving collections (send reminders, offer early payment discounts)",
                "Review and delay non-critical expenditures",
                "Explore short-term financing options as backup",
                "Optimize inventory levels to free up cash"
            ],
            'Low': [
                "Continue monitoring cash flow monthly",
                "Maintain healthy cash reserves",
                "Consider investment opportunities for excess cash"
            ]
        },
        'Customer Churn Rate': {
            'High': [
                "🚨 CRITICAL: Launch immediate customer retention campaign",
                "Conduct exit interviews with churned customers to identify root causes",
                "Implement win-back program for at-risk customers",
                "Review and improve product/service quality",
                "Offer special retention incentives or discounts",
                "Enhance customer support and response times"
            ],
            'Medium': [
                "Identify and prioritize high-value at-risk customers",
                "Improve customer onboarding and engagement",
                "Collect and act on customer feedback",
                "Enhance customer communication and support",
                "Review pricing strategy for competitiveness"
            ],
            'Low': [
                "Continue monitoring customer satisfaction",
                "Maintain regular customer engagement",
                "Gather feedback proactively"
            ]
        },
        'Revenue Growth': {
            'High': [
                "🚨 URGENT: Develop aggressive sales and marketing strategy",
                "Expand sales team or increase sales efforts",
                "Explore new market segments or geographic expansion",
                "Launch new products or services",
                "Review pricing strategy and consider promotions",
                "Strengthen partnerships and distribution channels"
            ],
            'Medium': [
                "Focus on upselling and cross-selling to existing customers",
                "Improve sales processes and efficiency",
                "Invest in marketing and brand awareness",
                "Analyze competitor strategies and market trends",
                "Enhance customer acquisition campaigns"
            ],
            'Low': [
                "Continue current growth strategies",
                "Monitor market conditions",
                "Look for organic growth opportunities"
            ]
        },
        'Employee Attrition Rate': {
            'High': [
                "🚨 CRITICAL: Conduct employee satisfaction survey immediately",
                "Review compensation and benefits packages",
                "Improve work-life balance and reduce burnout",
                "Enhance career development and growth opportunities",
                "Strengthen company culture and employee engagement",
                "Implement retention bonuses or incentives"
            ],
            'Medium': [
                "Conduct stay interviews with key employees",
                "Improve internal communication and feedback channels",
                "Provide professional development opportunities",
                "Review workload distribution and management practices",
                "Enhance recognition and reward programs"
            ],
            'Low': [
                "Continue monitoring employee satisfaction",
                "Maintain positive workplace culture",
                "Support employee growth and development"
            ]
        },
        'Customer Sentiment Score': {
            'High': [
                "🚨 URGENT: Investigate root causes of customer dissatisfaction",
                "Launch customer feedback campaign to gather detailed insights",
                "Address product/service quality issues immediately",
                "Improve customer service training and processes",
                "Enhance product features based on customer complaints",
                "Implement customer success programs"
            ],
            'Medium': [
                "Increase customer touchpoints and communication",
                "Act on customer feedback proactively",
                "Improve service quality and response times",
                "Enhance customer onboarding and support",
                "Develop customer loyalty programs"
            ],
            'Low': [
                "Continue gathering customer feedback",
                "Maintain high service standards",
                "Look for opportunities to exceed customer expectations"
            ]
        }
    }
    
    # Get recommendations
    if kpi_name in action_library:
        if risk_level in action_library[kpi_name]:
            recommendations = action_library[kpi_name][risk_level]
        else:
            recommendations = ["Continue monitoring this KPI"]
    else:
        recommendations = ["Review KPI trends and take appropriate action"]
    
    return recommendations


def generate_recommendations(risks, kpi_results, predictions):
    """
    Generate recommendations for all KPIs with risks.
    
    Parameters:
    -----------
    risks : list
        List of risk dictionaries
    kpi_results : dict
        Dictionary with current KPI values
    predictions : dict
        Dictionary with predicted KPI values
        
    Returns:
    --------
    dict : Dictionary with recommendations for each KPI
    """
    recommendations_dict = {}
    
    for risk in risks:
        kpi_name = risk['kpi_name']
        risk_level = risk['risk_level']
        
        # Get current and predicted values using canonical keys.
        kpi_key = RISK_NAME_TO_KEY.get(kpi_name, kpi_name.lower().replace(' ', '_'))
        current_value = kpi_results.get(kpi_key, {}).get('value', 0)
        predicted_raw = predictions.get(kpi_key, 0)
        if isinstance(predicted_raw, (list, tuple, np.ndarray)):
            predicted_value = predicted_raw[0] if len(predicted_raw) > 0 else current_value
        else:
            predicted_value = predicted_raw
        
        # Get trend explanation
        trend_explanation = get_trend_explanation(kpi_name, current_value, predicted_value)
        
        # Get action recommendations
        actions = recommend_actions(kpi_name, risk_level, current_value, predicted_value)
        
        recommendations_dict[kpi_key] = {
            'kpi_name': KPI_CONFIG.get(kpi_key, {}).get("label", kpi_name),
            'risk_level': risk_level,
            'trend_explanation': trend_explanation,
            'actions': actions
        }
    
    return recommendations_dict






