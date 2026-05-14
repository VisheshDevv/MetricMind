"""
Central configuration for KPI metadata and thresholds.

All threshold numbers must live in this file (single source of truth).
"""

from __future__ import annotations

KPI_CONFIG = {
    "cash_balance": {
        "label": "Cash Balance",
        "unit": "USD",
        "higher_is_better": True,
        "warning_threshold": 400_000,
        "danger_threshold": 300_000,
    },
    "customer_churn": {
        "label": "Customer Churn Rate",
        "unit": "%",
        "higher_is_better": False,
        "warning_threshold": 5.0,
        "danger_threshold": 8.0,
    },
    "revenue_growth": {
        "label": "Revenue Growth",
        "unit": "%",
        "higher_is_better": True,
        "warning_threshold": 0.0,
        "danger_threshold": -5.0,
    },
    "employee_attrition": {
        "label": "Employee Attrition Rate",
        "unit": "%",
        "higher_is_better": False,
        "warning_threshold": 5.0,
        "danger_threshold": 8.0,
    },
    "customer_sentiment": {
        "label": "Customer Sentiment Score",
        "unit": "/5.0",
        "higher_is_better": True,
        "warning_threshold": 3.0,
        "danger_threshold": 2.5,
    },
}

