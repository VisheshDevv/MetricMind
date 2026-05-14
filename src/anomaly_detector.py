"""
Anomaly detection helpers for KPI series using rolling z-score.
"""

import numpy as np

# Import the single source of truth for KPI series extraction.
# This replaces the duplicate logic that previously lived in this file.
from src.kpi_calculator import get_kpi_series


def detect_anomalies(series, threshold=2.0, window=6):
    """Return a bool mask where the rolling z-score exceeds *threshold*.

    Parameters
    ----------
    series : array-like
        Numeric KPI values in chronological order.
    threshold : float
        Number of standard deviations above which a point is flagged.
    window : int
        How many preceding data points form the rolling reference window.
    """
    values = np.asarray(series, dtype=float)
    n = len(values)
    flags = np.zeros(n, dtype=bool)
    if n == 0:
        return flags

    for i in range(n):
        start = max(0, i - window)
        ref = values[start:i]
        if len(ref) < 2:
            continue
        mean = np.mean(ref)
        std = np.std(ref)
        if std == 0:
            continue
        flags[i] = abs(values[i] - mean) > threshold * std

    return flags


def detect_all_anomalies(kpi_data):
    """Run anomaly detection across all KPIs and return a dict of bool masks."""
    # Maps each KPI key to the data-dict key where its DataFrame lives.
    mapping = {
        "cash_balance": "cash_balance",
        "customer_churn": "customer_churn",
        "revenue_growth": "revenue",
        "employee_attrition": "employee_attrition",
        "customer_sentiment": "customer_sentiment",
    }

    return {
        kpi_key: detect_anomalies(get_kpi_series(kpi_key, kpi_data.get(data_key)))
        for kpi_key, data_key in mapping.items()
    }

