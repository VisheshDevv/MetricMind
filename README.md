# MetricMind

MetricMind is a Streamlit KPI dashboard for business monitoring, anomaly signals, and forecast-driven decision support.

## Screenshot

_Add dashboard screenshot here (e.g., `docs/screenshot.png`)._

## Setup

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the app:
   ```bash
   streamlit run dashboard.py
   ```

## Features

- KPI monitoring across cash balance, churn, revenue growth, attrition, and sentiment
- Anomaly detection with red point highlights on trend charts
- 3-month forecasting with confidence band visualization
- Date range filtering that updates KPIs, forecasts, and chart views

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub.
2. Open [Streamlit Community Cloud](https://streamlit.io/cloud) and sign in.
3. Create a new app, select this repository and branch.
4. Set `dashboard.py` as the main file.
5. Deploy; Streamlit installs from `requirements.txt` automatically.
