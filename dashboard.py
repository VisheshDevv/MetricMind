"""
MetricMind dashboard.
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.anomaly_detector import detect_all_anomalies
from src.kpi_calculator import get_kpi_series
from src.data_loader import (
    CSV_FILES,
    any_kpi_loaded,
    categorize_uploads,
    get_expected_csv_guide,
    load_kpi_data,
)
from src.kpi_calculator import calculate_all_kpis
from src.kpi_predictor import predict_all_kpis
from src.recommender import generate_recommendations
from src.risk_detector import detect_all_risks

st.set_page_config(page_title="MetricMind", page_icon="🧠", layout="wide", initial_sidebar_state="expanded")

sns.set_style("whitegrid")
try:
    plt.style.use("seaborn-v0_8-darkgrid")
except OSError:
    plt.style.use("seaborn-darkgrid")

st.markdown(
    """
    <style>
    .main-header { font-size: 2.7rem; font-weight: 700; color: #1f77b4; text-align: center; margin-bottom: 0.5rem; }
    .sub-header { text-align: center; color: #666; margin-bottom: 1.5rem; }
    </style>
    """,
    unsafe_allow_html=True,
)

KPI_ORDER_FULL = ["cash_balance", "customer_churn", "revenue_growth", "employee_attrition", "customer_sentiment"]
KPI_DATA_KEY = {
    "cash_balance": "cash_balance",
    "customer_churn": "customer_churn",
    "revenue_growth": "revenue",
    "employee_attrition": "employee_attrition",
    "customer_sentiment": "customer_sentiment",
}


@st.cache_data(ttl=300, show_spinner=False)
def _cached_load_from_folder(folder_path: str):
    """Cache folder-based KPI loading for 5 minutes to avoid re-reading on every widget interaction."""
    return load_kpi_data(data_folder=folder_path, use_folder=True)


def get_status_color(status):
    return {"Green": "#00cc00", "Yellow": "#ffaa00", "Red": "#ff0000"}.get(status, "#666666")


def get_status_emoji(status):
    return {"Green": "🟢", "Yellow": "🟡", "Red": "🔴"}.get(status, "⚪")


def get_risk_color(risk_level):
    return {"Low": "#00cc00", "Medium": "#ffaa00", "High": "#ff0000"}.get(risk_level, "#666666")


def format_kpi_value(kpi_key, value):
    if kpi_key == "cash_balance":
        return f"${value:,.0f}"
    if kpi_key in ["customer_churn", "employee_attrition", "revenue_growth"]:
        return f"{value:.2f}%"
    return f"{value:.2f}"


def get_chart_series(kpi_key, df):
    if df is None or df.empty:
        return np.array([]), np.array([])
    if kpi_key == "cash_balance":
        return pd.to_datetime(df["date"]), df["cash_balance"].to_numpy(dtype=float)
    if kpi_key == "customer_churn":
        return pd.to_datetime(df["date"]), get_kpi_series(kpi_key, df)
    if kpi_key == "revenue_growth":
        values = get_kpi_series(kpi_key, df)
        if len(values) == 0:
            return np.array([]), np.array([])
        return pd.to_datetime(df["date"].iloc[1:]), values
    if kpi_key == "employee_attrition":
        return pd.to_datetime(df["date"]), get_kpi_series(kpi_key, df)
    if kpi_key == "customer_sentiment":
        return pd.to_datetime(df["date"]), df["sentiment_score"].to_numpy(dtype=float)
    return np.array([]), np.array([])


def render_trend_chart(
    kpi_key,
    df,
    ax,
    anomalies=None,
    forecast=None,
    forecast_upper=None,
    forecast_lower=None,
):
    dates, values = get_chart_series(kpi_key, df)
    if len(values) == 0:
        ax.set_title("Insufficient data for trend chart")
        return

    color_map = {
        "cash_balance": "#1f77b4",
        "customer_churn": "#d62728",
        "revenue_growth": "#2ca02c",
        "employee_attrition": "#ff7f0e",
        "customer_sentiment": "#9467bd",
    }
    ylabel_map = {
        "cash_balance": "Cash Balance ($)",
        "customer_churn": "Churn Rate (%)",
        "revenue_growth": "Revenue Growth (%)",
        "employee_attrition": "Attrition Rate (%)",
        "customer_sentiment": "Sentiment Score (1-5)",
    }
    title_map = {
        "cash_balance": "Cash Balance - Trend",
        "customer_churn": "Customer Churn Rate - Trend",
        "revenue_growth": "Revenue Growth - Trend",
        "employee_attrition": "Employee Attrition Rate - Trend",
        "customer_sentiment": "Customer Sentiment Score - Trend",
    }

    ax.plot(dates, values, marker="o", linewidth=2, markersize=5, color=color_map.get(kpi_key, "#1f77b4"), label="Historical")
    ax.set_ylabel(ylabel_map.get(kpi_key, "Value"))
    ax.set_title(title_map.get(kpi_key, "KPI Trend"))

    if anomalies is not None and len(anomalies) == len(values):
        anomaly_mask = np.asarray(anomalies, dtype=bool)
        if anomaly_mask.any():
            ax.scatter(dates[anomaly_mask], values[anomaly_mask], color="red", zorder=5, s=80, label="Anomaly")

    if forecast is not None and len(forecast) == 3 and len(dates) > 0:
        last_date = pd.to_datetime(dates.iloc[-1] if hasattr(dates, "iloc") else dates[-1])
        future_dates = [last_date + pd.DateOffset(months=i) for i in range(1, 4)]
        forecast_x = [last_date] + future_dates
        forecast_y = [float(values[-1])] + [float(v) for v in forecast]
        ax.plot(forecast_x, forecast_y, linestyle="--", color="orange", linewidth=2, marker="o", label="Forecast")

        if forecast_upper is not None and forecast_lower is not None and len(forecast_upper) == 3 and len(forecast_lower) == 3:
            ax.fill_between(future_dates, forecast_lower, forecast_upper, color="orange", alpha=0.2, label="Confidence Band")

    ax.set_xlabel("Date")
    ax.grid(True, alpha=0.3)
    ax.tick_params(axis="x", rotation=45)
    ax.legend(loc="best")


def filter_kpi_data_by_date_range(kpi_data, start_date, end_date):
    filtered = {}
    for key, df in kpi_data.items():
        if df is None or df.empty or "date" not in df.columns:
            filtered[key] = df
            continue
        local = df.copy()
        local["date"] = pd.to_datetime(local["date"])
        mask = (local["date"] >= pd.to_datetime(start_date)) & (local["date"] <= pd.to_datetime(end_date))
        filtered[key] = local.loc[mask].reset_index(drop=True)
    return filtered


def main():
    st.markdown('<h1 class="main-header">🧠 MetricMind</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">KPI monitoring, anomaly signals, and forecast intelligence</p>', unsafe_allow_html=True)
    st.markdown("---")

    with st.sidebar:
        st.header("⚙️ MetricMind Settings")
        st.subheader("📁 Data Source")
        data_mode = st.radio(
            "How to load KPI data",
            ("folder", "upload_csv", "upload_zip"),
            format_func=lambda x: {
                "folder": "Load from folder (CSVs on disk)",
                "upload_csv": "Upload CSV file(s)",
                "upload_zip": "Upload ZIP of CSVs",
            }[x],
            label_visibility="collapsed",
        )
        folder_path = st.text_input("Data folder path", value="data")
        uploaded_csvs = None
        uploaded_zip = None
        upload_pairs = []
        merge_with_folder = data_mode == "folder"

        if data_mode == "upload_csv":
            merge_with_folder = st.checkbox("Merge with folder (uploads override same KPIs)", value=True)
            uploaded_csvs = st.file_uploader("Upload KPI CSV files", type=["csv"], accept_multiple_files=True)
            with st.expander("Expected file names & columns"):
                st.markdown(get_expected_csv_guide())
            if uploaded_csvs:
                auto, manual = categorize_uploads(list(uploaded_csvs))
                upload_pairs.extend(auto)
                for i, uf in enumerate(manual):
                    choice = st.selectbox(f"Assign KPI for `{uf.name}`", ["(skip)"] + list(CSV_FILES.keys()), key=f"manual_kpi_{i}_{id(uf)}")
                    if choice != "(skip)":
                        upload_pairs.append((choice, uf))
        elif data_mode == "upload_zip":
            merge_with_folder = st.checkbox("Merge ZIP with folder (ZIP overrides same KPIs)", value=False)
            uploaded_zip = st.file_uploader("Upload a ZIP containing KPI CSVs", type=["zip"])
            with st.expander("Expected file names & columns"):
                st.markdown(get_expected_csv_guide())

        show_anomalies = st.checkbox("Show Anomalies", value=True)
        if st.button("🔄 Refresh"):
            st.rerun()

    use_folder = (data_mode == "folder") or merge_with_folder
    if data_mode == "upload_csv" and not uploaded_csvs and not merge_with_folder:
        st.warning("Upload at least one CSV, or enable merging with a folder.")
    if data_mode == "upload_zip" and uploaded_zip is None and not merge_with_folder:
        st.warning("Upload a ZIP file, or enable merging with a folder.")

    with st.spinner("Loading KPI data..."):
        if data_mode == "folder":
            kpi_data, load_errors = _cached_load_from_folder(folder_path.strip())
        else:
            kpi_data, load_errors = load_kpi_data(
                data_folder=folder_path.strip(),
                upload_pairs=upload_pairs if data_mode == "upload_csv" else None,
                uploaded_zip=uploaded_zip if data_mode == "upload_zip" else None,
                use_folder=use_folder,
            )

    if load_errors:
        with st.expander("Load messages", expanded=False):
            for msg in load_errors:
                st.caption(msg)

    if not any_kpi_loaded(kpi_data):
        st.error("❌ No KPI data loaded. Check filenames, required columns, and selected source.")
        return

    valid_dates = []
    for df in kpi_data.values():
        if df is not None and not df.empty and "date" in df.columns:
            valid_dates.extend(pd.to_datetime(df["date"]).tolist())
    if not valid_dates:
        st.error("No valid date columns found in loaded KPI data.")
        return

    min_date = min(valid_dates).date()
    max_date = max(valid_dates).date()
    with st.sidebar:
        selected_range = st.date_input("📅 Date Range", value=(min_date, max_date), min_value=min_date, max_value=max_date)
    if isinstance(selected_range, tuple) and len(selected_range) == 2:
        start_date, end_date = selected_range
    else:
        start_date = selected_range
        end_date = selected_range

    if start_date > end_date:
        st.warning("Start date is after end date. Swapping the selected dates.")
        start_date, end_date = end_date, start_date

    kpi_data = filter_kpi_data_by_date_range(kpi_data, start_date, end_date)
    if not any_kpi_loaded(kpi_data):
        st.warning("Selected date range has no data. Please choose a wider range.")
        return

    for kpi_key in KPI_ORDER_FULL:
        data_key = KPI_DATA_KEY[kpi_key]
        df = kpi_data.get(data_key)
        if df is not None and not df.empty and len(df) < 4:
            st.warning(f"{kpi_key.replace('_', ' ').title()} has fewer than 4 rows in this date range. Please select a wider range.")

    anomalies_by_kpi = detect_all_anomalies(kpi_data)

    with st.spinner("Calculating KPIs..."):
        kpi_results = calculate_all_kpis(kpi_data)
    with st.spinner("Generating predictions..."):
        predictions, forecast_upper, forecast_lower = predict_all_kpis(kpi_data)

    risks = detect_all_risks(kpi_results, predictions)
    recommendations = generate_recommendations(risks, kpi_results, predictions)
    kpi_order = [k for k in KPI_ORDER_FULL if k in kpi_results]

    st.header("📈 Current KPI Status")
    cols = st.columns(max(1, len(kpi_order)))
    for idx, kpi_key in enumerate(kpi_order):
        kpi = kpi_results[kpi_key]
        with cols[idx]:
            status = kpi["status"]
            st.metric(label=f"{get_status_emoji(status)} {kpi['label']}", value=format_kpi_value(kpi_key, kpi["value"]))
            st.markdown(
                f'<p style="color: {get_status_color(status)}; font-weight: bold;">Status: {status}</p>',
                unsafe_allow_html=True,
            )

    st.markdown("---")
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Detailed KPIs", "🔮 Predictions", "⚠️ Risk Analysis", "💡 Recommendations"])

    with tab1:
        st.header("Current KPI Details")
        for kpi_key in kpi_order:
            kpi = kpi_results[kpi_key]
            data_key = KPI_DATA_KEY[kpi_key]
            df = kpi_data.get(data_key)
            if df is None or df.empty:
                continue

            col1, col2 = st.columns([1, 2])
            with col1:
                st.subheader(kpi["label"])
                st.metric("Current Value", format_kpi_value(kpi_key, kpi["value"]))
                st.markdown(
                    f'**Status:** <span style="color: {get_status_color(kpi["status"])};">{kpi["status"]}</span>',
                    unsafe_allow_html=True,
                )

            with col2:
                fig, ax = plt.subplots(figsize=(10, 4))
                anomaly_mask = anomalies_by_kpi.get(kpi_key) if show_anomalies else None
                render_trend_chart(
                    kpi_key,
                    df,
                    ax,
                    anomalies=anomaly_mask,
                    forecast=predictions.get(kpi_key),
                    forecast_upper=forecast_upper.get(kpi_key),
                    forecast_lower=forecast_lower.get(kpi_key),
                )
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
            st.markdown("---")

    with tab2:
        st.header("🔮 3-Month Forecast")
        st.info("Forecasts are generated with rolling linear-regression predictions and a 1σ confidence band.")

        pred_cols = st.columns(max(1, len([k for k in kpi_order if k in predictions])))
        for idx, kpi_key in enumerate(kpi_order):
            if kpi_key not in predictions:
                continue
            current_value = kpi_results[kpi_key]["value"]
            next_month = predictions[kpi_key][0]
            with pred_cols[idx]:
                if current_value != 0:
                    delta = f"{((next_month - current_value) / abs(current_value)) * 100:+.2f}%"
                else:
                    delta = "N/A"
                st.metric(kpi_results[kpi_key]["label"], format_kpi_value(kpi_key, next_month), delta=delta)

        st.markdown("---")

        for kpi_key in kpi_order:
            if kpi_key not in predictions:
                continue
            kpi = kpi_results[kpi_key]
            current_value = kpi["value"]
            pred_values = predictions[kpi_key]

            col1, col2 = st.columns(2)
            with col1:
                st.subheader(f"{kpi['label']} Forecast Table")
                table_df = pd.DataFrame(
                    {
                        "Month 1": [pred_values[0]],
                        "Month 2": [pred_values[1]],
                        "Month 3": [pred_values[2]],
                    }
                )
                st.dataframe(table_df.style.format("{:.2f}"), use_container_width=True)
                st.write(f"**Current:** {format_kpi_value(kpi_key, current_value)}")

            with col2:
                fig, ax = plt.subplots(figsize=(6, 4))
                x = ["Current", "Month 1", "Month 2", "Month 3"]
                y = [current_value] + pred_values
                ax.plot(x, y, marker="o", color="#1f77b4")
                ax.set_title(f"{kpi['label']} - 3-Month Outlook")
                ax.grid(True, alpha=0.3)
                st.pyplot(fig)
                plt.close(fig)

    with tab3:
        st.header("⚠️ Risk Analysis")
        if not risks:
            st.success("✅ No risks detected. All KPIs are within acceptable ranges.")
        else:
            high_risks = [r for r in risks if r["risk_level"] == "High"]
            medium_risks = [r for r in risks if r["risk_level"] == "Medium"]
            low_risks = [r for r in risks if r["risk_level"] == "Low"]

            if high_risks:
                st.error("🔴 **HIGH RISK KPIs**")
                for risk in high_risks:
                    with st.expander(f"🔴 {risk['kpi_name']} - {risk['risk_level']} Risk", expanded=True):
                        st.warning(risk["risk_message"])
                st.markdown("---")
            if medium_risks:
                st.warning("🟡 **MEDIUM RISK KPIs**")
                for risk in medium_risks:
                    with st.expander(f"🟡 {risk['kpi_name']} - {risk['risk_level']} Risk"):
                        st.info(risk["risk_message"])
                st.markdown("---")
            if low_risks:
                st.success("🟢 **LOW RISK KPIs**")
                for risk in low_risks:
                    with st.expander(f"🟢 {risk['kpi_name']} - {risk['risk_level']} Risk"):
                        st.success(risk["risk_message"])

    with tab4:
        st.header("💡 Actionable Recommendations")
        st.info("Based on KPI analysis, forecasts, and risk assessment.")
        if not recommendations:
            st.success("✅ No immediate actions required. Continue monitoring KPIs.")
        else:
            for rec_data in recommendations.values():
                risk_level = rec_data["risk_level"]
                st.markdown(f"### {rec_data['kpi_name']}")
                st.markdown(
                    f'**Risk Level:** <span style="color: {get_risk_color(risk_level)}; font-weight: bold;">{risk_level}</span>',
                    unsafe_allow_html=True,
                )
                st.markdown("#### 📊 Trend Explanation")
                st.write(rec_data["trend_explanation"])
                st.markdown("#### 🎯 Recommended Actions")
                for action in rec_data["actions"]:
                    st.markdown(f"- {action}")
                st.markdown("---")

    st.markdown("---")
    st.markdown(
        """
    <div style='text-align: center; color: #666; padding: 20px;'>
        <p>MetricMind | Built with Streamlit</p>
    </div>
    """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()

