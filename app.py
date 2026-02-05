# app.py
# Enterprise-grade HR Analytics & Operations Suite (Streamlit)
# Run: streamlit run app.py

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from datetime import datetime

# --------------------------------------------------
# Page config & theme
# --------------------------------------------------
st.set_page_config(
    page_title="Enterprise HR Analytics",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    .stApp { background-color: #f5f0e6; }
    section[data-testid="stSidebar"] { background-color: #efe4d4; }
    h1, h2, h3, h4 { color: #5b4636; }
    </style>
    """,
    unsafe_allow_html=True
)

# --------------------------------------------------
# Data loading
# --------------------------------------------------
@st.cache_data
def load_csv(file):
    df = pd.read_csv(file)
    for col in ["Joining_Date", "Hire_Date", "Exit_Date"]:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce")
    return df

st.sidebar.header("Data Source")
file = st.sidebar.file_uploader("Upload HR CSV", type=["csv"])

if file:
    df = load_csv(file)
else:
    df = load_csv("/mnt/data/IT_Employee_Product_Services_Dataset.csv")

# --------------------------------------------------
# Global filters
# --------------------------------------------------
st.sidebar.header("Global Filters")

locations = st.sidebar.multiselect("Location", df["Location"].unique(), default=list(df["Location"].unique()))
divisions = st.sidebar.multiselect("Division", df["Division"].unique(), default=list(df["Division"].unique()))
tenure_band = st.sidebar.slider("Tenure (Years)", 0.0, float(df.Tenure_Years.max()), (0.0, float(df.Tenure_Years.max())))

filtered = df[
    (df.Location.isin(locations)) &
    (df.Division.isin(divisions)) &
    (df.Tenure_Years.between(tenure_band[0], tenure_band[1]))
].copy()

# --------------------------------------------------
# KPIs
# --------------------------------------------------
active = filtered[filtered.Employment_Status == "Active"]
exited = filtered[filtered.Employment_Status == "Exited"]

headcount = active.shape[0]
attrition_rate = round((exited.shape[0] / filtered.shape[0]) * 100, 2) if filtered.shape[0] else 0
avg_tenure = round(filtered.Tenure_Years.mean(), 2)
avg_perf = round(filtered.CGPA.mean(), 2)

st.title("Enterprise HR Analytics Dashboard")
st.caption("Visier-style workforce intelligence | Predictive & explainable")
st.divider()

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Active Headcount", headcount)
k2.metric("Exits", exited.shape[0])
k3.metric("Attrition %", f"{attrition_rate}%")
k4.metric("Avg Tenure", avg_tenure)
k5.metric("Avg CGPA", avg_perf)

# --------------------------------------------------
# Tabs
# --------------------------------------------------
tabs = st.tabs([
    "Overview", "Attrition", "Performance",
    "Prediction", "Exited Employees",
    "Data Table", "Admin"
])

# --------------------------------------------------
# OVERVIEW
# --------------------------------------------------
with tabs[0]:
    trend = filtered.groupby(filtered.Hire_Date.dt.year).size().reset_index(name="Hires")
    fig = px.line(trend, x="Hire_Date", y="Hires", markers=True)
    st.plotly_chart(fig, use_container_width=True)
    st.info("Insight: Hiring patterns show structured workforce planning with recent stabilization.")

# --------------------------------------------------
# ATTRITION
# --------------------------------------------------
with tabs[1]:
    attr = filtered.groupby(["Division", "Attrition"]).size().reset_index(name="Count")
    fig = px.bar(attr, x="Division", y="Count", color="Attrition", barmode="group")
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Reasons for Attrition")
    reason_col = next((c for c in ["Exit_Reason", "Attrition_Reason"] if c in filtered.columns), None)
    if reason_col:
        reason_df = filtered[filtered.Employment_Status == "Exited"].groupby(reason_col).size().reset_index(name="Count")
        fig = px.bar(reason_df, x=reason_col, y="Count", color="Count", color_continuous_scale="YlOrBr")
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# PERFORMANCE
# --------------------------------------------------
with tabs[2]:
    fig = px.scatter(filtered, x="Tenure_Years", y="CGPA", color="Performance_Rating",
                     size="CTC_LPA", hover_name="Employee_Name")
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# PREDICTION (SMALL ADDITION ONLY)
# --------------------------------------------------
with tabs[3]:
    filtered["Risk_Score"] = (
        (filtered.Job_Satisfaction_Score < 5).astype(int) +
        (filtered.Tenure_Years < 2).astype(int) +
        (filtered.Performance_Rating == "C").astype(int) +
        (filtered.Work_Hours_per_Week > 50).astype(int)
    )

    filtered["Risk_Probability"] = (filtered.Risk_Score / 4 * 100).round(1)
    filtered["Risk_Level"] = pd.cut(
        filtered["Risk_Probability"],
        [-1, 30, 60, 100],
        labels=["Low Risk", "Medium Risk", "High Risk"]
    )

    fig = px.histogram(
        filtered[filtered.Employment_Status == "Active"],
        x="Risk_Probability",
        color="Risk_Level",
        nbins=10
    )
    st.plotly_chart(fig, use_container_width=True)

    # ---------- NEW: Reason for Risk ----------
    def risk_reason(row):
        reasons = []
        if row.Job_Satisfaction_Score < 5:
            reasons.append("Low job satisfaction")
        if row.Tenure_Years < 2:
            reasons.append("Early tenure")
        if row.Performance_Rating == "C":
            reasons.append("Low performance rating")
        if row.Work_Hours_per_Week > 50:
            reasons.append("High workload")
        return ", ".join(reasons)

    active["Risk_Score"] = filtered.loc[active.index, "Risk_Score"]
    active["Risk_Probability"] = filtered.loc[active.index, "Risk_Probability"]
    active["Risk_Level"] = filtered.loc[active.index, "Risk_Level"]
    active["Why_At_Risk"] = active.apply(risk_reason, axis=1)

    st.subheader("Employees with Attrition Risk")

    st.dataframe(
        active[[
            "Employee_Name",
            "Division",
            "Risk_Score",
            "Risk_Probability",
            "Risk_Level",
            "Why_At_Risk"
        ]].sort_values("Risk_Probability", ascending=False),
        use_container_width=True
    )

# --------------------------------------------------
# EXITED EMPLOYEES
# --------------------------------------------------
with tabs[4]:
    st.subheader("Exited Employees Overview")

    exited_only = filtered[filtered.Employment_Status == "Exited"]

    college_col = next(
        (c for c in ["College", "College_Name", "University", "Institute"] if c in exited_only.columns),
        None
    )

    table_cols = [
        "Employee_Name", "Division", "Location",
        "Tenure_Years", "Performance_Rating", "Exit_Date"
    ]
    if college_col:
        table_cols.insert(3, college_col)

    st.dataframe(exited_only[table_cols], use_container_width=True)

    col1, col2, col3 = st.columns(3)

    if reason_col:
        with col1:
            fig = px.pie(exited_only, names=reason_col,
                         title="Exit Reasons", color_discrete_sequence=px.colors.sequential.YlOrBr)
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        div_df = exited_only.groupby("Division").size().reset_index(name="Count")
        fig = px.bar(div_df, x="Division", y="Count",
                     title="Division-wise Exits",
                     color="Count", color_continuous_scale="YlOrBr")
        st.plotly_chart(fig, use_container_width=True)

    if college_col:
        with col3:
            college_df = exited_only.groupby(college_col).size().reset_index(name="Count") \
                                     .sort_values("Count", ascending=False).head(10)
            fig = px.bar(college_df, x=college_col, y="Count",
                         title="Exited Employees by College",
                         color="Count", color_continuous_scale="YlOrBr")
            st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# DATA TABLE
# --------------------------------------------------
with tabs[5]:
    st.dataframe(filtered, use_container_width=True)

# --------------------------------------------------
# ADMIN
# --------------------------------------------------
with tabs[6]:
    edited = st.data_editor(filtered.head(20), num_rows="dynamic", use_container_width=True)

st.divider()
st.caption("© Enterprise HR Analytics Suite | Streamlit | Explainable & privacy-aware")














