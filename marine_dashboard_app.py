

# CLOUD SPARK RESOURCE DEFAULTS
import os

os.environ.setdefault("MARINE_SPARK_MASTER", "local[2]")
os.environ.setdefault("MARINE_DRIVER_MEMORY", "1g")


import os
import sys
import time
import math
from pathlib import Path
from datetime import date

import pandas as pd
import streamlit as st
import plotly.express as px
import pyspark

from pyspark.sql import SparkSession

import marine_dashboard_inference as ml_engine
import marine_environmental_reference as env_engine


# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

st.set_page_config(
    page_title="Marine Ecosystem Habitability",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded"
)

CLASS_COLORS = {
    "Not Suitable": "#DC6262",
    "Moderate": "#E5AD42",
    "Suitable": "#27AE80",
    "Unknown": "#94A3B8"
}

st.markdown("""
<style>
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    [data-testid="stMetric"] {
        border: 1px solid rgba(128,128,128,0.25);
        padding: 16px;
        border-radius: 12px;
    }

    [data-testid="stSidebar"] {
        border-right: 1px solid rgba(128,128,128,0.2);
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# 2. CACHED DATA AND MODEL LOADING
# ============================================================

@st.cache_data
def load_csv(filename):

    return pd.read_csv(RESULTS / filename)


@st.cache_data
def load_environmental_reference():

    return env_engine.load_reference(ROOT)


@st.cache_resource(show_spinner=False)
def load_spark_runtime():

    os.environ["SPARK_HOME"] = str(
        Path(pyspark.__file__).resolve().parent
    )

    os.environ["PYSPARK_PYTHON"] = sys.executable

    os.environ.setdefault(
        "SPARK_LOCAL_IP",
        "127.0.0.1"
    )

    spark = (
        SparkSession.builder
        .appName("Marine_Habitability_Dashboard")
        .master(
            os.environ.get(
                "MARINE_SPARK_MASTER",
                "local[4]"
            )
        )
        .config(
            "spark.driver.memory",
            os.environ.get(
                "MARINE_DRIVER_MEMORY",
                "4g"
            )
        )
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.default.parallelism", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")

    assets = ml_engine.load_models(ROOT)

    return spark, assets


# ============================================================
# 3. LIVE HYBRID PREDICTION
# ============================================================

def run_prediction(features, hybrid_key):

    spark, assets = load_spark_runtime()

    schema = ", ".join(
        f"{column} DOUBLE"
        for column in ml_engine.FEATURE_COLUMNS
    )

    values = tuple(
        float(features[column])
        for column in ml_engine.FEATURE_COLUMNS
    )

    input_df = spark.createDataFrame(
        [values],
        schema=schema
    )

    start = time.perf_counter()

    result = (
        ml_engine.predict_hybrids(
            input_df,
            assets,
            hybrid_keys=[hybrid_key]
        )
        .select(
            f"{hybrid_key}_prediction",
            f"{hybrid_key}_probability"
        )
        .first()
    )

    elapsed = time.perf_counter() - start

    class_id = int(
        result[f"{hybrid_key}_prediction"]
    )

    probabilities = list(
        result[f"{hybrid_key}_probability"]
    )

    if (
        len(probabilities) != 3
        or not all(
            math.isfinite(p) and 0 <= p <= 1
            for p in probabilities
        )
        or abs(sum(probabilities) - 1) > 1e-6
    ):

        raise ValueError(
            "Invalid model probability vector."
        )

    return {
        "class_id": class_id,
        "label": ml_engine.CLASS_NAMES[class_id],
        "probabilities": probabilities,
        "prediction_time": elapsed
    }


# ============================================================
# 4. PROJECT OVERVIEW PAGE
# ============================================================

def show_overview():

    st.title("🌊 Marine Ecosystem Habitability")

    st.subheader(
        "Prediction and Big Data Performance Analysis"
    )

    st.caption(
        "Hybrid Machine Learning and Apache Spark"
    )

    indicators = load_csv(
        "final_project_indicators.csv"
    ).iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(
        "Raw observations",
        f"{int(indicators['Raw_Records']):,}"
    )

    b.metric(
        "Cleaned observations",
        f"{int(indicators['Cleaned_Records']):,}"
    )

    c.metric(
        "Labeled observations",
        f"{int(indicators['Labeled_Records']):,}"
    )

    d.metric(
        "Hybrid ML models",
        int(indicators["Hybrid_Models"])
    )

    st.divider()

    st.subheader("Project objective")

    st.write(
        "Assess potential marine ecosystem habitability "
        "using oceanographic measurements, historical "
        "environmental anomalies and hybrid machine "
        "learning models."
    )

    st.info(
        "The suitability classes are rule-based "
        "environmental proxies. They are not independently "
        "validated animal survival outcomes."
    )

    st.subheader("Data and methodology")

    st.markdown("""
    - NOAA/CCHDO oceanographic CTD observations
    - Environmental measurements from 2020–2025
    - Apache Spark data cleaning and feature engineering
    - Depth-zone environmental anomaly detection
    - Marine Ecosystem Health Index (MEHI)
    - PCA and K-Means oceanographic clustering
    - Six calibrated soft-voting hybrid ML models
    - Scalability, partitioning, caching and storage analysis
    """)

    st.subheader("Best observed hybrid model")

    a, b, c = st.columns(3)

    a.metric(
        "Best hybrid",
        indicators["Best_Hybrid"]
    )

    b.metric(
        "Test accuracy",
        f"{indicators['Best_Hybrid_Accuracy']:.2%}"
    )

    c.metric(
        "Macro F1-score",
        f"{indicators['Best_Hybrid_Macro_F1']:.4f}"
    )

    st.warning(
        "The best model's Not Suitable recall is "
        f"{indicators['Best_Hybrid_Not_Suitable_Recall']:.2%}. "
        "The model should not be used as a standalone "
        "biological or environmental safety decision system."
    )

    coverage = load_csv("yearly_coverage.csv")

    st.subheader("Dataset coverage")

    st.dataframe(
        coverage,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 5. ENVIRONMENTAL RESULT DISPLAY
# ============================================================

def show_environmental_result(assessment):

    st.subheader("Environmental suitability assessment")

    label = assessment["suitability_label"]

    color = CLASS_COLORS[label]

    a, b, c = st.columns(3)

    with a:

        st.caption("Rule-based suitability")

        st.markdown(
            f"### :{ {'Suitable':'green', 'Moderate':'orange', 'Not Suitable':'red', 'Unknown':'gray'}[label] }[{label}]"
        )

    with b:

        health = assessment[
            "environmental_health_score"
        ]

        st.metric(
            "Environmental health score",
            f"{health:.2f} / 100"
            if health is not None
            else "Unavailable"
        )

    with c:

        st.metric(
            "Depth zone",
            assessment["depth_zone"] or "Unknown"
        )

    if health is not None:

        st.progress(
            max(0.0, min(1.0, health / 100))
        )

    st.caption(
        "This is an individual observation health score, "
        "not the aggregated regional MEHI."
    )

    anomaly_pd = pd.DataFrame([
        {
            "Variable": key.capitalize(),
            "Z-score": value,
            "Absolute anomaly": (
                abs(value)
                if value is not None
                else None
            )
        }

        for key, value
        in assessment["anomalies"].items()
    ])

    fig = px.bar(
        anomaly_pd,
        x="Variable",
        y="Absolute anomaly",
        color="Variable",
        title="Environmental anomaly magnitudes",
        text_auto=".3f"
    )

    fig.add_hline(
        y=1,
        line_dash="dash",
        line_color="#E5AD42",
        annotation_text="Moderate threshold"
    )

    fig.add_hline(
        y=3,
        line_dash="dash",
        line_color="#DC6262",
        annotation_text="Not Suitable threshold"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        anomaly_pd,
        use_container_width=True,
        hide_index=True
    )

    stress_pd = pd.DataFrame([
        {
            "Stress indicator":
                key.replace("_", " ").title(),

            "Stress score": value
        }

        for key, value
        in assessment["stress_indicators"].items()
    ])

    fig = px.bar(
        stress_pd,
        x="Stress score",
        y="Stress indicator",
        orientation="h",
        title="Environmental stress indicators",
        range_x=[0, 1],
        text_auto=".3f"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    for warning in assessment["warnings"]:

        st.warning(warning)


# ============================================================
# 6. MACHINE LEARNING RESULT DISPLAY
# ============================================================

def show_ml_result(prediction, hybrid_key, assessment):

    st.subheader("Hybrid machine learning prediction")

    model_name = ml_engine.HYBRID_MODELS[
        hybrid_key
    ]["name"]

    a, b, c = st.columns(3)

    a.metric(
        "Selected hybrid",
        model_name
    )

    b.metric(
        "Predicted class",
        prediction["label"]
    )

    c.metric(
        "Inference time",
        f"{prediction['prediction_time']:.3f} s"
    )

    probability_pd = pd.DataFrame({
        "Suitability": [
            ml_engine.CLASS_NAMES[i]
            for i in range(3)
        ],
        "Probability (%)": [
            value * 100
            for value in prediction["probabilities"]
        ]
    })

    fig = px.bar(
        probability_pd,
        x="Suitability",
        y="Probability (%)",
        color="Suitability",
        color_discrete_map=CLASS_COLORS,
        range_y=[0, 100],
        text_auto=".2f",
        title="Hybrid model class probabilities"
    )

    fig.update_layout(showlegend=False)

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "These are model probabilities for the "
        "rule-derived suitability classes, not animal "
        "survival probabilities."
    )

    metrics = load_csv(
        "hybrid_evaluation_metrics.csv"
    )

    selected_metrics = metrics[
        metrics["Hybrid_ID"] == hybrid_key
    ]

    if not selected_metrics.empty:

        row = selected_metrics.iloc[0]

        st.warning(
            "Observed 2025 Not Suitable recall for "
            f"{model_name}: "
            f"{row['Not_Suitable_Recall']:.2%}."
        )

    if prediction["label"] != assessment["suitability_label"]:

        st.warning(
            "The ML prediction and environmental "
            "reference disagree. Do not interpret the "
            "ML prediction as evidence of safe conditions."
        )

    else:

        st.info(
            "The ML prediction agrees with the "
            "environmental reference. This agreement "
            "does not establish biological validity."
        )


# ============================================================
# 7. LIVE HABITABILITY PREDICTION PAGE
# ============================================================

def show_prediction():

    st.title("🐟 Marine Habitability Prediction")

    st.write(
        "Enter marine environmental conditions to obtain "
        "a rule-based assessment and a live Spark ML prediction."
    )

    with st.form("marine_prediction_form"):

        a, b, c = st.columns(3)

        latitude = a.number_input(
            "Latitude (°)",
            min_value=-90.0,
            max_value=90.0,
            value=12.0,
            format="%.4f"
        )

        longitude = b.number_input(
            "Longitude (°)",
            min_value=-180.0,
            max_value=180.0,
            value=80.0,
            format="%.4f"
        )

        depth = c.number_input(
            "Approximate depth (m)",
            min_value=0.0,
            max_value=11000.0,
            value=500.0
        )

        a, b, c = st.columns(3)

        temperature = a.number_input(
            "Temperature (°C)",
            min_value=-5.0,
            max_value=40.0,
            value=8.0
        )

        salinity = b.number_input(
            "Practical salinity (PSS-78)",
            min_value=0.001,
            max_value=50.0,
            value=34.8,
            format="%.4f"
        )

        oxygen = c.number_input(
            "Dissolved oxygen (µmol/kg)",
            min_value=0.0,
            max_value=600.0,
            value=180.0
        )

        missing_oxygen = st.checkbox(
            "Dissolved oxygen measurement unavailable"
        )

        a, b = st.columns(2)

        observation_date = a.date_input(
            "Observation date",
            value=date(2025, 1, 1),
            min_value=date(1900, 1, 1),
            max_value=date(2100, 12, 31)
        )

        hybrid_key = b.selectbox(
            "Select hybrid model",
            options=list(ml_engine.HYBRID_MODELS),
            index=2,
            format_func=lambda key:
                ml_engine.HYBRID_MODELS[key]["name"]
        )

        submitted = st.form_submit_button(
            "Assess Marine Habitability",
            use_container_width=True,
            type="primary"
        )

    if not submitted:

        st.info(
            "Enter the measurements and submit the form "
            "to calculate suitability."
        )

        return

    if missing_oxygen:

        oxygen = None

    reference = load_environmental_reference()

    assessment = env_engine.assess_environment(
        depth_m=depth,
        temperature=temperature,
        salinity=salinity,
        oxygen=oxygen,
        reference=reference
    )

    if observation_date.year not in reference["training_years"]:

        st.warning(
            "The observation date is outside the "
            "2020–2024 reference training period. "
            "Model generalization may be limited."
        )

    if depth > 6905:

        st.warning(
            "Depth exceeds the maximum observed depth "
            "in the cleaned project dataset."
        )

    st.divider()

    show_environmental_result(assessment)

    if assessment["suitability_label"] == "Unknown":

        st.warning(
            "ML prediction skipped because complete "
            "environmental measurements are required."
        )

        return

    features = {
        "latitude": latitude,
        "longitude": longitude,
        "depth_m": depth,
        "ctd_temperature": temperature,
        "ctd_salinity": salinity,
        "ctd_oxygen": oxygen,
        "year": observation_date.year,
        "month": observation_date.month,
        "day_of_year":
            observation_date.timetuple().tm_yday
    }

    st.divider()

    try:

        with st.spinner(
            "Running live Apache Spark ML inference..."
        ):

            prediction = run_prediction(
                features,
                hybrid_key
            )

        show_ml_result(
            prediction,
            hybrid_key,
            assessment
        )

    except Exception as error:

        st.error(
            "Spark ML inference could not be completed."
        )

        st.exception(error)

    st.divider()

    st.caption(
        "Species-specific survival depends on additional "
        "factors including physiological tolerances, "
        "food availability, pollutants and habitat conditions."
    )


# ============================================================
# 8. INITIAL ANALYTICS PAGES
# ============================================================

def show_result_table(title, filename):

    st.subheader(title)

    st.dataframe(
        load_csv(filename),
        use_container_width=True,
        hide_index=True
    )


def show_marine_analytics():

    from marine_dashboard_analytics import (
        show_marine_analytics_page
    )

    show_marine_analytics_page(load_csv)


def show_model_comparison():

    from marine_dashboard_models import (
        show_model_comparison_page
    )

    show_model_comparison_page(load_csv)


def show_big_data_performance():

    from marine_dashboard_performance import (
        show_big_data_performance_page
    )

    show_big_data_performance_page(load_csv)


# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

with st.sidebar:

    st.title("🌊 Marine Analytics")

    st.caption(
        "Big Data Analytics Semester Project"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Project Overview",
            "Habitability Prediction",
            "Marine Analytics",
            "Hybrid Models",
            "Big Data Performance"
        ]
    )

    st.divider()

    st.markdown("""
    **Technology stack**

    Apache Spark · PySpark  
    Hybrid Machine Learning  
    Streamlit · Plotly
    """)

    st.caption("Oceanographic dataset: 2020–2025")


# ============================================================
# 10. PAGE ROUTING
# ============================================================

pages = {
    "Project Overview": show_overview,
    "Habitability Prediction": show_prediction,
    "Marine Analytics": show_marine_analytics,
    "Hybrid Models": show_model_comparison,
    "Big Data Performance": show_big_data_performance
}

pages[page]()
