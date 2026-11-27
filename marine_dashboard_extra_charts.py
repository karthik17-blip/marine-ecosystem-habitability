
import streamlit as st
import plotly.express as px


SUITABILITY_COLORS = {
    "Suitable": "#27AE80",
    "Moderate": "#E5AD42",
    "Not Suitable": "#DC6262",
    "Unknown": "#94A3B8"
}


# ============================================================
# 1. DEPTH-ZONE DISTRIBUTION
# ============================================================

def show_depth_chart(load_csv):

    df = load_csv("depth_distribution.csv")

    fig = px.bar(
        df,
        x="depth_zone",
        y=["Records", "Oxygen_Available"],
        barmode="group",
        category_orders={
            "depth_zone": [
                "Surface",
                "Upper Ocean",
                "Intermediate",
                "Deep",
                "Very Deep"
            ]
        },
        title="Observation coverage by ocean depth zone",
        labels={
            "depth_zone": "Depth zone",
            "value": "Observations",
            "variable": "Measurement coverage"
        }
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="final_depth_chart"
    )


# ============================================================
# 2. ANOMALY CLASSIFICATION
# ============================================================

def show_anomaly_chart(load_csv):

    df = load_csv("anomaly_classification.csv")

    fig = px.pie(
        df,
        names="Classification",
        values="Records",
        color="Classification",
        color_discrete_map={
            "Normal": "#27AE80",
            "Anomalous": "#DC6262",
            "Unknown": "#94A3B8"
        },
        hole=0.45,
        title="Environmental anomaly classification"
    )

    fig.update_traces(
        textinfo="label+percent"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="final_anomaly_chart"
    )


# ============================================================
# 3. ENVIRONMENTAL SUITABILITY
# ============================================================

def show_suitability_chart(load_csv):

    df = load_csv("suitability_distribution.csv")

    fig = px.pie(
        df,
        names="suitability_label",
        values="Records",
        color="suitability_label",
        color_discrete_map=SUITABILITY_COLORS,
        hole=0.45,
        title="Environmental suitability distribution"
    )

    fig.update_traces(
        textinfo="label+percent"
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="final_suitability_chart"
    )

    st.caption(
        "Percentages include all cleaned observations. "
        "Unknown indicates insufficient environmental "
        "measurements. Suitability is a rule-based "
        "environmental proxy, not verified animal survival."
    )


# ============================================================
# 4. PCA EXPLAINED VARIANCE
# ============================================================

def show_pca_chart(load_csv):

    df = load_csv("pca_explained_variance.csv")

    a, b = st.columns(2)

    a.metric(
        "Principal components",
        len(df)
    )

    b.metric(
        "Cumulative explained variance",
        f"{df['Cumulative_Percentage'].max():.2f}%"
    )

    fig = px.bar(
        df,
        x="Component",
        y="Explained_Percentage",
        text_auto=".2f",
        title="PCA explained and cumulative variance",
        labels={
            "Explained_Percentage": "Variance (%)"
        }
    )

    fig.add_scatter(
        x=df["Component"],
        y=df["Cumulative_Percentage"],
        mode="lines+markers",
        name="Cumulative variance"
    )

    fig.update_yaxes(range=[0, 100])

    st.plotly_chart(
        fig,
        use_container_width=True,
        key="final_pca_chart"
    )

    st.caption(
        "PCA reduced 12 clustering features to three "
        "principal components. PCA was used for exploratory "
        "clustering, not supervised hybrid prediction."
    )
