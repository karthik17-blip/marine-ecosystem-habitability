
from marine_dashboard_extra_charts import (
    show_depth_chart,
    show_anomaly_chart,
    show_suitability_chart,
    show_pca_chart
)


import pandas as pd
import streamlit as st
import plotly.express as px


# ============================================================
# 1. CHART DISPLAY HELPER
# ============================================================

def show_chart(fig, key):

    fig.update_layout(
        margin=dict(l=20, r=20, t=60, b=20),
        legend_title_text=""
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        key=key
    )


# ============================================================
# 2. DATASET COVERAGE
# ============================================================

def show_dataset_coverage(load_csv):

    coverage = load_csv(
        "yearly_coverage.csv"
    ).sort_values("year")

    a, b, c = st.columns(3)

    a.metric(
        "Raw observations",
        f"{coverage['Raw_Records'].sum():,}"
    )

    b.metric(
        "Cleaned observations",
        f"{coverage['Cleaned_Records'].sum():,}"
    )

    c.metric(
        "Oxygen measurements available",
        f"{coverage['Oxygen_Available'].sum():,}"
    )

    fig = px.bar(
        coverage,
        x="year",
        y=[
            "Raw_Records",
            "Cleaned_Records",
            "Oxygen_Available"
        ],
        barmode="group",
        title="Yearly oceanographic observations",
        labels={
            "year": "Year",
            "value": "Observations",
            "variable": "Dataset stage"
        }
    )

    show_chart(fig, "marine_yearly_coverage")

    a, b = st.columns(2)

    with a:

        fig = px.bar(
            coverage,
            x="year",
            y=[
                "Raw_Profiles",
                "Cleaned_Profiles"
            ],
            barmode="group",
            title="Yearly profile coverage",
            labels={
                "year": "Year",
                "value": "Profiles"
            }
        )

        show_chart(fig, "marine_profile_coverage")

    with b:

        fig = px.line(
            coverage,
            x="year",
            y="Retention_Percentage",
            markers=True,
            title="Data retention after cleaning",
            labels={
                "year": "Year",
                "Retention_Percentage": "Retention (%)"
            }
        )

        fig.update_yaxes(range=[0, 105])

        show_chart(fig, "marine_retention")

    st.caption(
        "Annual observation counts reflect survey coverage "
        "and sampling effort, not marine population size."
    )

    st.subheader("Yearly coverage table")

    st.dataframe(
        coverage,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Depth-zone distribution")

    show_depth_chart(load_csv)

    st.dataframe(
        load_csv("depth_distribution.csv"),
        hide_index=True,
        use_container_width=True
    )


# ============================================================
# 3. MEHI ANALYSIS
# ============================================================

def show_mehi_analysis(load_csv):

    yearly = load_csv(
        "yearly_mehi.csv"
    ).sort_values("Year")

    regional = load_csv(
        "mehi_region_year.csv"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Geographic regions",
        regional["region_id"].nunique()
    )

    b.metric(
        "Region-year groups",
        len(regional)
    )

    c.metric(
        "Groups with MEHI",
        int(regional["MEHI"].notna().sum())
    )

    fig = px.line(
        yearly,
        x="Year",
        y="MEHI",
        markers=True,
        title="Yearly observation-weighted MEHI",
        hover_data=[
            "Observations",
            "Scored_Observations",
            "Regions"
        ]
    )

    fig.update_yaxes(range=[0, 100])

    show_chart(fig, "marine_yearly_mehi")

    st.caption(
        "MEHI is a relative environmental index. "
        "Yearly changes may reflect differences in "
        "survey locations, depths and sampling coverage."
    )

    # ========================================================
    # REGIONAL MEHI GEOGRAPHIC VISUALIZATION
    # ========================================================

    st.subheader("Global marine environmental conditions")

    available_years = sorted(
        regional["year"].unique().tolist()
    )

    selected_year = st.selectbox(
        "Select observation year",
        available_years,
        index=len(available_years) - 1,
        key="marine_map_year"
    )

    selected = regional[
        regional["year"] == selected_year
    ].copy()

    # Region IDs encode the lower-left coordinates
    # of the original 5-degree geographic grid.

    coordinates = selected[
        "region_id"
    ].astype(str).str.extract(
        r"^R_(-?\d+(?:\.\d+)?)_(-?\d+(?:\.\d+)?)$"
    )

    selected["latitude_center"] = (
        pd.to_numeric(
            coordinates[0],
            errors="coerce"
        ) + 2.5
    ).clip(-90, 90)

    selected["longitude_center"] = (
        (
            pd.to_numeric(
                coordinates[1],
                errors="coerce"
            ) + 2.5 + 180
        ) % 360
    ) - 180

    map_data = selected.dropna(
        subset=[
            "latitude_center",
            "longitude_center",
            "MEHI"
        ]
    )

    a, b, c = st.columns(3)

    a.metric(
        "Selected year",
        str(selected_year)
    )

    b.metric(
        "Mapped regions",
        len(map_data)
    )

    c.metric(
        "Groups without MEHI",
        int(selected["MEHI"].isna().sum())
    )

    if not map_data.empty:

        fig = px.scatter_geo(
            map_data,
            lat="latitude_center",
            lon="longitude_center",
            color="MEHI",
            size="observations",
            size_max=25,
            hover_name="region_id",
            hover_data={
                "MEHI": ":.2f",
                "observations": True,
                "profiles": True,
                "mean_temperature": ":.2f",
                "mean_salinity": ":.3f",
                "mean_oxygen": ":.2f",
                "score_coverage_percentage": ":.2f",
                "latitude_center": False,
                "longitude_center": False
            },
            color_continuous_scale="Viridis",
            range_color=[0, 100],
            projection="natural earth",
            title=f"Regional MEHI — {selected_year}"
        )

        fig.update_geos(
            showland=True,
            landcolor="#D8DEE5",
            showocean=True,
            oceancolor="#CDE5F2",
            showcoastlines=True,
            coastlinecolor="#8295A5",
            showcountries=False
        )

        fig.update_layout(height=550)

        show_chart(fig, "marine_regional_map")

    else:

        st.info(
            "No valid regional MEHI coordinates "
            "are available for this year."
        )

    st.caption(
        "Markers represent approximate centers of sampled "
        "5° × 5° geographic grid cells, not exact sampling "
        "locations. Marker size represents observation count. "
        "Unscored and unsampled regions are not assigned "
        "environmental health values."
    )

    st.subheader("Regional MEHI records")

    st.dataframe(
        selected.sort_values(
            "MEHI",
            ascending=False
        ),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download selected regional MEHI data",
        data=selected.to_csv(index=False),
        file_name=f"regional_mehi_{selected_year}.csv",
        mime="text/csv"
    )


# ============================================================
# 4. ENVIRONMENTAL ANOMALIES
# ============================================================

def show_anomaly_analysis(load_csv):

    st.subheader("Environmental anomaly detection")

    show_anomaly_chart(load_csv)
    show_suitability_chart(load_csv)

    st.write(
        "Temperature, salinity and oxygen measurements "
        "are compared against historical depth-zone "
        "reference conditions."
    )

    datasets = [
        (
            "Overall anomaly classification",
            "anomaly_classification.csv"
        ),
        (
            "Depth-zone anomaly distribution",
            "depth_zone_anomalies.csv"
        ),
        (
            "Yearly environmental anomalies",
            "yearly_anomalies.csv"
        ),
        (
            "Environmental suitability distribution",
            "suitability_distribution.csv"
        )
    ]

    for title, filename in datasets:

        st.subheader(title)

        st.dataframe(
            load_csv(filename),
            hide_index=True,
            use_container_width=True
        )

    st.info(
        "Anomalous conditions are departures from "
        "historical reference conditions. They are not "
        "automatically evidence of pollution or mortality."
    )


# ============================================================
# 5. PCA AND K-MEANS CLUSTER ANALYSIS
# ============================================================

def show_cluster_analysis(load_csv):

    clusters = load_csv(
        "cluster_profiles.csv"
    ).sort_values("cluster")

    clusters["Cluster"] = (
        "Cluster " + clusters["cluster"].astype(str)
    )

    a, b, c = st.columns(3)

    a.metric(
        "Oceanographic clusters",
        clusters["cluster"].nunique()
    )

    b.metric(
        "Clustered observations",
        f"{clusters['observations'].sum():,}"
    )

    c.metric(
        "Highest mean health cluster",
        clusters.loc[
            clusters["mean_health_score"].idxmax(),
            "Cluster"
        ]
    )

    a, b = st.columns(2)

    with a:

        fig = px.pie(
            clusters,
            names="Cluster",
            values="observations",
            hole=0.45,
            title="Cluster observation distribution"
        )

        show_chart(fig, "marine_cluster_distribution")

    with b:

        fig = px.bar(
            clusters,
            x="Cluster",
            y="mean_health_score",
            color="Cluster",
            text_auto=".2f",
            title="Mean environmental health by cluster"
        )

        fig.update_yaxes(range=[0, 100])
        fig.update_layout(showlegend=False)

        show_chart(fig, "marine_cluster_health")

    fig = px.scatter(
        clusters,
        x="mean_temperature",
        y="mean_oxygen",
        color="Cluster",
        size="observations",
        size_max=55,
        hover_data=[
            "mean_depth",
            "mean_salinity",
            "mean_health_score",
            "profiles"
        ],
        title="Cluster-level temperature and oxygen",
        labels={
            "mean_temperature": "Mean temperature (°C)",
            "mean_oxygen": "Mean oxygen (µmol/kg)"
        }
    )

    show_chart(fig, "marine_cluster_environment")

    a, b = st.columns(2)

    with a:

        fig = px.bar(
            clusters,
            x="Cluster",
            y="mean_depth",
            color="Cluster",
            title="Mean depth by cluster",
            labels={
                "mean_depth": "Approximate depth (m)"
            },
            text_auto=".1f"
        )

        fig.update_layout(showlegend=False)

        show_chart(fig, "marine_cluster_depth")

    with b:

        fig = px.bar(
            clusters,
            x="Cluster",
            y="mean_salinity",
            color="Cluster",
            title="Mean salinity by cluster",
            text_auto=".3f"
        )

        fig.update_layout(showlegend=False)

        show_chart(fig, "marine_cluster_salinity")

    st.subheader("PCA explained variance")

    show_pca_chart(load_csv)

    st.dataframe(
        load_csv("pca_explained_variance.csv"),
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Detailed cluster profiles")

    st.dataframe(
        clusters,
        hide_index=True,
        use_container_width=True
    )

    st.subheader("Cluster depth distribution")

    st.dataframe(
        load_csv("cluster_depth_distribution.csv"),
        hide_index=True,
        use_container_width=True
    )

    st.caption(
        "Clusters describe patterns within the sampled "
        "training-period oceanographic observations. "
        "They are not independently verified habitat types "
        "or water masses."
    )


# ============================================================
# 6. MARINE ANALYTICS PAGE
# ============================================================

def show_marine_analytics_page(load_csv):

    st.title("🌐 Marine Environmental Analytics")

    st.write(
        "Explore oceanographic observations, environmental "
        "conditions, regional MEHI and unsupervised clusters."
    )

    tabs = st.tabs([
        "Dataset Coverage",
        "MEHI & Geographic Map",
        "Environmental Anomalies",
        "PCA & Clusters"
    ])

    with tabs[0]:

        show_dataset_coverage(load_csv)

    with tabs[1]:

        show_mehi_analysis(load_csv)

    with tabs[2]:

        show_anomaly_analysis(load_csv)

    with tabs[3]:

        show_cluster_analysis(load_csv)
