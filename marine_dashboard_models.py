
import pandas as pd
import streamlit as st
import plotly.express as px

from marine_dashboard_analytics import show_chart


CLASS_ORDER = [
    "Not Suitable",
    "Moderate",
    "Suitable"
]


# ============================================================
# 1. CLASSIFICATION PERFORMANCE
# ============================================================

def show_classification_performance(metrics):

    best = metrics.loc[metrics["Macro_F1"].idxmax()]

    a, b, c, d = st.columns(4)

    a.metric("Best hybrid", best["Hybrid_Name"])
    b.metric("Accuracy", f"{best['Accuracy']:.2%}")
    c.metric("Macro F1", f"{best['Macro_F1']:.4f}")
    d.metric("Macro ROC-AUC", f"{best['Macro_ROC_AUC']:.4f}")

    selected_metrics = st.multiselect(
        "Select evaluation metrics",
        options=[
            "Accuracy",
            "Macro_Precision",
            "Macro_Recall",
            "Macro_F1",
            "Weighted_Precision",
            "Weighted_Recall",
            "Weighted_F1",
            "Macro_ROC_AUC",
            "Weighted_ROC_AUC"
        ],
        default=[
            "Accuracy",
            "Macro_F1",
            "Weighted_F1",
            "Macro_ROC_AUC"
        ]
    )

    if selected_metrics:

        chart_data = metrics.melt(
            id_vars=["Hybrid_Name"],
            value_vars=selected_metrics,
            var_name="Metric",
            value_name="Score"
        )

        fig = px.bar(
            chart_data,
            x="Hybrid_Name",
            y="Score",
            color="Metric",
            barmode="group",
            range_y=[0, 1.05],
            text_auto=".3f",
            title="Hybrid classification performance"
        )

        show_chart(fig, "hybrid_classification")

    st.subheader("Minority-class performance")

    fig = px.bar(
        metrics,
        x="Hybrid_Name",
        y=[
            "Not_Suitable_Precision",
            "Not_Suitable_Recall",
            "Not_Suitable_F1"
        ],
        barmode="group",
        text_auto=".3f",
        title="Not Suitable class performance",
        labels={
            "value": "Score",
            "variable": "Metric"
        }
    )

    fig.update_yaxes(range=[0, 1.05])

    show_chart(fig, "hybrid_minority_performance")

    st.warning(
        "High overall accuracy does not imply reliable "
        "detection of Not Suitable conditions. The rare "
        "class has substantially lower recall. Precision "
        "is recorded as zero when no positive predictions "
        "are made."
    )

    st.subheader("Complete evaluation results")

    st.dataframe(
        metrics.sort_values("Macro_F1", ascending=False),
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        "Download classification metrics",
        metrics.to_csv(index=False),
        file_name="hybrid_evaluation_metrics.csv",
        mime="text/csv"
    )


# ============================================================
# 2. CONFUSION MATRIX ANALYSIS
# ============================================================

def show_confusion_matrices(metrics, confusion):

    model_names = dict(
        zip(metrics["Hybrid_ID"], metrics["Hybrid_Name"])
    )

    hybrid_key = st.selectbox(
        "Select hybrid model",
        options=list(model_names),
        index=list(model_names).index("hybrid_3"),
        format_func=lambda key: model_names[key],
        key="confusion_model"
    )

    selected = confusion[
        confusion["Hybrid_ID"] == hybrid_key
    ]

    matrix = selected.pivot_table(
        index="Actual_Label",
        columns="Predicted_Label",
        values="Count",
        aggfunc="sum",
        fill_value=0
    ).reindex(
        index=CLASS_ORDER,
        columns=CLASS_ORDER,
        fill_value=0
    )

    matrix = matrix.fillna(0).astype(int)

    normalized = st.checkbox(
        "Normalize by actual class",
        value=False
    )

    if normalized:

        display_matrix = (
            matrix.div(
                matrix.sum(axis=1).replace(0, float("nan")),
                axis=0
            ) * 100
        ).fillna(0)

        display_format = ".2f"
        color_label = "Percentage (%)"

    else:

        display_matrix = matrix
        display_format = "d"
        color_label = "Observations"

    fig = px.imshow(
        display_matrix,
        x=CLASS_ORDER,
        y=CLASS_ORDER,
        text_auto=display_format,
        color_continuous_scale="Blues",
        aspect="auto",
        labels={
            "x": "Predicted suitability",
            "y": "Actual suitability",
            "color": color_label
        },
        title=f"Confusion matrix — {model_names[hybrid_key]}"
    )

    show_chart(fig, "selected_confusion_matrix")

    actual_not_suitable = int(
        matrix.loc["Not Suitable"].sum()
    )

    correctly_detected = int(
        matrix.loc["Not Suitable", "Not Suitable"]
    )

    missed = actual_not_suitable - correctly_detected

    a, b, c = st.columns(3)

    a.metric(
        "Actual Not Suitable",
        f"{actual_not_suitable:,}"
    )

    b.metric(
        "Correctly detected",
        f"{correctly_detected:,}"
    )

    c.metric(
        "Missed Not Suitable",
        f"{missed:,}"
    )

    st.subheader("Confusion matrix counts")

    st.dataframe(
        matrix,
        use_container_width=True
    )

    st.caption(
        "Actual classes are environmental rule-derived "
        "reference labels, not observed animal survival outcomes."
    )


# ============================================================
# 3. COMPUTATIONAL COST
# ============================================================

def show_computational_cost(cost):

    fastest = cost.loc[
        cost["Median_Prediction_Time_Seconds"].idxmin()
    ]

    a, b, c = st.columns(3)

    a.metric("Fastest hybrid", fastest["Hybrid_Name"])

    b.metric(
        "Median prediction time",
        f"{fastest['Median_Prediction_Time_Seconds']:.4f} s"
    )

    c.metric(
        "Prediction throughput",
        f"{fastest['Prediction_Throughput']:,.0f} records/s"
    )

    charts = [
        (
            "Component_Fit_Time_Seconds",
            "Combined component fitting time",
            "Seconds",
            "hybrid_training_cost"
        ),
        (
            "Median_Prediction_Time_Seconds",
            "Median hybrid prediction time",
            "Seconds",
            "hybrid_prediction_cost"
        ),
        (
            "Evaluation_Time_Seconds",
            "Model evaluation time",
            "Seconds",
            "hybrid_evaluation_cost"
        ),
        (
            "Prediction_Throughput",
            "Prediction throughput",
            "Records per second",
            "hybrid_throughput"
        ),
        (
            "Peak_RSS_GiB",
            "Peak process-tree memory during prediction",
            "GiB",
            "hybrid_memory"
        )
    ]

    for column, title, unit, key in charts:

        fig = px.bar(
            cost.sort_values(column),
            x="Hybrid_Name",
            y=column,
            color="Hybrid_Name",
            title=title,
            text_auto=".3s",
            labels={column: unit}
        )

        fig.update_layout(showlegend=False)

        show_chart(fig, key)

    st.caption(
        "Prediction times are medians from three measured "
        "runs on the full test dataset. Component fitting "
        "times exclude probability calibration and represent "
        "shared base-model training costs, not separate "
        "training runs for each hybrid."
    )

    st.dataframe(
        cost,
        hide_index=True,
        use_container_width=True
    )


# ============================================================
# 4. PERFORMANCE VERSUS COMPUTATIONAL COST
# ============================================================

def show_performance_tradeoff(cost):

    fig = px.scatter(
        cost,
        x="Median_Prediction_Time_Seconds",
        y="Macro_F1",
        color="Hybrid_Name",
        size="Component_Fit_Time_Seconds",
        size_max=45,
        text="Hybrid_Name",
        hover_data=[
            "Accuracy",
            "Macro_ROC_AUC",
            "Not_Suitable_Recall",
            "Prediction_Throughput",
            "Peak_RSS_GiB"
        ],
        title="Predictive performance versus inference cost",
        labels={
            "Median_Prediction_Time_Seconds":
                "Median prediction time (s)",
            "Macro_F1": "Macro F1-score"
        }
    )

    fig.update_traces(textposition="top center")
    fig.update_layout(showlegend=False)

    show_chart(fig, "hybrid_tradeoff")

    ranked = cost.sort_values(
        "Macro_F1_Per_Prediction_Second",
        ascending=False
    )

    fig = px.bar(
        ranked,
        x="Hybrid_Name",
        y="Macro_F1_Per_Prediction_Second",
        color="Hybrid_Name",
        text_auto=".4f",
        title="Macro F1 per prediction second"
    )

    fig.update_layout(showlegend=False)

    show_chart(fig, "hybrid_efficiency")

    best = cost.loc[cost["Macro_F1"].idxmax()]

    efficient = ranked.iloc[0]

    fastest = cost.loc[
        cost["Median_Prediction_Time_Seconds"].idxmin()
    ]

    a, b, c = st.columns(3)

    a.metric("Highest Macro F1", best["Hybrid_Name"])

    b.metric(
        "Highest measured F1/time ratio",
        efficient["Hybrid_Name"]
    )

    c.metric("Fastest inference", fastest["Hybrid_Name"])

    st.info(
        "DT + RF is the default dashboard model because "
        "it achieved the highest observed Macro F1. "
        "Its minority-class limitations remain important."
    )

    st.caption(
        "The F1/time ratio is an experimental comparison "
        "indicator, not a standard classification metric. "
        "Timing results depend on hardware and workload."
    )


# ============================================================
# 5. MAIN MODEL COMPARISON PAGE
# ============================================================

def show_model_comparison_page(load_csv):

    st.title("🤖 Hybrid Machine Learning Performance")

    st.write(
        "Compare six calibrated soft-voting hybrid models "
        "using the held-out 2025 test dataset."
    )

    metrics = load_csv("hybrid_evaluation_metrics.csv")

    confusion = load_csv("hybrid_confusion_matrices.csv")

    cost = load_csv("hybrid_computational_cost_summary.csv")

    a, b, c = st.columns(3)

    a.metric("Hybrid models", len(metrics))

    b.metric(
        "Testing observations",
        f"{int(metrics['Testing_Records'].iloc[0]):,}"
    )

    c.metric("Suitability classes", 3)

    tabs = st.tabs([
        "Classification Performance",
        "Confusion Matrices",
        "Computational Cost",
        "Performance vs Cost"
    ])

    with tabs[0]:

        show_classification_performance(metrics)

    with tabs[1]:

        show_confusion_matrices(metrics, confusion)

    with tabs[2]:

        show_computational_cost(cost)

    with tabs[3]:

        show_performance_tradeoff(cost)
