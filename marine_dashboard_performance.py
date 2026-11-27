
import pandas as pd
import streamlit as st
import plotly.express as px

from marine_dashboard_analytics import show_chart


# ============================================================
# 1. COMMON CHART AND TABLE FUNCTIONS
# ============================================================

def bar_chart(
    df, x, y, title, key,
    orientation="v"
):

    fig = px.bar(
        df,
        x=x,
        y=y,
        orientation=orientation,
        title=title,
        text_auto=".3s",
        barmode="group"
    )

    show_chart(fig, key)


def line_chart(df, x, y, title, key):

    fig = px.line(
        df,
        x=x,
        y=y,
        markers=True,
        title=title
    )

    show_chart(fig, key)


def show_table(df, filename):

    st.dataframe(
        df,
        hide_index=True,
        use_container_width=True
    )

    st.download_button(
        f"Download {filename}",
        data=df.to_csv(index=False),
        file_name=filename,
        mime="text/csv",
        key=f"download_{filename}"
    )


# ============================================================
# 2. PIPELINE EXECUTION PERFORMANCE
# ============================================================

def show_pipeline_performance(load_csv):

    timings = load_csv(
        "final_pipeline_stage_timings.csv"
    )

    indicators = load_csv(
        "final_project_indicators.csv"
    ).iloc[0]

    slowest = timings.loc[
        timings["Time_Seconds"].idxmax()
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Measured pipeline subtotal",
        f"{indicators['Measured_Pipeline_Subtotal_Seconds']:.2f} s"
    )

    b.metric(
        "Measured subtotal in minutes",
        f"{indicators['Measured_Pipeline_Subtotal_Minutes']:.2f}"
    )

    c.metric(
        "Longest recorded stage",
        slowest["Pipeline_Stage"]
    )

    bar_chart(
        timings.sort_values("Time_Seconds"),
        "Time_Seconds",
        "Pipeline_Stage",
        "Pipeline stage execution times",
        "pipeline_stage_times",
        orientation="h"
    )

    fig = px.pie(
        timings,
        names="Pipeline_Stage",
        values="Time_Seconds",
        hole=0.45,
        title="Distribution of measured pipeline time"
    )

    show_chart(fig, "pipeline_time_distribution")

    st.caption(
        "The subtotal is the sum of selected measured "
        "pipeline stages. It is not a separately measured "
        "continuous end-to-end execution time."
    )

    show_table(
        timings,
        "final_pipeline_stage_timings.csv"
    )

    optimization = load_csv(
        "final_optimization_comparison.csv"
    )

    st.subheader("Optimization comparison")

    bar_chart(
        optimization.sort_values("Speedup"),
        "Speedup",
        "Optimization",
        "Measured optimization speedups",
        "optimization_speedups",
        orientation="h"
    )

    bar_chart(
        optimization,
        "Optimization",
        [
            "Baseline_Time_Seconds",
            "Optimized_Time_Seconds"
        ],
        "Baseline versus optimized execution time",
        "optimization_execution_times"
    )

    show_table(
        optimization,
        "final_optimization_comparison.csv"
    )


# ============================================================
# 3. DATASET SCALABILITY
# ============================================================

def show_scalability(load_csv):

    df = load_csv(
        "combined_scalability_summary.csv"
    ).sort_values("Dataset_Percentage")

    full = df.iloc[-1]

    a, b, c = st.columns(3)

    a.metric(
        "Maximum processing records",
        f"{int(full['Processing_Records']):,}"
    )

    b.metric(
        "Maximum training records",
        f"{int(full['Training_Records']):,}"
    )

    c.metric(
        "Dataset sizes tested",
        len(df)
    )

    charts = [
        (
            ["Processing_Records", "Training_Records"],
            "Dataset size versus observation count",
            "scaling_records"
        ),
        (
            ["Processing_Time_s", "Training_Time_s"],
            "Dataset size versus execution time (s)",
            "scaling_time"
        ),
        (
            [
                "Processing_Peak_RSS_GiB",
                "Training_Peak_RSS_GiB"
            ],
            "Dataset size versus peak memory (GiB)",
            "scaling_memory"
        ),
        (
            [
                "Processing_Throughput",
                "Training_Throughput"
            ],
            "Dataset size versus throughput (records/s)",
            "scaling_throughput"
        ),
        (
            [
                "Processing_Preparation_s",
                "Training_Preparation_s"
            ],
            "Dataset preparation time (s)",
            "scaling_preparation"
        ),
        (
            [
                "Processing_Preparation_Plus_Median_s",
                "Training_Preparation_Plus_Median_s"
            ],
            "Preparation plus median execution time (s)",
            "scaling_combined_time"
        )
    ]

    for columns, title, key in charts:

        line_chart(
            df,
            "Dataset_Percentage",
            columns,
            title,
            key
        )

    st.caption(
        "Five nested dataset sizes were tested: "
        "10%, 25%, 50%, 75% and 100%. "
        "Each workload used three measured repetitions "
        "after warm-up. Training scalability uses a "
        "representative Decision Tree model and excludes "
        "calibration and test profiles."
    )

    st.info(
        "Peak memory is sampled process-tree RSS, "
        "including the Python and Spark JVM processes. "
        "It is not Spark storage memory or an exact "
        "measurement of unique physical memory."
    )

    show_table(
        df,
        "combined_scalability_summary.csv"
    )


# ============================================================
# 4. SPARK PARTITION PERFORMANCE
# ============================================================

def show_partition_performance(load_csv):

    df = load_csv(
        "partition_performance_summary.csv"
    ).sort_values("Partitions")

    best = df.loc[
        df["Median_Processing_Time_Seconds"].idxmin()
    ]

    a, b, c = st.columns(3)

    a.metric(
        "Best measured partition count",
        int(best["Partitions"])
    )

    b.metric(
        "Median processing time",
        f"{best['Median_Processing_Time_Seconds']:.4f} s"
    )

    c.metric(
        "Speedup versus 2 partitions",
        f"{best['Speedup_vs_2_Partitions']:.2f}×"
    )

    charts = [
        (
            "Median_Processing_Time_Seconds",
            "Partition count versus processing time (s)",
            "partition_time"
        ),
        (
            "Median_Tasks",
            "Partition count versus executed tasks",
            "partition_tasks"
        ),
        (
            ["Shuffle_Read_KiB", "Shuffle_Write_KiB"],
            "Partition count versus shuffle volume (KiB)",
            "partition_shuffle"
        ),
        (
            "Peak_RSS_GiB",
            "Partition count versus peak memory (GiB)",
            "partition_memory"
        ),
        (
            "Throughput_Records_Per_Second",
            "Partition count versus throughput",
            "partition_throughput"
        ),
        (
            "Speedup_vs_2_Partitions",
            "Speedup relative to 2 partitions",
            "partition_speedup"
        ),
        (
            "Preparation_Plus_Median_s",
            "Preparation plus median processing time (s)",
            "partition_total_time"
        )
    ]

    for columns, title, key in charts:

        bar_chart(
            df,
            "Partitions",
            columns,
            title,
            key
        )

    st.caption(
        "All partition experiments used the same "
        "cleaned dataset and aggregation workload on "
        "local[4]. Adaptive Query Execution was disabled "
        "during this controlled experiment."
    )

    st.info(
        "The fastest partition count applies to this "
        "specific cached workload and hardware. It is "
        "not necessarily optimal for every Spark job."
    )

    show_table(
        df,
        "partition_performance_summary.csv"
    )


# ============================================================
# 5. CSV VERSUS PARQUET
# ============================================================

def show_storage_performance(load_csv):

    df = load_csv(
        "worksheet_storage_format_table.csv"
    )

    csv_row = df[
        df["Format"].str.lower() == "csv"
    ].iloc[0]

    parquet_row = df[
        df["Format"].str.lower() == "parquet"
    ].iloc[0]

    reduction = (
        1 - parquet_row["Size_MiB"]
        / csv_row["Size_MiB"]
    ) * 100

    read_speedup = (
        csv_row["Median_Read_Time_Seconds"]
        / parquet_row["Median_Read_Time_Seconds"]
    )

    aggregation_speedup = (
        csv_row["Median_Read_And_Aggregation_Time_Seconds"]
        / parquet_row["Median_Read_And_Aggregation_Time_Seconds"]
    )

    a, b, c = st.columns(3)

    a.metric(
        "Storage reduction",
        f"{reduction:.2f}%"
    )

    b.metric(
        "Read speedup",
        f"{read_speedup:.2f}×"
    )

    c.metric(
        "Read + aggregation speedup",
        f"{aggregation_speedup:.2f}×"
    )

    charts = [
        (
            "Size_MiB",
            "Storage size (MiB)",
            "storage_size"
        ),
        (
            [
                "Median_Write_Time_Seconds",
                "Median_Read_Time_Seconds"
            ],
            "Read and write execution times (s)",
            "storage_read_write"
        ),
        (
            [
                "Median_Cached_Aggregation_Time_Seconds",
                "Median_Read_And_Aggregation_Time_Seconds"
            ],
            "Aggregation execution times (s)",
            "storage_aggregation"
        ),
        (
            [
                "Write_Throughput_Records_Per_Second",
                "Read_Throughput_Records_Per_Second"
            ],
            "Storage throughput (records/s)",
            "storage_throughput"
        ),
        (
            "Maximum_Peak_RSS_GiB",
            "Maximum measured peak memory (GiB)",
            "storage_memory"
        )
    ]

    for columns, title, key in charts:

        bar_chart(
            df,
            "Format",
            columns,
            title,
            key
        )

    st.caption(
        "CSV and Snappy Parquet contain identical "
        "observations and selected columns. The "
        "aggregation outputs were verified for consistency. "
        "The measurements are not cold-disk benchmarks."
    )

    show_table(
        df,
        "worksheet_storage_format_table.csv"
    )


# ============================================================
# 6. CACHING PERFORMANCE
# ============================================================

def show_caching_performance(load_csv):

    df = load_csv(
        "caching_performance_summary.csv"
    )

    indicators = load_csv(
        "final_project_indicators.csv"
    ).iloc[0]

    a, b = st.columns(2)

    a.metric(
        "Caching speedup",
        f"{indicators['Caching_Speedup']:.2f}×"
    )

    b.metric(
        "Estimated break-even queries",
        int(indicators["Caching_Break_Even_Queries"])
    )

    charts = [
        (
            "Median_Aggregation_Seconds",
            "Cached versus uncached aggregation time (s)",
            "cache_aggregation"
        ),
        (
            "Median_Cache_Preparation_Seconds",
            "Cache preparation overhead (s)",
            "cache_preparation"
        ),
        (
            "Throughput_Records_Per_Second",
            "Aggregation throughput (records/s)",
            "cache_throughput"
        ),
        (
            "Peak_Aggregation_RSS_GiB",
            "Peak aggregation memory (GiB)",
            "cache_memory"
        )
    ]

    for columns, title, key in charts:

        bar_chart(
            df,
            "Condition",
            columns,
            title,
            key
        )

    st.info(
        "Caching improves repeated aggregation performance, "
        "but the initial materialization cost must be "
        "recovered through repeated queries."
    )

    show_table(
        df,
        "caching_performance_summary.csv"
    )

    st.subheader("Caching performance indicators")

    show_table(
        load_csv("caching_performance_indicators.csv"),
        "caching_performance_indicators.csv"
    )


# ============================================================
# 7. SPARK EXECUTION STATISTICS
# ============================================================

def show_spark_statistics(load_csv):

    indicators = load_csv(
        "final_project_indicators.csv"
    ).iloc[0]

    a, b, c = st.columns(3)

    a.metric(
        "Historical Spark jobs",
        f"{int(indicators['Historical_Jobs_Snapshot']):,}"
    )

    b.metric(
        "Historical Spark stages",
        f"{int(indicators['Historical_Stages_Snapshot']):,}"
    )

    c.metric(
        "Historical Spark tasks",
        f"{int(indicators['Historical_Tasks_Snapshot']):,}"
    )

    st.subheader("Spark execution environment")

    st.markdown("""
    | Configuration | Experimental environment |
    |---|---|
    | Deployment mode | Local |
    | Spark master | local[4] |
    | Driver memory | 4 GiB |
    | Apache Spark | 3.5.7 |
    | Java | OpenJDK 17 |
    | Installed system RAM | 24 GiB |
    | Hardware architecture | Apple Silicon ARM64 |
    """)

    st.subheader("Historical Spark execution summary")

    show_table(
        load_csv("spark_historical_summary.csv"),
        "spark_historical_summary.csv"
    )

    st.subheader("Spark bottleneck analysis")

    show_table(
        load_csv("spark_bottleneck_summary.csv"),
        "spark_bottleneck_summary.csv"
    )

    st.caption(
        "These statistics were extracted from the "
        "historical Spark event log at the recorded "
        "experiment checkpoint. They are not live "
        "dashboard execution statistics."
    )

    st.warning(
        "The experiments were conducted on a single "
        "laptop. Multi-node distributed scalability "
        "and network overhead were not measured."
    )


# ============================================================
# 8. MAIN BIG DATA PERFORMANCE PAGE
# ============================================================

def show_big_data_performance_page(load_csv):

    st.title("⚡ Big Data Performance Analysis")

    st.write(
        "Explore measured Apache Spark execution "
        "performance, resource utilization and "
        "optimization experiments."
    )

    tabs = st.tabs([
        "Pipeline Timings",
        "Scalability",
        "Partitioning",
        "CSV vs Parquet",
        "Caching",
        "Spark Statistics"
    ])

    functions = [
        show_pipeline_performance,
        show_scalability,
        show_partition_performance,
        show_storage_performance,
        show_caching_performance,
        show_spark_statistics
    ]

    for tab, function in zip(tabs, functions):

        with tab:

            function(load_csv)
