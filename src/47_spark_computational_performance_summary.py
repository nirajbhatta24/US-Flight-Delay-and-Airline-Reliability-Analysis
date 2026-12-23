
import json

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

spark = create_spark(
    "US Flight Analysis - Computational Performance Summary"
)

RESULTS_DIR = PROJECT_ROOT / "results"


def load_json(filename):

    with open(
        RESULTS_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


try:

    # 1. Load previous computational results

    execution = load_json(
        "spark_execution_plan_analysis.json"
    )

    partitioning = load_json(
        "spark_partitioning_analysis.json"
    )

    caching = load_json(
        "spark_caching_persistence_analysis.json"
    )

    scalability = load_json(
        "spark_scalability_analysis.json"
    )

    # 2. Computational experiment coverage

    partition_runs = len(
        partitioning["individual_experiments"]
    )

    cache_runs = sum(
        len(result["query_times_seconds"])
        for result in caching["individual_experiments"]
    )

    scalability_runs = len(
        scalability["individual_experiments"]
    )

    total_runs = (
        partition_runs
        + cache_runs
        + scalability_runs
    )

    print("\n===== COMPUTATIONAL EXPERIMENT COVERAGE =====")

    coverage_rows = [
        ("Shuffle Partitioning", 5, partition_runs),
        ("Caching and Persistence", 3, cache_runs),
        ("Data Scalability", 4, scalability_runs),
        ("Total", 12, total_runs)
    ]

    spark.createDataFrame(
        coverage_rows,
        [
            "experiment",
            "configurations",
            "measured_executions"
        ]
    ).show(truncate=False)

    # 3. Extract partitioning results

    partition_reference = next(
        result
        for result in partitioning["performance_summary"]
        if result["shuffle_partitions"] == 16
    )

    best_partition = partitioning[
        "best_configuration"
    ]

    # 4. Extract caching results

    no_cache = next(
        result
        for result in caching["performance_summary"]
        if result["storage_strategy"] == "NO_CACHE"
    )

    best_cache_query = caching[
        "best_query_strategy"
    ]

    best_cache_workload = caching[
        "best_workload_strategy"
    ]

    # 5. Consolidate computational improvements

    optimization_rows = [
        (
            "Shuffle Partitioning",
            partition_reference["median_seconds"],
            best_partition["median_seconds"]
        ),
        (
            "Repeated Query Caching",
            no_cache["median_query_seconds"],
            best_cache_query["median_query_seconds"]
        ),
        (
            "Three-Query Cached Workload",
            no_cache["median_total_workload_seconds"],
            best_cache_workload[
                "median_total_workload_seconds"
            ]
        )
    ]

    optimization_summary = []

    for experiment, original, optimized in optimization_rows:

        speedup = original / optimized

        reduction = (
            (original - optimized)
            / original
            * 100.0
        )

        optimization_summary.append({
            "experiment": experiment,
            "original_seconds": original,
            "optimized_seconds": optimized,
            "speedup": speedup,
            "time_reduction_percentage": reduction
        })

    print("\n===== COMPUTATIONAL OPTIMIZATION SUMMARY =====")

    spark.createDataFrame(
        [
            (
                result["experiment"],
                round(result["original_seconds"], 4),
                round(result["optimized_seconds"], 4),
                round(result["speedup"], 4),
                round(
                    result["time_reduction_percentage"],
                    4
                )
            )
            for result in optimization_summary
        ],
        [
            "experiment",
            "original_seconds",
            "optimized_seconds",
            "speedup",
            "time_reduction_pct"
        ]
    ).show(truncate=False)

    # 6. Scalability performance summary

    full_scalability = scalability[
        "full_dataset_scalability"
    ]

    print("\n===== DATA SCALABILITY SUMMARY =====")

    scalability_rows = [
        (
            result["dataset_records"],
            round(result["median_seconds"], 4),
            round(result["data_growth_factor"], 4),
            round(result["time_growth_factor"], 4),
            round(
                result["median_records_per_second"],
                2
            )
        )
        for result in scalability["performance_summary"]
    ]

    spark.createDataFrame(
        scalability_rows,
        [
            "dataset_records",
            "median_seconds",
            "data_growth",
            "time_growth",
            "records_per_second"
        ]
    ).orderBy(
        "dataset_records"
    ).show(truncate=False)

    # 7. Verify analytical consistency

    route_count = execution["supported_routes"]

    covered_flights = execution[
        "covered_eligible_flights"
    ]

    for result in partitioning["individual_experiments"]:

        assert result["supported_routes"] == route_count
        assert result["covered_flights"] == covered_flights

    for result in caching["individual_experiments"]:

        assert result["supported_routes"] == route_count
        assert result["covered_flights"] == covered_flights

    assert (
        full_scalability["supported_routes"]
        == route_count
    )

    assert (
        full_scalability["covered_flights"]
        == covered_flights
    )

    # 8. Recommended workload configuration

    recommended_configuration = {
        "spark_master": execution["spark_master"],
        "shuffle_partitions": best_partition[
            "shuffle_partitions"
        ],
        "storage_strategy": best_cache_workload[
            "storage_strategy"
        ],
        "estimated_cache_break_even_queries":
            best_cache_workload["break_even_queries"],
        "benchmark_aqe_enabled": False,
        "scope": (
            "Repeated route reliability aggregation "
            "on the local Spark environment"
        )
    }

    print("\n===== RECOMMENDED WORKLOAD CONFIGURATION =====")

    for parameter, value in recommended_configuration.items():

        print(f"{parameter}: {value}")

    # 9. Computational limitations

    limitations = [
        "Single-machine local Spark environment.",
        "Maximum dataset size limited to 500000 records.",
        "Scalability timings exclude dataset preparation.",
        "Only required analytical columns were cached.",
        "Operating system file cache was not cleared.",
        "Adaptive Query Execution was disabled during benchmarks.",
        "Qualifying route counts vary across dataset sizes.",
        "Runtime warm-up effects may remain.",
        "Disk fallback was not independently verified.",
        "Observed performance improvements are workload-specific."
    ]

    print("\n===== COMPUTATIONAL LIMITATIONS =====")

    for number, limitation in enumerate(
        limitations,
        start=1
    ):

        print(f"{number}. {limitation}")

    # 10. Save consolidated computational results

    output = {
        "spark_version": execution["spark_version"],
        "spark_master": execution["spark_master"],

        "total_measured_executions": total_runs,

        "experiment_counts": {
            "partitioning": partition_runs,
            "caching": cache_runs,
            "scalability": scalability_runs
        },

        "supported_routes": route_count,
        "covered_eligible_flights": covered_flights,

        "execution_plan_analysis": execution,

        "optimization_summary":
            optimization_summary,

        "partitioning_summary":
            partitioning["performance_summary"],

        "caching_summary":
            caching["performance_summary"],

        "scalability_summary":
            scalability["performance_summary"],

        "recommended_configuration":
            recommended_configuration,

        "limitations": limitations
    }

    output_path = (
        RESULTS_DIR /
        "spark_computational_performance_summary.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            output,
            file,
            indent=4
        )

    print("\n===== SAVED COMPUTATIONAL PERFORMANCE SUMMARY =====")

    print("Results Path:", output_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
