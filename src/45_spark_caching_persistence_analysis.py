
import json
import math
import random
import statistics

from time import perf_counter
from pyspark import StorageLevel

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

from flight_storage import load_analytical_data

spark = create_spark(
    "US Flight Analysis - Caching and Persistence"
)

sc = spark.sparkContext

RESULTS_DIR = PROJECT_ROOT / "results"

REPETITIONS = 3
QUERIES_PER_REPETITION = 3
SHUFFLE_PARTITIONS = 4

STORAGE_CONFIGURATIONS = {
    "NO_CACHE": None,
    "MEMORY_ONLY": StorageLevel.MEMORY_ONLY,
    "MEMORY_AND_DISK": StorageLevel.MEMORY_AND_DISK
}

original_aqe = spark.conf.get(
    "spark.sql.adaptive.enabled"
)

original_shuffle = spark.conf.get(
    "spark.sql.shuffle.partitions"
)

reference_signature = None

query = """
    SELECT
        route_id,
        origin,
        dest,

        COUNT(*) AS eligible_flights,

        SUM(arrival_delayed_flag)
            AS delayed_flights,

        ROUND(
            AVG(arrival_delayed_flag) * 100,
            4
        ) AS delay_rate_pct,

        ROUND(
            AVG(arr_delay),
            4
        ) AS mean_arrival_delay

    FROM caching_benchmark_data

    WHERE arrival_eligible_flag = 1

    GROUP BY
        route_id,
        origin,
        dest

    HAVING COUNT(*) >= 50

    ORDER BY
        delay_rate_pct DESC,
        route_id ASC
"""


def run_experiment(strategy, repetition, warmup=False):

    global reference_signature

    spark.catalog.clearCache()

    dataset = load_analytical_data(spark).select(
        "route_id",
        "origin",
        "dest",
        "arrival_eligible_flag",
        "arrival_delayed_flag",
        "arr_delay"
    )

    storage_level = STORAGE_CONFIGURATIONS[strategy]

    cache_creation_seconds = 0.0

    try:

        # 1. Materialise persisted data

        if storage_level is not None:

            sc.setJobGroup(
                f"{strategy}_{repetition}_cache",
                f"{strategy} - Cache Materialisation"
            )

            start_time = perf_counter()

            dataset.persist(storage_level)

            total_records = dataset.count()

            cache_creation_seconds = (
                perf_counter() - start_time
            )

            assert total_records == 500000

        dataset.createOrReplaceTempView(
            "caching_benchmark_data"
        )

        # 2. Verify query execution strategy

        execution_plan = (
            spark.sql(query)
            ._jdf.queryExecution()
            .executedPlan()
            .toString()
        )

        uses_cached_scan = (
            "InMemoryTableScan" in execution_plan
        )

        assert uses_cached_scan == (
            storage_level is not None
        )

        # 3. Execute repeated analytical queries

        query_times = []

        query_count = (
            1 if warmup
            else QUERIES_PER_REPETITION
        )

        for query_number in range(
            1,
            query_count + 1
        ):

            description = (
                f"{strategy} - "
                f"Repetition {repetition} - "
                f"Query {query_number}"
            )

            sc.setJobGroup(
                description,
                description
            )

            start_time = perf_counter()

            rows = spark.sql(query).collect()

            elapsed = perf_counter() - start_time

            signature = [
                tuple(row)
                for row in rows
            ]

            if reference_signature is None:

                reference_signature = signature

            else:

                assert signature == reference_signature

            assert len(rows) == 2953

            covered_flights = sum(
                row["eligible_flights"]
                for row in rows
            )

            assert covered_flights == 422199

            query_times.append(elapsed)

        # 4. Return experiment results

        return {
            "storage_strategy": strategy,
            "repetition": repetition,
            "storage_level": str(dataset.storageLevel),
            "uses_cached_scan": uses_cached_scan,

            "cache_creation_seconds":
                cache_creation_seconds,

            "query_times_seconds": query_times,

            "mean_query_seconds":
                statistics.mean(query_times),

            "median_query_seconds":
                statistics.median(query_times),

            "total_query_seconds":
                sum(query_times),

            "total_workload_seconds": (
                cache_creation_seconds
                + sum(query_times)
            ),

            "supported_routes": len(rows),
            "covered_flights": covered_flights,

            "execution_plan": execution_plan
        }

    finally:

        if storage_level is not None:
            dataset.unpersist(blocking=True)

        spark.catalog.dropTempView(
            "caching_benchmark_data"
        )

        spark.catalog.clearCache()


try:

    # 5. Configure the benchmark

    spark.conf.set(
        "spark.sql.adaptive.enabled",
        "false"
    )

    spark.conf.set(
        "spark.sql.shuffle.partitions",
        str(SHUFFLE_PARTITIONS)
    )

    print("\n===== CACHING EXPERIMENT CONFIGURATION =====")

    print("Spark Master:", sc.master)
    print("Dataset Records: 500000")
    print("Shuffle Partitions:", SHUFFLE_PARTITIONS)
    print("Adaptive Query Execution: Disabled")

    print(
        "Storage Strategies:",
        list(STORAGE_CONFIGURATIONS)
    )

    print("Repetitions:", REPETITIONS)

    print(
        "Queries Per Repetition:",
        QUERIES_PER_REPETITION
    )

    print(
        "Total Measured Queries:",
        len(STORAGE_CONFIGURATIONS)
        * REPETITIONS
        * QUERIES_PER_REPETITION
    )

    # 6. Warm up all storage configurations

    print("\n===== STORAGE CONFIGURATION WARM-UP =====")

    for strategy in STORAGE_CONFIGURATIONS:

        result = run_experiment(
            strategy,
            repetition=0,
            warmup=True
        )

        print(
            f"{strategy:<20} "
            f"Setup: "
            f"{result['cache_creation_seconds']:.4f}s "
            f"Query: "
            f"{result['median_query_seconds']:.4f}s"
        )

    # 7. Execute measured experiments

    print("\n===== REPEATED CACHING EXPERIMENTS =====")

    experiment_results = []

    generator = random.Random(42)

    for repetition in range(1, REPETITIONS + 1):

        execution_order = list(
            STORAGE_CONFIGURATIONS
        )

        generator.shuffle(execution_order)

        print(
            f"\nRepetition {repetition}"
            f" - Order: {execution_order}"
        )

        for strategy in execution_order:

            result = run_experiment(
                strategy,
                repetition
            )

            experiment_results.append(result)

            print(
                f"\nStrategy: {strategy}"
            )

            print(
                "Cache Creation:",
                round(
                    result["cache_creation_seconds"],
                    4
                ),
                "seconds"
            )

            for number, elapsed in enumerate(
                result["query_times_seconds"],
                start=1
            ):

                print(
                    f"Query {number}: "
                    f"{elapsed:.4f} seconds"
                )

            print(
                "Total Workload:",
                round(
                    result["total_workload_seconds"],
                    4
                ),
                "seconds"
            )

    # 8. Individual experiment results

    print("\n===== INDIVIDUAL CACHING EXPERIMENTS =====")

    individual_rows = [
        (
            result["storage_strategy"],
            result["repetition"],
            round(
                result["cache_creation_seconds"], 4
            ),
            round(
                result["median_query_seconds"], 4
            ),
            round(
                result["total_workload_seconds"], 4
            )
        )
        for result in experiment_results
    ]

    spark.createDataFrame(
        individual_rows,
        [
            "storage_strategy",
            "repetition",
            "cache_creation_seconds",
            "median_query_seconds",
            "total_workload_seconds"
        ]
    ).orderBy(
        "storage_strategy",
        "repetition"
    ).show(9, truncate=False)

    # 9. Calculate statistical summaries

    summary_results = []

    for strategy in STORAGE_CONFIGURATIONS:

        experiments = [
            result
            for result in experiment_results
            if result["storage_strategy"] == strategy
        ]

        all_query_times = [
            elapsed
            for result in experiments
            for elapsed in result["query_times_seconds"]
        ]

        cache_times = [
            result["cache_creation_seconds"]
            for result in experiments
        ]

        workload_times = [
            result["total_workload_seconds"]
            for result in experiments
        ]

        summary_results.append({
            "storage_strategy": strategy,

            "measured_queries": len(all_query_times),

            "median_cache_creation_seconds":
                statistics.median(cache_times),

            "mean_query_seconds":
                statistics.mean(all_query_times),

            "median_query_seconds":
                statistics.median(all_query_times),

            "minimum_query_seconds":
                min(all_query_times),

            "maximum_query_seconds":
                max(all_query_times),

            "standard_deviation":
                statistics.stdev(all_query_times),

            "median_total_workload_seconds":
                statistics.median(workload_times)
        })

    # 10. Calculate speedup and break-even point

    baseline = next(
        result
        for result in summary_results
        if result["storage_strategy"] == "NO_CACHE"
    )

    baseline_query_time = baseline[
        "median_query_seconds"
    ]

    baseline_workload_time = baseline[
        "median_total_workload_seconds"
    ]

    for result in summary_results:

        query_time = result[
            "median_query_seconds"
        ]

        workload_time = result[
            "median_total_workload_seconds"
        ]

        cache_time = result[
            "median_cache_creation_seconds"
        ]

        result["query_speedup"] = (
            baseline_query_time / query_time
        )

        result["query_time_reduction_pct"] = (
            (
                baseline_query_time - query_time
            )
            / baseline_query_time * 100.0
        )

        result["total_workload_speedup"] = (
            baseline_workload_time / workload_time
        )

        time_saved_per_query = (
            baseline_query_time - query_time
        )

        if (
            result["storage_strategy"] != "NO_CACHE"
            and time_saved_per_query > 0
        ):

            result["break_even_queries"] = (
                math.ceil(
                    cache_time / time_saved_per_query
                )
            )

        else:

            result["break_even_queries"] = None

    # 11. Query performance comparison

    print("\n===== CACHING PERFORMANCE SUMMARY =====")

    summary_rows = [
        (
            result["storage_strategy"],
            result["measured_queries"],
            round(result["mean_query_seconds"], 4),
            round(result["median_query_seconds"], 4),
            round(result["standard_deviation"], 4),
            round(result["query_speedup"], 4),
            round(result["query_time_reduction_pct"], 4)
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        summary_rows,
        [
            "storage_strategy",
            "measured_queries",
            "mean_seconds",
            "median_seconds",
            "std_dev",
            "speedup",
            "time_reduction_pct"
        ]
    ).orderBy(
        "median_seconds"
    ).show(truncate=False)

    # 12. Total workload comparison

    print("\n===== CACHE CREATION AND WORKLOAD COST =====")

    workload_rows = [
        (
            result["storage_strategy"],
            round(
                result["median_cache_creation_seconds"],
                4
            ),
            round(
                result["median_total_workload_seconds"],
                4
            ),
            round(
                result["total_workload_speedup"],
                4
            ),
            (
                str(result["break_even_queries"])
                if result["break_even_queries"] is not None
                else "N/A"
            )
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        workload_rows,
        [
            "storage_strategy",
            "cache_creation_seconds",
            "total_workload_seconds",
            "workload_speedup",
            "estimated_break_even_queries"
        ]
    ).orderBy(
        "total_workload_seconds"
    ).show(truncate=False)

    # 13. Verify execution strategy

    print("\n===== CACHE EXECUTION PLAN VERIFICATION =====")

    for strategy in STORAGE_CONFIGURATIONS:

        result = next(
            item
            for item in experiment_results
            if item["storage_strategy"] == strategy
        )

        print(
            f"\nStorage Strategy: {strategy}"
        )

        print(
            "Storage Level:",
            result["storage_level"]
        )

        print(
            "Uses InMemoryTableScan:",
            result["uses_cached_scan"]
        )

        plan_path = (
            RESULTS_DIR
            / f"spark_cache_plan_{strategy.lower()}.txt"
        )

        with open(
            plan_path,
            "w",
            encoding="utf-8"
        ) as file:

            file.write(result["execution_plan"])

    # 14. Best observed storage configurations

    best_query_strategy = min(
        summary_results,
        key=lambda result:
            result["median_query_seconds"]
    )

    best_workload_strategy = min(
        summary_results,
        key=lambda result:
            result["median_total_workload_seconds"]
    )

    print("\n===== BEST OBSERVED STORAGE STRATEGIES =====")

    print(
        "Fastest Repeated Queries:",
        best_query_strategy["storage_strategy"]
    )

    print(
        "Median Query Time:",
        round(
            best_query_strategy["median_query_seconds"],
            4
        )
    )

    print(
        "Best Total Workload:",
        best_workload_strategy["storage_strategy"]
    )

    print(
        "Median Total Workload Time:",
        round(
            best_workload_strategy[
                "median_total_workload_seconds"
            ],
            4
        )
    )

    # 15. Save experimental results

    output = {
        "spark_version": spark.version,
        "spark_master": sc.master,
        "dataset_records": 500000,
        "shuffle_partitions": SHUFFLE_PARTITIONS,
        "adaptive_query_execution": False,
        "repetitions": REPETITIONS,
        "queries_per_repetition": QUERIES_PER_REPETITION,
        "query": query.strip(),
        "individual_experiments": experiment_results,
        "performance_summary": summary_results,
        "best_query_strategy": best_query_strategy,
        "best_workload_strategy": best_workload_strategy
    }

    output_path = (
        RESULTS_DIR
        / "spark_caching_persistence_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED CACHING RESULTS =====")

    print("Results Path:", output_path)

finally:

    spark.conf.set(
        "spark.sql.adaptive.enabled",
        original_aqe
    )

    spark.conf.set(
        "spark.sql.shuffle.partitions",
        original_shuffle
    )

    spark.catalog.clearCache()
    spark.stop()
