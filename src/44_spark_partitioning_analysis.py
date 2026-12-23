
import json
import random
import statistics

from time import perf_counter

from pyspark.sql import functions as F

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

from flight_storage import load_analytical_data

spark = create_spark(
    "US Flight Analysis - Partitioning Analysis"
)

sc = spark.sparkContext

RESULTS_DIR = PROJECT_ROOT / "results"

PARTITION_CONFIGURATIONS = [4, 8, 16, 32, 64]

REPETITIONS = 3
REFERENCE_PARTITIONS = 16

original_aqe = spark.conf.get(
    "spark.sql.adaptive.enabled"
)

original_shuffle = spark.conf.get(
    "spark.sql.shuffle.partitions"
)

try:

    # 1. Disable AQE for controlled comparison

    spark.conf.set(
        "spark.sql.adaptive.enabled",
        "false"
    )

    # 2. Load required analytical attributes

    benchmark_data = (
        load_analytical_data(spark)
        .select(
            "route_id",
            "origin",
            "dest",
            "arrival_eligible_flag",
            "arrival_delayed_flag",
            "arr_delay"
        )
        .cache()
    )

    total_records = benchmark_data.count()

    input_partitions = (
        benchmark_data.rdd.getNumPartitions()
    )

    benchmark_data.createOrReplaceTempView(
        "partition_benchmark_data"
    )

    # 3. Benchmark configuration

    print("\n===== PARTITIONING EXPERIMENT CONFIGURATION =====")

    print("Spark Master:", sc.master)
    print("Dataset Records:", total_records)
    print("Input Partitions:", input_partitions)
    print("Default Parallelism:", sc.defaultParallelism)
    print("Shuffle Configurations:", PARTITION_CONFIGURATIONS)
    print("Repetitions:", REPETITIONS)
    print("Adaptive Query Execution: Disabled")
    print("Input Cache:", benchmark_data.storageLevel)

    # 4. Inspect input partition distribution

    print("\n===== INPUT PARTITION DISTRIBUTION =====")

    partition_distribution = (
        benchmark_data
        .withColumn(
            "partition_id",
            F.spark_partition_id()
        )
        .groupBy("partition_id")
        .count()
        .withColumnRenamed(
            "count",
            "flight_records"
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("flight_records")
                * 100.0 / total_records,
                4
            )
        )
        .orderBy("partition_id")
    )

    partition_distribution.show(truncate=False)

    distribution_results = [
        row.asDict()
        for row in partition_distribution.collect()
    ]

    # 5. Define representative analytical workload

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

        FROM partition_benchmark_data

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

    # 6. Define reusable benchmark function

    def execute_workload(partitions, description):

        spark.conf.set(
            "spark.sql.shuffle.partitions",
            str(partitions)
        )

        sc.setJobGroup(
            description,
            description
        )

        start_time = perf_counter()

        result_df = spark.sql(query)

        rows = result_df.collect()

        execution_time = (
            perf_counter() - start_time
        )

        return rows, execution_time

    # 7. Warm up each partition configuration

    print("\n===== PARTITION CONFIGURATION WARM-UP =====")

    reference_results = None

    for partitions in PARTITION_CONFIGURATIONS:

        rows, elapsed = execute_workload(
            partitions,
            f"Warm-up - {partitions} partitions"
        )

        signature = [
            tuple(row)
            for row in rows
        ]

        if reference_results is None:
            reference_results = signature

        else:
            assert signature == reference_results

        print(
            f"Partitions: {partitions:<3} "
            f"Warm-up: {elapsed:.4f} seconds"
        )

    # 8. Execute repeated partition benchmarks

    print("\n===== REPEATED PARTITION EXPERIMENTS =====")

    experiment_results = []

    random_generator = random.Random(42)

    for repetition in range(1, REPETITIONS + 1):

        execution_order = (
            PARTITION_CONFIGURATIONS.copy()
        )

        random_generator.shuffle(
            execution_order
        )

        print(
            f"\nRepetition {repetition}"
            f" - Order: {execution_order}"
        )

        for partitions in execution_order:

            rows, elapsed = execute_workload(
                partitions,
                (
                    f"Repetition {repetition} "
                    f"- {partitions} partitions"
                )
            )

            signature = [
                tuple(row)
                for row in rows
            ]

            # Ensure analytical results remain identical

            assert signature == reference_results

            covered_flights = sum(
                row["eligible_flights"]
                for row in rows
            )

            experiment_results.append({
                "repetition": repetition,
                "shuffle_partitions": partitions,
                "execution_seconds": elapsed,
                "supported_routes": len(rows),
                "covered_flights": covered_flights,
                "records_per_second": (
                    total_records / elapsed
                )
            })

            print(
                f"Partitions: {partitions:<3} "
                f"Time: {elapsed:.4f} seconds"
            )

    # 9. Calculate performance statistics

    summary_results = []

    for partitions in PARTITION_CONFIGURATIONS:

        execution_times = [
            result["execution_seconds"]
            for result in experiment_results
            if result["shuffle_partitions"] == partitions
        ]

        mean_time = statistics.mean(
            execution_times
        )

        median_time = statistics.median(
            execution_times
        )

        summary_results.append({
            "shuffle_partitions": partitions,
            "repetitions": len(execution_times),
            "mean_seconds": mean_time,
            "median_seconds": median_time,
            "minimum_seconds": min(execution_times),
            "maximum_seconds": max(execution_times),
            "standard_deviation": (
                statistics.stdev(execution_times)
            ),
            "median_records_per_second": (
                total_records / median_time
            )
        })

    # 10. Compare against original configuration

    reference_time = next(
        result["median_seconds"]
        for result in summary_results
        if result["shuffle_partitions"]
        == REFERENCE_PARTITIONS
    )

    for result in summary_results:

        result["speedup_vs_16_partitions"] = (
            reference_time
            / result["median_seconds"]
        )

        result["time_reduction_percentage"] = (
            (
                reference_time
                - result["median_seconds"]
            )
            / reference_time
            * 100.0
        )

    # 11. Individual experimental results

    print("\n===== INDIVIDUAL PARTITION EXPERIMENTS =====")

    experiment_rows = [
        (
            result["repetition"],
            result["shuffle_partitions"],
            round(result["execution_seconds"], 4),
            result["supported_routes"],
            result["covered_flights"]
        )
        for result in experiment_results
    ]

    spark.createDataFrame(
        experiment_rows,
        [
            "repetition",
            "shuffle_partitions",
            "execution_seconds",
            "supported_routes",
            "covered_flights"
        ]
    ).orderBy(
        "shuffle_partitions",
        "repetition"
    ).show(15, truncate=False)

    # 12. Statistical performance summary

    print("\n===== PARTITION PERFORMANCE SUMMARY =====")

    summary_rows = [
        (
            result["shuffle_partitions"],
            round(result["mean_seconds"], 4),
            round(result["median_seconds"], 4),
            round(result["minimum_seconds"], 4),
            round(result["maximum_seconds"], 4),
            round(result["standard_deviation"], 4),
            round(
                result["median_records_per_second"],
                2
            )
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        summary_rows,
        [
            "shuffle_partitions",
            "mean_seconds",
            "median_seconds",
            "min_seconds",
            "max_seconds",
            "std_dev",
            "records_per_second"
        ]
    ).orderBy(
        "median_seconds"
    ).show(truncate=False)

    # 13. Speedup comparison

    print("\n===== PARTITION SPEEDUP COMPARISON =====")

    speedup_rows = [
        (
            result["shuffle_partitions"],
            round(
                result["median_seconds"], 4
            ),
            round(
                result["speedup_vs_16_partitions"], 4
            ),
            round(
                result["time_reduction_percentage"], 4
            )
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        speedup_rows,
        [
            "shuffle_partitions",
            "median_seconds",
            "speedup",
            "time_reduction_pct"
        ]
    ).orderBy(
        "speedup",
        ascending=False
    ).show(truncate=False)

    # 14. Identify best observed configuration

    best_configuration = min(
        summary_results,
        key=lambda result: result["median_seconds"]
    )

    print("\n===== BEST OBSERVED PARTITION CONFIGURATION =====")

    print(
        "Shuffle Partitions:",
        best_configuration["shuffle_partitions"]
    )

    print(
        "Median Execution Time:",
        round(
            best_configuration["median_seconds"],
            4
        )
    )

    print(
        "Speedup Against 16 Partitions:",
        round(
            best_configuration[
                "speedup_vs_16_partitions"
            ],
            4
        )
    )

    print(
        "Execution Time Reduction (%):",
        round(
            best_configuration[
                "time_reduction_percentage"
            ],
            4
        )
    )

    # 15. Save experimental results

    output = {
        "spark_version": spark.version,
        "spark_master": sc.master,
        "default_parallelism": sc.defaultParallelism,
        "dataset_records": total_records,
        "input_partitions": input_partitions,
        "shuffle_configurations": (
            PARTITION_CONFIGURATIONS
        ),
        "repetitions": REPETITIONS,
        "adaptive_query_execution": False,
        "input_cached": True,
        "reference_shuffle_partitions": (
            REFERENCE_PARTITIONS
        ),
        "input_partition_distribution": (
            distribution_results
        ),
        "query": query.strip(),
        "individual_experiments": experiment_results,
        "performance_summary": summary_results,
        "best_configuration": best_configuration
    }

    output_path = (
        RESULTS_DIR /
        "spark_partitioning_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED PARTITIONING RESULTS =====")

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

