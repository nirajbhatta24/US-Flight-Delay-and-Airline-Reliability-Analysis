
import json
import random
import statistics

from time import perf_counter

from pyspark import StorageLevel
from pyspark.sql import functions as F

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

from flight_storage import load_analytical_data

spark = create_spark(
    "US Flight Analysis - Scalability Analysis"
)

sc = spark.sparkContext

RESULTS_DIR = PROJECT_ROOT / "results"

DATASET_SIZES = [
    50000,
    100000,
    250000,
    500000
]

REPETITIONS = 5
SEED = 42
PARTITIONS = 4

original_aqe = spark.conf.get(
    "spark.sql.adaptive.enabled"
)

original_shuffle = spark.conf.get(
    "spark.sql.shuffle.partitions"
)

prepared_datasets = {}
dataset_statistics = {}
reference_signatures = {}

query_template = """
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

    FROM {view_name}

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


try:

    # 1. Configure Spark

    spark.conf.set(
        "spark.sql.adaptive.enabled",
        "false"
    )

    spark.conf.set(
        "spark.sql.shuffle.partitions",
        str(PARTITIONS)
    )

    print("\n===== SCALABILITY EXPERIMENT CONFIGURATION =====")

    print("Spark Master:", sc.master)
    print("Dataset Sizes:", DATASET_SIZES)
    print("Input Partitions:", PARTITIONS)
    print("Shuffle Partitions:", PARTITIONS)
    print("Persistence: MEMORY_AND_DISK")
    print("Adaptive Query Execution: Disabled")
    print("Random Seed:", SEED)
    print("Repetitions:", REPETITIONS)

    print(
        "Total Measured Experiments:",
        len(DATASET_SIZES) * REPETITIONS
    )

    # 2. Load analytical dataset

    source_data = load_analytical_data(spark)

    required_columns = [
        "route_id",
        "origin",
        "dest",
        "arrival_eligible_flag",
        "arrival_delayed_flag",
        "arr_delay"
    ]

    identity_columns = [
        "flight_date",
        "airline_code",
        "flight_number",
        "origin",
        "dest",
        "sched_dep_time"
    ]

    # 3. Generate deterministic sampling keys

    sampling_data = source_data.select(

        *list(
            dict.fromkeys(
                required_columns + identity_columns
            )
        ),

        F.xxhash64(
            F.lit(SEED),
            *[
                F.col(column)
                for column in identity_columns
            ]
        ).alias("sample_key")

    )

    # 4. Prepare exact-sized nested datasets

    print("\n===== SCALABILITY DATASET PREPARATION =====")

    for size in DATASET_SIZES:

        start_time = perf_counter()

        subset = (
            sampling_data
            .orderBy(
                "sample_key",
                *identity_columns
            )
            .limit(size)
            .repartition(
                PARTITIONS,
                "sample_key"
            )
            .select(*required_columns)
            .persist(StorageLevel.MEMORY_AND_DISK)
        )

        actual_count = subset.count()

        preparation_seconds = (
            perf_counter() - start_time
        )

        assert actual_count == size

        input_partitions = (
            subset.rdd.getNumPartitions()
        )

        assert input_partitions == PARTITIONS

        eligible_count = subset.filter(
            F.col("arrival_eligible_flag") == 1
        ).count()

        view_name = f"scalability_data_{size}"

        subset.createOrReplaceTempView(
            view_name
        )

        prepared_datasets[size] = subset

        dataset_statistics[size] = {
            "dataset_records": actual_count,

            "input_partitions":
                input_partitions,

            "eligible_flights":
                eligible_count,

            "preparation_seconds":
                preparation_seconds
        }

        print(
            f"Dataset: {size:>7,} | "
            f"Eligible: {eligible_count:>7,} | "
            f"Partitions: {input_partitions} | "
            f"Preparation: {preparation_seconds:.4f}s"
        )

    # 5. Define benchmark function

    def execute_workload(size, description):

        query = query_template.format(
            view_name=f"scalability_data_{size}"
        )

        sc.setJobGroup(
            description,
            description
        )

        start_time = perf_counter()

        rows = spark.sql(query).collect()

        elapsed = (
            perf_counter() - start_time
        )

        signature = [
            tuple(row)
            for row in rows
        ]

        if size not in reference_signatures:

            reference_signatures[size] = signature

        else:

            assert (
                signature
                == reference_signatures[size]
            )

        supported_routes = len(rows)

        covered_flights = sum(
            row["eligible_flights"]
            for row in rows
        )

        if size == 500000:

            assert supported_routes == 2953
            assert covered_flights == 422199

        return {
            "dataset_records": size,
            "execution_seconds": elapsed,

            "supported_routes":
                supported_routes,

            "covered_flights":
                covered_flights,

            "records_per_second":
                size / elapsed
        }

    # 6. Warm up every dataset configuration

    print("\n===== SCALABILITY WARM-UP =====")

    for size in DATASET_SIZES:

        result = execute_workload(
            size,
            f"Warm-up - {size} records"
        )

        print(
            f"Records: {size:>7,} | "
            f"Time: "
            f"{result['execution_seconds']:.4f}s"
        )

    # 7. Execute repeated experiments

    print("\n===== REPEATED SCALABILITY EXPERIMENTS =====")

    generator = random.Random(SEED)

    experiment_results = []

    for repetition in range(
        1,
        REPETITIONS + 1
    ):

        execution_order = DATASET_SIZES.copy()

        generator.shuffle(execution_order)

        print(
            f"\nRepetition {repetition} "
            f"- Order: {execution_order}"
        )

        for size in execution_order:

            result = execute_workload(
                size,
                (
                    f"Repetition {repetition} "
                    f"- {size} records"
                )
            )

            result["repetition"] = repetition

            experiment_results.append(result)

            print(
                f"Records: {size:>7,} | "
                f"Time: "
                f"{result['execution_seconds']:.4f}s"
            )

    # 8. Individual results

    print("\n===== INDIVIDUAL SCALABILITY RESULTS =====")

    individual_rows = [
        (
            result["repetition"],
            result["dataset_records"],
            round(
                result["execution_seconds"], 4
            ),
            result["supported_routes"],
            result["covered_flights"],
            round(
                result["records_per_second"], 2
            )
        )
        for result in experiment_results
    ]

    spark.createDataFrame(
        individual_rows,
        [
            "repetition",
            "dataset_records",
            "execution_seconds",
            "supported_routes",
            "covered_flights",
            "records_per_second"
        ]
    ).orderBy(
        "dataset_records",
        "repetition"
    ).show(20, truncate=False)

    # 9. Calculate statistical summaries

    summary_results = []

    for size in DATASET_SIZES:

        experiments = [
            result
            for result in experiment_results
            if result["dataset_records"] == size
        ]

        times = [
            result["execution_seconds"]
            for result in experiments
        ]

        median_time = statistics.median(times)

        eligible = dataset_statistics[size][
            "eligible_flights"
        ]

        covered = experiments[0][
            "covered_flights"
        ]

        summary_results.append({
            "dataset_records": size,

            "dataset_percentage":
                size / 500000 * 100.0,

            "repetitions": len(times),

            "mean_seconds":
                statistics.mean(times),

            "median_seconds":
                median_time,

            "minimum_seconds":
                min(times),

            "maximum_seconds":
                max(times),

            "standard_deviation":
                statistics.stdev(times),

            "median_records_per_second":
                size / median_time,

            "eligible_flights":
                eligible,

            "supported_routes":
                experiments[0]["supported_routes"],

            "covered_flights":
                covered,

            "route_coverage_percentage":
                covered / eligible * 100.0
        })

    # 10. Compare data and execution time growth

    reference = summary_results[0]

    reference_records = reference[
        "dataset_records"
    ]

    reference_time = reference[
        "median_seconds"
    ]

    reference_throughput = reference[
        "median_records_per_second"
    ]

    for result in summary_results:

        result["data_growth_factor"] = (
            result["dataset_records"]
            / reference_records
        )

        result["time_growth_factor"] = (
            result["median_seconds"]
            / reference_time
        )

        result["linear_reference_seconds"] = (
            reference_time
            * result["data_growth_factor"]
        )

        result["throughput_growth_factor"] = (
            result["median_records_per_second"]
            / reference_throughput
        )

    # 11. Display statistical performance

    print("\n===== SCALABILITY PERFORMANCE SUMMARY =====")

    performance_rows = [
        (
            result["dataset_records"],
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
        performance_rows,
        [
            "dataset_records",
            "mean_seconds",
            "median_seconds",
            "min_seconds",
            "max_seconds",
            "std_dev",
            "records_per_second"
        ]
    ).orderBy(
        "dataset_records"
    ).show(truncate=False)

    # 12. Data growth versus execution growth

    print("\n===== DATA GROWTH VS EXECUTION GROWTH =====")

    growth_rows = [
        (
            result["dataset_records"],
            round(result["data_growth_factor"], 4),
            round(result["time_growth_factor"], 4),
            round(result["median_seconds"], 4),
            round(
                result["linear_reference_seconds"],
                4
            ),
            round(
                result["throughput_growth_factor"],
                4
            )
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        growth_rows,
        [
            "dataset_records",
            "data_growth",
            "time_growth",
            "observed_seconds",
            "linear_reference_seconds",
            "throughput_growth"
        ]
    ).orderBy(
        "dataset_records"
    ).show(truncate=False)

    # 13. Analytical workload coverage

    print("\n===== ANALYTICAL WORKLOAD COVERAGE =====")

    coverage_rows = [
        (
            result["dataset_records"],
            result["eligible_flights"],
            result["supported_routes"],
            result["covered_flights"],
            round(
                result["route_coverage_percentage"],
                4
            )
        )
        for result in summary_results
    ]

    spark.createDataFrame(
        coverage_rows,
        [
            "dataset_records",
            "eligible_flights",
            "supported_routes",
            "covered_flights",
            "coverage_percentage"
        ]
    ).orderBy(
        "dataset_records"
    ).show(truncate=False)

    # 14. Full dataset scalability comparison

    full_dataset = summary_results[-1]

    print("\n===== FULL DATASET SCALABILITY =====")

    print(
        "Data Growth:",
        round(
            full_dataset["data_growth_factor"],
            4
        )
    )

    print(
        "Execution Time Growth:",
        round(
            full_dataset["time_growth_factor"],
            4
        )
    )

    print(
        "Throughput Growth:",
        round(
            full_dataset["throughput_growth_factor"],
            4
        )
    )

    print(
        "Full Dataset Median Time:",
        round(
            full_dataset["median_seconds"],
            4
        )
    )

    # 15. Save scalability results

    output = {
        "spark_version": spark.version,
        "spark_master": sc.master,
        "dataset_sizes": DATASET_SIZES,
        "input_partitions": PARTITIONS,
        "shuffle_partitions": PARTITIONS,
        "adaptive_query_execution": False,
        "storage_strategy": "MEMORY_AND_DISK",
        "sampling_method": "Deterministic nested hash subsets",
        "random_seed": SEED,
        "repetitions": REPETITIONS,
        "reference_dataset_records": reference_records,

        "dataset_preparation":
            list(dataset_statistics.values()),

        "individual_experiments":
            experiment_results,

        "performance_summary":
            summary_results,

        "full_dataset_scalability":
            full_dataset
    }

    output_path = (
        RESULTS_DIR
        / "spark_scalability_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED SCALABILITY RESULTS =====")

    print("Results Path:", output_path)

finally:

    for dataset in prepared_datasets.values():

        dataset.unpersist(blocking=True)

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
