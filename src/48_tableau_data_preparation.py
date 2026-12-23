
import json
import shutil
import tempfile

from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    LongType,
    DoubleType,
    BooleanType
)

from flight_common import (
    create_spark,
    PROJECT_ROOT
)

from flight_storage import (
    load_analytical_data,
    ANALYTICAL_CSV_PATH
)

spark = create_spark(
    "US Flight Analysis - Tableau Data Preparation"
)

RESULTS_DIR = PROJECT_ROOT / "results"

TABLEAU_DIR = PROJECT_ROOT / "tableau" / "data"

TABLEAU_DIR.mkdir(
    parents=True,
    exist_ok=True
)

manifest = []

METRIC_COLUMNS = [
    "tn",
    "fp",
    "fn",
    "tp",
    "accuracy",
    "precision",
    "recall",
    "specificity",
    "f1_score",
    "balanced_accuracy",
    "roc_auc",
    "pr_auc"
]


def load_json(filename):

    with open(
        RESULTS_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def extract_metrics(metrics):

    return {
        name: metrics[name]
        for name in METRIC_COLUMNS
    }


# Create explicit schemas for flat result tables

def create_result_dataframe(records):

    if not records:

        raise ValueError("Empty result table")

    columns = list(
        dict.fromkeys(
            key
            for record in records
            for key in record
        )
    )

    fields = []

    for column in columns:

        values = [
            record.get(column)
            for record in records
            if record.get(column) is not None
        ]

        if not values:

            data_type = DoubleType()

        elif all(
            isinstance(value, bool)
            for value in values
        ):

            data_type = BooleanType()

        elif all(
            type(value) is int
            for value in values
        ):

            data_type = LongType()

        elif all(
            type(value) in (int, float)
            for value in values
        ):

            data_type = DoubleType()

        elif all(
            isinstance(value, str)
            for value in values
        ):

            data_type = StringType()

        else:

            raise TypeError(
                f"Unsupported column: {column}"
            )

        fields.append(
            StructField(
                column,
                data_type,
                True
            )
        )

    schema = StructType(fields)

    rows = []

    for record in records:

        row = []

        for field in fields:

            value = record.get(field.name)

            if (
                value is not None
                and isinstance(
                    field.dataType,
                    DoubleType
                )
            ):

                value = float(value)

            row.append(value)

        rows.append(tuple(row))

    return spark.createDataFrame(
        rows,
        schema
    )


def register_export(path, records, attributes, purpose):

    manifest.append({
        "filename": path.name,
        "relative_path": path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "records": records,
        "attributes": attributes,
        "purpose": purpose
    })

    print(
        f"{path.name:<38}"
        f"{records:>10,}"
        f"{attributes:>12}"
    )


# Export one directly named CSV file

def export_table(records, filename, purpose):

    dataframe = create_result_dataframe(
        records
    )

    destination = TABLEAU_DIR / filename

    with tempfile.TemporaryDirectory(
        dir=TABLEAU_DIR
    ) as temporary:

        from pathlib import Path

        temporary_path = (
            Path(temporary) / "spark_output"
        )

        (
            dataframe.coalesce(1)
            .write
            .mode("overwrite")
            .option("header", True)
            .csv(temporary_path.as_uri())
        )

        parts = list(
            temporary_path.glob("part-*.csv")
        )

        assert len(parts) == 1

        parts[0].replace(destination)

    register_export(
        destination,
        len(records),
        len(dataframe.columns),
        purpose
    )


try:

    # 1. Validate the main analytical dataset

    print("\n===== TABLEAU MAIN DATASET =====")

    analytical_df = load_analytical_data(spark)

    analytical_count = analytical_df.count()

    assert analytical_count == 500000
    assert len(analytical_df.columns) == 70

    print("Main Dataset:", ANALYTICAL_CSV_PATH)
    print("Records:", analytical_count)
    print("Attributes:", len(analytical_df.columns))

    print("\n===== TABLEAU DATA EXPORT =====")

    print(
        f"{'Filename':<38}"
        f"{'Records':>10}"
        f"{'Attributes':>12}"
    )

    print("-" * 60)

    register_export(
        ANALYTICAL_CSV_PATH,
        analytical_count,
        len(analytical_df.columns),
        "Main flight reliability analysis"
    )

    # 2. Load machine learning results

    tuning = load_json(
        "ml_hyperparameter_tuning_results.json"
    )

    thresholds = load_json(
        "ml_threshold_sweep_results.json"
    )

    optimized = load_json(
        "ml_threshold_optimization_results.json"
    )

    final_test = load_json(
        "ml_final_test_evaluation.json"
    )

    baseline = load_json(
        "ml_baseline_metrics.json"
    )

    interpretation = load_json(
        "ml_model_interpretation.json"
    )

    assert len(tuning) == 14
    assert len(thresholds) == 396
    assert len(optimized) == 4

    # 3. Export all model configurations

    experiment_rows = []

    for result in tuning:

        experiment_rows.append({
            "experiment_id": result["experiment_id"],
            "algorithm": result["algorithm"],
            "feature_configuration":
                result["feature_configuration"],
            "feature_dimensions":
                result["feature_dimensions"],
            "class_weighted":
                result["class_weighted"],
            "total_iterations":
                result["total_iterations"],
            "iteration_limit_reached":
                result["iteration_limit_reached"],
            **extract_metrics(result["metrics"]),
            "training_time_seconds":
                result["metrics"]["training_time_seconds"],
            "prediction_time_seconds":
                result["metrics"]["prediction_time_seconds"]
        })

    export_table(
        experiment_rows,
        "ml_experiments.csv",
        "Comparison of all 14 trained configurations"
    )

    # 4. Export threshold optimisation sweep

    export_table(
        thresholds,
        "ml_threshold_sweep.csv",
        "Precision, recall and F1 by threshold"
    )

    # 5. Export default versus optimized candidates

    candidate_rows = []

    for result in optimized:

        for stage, threshold, metrics in [
            (
                "Default",
                result["default_threshold"],
                result["default_metrics"]
            ),
            (
                "Optimized",
                result["optimal_threshold"],
                result["optimized_metrics"]
            )
        ]:

            candidate_rows.append({
                "experiment_id": result["experiment_id"],
                "algorithm": result["algorithm"],
                "stage": stage,
                "threshold": threshold,
                "class_weighted":
                    result["class_weighted"],
                **extract_metrics(metrics)
            })

    export_table(
        candidate_rows,
        "ml_candidate_comparison.csv",
        "Default versus optimized classification performance"
    )

    # 6. Export final validation and test evaluation

    evaluation_rows = [
        {
            "dataset": "Validation",
            "model": "Logistic Regression LR05",
            **extract_metrics(
                final_test["validation_metrics"]
            )
        },
        {
            "dataset": "Testing",
            "model": "Logistic Regression LR05",
            **extract_metrics(
                final_test["test_metrics"]
            )
        }
    ]

    for benchmark in baseline["benchmarks"]:

        evaluation_rows.append({
            "dataset": "Validation",
            "model": benchmark["benchmark"],
            **extract_metrics(benchmark)
        })

    for name, key in [
        ("Majority Class", "majority_class_benchmark"),
        ("Always Delayed", "always_delayed_benchmark")
    ]:

        evaluation_rows.append({
            "dataset": "Testing",
            "model": name,
            **extract_metrics(final_test[key])
        })

    export_table(
        evaluation_rows,
        "ml_final_evaluation.csv",
        "Final model and statistical benchmark evaluation"
    )

    # 7. Prepare independent test prediction CSV

    prediction_directory = (
        PROJECT_ROOT / final_test["prediction_path"]
    )

    prediction_parts = list(
        prediction_directory.glob("part-*.csv")
    )

    assert len(prediction_parts) == 1

    prediction_df = (
        spark.read
        .option("header", True)
        .csv(prediction_parts[0].as_uri())
    )

    prediction_count = prediction_df.count()

    assert prediction_count == 73149

    prediction_destination = (
        TABLEAU_DIR / "ml_test_predictions.csv"
    )

    shutil.copy2(
        prediction_parts[0],
        prediction_destination
    )

    register_export(
        prediction_destination,
        prediction_count,
        len(prediction_df.columns),
        "Flight-level independent test predictions"
    )

    # 8. Export numerical and categorical coefficients

    export_table(
        interpretation["numerical_coefficients"],
        "ml_numerical_coefficients.csv",
        "Numerical feature interpretation"
    )

    export_table(
        interpretation["categorical_coefficients"],
        "ml_categorical_coefficients.csv",
        "Categorical odds ratio comparisons"
    )

    # 9. Export subgroup prediction performance

    group_rows = []

    group_configurations = [
        ("Month", "monthly_performance", "month"),
        ("Airline", "airline_performance", "airline_code"),
        (
            "Arrival Hour",
            "arrival_hour_performance",
            "sched_arr_hour_category"
        ),
        ("Origin Airport", "origin_performance", "origin"),
        ("Destination Airport", "destination_performance", "dest")
    ]

    for group_type, result_key, category_key in group_configurations:

        for record in interpretation[result_key]:

            group_rows.append({
                "group_type": group_type,
                "group_value": str(record[category_key]),
                **{
                    key: value
                    for key, value in record.items()
                    if key != category_key
                }
            })

    export_table(
        group_rows,
        "ml_group_performance.csv",
        "Monthly, airline, hourly and airport prediction errors"
    )

    # 10. Export probability calibration

    export_table(
        interpretation["calibration_bins"],
        "ml_calibration_bins.csv",
        "Predicted versus observed delay probability"
    )

    export_table(
        [interpretation["calibration_statistics"]],
        "ml_calibration_summary.csv",
        "Brier score and calibration statistics"
    )

    # 11. Load Spark computational results

    partitioning = load_json(
        "spark_partitioning_analysis.json"
    )

    caching = load_json(
        "spark_caching_persistence_analysis.json"
    )

    scalability = load_json(
        "spark_scalability_analysis.json"
    )

    computational = load_json(
        "spark_computational_performance_summary.json"
    )

    # 12. Export computational performance summaries

    export_table(
        partitioning["performance_summary"],
        "spark_partitioning.csv",
        "Shuffle partition performance"
    )

    export_table(
        caching["performance_summary"],
        "spark_caching.csv",
        "Caching and persistence performance"
    )

    export_table(
        scalability["performance_summary"],
        "spark_scalability.csv",
        "Data volume scalability"
    )

    export_table(
        computational["optimization_summary"],
        "spark_optimization.csv",
        "Overall computational performance improvements"
    )

    # 13. Export individual benchmark executions

    benchmark_rows = []

    for result in partitioning["individual_experiments"]:

        benchmark_rows.append({
            "experiment_type": "Partitioning",
            "configuration":
                f"{result['shuffle_partitions']} partitions",
            "repetition": result["repetition"],
            "query_number": 1,
            "dataset_records": 500000,
            "execution_seconds":
                result["execution_seconds"]
        })

    for result in caching["individual_experiments"]:

        for query_number, seconds in enumerate(
            result["query_times_seconds"],
            start=1
        ):

            benchmark_rows.append({
                "experiment_type": "Caching",
                "configuration":
                    result["storage_strategy"],
                "repetition":
                    result["repetition"],
                "query_number": query_number,
                "dataset_records": 500000,
                "execution_seconds": seconds
            })

    for result in scalability["individual_experiments"]:

        benchmark_rows.append({
            "experiment_type": "Scalability",
            "configuration":
                str(result["dataset_records"]) + " records",
            "repetition": result["repetition"],
            "query_number": 1,
            "dataset_records":
                result["dataset_records"],
            "execution_seconds":
                result["execution_seconds"]
        })

    assert len(benchmark_rows) == 62

    export_table(
        benchmark_rows,
        "spark_benchmark_runs.csv",
        "All 62 measured benchmark executions"
    )

    # 14. Save export manifest

    manifest_path = (
        TABLEAU_DIR / "tableau_data_manifest.json"
    )

    with open(
        manifest_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            manifest,
            file,
            indent=4
        )

    print("\n===== TABLEAU DATA SOURCES =====")

    print(
        "Total CSV Data Sources:",
        len(manifest)
    )

    print("Main Dataset:", ANALYTICAL_CSV_PATH)

    print("Supporting Datasets:", TABLEAU_DIR)

    print("Data Manifest:", manifest_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
