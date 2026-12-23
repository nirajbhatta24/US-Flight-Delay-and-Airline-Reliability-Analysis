
import json
import math

from pyspark.ml import PipelineModel
from pyspark.sql import functions as F
from pyspark.sql.types import (
    StructType,
    StructField,
    DoubleType,
    StringType
)

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_features import (
    register_ml_view,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

from flight_ml_evaluation import (
    evaluate_binary_predictions
)

spark = create_spark(
    "US Flight Analysis - Model Interpretation"
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

MIN_GROUP_RECORDS = 500


def load_json(path):

    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def collect_records(dataframe):

    return [
        row.asDict()
        for row in dataframe.collect()
    ]


def group_performance(dataset, group_column):

    grouped = dataset.groupBy(group_column).agg(

        F.count("*").alias("total_flights"),

        F.sum(
            F.when(
                F.col("prediction_outcome") == "True Positive",
                1
            ).otherwise(0)
        ).alias("tp"),

        F.sum(
            F.when(
                F.col("prediction_outcome") == "True Negative",
                1
            ).otherwise(0)
        ).alias("tn"),

        F.sum(
            F.when(
                F.col("prediction_outcome") == "False Positive",
                1
            ).otherwise(0)
        ).alias("fp"),

        F.sum(
            F.when(
                F.col("prediction_outcome") == "False Negative",
                1
            ).otherwise(0)
        ).alias("fn"),

        F.avg("score").alias("mean_delay_score")
    )

    return (
        grouped
        .withColumn(
            "actual_delays",
            F.col("tp") + F.col("fn")
        )
        .withColumn(
            "actual_delay_rate",
            F.round(
                F.col("actual_delays")
                / F.col("total_flights"), 6
            )
        )
        .withColumn(
            "accuracy",
            F.round(
                (F.col("tp") + F.col("tn"))
                / F.col("total_flights"), 6
            )
        )
        .withColumn(
            "precision",
            F.when(
                F.col("tp") + F.col("fp") > 0,
                F.round(
                    F.col("tp")
                    / (F.col("tp") + F.col("fp")), 6
                )
            )
        )
        .withColumn(
            "recall",
            F.when(
                F.col("tp") + F.col("fn") > 0,
                F.round(
                    F.col("tp")
                    / (F.col("tp") + F.col("fn")), 6
                )
            )
        )
        .withColumn(
            "f1_score",
            F.when(
                2 * F.col("tp")
                + F.col("fp")
                + F.col("fn") > 0,
                F.round(
                    2.0 * F.col("tp")
                    / (
                        2 * F.col("tp")
                        + F.col("fp")
                        + F.col("fn")
                    ), 6
                )
            )
        )
        .withColumn(
            "false_alert_rate",
            F.when(
                F.col("tp") + F.col("fp") > 0,
                F.round(
                    F.col("fp")
                    / (F.col("tp") + F.col("fp")), 6
                )
            )
        )
        .withColumn(
            "mean_delay_score",
            F.round("mean_delay_score", 6)
        )
    )


try:

    # 1. Load final model and evaluation results

    configuration = load_json(
        MODELS_DIR / "final_model_config.json"
    )

    test_results = load_json(
        RESULTS_DIR / "ml_final_test_evaluation.json"
    )

    baseline = load_json(
        RESULTS_DIR / "ml_baseline_metrics.json"
    )

    final_pipeline = PipelineModel.load(
        (
            PROJECT_ROOT
            / configuration["final_pipeline_path"]
        ).as_uri()
    )

    classifier = final_pipeline.stages[-1]
    indexer = final_pipeline.stages[0]
    encoder = final_pipeline.stages[1]

    coefficients = classifier.coefficients.toArray()

    category_sizes = encoder.categorySizes
    labels_array = indexer.labelsArray

    threshold = configuration["optimal_threshold"]

    # 2. Load saved independent test predictions

    ml_schema = register_ml_view(spark).schema

    prediction_schema = StructType(
        list(ml_schema.fields) + [
            StructField("score", DoubleType(), True),
            StructField("prediction", DoubleType(), True),
            StructField(
                "prediction_outcome",
                StringType(),
                True
            )
        ]
    )

    predictions = (
        spark.read
        .schema(prediction_schema)
        .option("header", True)
        .option("enforceSchema", False)
        .option("mode", "FAILFAST")
        .csv(
            (
                PROJECT_ROOT
                / test_results["prediction_path"]
            ).as_uri()
        )
        .cache()
    )

    test_count = predictions.count()

    assert test_count == 73149
    assert len(coefficients) == 760
    assert sum(category_sizes) == 754

    # Verify saved predictions against test results

    actual_metrics = evaluate_binary_predictions(
        predictions
    )

    for metric in ["tn", "fp", "fn", "tp"]:

        assert (
            actual_metrics[metric]
            == test_results["test_metrics"][metric]
        )

    # 3. Model interpretation overview

    print("\n===== MODEL INTERPRETATION OVERVIEW =====")

    print("Algorithm:", configuration["algorithm"])
    print("Experiment:", configuration["experiment_id"])
    print("Testing Records:", test_count)
    print("Feature Dimensions:", len(coefficients))
    print("Classification Threshold:", threshold)

    print(
        "Model Intercept:",
        round(float(classifier.intercept), 6)
    )

    # 4. Numerical feature coefficients

    print("\n===== NUMERICAL FEATURE INTERPRETATION =====")

    numerical_start = sum(category_sizes)

    numerical_rows = []

    for index, feature in enumerate(
        NUMERICAL_FEATURES,
        start=numerical_start
    ):

        coefficient = float(coefficients[index])
        odds_ratio = math.exp(coefficient)

        numerical_rows.append(
            (
                feature,
                round(coefficient, 6),
                round(odds_ratio, 6),
                (
                    "Higher Estimated Delay Odds"
                    if coefficient > 0
                    else "Lower Estimated Delay Odds"
                    if coefficient < 0
                    else "No Estimated Change"
                )
            )
        )

    numerical_df = spark.createDataFrame(
        numerical_rows,
        [
            "feature",
            "coefficient",
            "odds_ratio_per_standard_deviation",
            "interpretation"
        ]
    )

    numerical_df.orderBy(
        F.abs(F.col("coefficient")).desc()
    ).show(truncate=False)

    # 5. Categorical coefficient interpretation

    categorical_rows = []

    offset = 0

    for feature, labels, size in zip(
        CATEGORICAL_FEATURES,
        labels_array,
        category_sizes
    ):

        reference_category = labels[0]

        reference_coefficient = float(
            coefficients[offset]
        )

        for index, category in enumerate(labels):

            coefficient = float(
                coefficients[offset + index]
            )

            contrast = (
                coefficient - reference_coefficient
            )

            categorical_rows.append(
                (
                    feature,
                    category,
                    reference_category,
                    round(coefficient, 6),
                    round(contrast, 6),
                    round(math.exp(contrast), 6)
                )
            )

        offset += size

    categorical_df = spark.createDataFrame(
        categorical_rows,
        [
            "feature",
            "category",
            "reference_category",
            "coefficient",
            "coefficient_difference",
            "relative_odds_ratio"
        ]
    )

    print("\n===== AIRLINE COEFFICIENT COMPARISON =====")

    categorical_df.filter(
        F.col("feature") == "airline_code"
    ).orderBy(
        "relative_odds_ratio",
        ascending=False
    ).show(14, truncate=False)

    print("\n===== WEEKDAY COEFFICIENT COMPARISON =====")

    categorical_df.filter(
        F.col("feature") == "weekday_name"
    ).orderBy(
        "relative_odds_ratio",
        ascending=False
    ).show(7, truncate=False)

    # 6. Monthly prediction performance

    print("\n===== MONTHLY TEST PERFORMANCE =====")

    monthly_predictions = predictions.withColumn(
        "month",
        F.date_format("flight_date", "yyyy-MM")
    )

    monthly_performance = group_performance(
        monthly_predictions,
        "month"
    )

    monthly_performance.orderBy("month").show(
        truncate=False
    )

    # 7. Airline prediction performance

    print("\n===== AIRLINE TEST PERFORMANCE =====")

    airline_performance = group_performance(
        predictions,
        "airline_code"
    )

    airline_performance.filter(
        F.col("total_flights") >= MIN_GROUP_RECORDS
    ).orderBy(
        "recall",
        ascending=False
    ).show(14, truncate=False)

    # 8. Scheduled arrival hour performance

    print("\n===== ARRIVAL HOUR TEST PERFORMANCE =====")

    hourly_performance = group_performance(
        predictions,
        "sched_arr_hour_category"
    )

    hourly_performance.filter(
        F.col("total_flights") >= MIN_GROUP_RECORDS
    ).orderBy(
        F.col("sched_arr_hour_category").cast("int")
    ).show(24, truncate=False)

    # 9. Airport-level error analysis

    origin_performance = group_performance(
        predictions,
        "origin"
    )

    destination_performance = group_performance(
        predictions,
        "dest"
    )

    print("\n===== TOP ORIGIN AIRPORTS BY MISSED DELAYS =====")

    origin_performance.filter(
        F.col("total_flights") >= MIN_GROUP_RECORDS
    ).orderBy(
        "fn",
        ascending=False
    ).show(10, truncate=False)

    print("\n===== TOP DESTINATIONS BY FALSE ALERTS =====")

    destination_performance.filter(
        F.col("total_flights") >= MIN_GROUP_RECORDS
    ).orderBy(
        "fp",
        ascending=False
    ).show(10, truncate=False)

    # 10. Probability calibration

    print("\n===== PROBABILITY CALIBRATION =====")

    calibration_df = (
        predictions
        .withColumn(
            "score_bin",
            F.least(
                F.lit(9),
                F.floor(F.col("score") * 10)
            ).cast("int")
        )
        .groupBy("score_bin")
        .agg(
            F.count("*").alias("flight_count"),
            F.avg("score").alias("mean_predicted_score"),
            F.avg("label").alias("observed_delay_rate")
        )
        .withColumn(
            "lower_bound",
            F.round(F.col("score_bin") / 10.0, 2)
        )
        .withColumn(
            "upper_bound",
            F.round(
                (F.col("score_bin") + 1) / 10.0, 2
            )
        )
        .withColumn(
            "calibration_gap",
            F.round(
                F.col("mean_predicted_score")
                - F.col("observed_delay_rate"), 6
            )
        )
    )

    calibration_df.orderBy("score_bin").show(
        10, truncate=False
    )

    # 11. Brier score evaluation

    print("\n===== BRIER SCORE EVALUATION =====")

    training_prevalence = baseline[
        "training_delay_prevalence"
    ]

    calibration_statistics = predictions.agg(

        F.avg(
            F.pow(
                F.col("score") - F.col("label"), 2
            )
        ).alias("model_brier_score"),

        F.avg(
            F.pow(
                F.lit(training_prevalence)
                - F.col("label"), 2
            )
        ).alias("benchmark_brier_score"),

        F.avg("score").alias("mean_predicted_score"),

        F.avg("label").alias("observed_delay_rate")

    ).first().asDict()

    for metric, value in calibration_statistics.items():
        print(f"{metric}: {value:.6f}")

    brier_skill_score = (
        1.0
        - calibration_statistics["model_brier_score"]
        / calibration_statistics["benchmark_brier_score"]
    )

    print(
        "Brier Skill Score:",
        round(brier_skill_score, 6)
    )

    calibration_statistics["brier_skill_score"] = (
        brier_skill_score
    )

    # 12. Data quality sensitivity analysis

    print("\n===== DATA QUALITY SENSITIVITY ANALYSIS =====")

    flagged_count = predictions.filter(
        F.col("arrival_arithmetic_mismatch_flag") == 1
    ).count()

    print("Flagged Test Records:", flagged_count)

    unflagged_predictions = predictions.filter(
        F.col("arrival_arithmetic_mismatch_flag") == 0
    )

    if flagged_count > 0:

        sensitivity_metrics = evaluate_binary_predictions(
            unflagged_predictions
        )

    else:

        sensitivity_metrics = actual_metrics.copy()

    sensitivity_rows = [
        (
            metric,
            round(actual_metrics[metric], 6),
            round(sensitivity_metrics[metric], 6)
        )
        for metric in [
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc"
        ]
    ]

    spark.createDataFrame(
        sensitivity_rows,
        [
            "metric",
            "all_test_records",
            "unflagged_records"
        ]
    ).show(truncate=False)

    # 13. Save interpretation results

    interpretation_results = {
        "algorithm": configuration["algorithm"],
        "experiment_id": configuration["experiment_id"],
        "evaluation_dataset": "Testing",
        "test_records": test_count,
        "classification_threshold": threshold,
        "minimum_group_records": MIN_GROUP_RECORDS,
        "intercept": float(classifier.intercept),

        "numerical_coefficients": collect_records(
            numerical_df
        ),

        "categorical_coefficients": collect_records(
            categorical_df
        ),

        "monthly_performance": collect_records(
            monthly_performance
        ),

        "airline_performance": collect_records(
            airline_performance
        ),

        "arrival_hour_performance": collect_records(
            hourly_performance
        ),

        "origin_performance": collect_records(
            origin_performance
        ),

        "destination_performance": collect_records(
            destination_performance
        ),

        "calibration_bins": collect_records(
            calibration_df
        ),

        "calibration_statistics": calibration_statistics,

        "flagged_test_records": flagged_count,

        "sensitivity_metrics": sensitivity_metrics
    }

    output_path = (
        RESULTS_DIR / "ml_model_interpretation.json"
    )

    with open(
        output_path, "w", encoding="utf-8"
    ) as file:

        json.dump(
            interpretation_results,
            file,
            indent=4
        )

    print("\n===== SAVED MODEL INTERPRETATION =====")

    print("Results Path:", output_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
