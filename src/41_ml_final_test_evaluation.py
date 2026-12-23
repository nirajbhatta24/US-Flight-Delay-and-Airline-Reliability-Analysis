
import json

from pyspark.ml import PipelineModel
from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_features import register_ml_view
from flight_ml_split import split_ml_data

from flight_ml_evaluation import (
    evaluate_binary_predictions
)

spark = create_spark(
    "US Flight Analysis - Independent Test Evaluation"
)

MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"

try:

    # 1. Load final model configuration

    configuration_path = (
        MODELS_DIR / "final_model_config.json"
    )

    with open(
        configuration_path,
        "r",
        encoding="utf-8"
    ) as file:

        configuration = json.load(file)

    threshold = configuration["optimal_threshold"]

    validation_metrics = configuration[
        "validation_metrics"
    ]

    pipeline_path = (
        PROJECT_ROOT /
        configuration["final_pipeline_path"]
    )

    final_pipeline = PipelineModel.load(
        pipeline_path.as_uri()
    )

    assert configuration["experiment_id"] == "LR05"
    assert len(final_pipeline.stages) == 6

    # 2. Load independent test dataset

    ml_df = register_ml_view(spark)

    (
        _,
        _,
        test_df,
        train_end,
        validation_end
    ) = split_ml_data(ml_df)

    assert (
        train_end.isoformat()
        == configuration["training_end_date"]
    )

    assert (
        validation_end.isoformat()
        == configuration["validation_end_date"]
    )

    test_df = test_df.cache()

    test_statistics = test_df.agg(
        F.count("*").alias("total_records"),
        F.min("flight_date").alias("start_date"),
        F.max("flight_date").alias("end_date")
    ).first()

    test_count = test_statistics["total_records"]

    assert test_count == configuration[
        "reserved_test_records"
    ]

    assert (
        test_statistics["start_date"]
        > validation_end
    )

    print("\n===== INDEPENDENT TEST CONFIGURATION =====")

    print("Algorithm:", configuration["algorithm"])
    print("Experiment:", configuration["experiment_id"])
    print("Classification Threshold:", threshold)
    print("Testing Records:", test_count)
    print("Start Date:", test_statistics["start_date"])
    print("End Date:", test_statistics["end_date"])

    # 3. Test class distribution

    print("\n===== TEST CLASS DISTRIBUTION =====")

    (
        test_df.groupBy("label")
        .count()
        .withColumnRenamed("count", "flight_count")
        .withColumn(
            "flight_class",
            F.when(
                F.col("label") == 1.0,
                "Delayed"
            ).otherwise("Non-Delayed")
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("flight_count")
                * 100.0 / test_count,
                4
            )
        )
        .select(
            "label",
            "flight_class",
            "flight_count",
            "percentage"
        )
        .orderBy("label")
        .show(truncate=False)
    )

    # 4. Generate independent test predictions

    predictions = (
        final_pipeline.transform(test_df)
        .select(
            *ml_df.columns,
            F.col("prediction").alias(
                "native_prediction"
            ),
            vector_to_array(
                F.col("probability")
            )[1].alias("score")
        )
        .withColumn(
            "prediction",
            F.when(
                F.col("score") >= threshold,
                1.0
            ).otherwise(0.0)
        )
        .withColumn(
            "prediction_outcome",
            F.when(
                (F.col("label") == 1.0) &
                (F.col("prediction") == 1.0),
                "True Positive"
            ).when(
                (F.col("label") == 0.0) &
                (F.col("prediction") == 0.0),
                "True Negative"
            ).when(
                (F.col("label") == 0.0) &
                (F.col("prediction") == 1.0),
                "False Positive"
            ).otherwise("False Negative")
        )
        .cache()
    )

    assert predictions.count() == test_count

    assert predictions.filter(
        F.col("score").isNull()
        | F.isnan("score")
        | (F.col("score") < 0.0)
        | (F.col("score") > 1.0)
    ).count() == 0

    # 5. Calculate test evaluation metrics

    test_metrics = evaluate_binary_predictions(
        predictions
    )

    tn = test_metrics["tn"]
    fp = test_metrics["fp"]
    fn = test_metrics["fn"]
    tp = test_metrics["tp"]

    assert tn + fp + fn + tp == test_count

    # 6. Independent test confusion matrix

    print("\n===== INDEPENDENT TEST CONFUSION MATRIX =====")

    confusion_rows = [
        ("Actual Non-Delayed", tn, fp),
        ("Actual Delayed", fn, tp)
    ]

    spark.createDataFrame(
        confusion_rows,
        [
            "actual_class",
            "predicted_non_delayed",
            "predicted_delayed"
        ]
    ).show(truncate=False)

    # 7. Independent test performance

    print("\n===== INDEPENDENT TEST PERFORMANCE =====")

    metric_names = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc"
    ]

    spark.createDataFrame(
        [
            (metric, round(test_metrics[metric], 6))
            for metric in metric_names
        ],
        ["metric", "value"]
    ).show(truncate=False)

    # 8. Compare validation and test performance

    print("\n===== VALIDATION VS TEST PERFORMANCE =====")

    performance_changes = {
        metric: (
            test_metrics[metric]
            - validation_metrics[metric]
        )
        for metric in metric_names
    }

    comparison_rows = [
        (
            metric,
            round(validation_metrics[metric], 6),
            round(test_metrics[metric], 6),
            round(performance_changes[metric], 6)
        )
        for metric in metric_names
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "metric",
            "validation",
            "testing",
            "test_minus_validation"
        ]
    ).show(truncate=False)

    # 9. Load training-derived benchmark information

    with open(
        RESULTS_DIR / "ml_baseline_metrics.json",
        "r",
        encoding="utf-8"
    ) as file:

        baseline_configuration = json.load(file)

    training_prevalence = baseline_configuration[
        "training_delay_prevalence"
    ]

    # 10. Evaluate statistical benchmarks on test data

    test_labels = predictions.select("label")

    majority_predictions = (
        test_labels
        .withColumn("prediction", F.lit(0.0))
        .withColumn(
            "score",
            F.lit(training_prevalence)
        )
    )

    always_delayed_predictions = (
        test_labels
        .withColumn("prediction", F.lit(1.0))
        .withColumn(
            "score",
            F.lit(training_prevalence)
        )
    )

    majority_metrics = evaluate_binary_predictions(
        majority_predictions
    )

    always_delayed_metrics = evaluate_binary_predictions(
        always_delayed_predictions
    )

    print("\n===== TEST BENCHMARK COMPARISON =====")

    benchmark_rows = [
        (
            metric,
            round(majority_metrics[metric], 6),
            round(always_delayed_metrics[metric], 6),
            round(test_metrics[metric], 6)
        )
        for metric in metric_names
    ]

    spark.createDataFrame(
        benchmark_rows,
        [
            "metric",
            "majority_class",
            "always_delayed",
            "final_model_LR05"
        ]
    ).show(truncate=False)

    # 11. PR-AUC benchmark improvement

    test_prevalence = (tp + fn) / test_count

    pr_improvement = (
        test_metrics["pr_auc"]
        - majority_metrics["pr_auc"]
    )

    relative_pr_improvement = (
        pr_improvement
        / majority_metrics["pr_auc"]
        * 100.0
    )

    print("\n===== TEST PR-AUC IMPROVEMENT =====")

    print(
        "Test Delay Prevalence:",
        round(test_prevalence, 6)
    )

    print(
        "No-Skill PR Reference:",
        round(majority_metrics["pr_auc"], 6)
    )

    print(
        "Model PR-AUC:",
        round(test_metrics["pr_auc"], 6)
    )

    print(
        "Absolute Improvement:",
        round(pr_improvement, 6)
    )

    print(
        "Relative Improvement (%):",
        round(relative_pr_improvement, 4)
    )

    # 12. Operational performance

    print("\n===== TEST OPERATIONAL PERFORMANCE =====")

    total_alerts = tp + fp

    false_alert_percentage = (
        fp * 100.0 / total_alerts
        if total_alerts else 0.0
    )

    operational_metrics = {
        "total_delay_alerts": total_alerts,
        "correct_delay_alerts": tp,
        "false_delay_alerts": fp,
        "missed_delays": fn,
        "correct_non_delays": tn,
        "delay_detection_percentage": (
            test_metrics["recall"] * 100.0
        ),
        "false_alert_percentage": (
            false_alert_percentage
        )
    }

    for metric, value in operational_metrics.items():

        print(
            f"{metric}: "
            f"{round(value, 4) if isinstance(value, float) else value}"
        )

    # 13. Verify fixed threshold behaviour

    native_mismatches = predictions.filter(
        F.col("native_prediction")
        != F.col("prediction")
    ).count()

    print("\n===== TEST THRESHOLD VERIFICATION =====")

    print("Fixed Threshold:", threshold)

    print(
        "Native Prediction Mismatches:",
        native_mismatches
    )

    # 14. Save independent test predictions

    prediction_path = (
        RESULTS_DIR / "ml_test_predictions_csv"
    )

    (
        predictions
        .drop("native_prediction")
        .coalesce(1)
        .write
        .mode("overwrite")
        .option("header", True)
        .csv(prediction_path.as_uri())
    )

    # 15. Save final test evaluation

    output = {
        "algorithm": configuration["algorithm"],
        "experiment_id": configuration["experiment_id"],
        "evaluation_dataset": "Testing",
        "test_records": test_count,

        "test_start_date": (
            test_statistics["start_date"].isoformat()
        ),

        "test_end_date": (
            test_statistics["end_date"].isoformat()
        ),

        "classification_threshold": threshold,
        "decision_rule": "score >= threshold",

        "test_delay_prevalence": test_prevalence,

        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "performance_changes": performance_changes,

        "majority_class_benchmark": majority_metrics,
        "always_delayed_benchmark": always_delayed_metrics,

        "absolute_pr_improvement": pr_improvement,

        "relative_pr_improvement_percentage": (
            relative_pr_improvement
        ),

        "operational_metrics": operational_metrics,

        "native_prediction_mismatches": (
            native_mismatches
        ),

        "prediction_path": prediction_path.relative_to(
            PROJECT_ROOT
        ).as_posix()
    }

    results_path = (
        RESULTS_DIR / "ml_final_test_evaluation.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED INDEPENDENT TEST RESULTS =====")

    print("Evaluation Results:", results_path)
    print("Test Predictions:", prediction_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
