
import json

from pyspark.ml.classification import LogisticRegression
from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_training import (
    prepare_development_data,
    train_and_evaluate
)

spark = create_spark(
    "US Flight Analysis - Logistic Regression"
)

try:
    # 1. Load prepared development datasets

    train_prepared, validation_prepared = (
        prepare_development_data(spark)
    )

    # 2. Logistic Regression configuration

    parameters = {
        "family": "binomial",
        "maxIter": 300,
        "regParam": 0.001,
        "elasticNetParam": 0.0,
        "threshold": 0.5,
        "tol": 1e-6,
        "standardization": False
    }

    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        **parameters
    )

    print("\n===== LOGISTIC REGRESSION CONFIGURATION =====")

    print("Model Role: Base Model")
    print("Training Records: 342562")
    print("Validation Records: 73925")

    for parameter, value in parameters.items():
        print(f"{parameter}: {value}")

    # 3. Train and evaluate Logistic Regression

    model, metrics = train_and_evaluate(
        classifier,
        train_prepared,
        validation_prepared
    )

    # 4. Model training information

    print("\n===== LOGISTIC REGRESSION TRAINING =====")

    summary = model.summary

    objective_history = [
        float(value)
        for value in summary.objectiveHistory
    ]

    total_iterations = summary.totalIterations

    print("Model Features:", model.numFeatures)
    print("Total Iterations:", total_iterations)
    print("Maximum Iterations:", parameters["maxIter"])

    print(
        "Initial Objective:",
        round(objective_history[0], 8)
    )

    print(
        "Final Objective:",
        round(objective_history[-1], 8)
    )

    print(
        "Iteration Limit Reached:",
        total_iterations >= parameters["maxIter"]
    )

    print(
        "Training Time (seconds):",
        round(metrics["training_time_seconds"], 4)
    )

    print(
        "Prediction Time (seconds):",
        round(metrics["prediction_time_seconds"], 4)
    )

    # 5. Validation confusion matrix

    print("\n===== VALIDATION CONFUSION MATRIX =====")

    confusion_rows = [
        (
            "Actual Non-Delayed",
            metrics["tn"],
            metrics["fp"]
        ),
        (
            "Actual Delayed",
            metrics["fn"],
            metrics["tp"]
        )
    ]

    spark.createDataFrame(
        confusion_rows,
        [
            "actual_class",
            "predicted_non_delayed",
            "predicted_delayed"
        ]
    ).show(truncate=False)

    # 6. Validation performance metrics

    print("\n===== LOGISTIC REGRESSION EVALUATION =====")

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

    metric_rows = [
        (name, round(metrics[name], 6))
        for name in metric_names
    ]

    spark.createDataFrame(
        metric_rows,
        ["metric", "value"]
    ).show(truncate=False)

    # 7. Compare with statistical benchmarks

    print("\n===== COMPARISON WITH BENCHMARKS =====")

    benchmark_path = (
        PROJECT_ROOT /
        "results" /
        "ml_baseline_metrics.json"
    )

    with open(
        benchmark_path,
        "r",
        encoding="utf-8"
    ) as file:

        baseline_results = json.load(file)

    benchmarks = {
        item["benchmark"]: item
        for item in baseline_results["benchmarks"]
    }

    majority = benchmarks["Majority Class"]
    always_delayed = benchmarks["Always Delayed"]

    comparison_rows = [
        (
            name,
            round(majority[name], 6),
            round(always_delayed[name], 6),
            round(metrics[name], 6)
        )
        for name in metric_names
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "metric",
            "majority_class",
            "always_delayed",
            "logistic_regression"
        ]
    ).show(truncate=False)

    # 8. Save fitted Logistic Regression model

    model_path = (
        PROJECT_ROOT /
        "models" /
        "logistic_regression_base"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.write().overwrite().save(
        model_path.as_uri()
    )

    # 9. Save evaluation results

    results_path = (
        PROJECT_ROOT /
        "results" /
        "ml_logistic_regression_metrics.json"
    )

    results_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results = {
        "model": "Logistic Regression",
        "model_role": "Base Model",
        "evaluation_dataset": "Validation",
        "training_records": 342562,
        "validation_records": 73925,
        "feature_dimensions": model.numFeatures,
        "parameters": parameters,
        "total_iterations": total_iterations,
        "objective_history": objective_history,
        "iteration_limit_reached": (
            total_iterations >= parameters["maxIter"]
        ),
        "metrics": metrics
    }

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)

    print("\n===== SAVED LOGISTIC REGRESSION MODEL =====")

    print("Model Path:", model_path)
    print("Results Path:", results_path)

finally:
    spark.catalog.clearCache()
    spark.stop()
