
import json

from pyspark.ml.classification import LogisticRegression

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_training import (
    prepare_development_data,
    train_and_evaluate
)

spark = create_spark(
    "US Flight Analysis - LR Convergence Investigation"
)

RESULTS_DIR = PROJECT_ROOT / "results"

try:

    # 1. Load existing tuning results

    results_path = (
        RESULTS_DIR /
        "ml_hyperparameter_tuning_results.json"
    )

    with open(
        results_path,
        "r",
        encoding="utf-8"
    ) as file:

        tuning_results = json.load(file)

    original = next(
        result
        for result in tuning_results
        if result["experiment_id"] == "LR01"
    )

    # 2. Load prepared development datasets

    train_prepared, validation_prepared = (
        prepare_development_data(spark)
    )

    # 3. Preserve original parameters

    parameters = {
        **original["parameters"],
        "maxIter": 2000
    }

    print("\n===== CONVERGENCE EXPERIMENT CONFIGURATION =====")

    print("Experiment: LR05")
    print("Reference Experiment: LR01")

    for parameter, value in parameters.items():
        print(f"{parameter}: {value}")

    classifier = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        **parameters
    )

    # 4. Train and evaluate the model

    model, metrics = train_and_evaluate(
        classifier,
        train_prepared,
        validation_prepared
    )

    summary = model.summary

    total_iterations = summary.totalIterations

    objective_history = [
        float(value)
        for value in summary.objectiveHistory
    ]

    iteration_limit_reached = (
        total_iterations >= parameters["maxIter"]
    )

    # 5. Optimisation diagnostics

    print("\n===== LOGISTIC REGRESSION CONVERGENCE =====")

    print("Total Iterations:", total_iterations)

    print(
        "Maximum Iterations:",
        parameters["maxIter"]
    )

    print(
        "Iteration Limit Reached:",
        iteration_limit_reached
    )

    print(
        "Initial Objective:",
        round(objective_history[0], 8)
    )

    print(
        "Final Objective:",
        round(objective_history[-1], 8)
    )

    print(
        "Training Time (seconds):",
        round(metrics["training_time_seconds"], 4)
    )

    # 6. Compare LR01 and LR05

    print("\n===== CONTROLLED ITERATION EXPERIMENT =====")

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

    comparison_rows = [
        (
            metric,
            round(original["metrics"][metric], 6),
            round(metrics[metric], 6),
            round(
                metrics[metric]
                - original["metrics"][metric],
                6
            )
        )
        for metric in metric_names
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "metric",
            "LR01",
            "LR05",
            "difference"
        ]
    ).show(truncate=False)

    # 7. Save the new model separately

    model_path = (
        PROJECT_ROOT /
        "models" /
        "tuned_models" /
        "LR05"
    )

    model.write().overwrite().save(
        model_path.as_uri()
    )

    # 8. Record the additional experiment

    new_result = {
        "experiment_id": "LR05",
        "algorithm": "Logistic Regression",
        "feature_configuration": "Full",
        "feature_dimensions": model.numFeatures,
        "class_weighted": False,
        "parameters": parameters,
        "total_iterations": total_iterations,
        "iteration_limit_reached": iteration_limit_reached,
        "objective_history": objective_history,
        "model_path": model_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "preprocessing_path": original[
            "preprocessing_path"
        ],
        "metrics": metrics
    }

    # Avoid duplicate LR05 results when rerunning

    tuning_results = [
        result
        for result in tuning_results
        if result["experiment_id"] != "LR05"
    ]

    tuning_results.append(new_result)

    assert len(tuning_results) == 14

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            tuning_results,
            file,
            indent=4
        )

    # 9. Updated eligible candidate ranking

    print("\n===== UPDATED ELIGIBLE MODEL RANKING =====")

    eligible_results = [
        result
        for result in tuning_results
        if not result["iteration_limit_reached"]
    ]

    ranking_rows = [
        (
            result["experiment_id"],
            result["algorithm"],
            round(result["metrics"]["pr_auc"], 6),
            round(result["metrics"]["roc_auc"], 6),
            round(result["metrics"]["f1_score"], 6)
        )
        for result in eligible_results
    ]

    spark.createDataFrame(
        ranking_rows,
        [
            "experiment_id",
            "algorithm",
            "pr_auc",
            "roc_auc",
            "f1_score"
        ]
    ).orderBy(
        "pr_auc",
        ascending=False
    ).show(14, truncate=False)

    print("\n===== SAVED CONVERGENCE EXPERIMENT =====")

    print("Model Path:", model_path)
    print("Updated Results:", results_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
