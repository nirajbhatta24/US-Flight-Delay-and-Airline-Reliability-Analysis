
import json

from pyspark.ml.classification import DecisionTreeClassifier

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_training import (
    prepare_development_data,
    train_and_evaluate
)

spark = create_spark(
    "US Flight Analysis - Decision Tree Classifier"
)

try:

    # 1. Load prepared development datasets

    train_prepared, validation_prepared = (
        prepare_development_data(spark)
    )

    # 2. Decision Tree configuration

    parameters = {
        "maxDepth": 8,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "impurity": "gini",
        "seed": 42,
        "maxMemoryInMB": 128
    }

    classifier = DecisionTreeClassifier(
        featuresCol="features",
        labelCol="label",
        **parameters
    )

    print("\n===== DECISION TREE CONFIGURATION =====")

    print("Model Role: Comparison Model 1")
    print("Training Records: 342562")
    print("Validation Records: 73925")

    for parameter, value in parameters.items():
        print(f"{parameter}: {value}")

    # 3. Train and evaluate Decision Tree

    model, metrics = train_and_evaluate(
        classifier,
        train_prepared,
        validation_prepared
    )

    # 4. Model training information

    print("\n===== DECISION TREE TRAINING =====")

    print("Model Features:", model.numFeatures)
    print("Number of Classes:", model.numClasses)
    print("Actual Tree Depth:", model.depth)
    print("Total Tree Nodes:", model.numNodes)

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

    print("\n===== DECISION TREE EVALUATION =====")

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

    # 7. Load Logistic Regression results

    logistic_path = (
        PROJECT_ROOT /
        "results" /
        "ml_logistic_regression_metrics.json"
    )

    with open(
        logistic_path,
        "r",
        encoding="utf-8"
    ) as file:
        logistic_results = json.load(file)

    logistic_metrics = logistic_results["metrics"]

    # 8. Compare with the base model

    print("\n===== BASE MODEL COMPARISON =====")

    comparison_rows = [
        (
            name,
            round(logistic_metrics[name], 6),
            round(metrics[name], 6),
            round(
                metrics[name] - logistic_metrics[name],
                6
            )
        )
        for name in metric_names
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "metric",
            "logistic_regression",
            "decision_tree",
            "difference"
        ]
    ).show(truncate=False)

    # 9. Decision Tree feature importance

    print("\n===== TOP DECISION TREE FEATURE IMPORTANCE =====")

    feature_metadata = (
        train_prepared.schema["features"]
        .metadata
        .get("ml_attr", {})
        .get("attrs", {})
    )

    feature_names = {}

    for attributes in feature_metadata.values():
        for attribute in attributes:
            feature_names[attribute["idx"]] = (
                attribute.get(
                    "name",
                    f"feature_{attribute['idx']}"
                )
            )

    numerical_names = [
        "distance",
        "sched_elapsed_time",
        "dep_time_sin",
        "dep_time_cos",
        "month_sin",
        "month_cos"
    ]

    for index, name in enumerate(
        numerical_names,
        start=754
    ):
        feature_names[index] = name

    importance_values = (
        model.featureImportances.toArray()
    )

    importance_rows = [
        (
            index,
            feature_names.get(
                index,
                f"feature_{index}"
            ),
            float(importance)
        )
        for index, importance in enumerate(
            importance_values
        )
        if importance > 0
    ]

    if importance_rows:

        importance_df = spark.createDataFrame(
            importance_rows,
            [
                "feature_index",
                "feature_name",
                "importance"
            ]
        )

        importance_df.orderBy(
            "importance",
            ascending=False
        ).show(10, truncate=False)

    else:
        print("No nonzero feature importance values.")

    # 10. Save fitted Decision Tree model

    model_path = (
        PROJECT_ROOT /
        "models" /
        "decision_tree_classifier"
    )

    model_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    model.write().overwrite().save(
        model_path.as_uri()
    )

    # 11. Save evaluation results

    results_path = (
        PROJECT_ROOT /
        "results" /
        "ml_decision_tree_metrics.json"
    )

    results = {
        "model": "Decision Tree",
        "model_role": "Comparison Model 1",
        "evaluation_dataset": "Validation",
        "training_records": 342562,
        "validation_records": 73925,
        "feature_dimensions": model.numFeatures,
        "parameters": parameters,
        "tree_depth": model.depth,
        "total_nodes": model.numNodes,
        "metrics": metrics,
        "feature_importance": [
            {
                "feature_index": index,
                "feature_name": name,
                "importance": importance
            }
            for index, name, importance
            in importance_rows
        ]
    }

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    # 12. Save tree structure

    tree_path = (
        PROJECT_ROOT /
        "results" /
        "ml_decision_tree_structure.txt"
    )

    with open(
        tree_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(model.toDebugString)

    print("\n===== SAVED DECISION TREE MODEL =====")

    print("Model Path:", model_path)
    print("Results Path:", results_path)
    print("Tree Structure:", tree_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
