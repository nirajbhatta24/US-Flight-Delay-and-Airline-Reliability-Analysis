
import json

from pyspark.ml.classification import RandomForestClassifier

from flight_common import create_spark, PROJECT_ROOT
from flight_ml_features import NUMERICAL_FEATURES

from flight_ml_training import (
    prepare_development_data,
    train_and_evaluate
)

spark = create_spark(
    "US Flight Analysis - Random Forest Classifier"
)

try:

    # 1. Load prepared development datasets

    train_prepared, validation_prepared = (
        prepare_development_data(spark)
    )

    # 2. Random Forest configuration

    parameters = {
        "numTrees": 50,
        "maxDepth": 8,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "impurity": "gini",
        "featureSubsetStrategy": "sqrt",
        "subsamplingRate": 1.0,
        "bootstrap": True,
        "seed": 42,
        "maxMemoryInMB": 128
    }

    classifier = RandomForestClassifier(
        featuresCol="features",
        labelCol="label",
        **parameters
    )

    print("\n===== RANDOM FOREST CONFIGURATION =====")

    print("Model Role: Comparison Model 2")
    print("Training Records: 342562")
    print("Validation Records: 73925")

    for parameter, value in parameters.items():
        print(f"{parameter}: {value}")

    # 3. Train and evaluate Random Forest

    model, metrics = train_and_evaluate(
        classifier,
        train_prepared,
        validation_prepared
    )

    # 4. Model training information

    print("\n===== RANDOM FOREST TRAINING =====")

    tree_depths = [
        tree.depth
        for tree in model.trees
    ]

    tree_nodes = [
        tree.numNodes
        for tree in model.trees
    ]

    print("Model Features:", model.numFeatures)
    print("Number of Classes:", model.numClasses)
    print("Number of Trees:", model.getNumTrees)
    print("Total Tree Nodes:", model.totalNumNodes)
    print("Minimum Tree Depth:", min(tree_depths))
    print("Maximum Tree Depth:", max(tree_depths))

    print(
        "Average Tree Depth:",
        round(
            sum(tree_depths) / len(tree_depths),
            4
        )
    )

    print(
        "Training Time (seconds):",
        round(metrics["training_time_seconds"], 4)
    )

    print(
        "Prediction Time (seconds):",
        round(metrics["prediction_time_seconds"], 4)
    )

    # 5. Individual tree statistics

    print("\n===== INDIVIDUAL TREE STATISTICS =====")

    tree_rows = [
        (
            index,
            tree.depth,
            tree.numNodes
        )
        for index, tree in enumerate(
            model.trees,
            start=1
        )
    ]

    spark.createDataFrame(
        tree_rows,
        [
            "tree_number",
            "tree_depth",
            "total_nodes"
        ]
    ).show(10, truncate=False)

    # 6. Validation confusion matrix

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

    # 7. Validation performance metrics

    print("\n===== RANDOM FOREST EVALUATION =====")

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

    # 8. Load previous model results

    logistic_path = (
        PROJECT_ROOT /
        "results" /
        "ml_logistic_regression_metrics.json"
    )

    decision_tree_path = (
        PROJECT_ROOT /
        "results" /
        "ml_decision_tree_metrics.json"
    )

    with open(
        logistic_path,
        "r",
        encoding="utf-8"
    ) as file:
        logistic_results = json.load(file)

    with open(
        decision_tree_path,
        "r",
        encoding="utf-8"
    ) as file:
        decision_tree_results = json.load(file)

    logistic_metrics = logistic_results["metrics"]
    decision_tree_metrics = decision_tree_results["metrics"]

    # 9. Comparative model evaluation

    print("\n===== CLASSIFICATION MODEL COMPARISON =====")

    comparison_rows = [
        (
            name,
            round(logistic_metrics[name], 6),
            round(decision_tree_metrics[name], 6),
            round(metrics[name], 6)
        )
        for name in metric_names
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "metric",
            "logistic_regression",
            "decision_tree",
            "random_forest"
        ]
    ).show(truncate=False)

    # 10. Random Forest feature importance

    print("\n===== TOP RANDOM FOREST FEATURE IMPORTANCE =====")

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

    numerical_start = (
        model.numFeatures - len(NUMERICAL_FEATURES)
    )

    for index, name in enumerate(
        NUMERICAL_FEATURES,
        start=numerical_start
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
        ).show(15, truncate=False)

    else:
        print("No nonzero feature importance values.")

    # 11. Group feature importance by original predictor

    print("\n===== GROUPED FEATURE IMPORTANCE =====")

    feature_groups = [
        ("airline_code", 0, 15),
        ("origin", 15, 368),
        ("dest", 368, 721),
        ("weekday_name", 721, 729),
        ("sched_arr_hour_category", 729, 754)
    ]

    grouped_rows = []

    for name, start, end in feature_groups:

        importance = float(
            importance_values[start:end].sum()
        )

        grouped_rows.append(
            (name, importance, importance * 100.0)
        )

    for index, name in enumerate(
        NUMERICAL_FEATURES,
        start=754
    ):

        importance = float(importance_values[index])

        grouped_rows.append(
            (name, importance, importance * 100.0)
        )

    grouped_df = spark.createDataFrame(
        grouped_rows,
        [
            "original_feature",
            "importance",
            "importance_percentage"
        ]
    )

    grouped_df.orderBy(
        "importance",
        ascending=False
    ).show(truncate=False)

    # 12. Save fitted Random Forest model

    model_path = (
        PROJECT_ROOT /
        "models" /
        "random_forest_classifier"
    )

    model.write().overwrite().save(
        model_path.as_uri()
    )

    # 13. Save evaluation results

    results_path = (
        PROJECT_ROOT /
        "results" /
        "ml_random_forest_metrics.json"
    )

    results = {
        "model": "Random Forest",
        "model_role": "Comparison Model 2",
        "evaluation_dataset": "Validation",
        "training_records": 342562,
        "validation_records": 73925,
        "feature_dimensions": model.numFeatures,
        "parameters": parameters,
        "number_of_trees": model.getNumTrees,
        "total_nodes": model.totalNumNodes,
        "average_tree_depth": (
            sum(tree_depths) / len(tree_depths)
        ),
        "metrics": metrics,
        "feature_importance": [
            {
                "feature_index": index,
                "feature_name": name,
                "importance": importance
            }
            for index, name, importance
            in importance_rows
        ],
        "grouped_feature_importance": [
            {
                "feature": name,
                "importance": importance,
                "importance_percentage": percentage
            }
            for name, importance, percentage
            in grouped_rows
        ]
    }

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(results, file, indent=4)

    # 14. Save Random Forest structure

    forest_path = (
        PROJECT_ROOT /
        "results" /
        "ml_random_forest_structure.txt"
    )

    with open(
        forest_path,
        "w",
        encoding="utf-8"
    ) as file:
        file.write(model.toDebugString)

    print("\n===== SAVED RANDOM FOREST MODEL =====")

    print("Model Path:", model_path)
    print("Results Path:", results_path)
    print("Forest Structure:", forest_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
