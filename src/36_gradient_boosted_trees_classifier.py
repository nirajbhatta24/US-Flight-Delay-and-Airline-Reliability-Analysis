
import json

from pyspark.ml.classification import GBTClassifier

from flight_common import create_spark, PROJECT_ROOT
from flight_ml_features import NUMERICAL_FEATURES

from flight_ml_training import (
    prepare_development_data,
    train_and_evaluate
)

spark = create_spark(
    "US Flight Analysis - Gradient Boosted Trees"
)

try:

    # 1. Load prepared development datasets

    train_prepared, validation_prepared = (
        prepare_development_data(spark)
    )

    # 2. Gradient-Boosted Trees configuration

    parameters = {
        "maxIter": 20,
        "maxDepth": 5,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "stepSize": 0.1,
        "lossType": "logistic",
        "featureSubsetStrategy": "all",
        "subsamplingRate": 1.0,
        "seed": 42,
        "maxMemoryInMB": 128
    }

    classifier = GBTClassifier(
        featuresCol="features",
        labelCol="label",
        **parameters
    )

    print("\n===== GRADIENT BOOSTED TREES CONFIGURATION =====")

    print("Model Role: Comparison Model 3")
    print("Training Records: 342562")
    print("Validation Records: 73925")

    for parameter, value in parameters.items():
        print(f"{parameter}: {value}")

    # 3. Train and evaluate GBT

    model, metrics = train_and_evaluate(
        classifier,
        train_prepared,
        validation_prepared
    )

    # 4. Model training information

    print("\n===== GRADIENT BOOSTED TREES TRAINING =====")

    tree_depths = [
        tree.depth
        for tree in model.trees
    ]

    tree_nodes = [
        tree.numNodes
        for tree in model.trees
    ]

    average_depth = (
        sum(tree_depths) / len(tree_depths)
    )

    print("Model Features:", model.numFeatures)
    print("Number of Classes:", model.numClasses)
    print("Number of Trees:", model.getNumTrees)
    print("Total Tree Nodes:", model.totalNumNodes)
    print("Minimum Tree Depth:", min(tree_depths))
    print("Maximum Tree Depth:", max(tree_depths))
    print("Average Tree Depth:", round(average_depth, 4))

    print(
        "Training Time (seconds):",
        round(metrics["training_time_seconds"], 4)
    )

    print(
        "Prediction Time (seconds):",
        round(metrics["prediction_time_seconds"], 4)
    )

    # 5. Boosting tree statistics

    print("\n===== BOOSTING TREE STATISTICS =====")

    tree_rows = [
        (
            index,
            tree.depth,
            tree.numNodes,
            float(weight)
        )
        for index, (tree, weight) in enumerate(
            zip(model.trees, model.treeWeights),
            start=1
        )
    ]

    spark.createDataFrame(
        tree_rows,
        [
            "tree_number",
            "tree_depth",
            "total_nodes",
            "tree_weight"
        ]
    ).show(20, truncate=False)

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

    print("\n===== GRADIENT BOOSTED TREES EVALUATION =====")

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

    results_directory = PROJECT_ROOT / "results"

    previous_files = [
        "ml_logistic_regression_metrics.json",
        "ml_decision_tree_metrics.json",
        "ml_random_forest_metrics.json"
    ]

    previous_results = []

    for filename in previous_files:

        with open(
            results_directory / filename,
            "r",
            encoding="utf-8"
        ) as file:

            previous_results.append(
                json.load(file)
            )

    logistic_metrics = previous_results[0]["metrics"]
    decision_tree_metrics = previous_results[1]["metrics"]
    random_forest_metrics = previous_results[2]["metrics"]

    # 9. Compare all four classification models

    print("\n===== FOUR MODEL CLASSIFICATION COMPARISON =====")

    comparison_rows = [
        (
            name,
            round(logistic_metrics[name], 6),
            round(decision_tree_metrics[name], 6),
            round(random_forest_metrics[name], 6),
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
            "random_forest",
            "gradient_boosted_trees"
        ]
    ).show(truncate=False)

    # 10. GBT feature importance

    print("\n===== TOP GBT FEATURE IMPORTANCE =====")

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

    # 11. Grouped feature importance

    print("\n===== GROUPED GBT FEATURE IMPORTANCE =====")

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
        start=numerical_start
    ):

        importance = float(
            importance_values[index]
        )

        grouped_rows.append(
            (name, importance, importance * 100.0)
        )

    spark.createDataFrame(
        grouped_rows,
        [
            "original_feature",
            "importance",
            "importance_percentage"
        ]
    ).orderBy(
        "importance",
        ascending=False
    ).show(truncate=False)

    # 12. Save fitted GBT model

    model_path = (
        PROJECT_ROOT /
        "models" /
        "gradient_boosted_trees_classifier"
    )

    model.write().overwrite().save(
        model_path.as_uri()
    )

    # 13. Save evaluation results

    results_path = (
        results_directory /
        "ml_gradient_boosted_trees_metrics.json"
    )

    results = {
        "model": "Gradient-Boosted Trees",
        "model_role": "Comparison Model 3",
        "evaluation_dataset": "Validation",
        "training_records": 342562,
        "validation_records": 73925,
        "feature_dimensions": model.numFeatures,
        "parameters": parameters,
        "number_of_trees": model.getNumTrees,
        "total_nodes": model.totalNumNodes,
        "average_tree_depth": average_depth,
        "tree_weights": [
            float(weight)
            for weight in model.treeWeights
        ],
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

    # 14. Save GBT model structure

    structure_path = (
        results_directory /
        "ml_gradient_boosted_trees_structure.txt"
    )

    with open(
        structure_path,
        "w",
        encoding="utf-8"
    ) as file:

        file.write(model.toDebugString)

    print("\n===== SAVED GRADIENT BOOSTED TREES MODEL =====")

    print("Model Path:", model_path)
    print("Results Path:", results_path)
    print("Model Structure:", structure_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
