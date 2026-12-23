
import json

from pyspark.ml import PipelineModel

from pyspark.ml.classification import (
    LogisticRegressionModel,
    DecisionTreeClassificationModel,
    RandomForestClassificationModel,
    GBTClassificationModel
)

from pyspark.ml.feature import Bucketizer
from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_features import register_ml_view
from flight_ml_split import split_ml_data

from flight_ml_training import create_scored_predictions

from flight_ml_evaluation import (
    safe_divide,
    evaluate_binary_predictions
)

spark = create_spark(
    "US Flight Analysis - Threshold Optimization"
)

RESULTS_DIR = PROJECT_ROOT / "results"

THRESHOLDS = [
    i / 100.0
    for i in range(1, 100)
]

MODEL_CLASSES = {
    "Logistic Regression": LogisticRegressionModel,
    "Decision Tree": DecisionTreeClassificationModel,
    "Random Forest": RandomForestClassificationModel,
    "Gradient-Boosted Trees": GBTClassificationModel
}


def calculate_threshold_metrics(tn, fp, fn, tp):

    total = tn + fp + fn + tp

    precision = safe_divide(tp, tp + fp)
    recall = safe_divide(tp, tp + fn)
    specificity = safe_divide(tn, tn + fp)

    return {
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
        "accuracy": safe_divide(tn + tp, total),
        "precision": precision,
        "recall": recall,
        "specificity": specificity,
        "f1_score": safe_divide(
            2 * precision * recall,
            precision + recall
        ),
        "balanced_accuracy": (
            recall + specificity
        ) / 2.0
    }


def evaluate_thresholds(predictions):

    # Group scores into threshold intervals

    bucketizer = Bucketizer(
        splits=(
            [float("-inf")]
            + THRESHOLDS
            + [float("inf")]
        ),
        inputCol="score",
        outputCol="score_bucket",
        handleInvalid="error"
    )

    bucketed_predictions = bucketizer.transform(
        predictions
    )

    bucket_counts = (
        bucketed_predictions
        .groupBy("score_bucket", "label")
        .count()
        .collect()
    )

    negative_counts = [0] * 100
    positive_counts = [0] * 100

    for row in bucket_counts:

        bucket = int(row["score_bucket"])

        if row["label"] == 1.0:
            positive_counts[bucket] = row["count"]
        else:
            negative_counts[bucket] = row["count"]

    total_positive = sum(positive_counts)
    total_negative = sum(negative_counts)

    threshold_results = []

    # Compute confusion matrix for each threshold

    for index, threshold in enumerate(
        THRESHOLDS,
        start=1
    ):

        tp = sum(positive_counts[index:])
        fp = sum(negative_counts[index:])

        fn = total_positive - tp
        tn = total_negative - fp

        metrics = calculate_threshold_metrics(
            tn, fp, fn, tp
        )

        threshold_results.append({
            "threshold": threshold,
            **metrics
        })

    return threshold_results


try:

    # 1. Load previous tuning results

    tuning_path = (
        RESULTS_DIR /
        "ml_hyperparameter_tuning_results.json"
    )

    with open(
        tuning_path,
        "r",
        encoding="utf-8"
    ) as file:

        tuning_results = json.load(file)

    # 2. Select best eligible candidate per algorithm

    selected_candidates = []

    for algorithm in MODEL_CLASSES:

        candidates = [
            result
            for result in tuning_results
            if result["algorithm"] == algorithm
            and not result["iteration_limit_reached"]
        ]

        if not candidates:
            raise ValueError(
                f"No eligible candidate for {algorithm}"
            )

        best_candidate = max(
            candidates,
            key=lambda result: result["metrics"]["pr_auc"]
        )

        selected_candidates.append(best_candidate)

    print("\n===== SELECTED MODEL CANDIDATES =====")

    candidate_rows = [
        (
            result["algorithm"],
            result["experiment_id"],
            result["class_weighted"],
            round(result["metrics"]["pr_auc"], 6)
        )
        for result in selected_candidates
    ]

    spark.createDataFrame(
        candidate_rows,
        [
            "algorithm",
            "experiment_id",
            "class_weighted",
            "pr_auc"
        ]
    ).orderBy(
        "pr_auc",
        ascending=False
    ).show(truncate=False)

    # 3. Load validation dataset only

    ml_df = register_ml_view(spark)

    _, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    validation_df = validation_df.cache()

    validation_count = validation_df.count()

    assert validation_count == 73925

    print("\n===== THRESHOLD OPTIMIZATION CONFIGURATION =====")

    print("Evaluation Dataset: Validation")
    print("Validation Records:", validation_count)
    print("Minimum Threshold: 0.01")
    print("Maximum Threshold: 0.99")
    print("Threshold Interval: 0.01")
    print("Thresholds Per Model:", len(THRESHOLDS))
    print(
        "Total Threshold Experiments:",
        len(THRESHOLDS) * len(selected_candidates)
    )
    print("Threshold Selection Metric: F1-score")

    # 4. Load validation benchmark

    with open(
        RESULTS_DIR / "ml_baseline_metrics.json",
        "r",
        encoding="utf-8"
    ) as file:

        baseline_results = json.load(file)

    always_delayed_f1 = next(
        result["f1_score"]
        for result in baseline_results["benchmarks"]
        if result["benchmark"] == "Always Delayed"
    )

    # 5. Reuse fitted preprocessing pipelines

    prepared_datasets = {}

    all_threshold_results = []
    optimized_results = []

    for candidate in selected_candidates:

        algorithm = candidate["algorithm"]
        experiment_id = candidate["experiment_id"]

        preprocessing_path = (
            PROJECT_ROOT /
            candidate["preprocessing_path"]
        )

        model_path = (
            PROJECT_ROOT /
            candidate["model_path"]
        )

        pipeline_key = str(preprocessing_path)

        if pipeline_key not in prepared_datasets:

            preprocessing_model = PipelineModel.load(
                preprocessing_path.as_uri()
            )

            prepared = preprocessing_model.transform(
                validation_df
            ).select(
                "features",
                "label"
            ).cache()

            assert prepared.count() == validation_count

            prepared_datasets[pipeline_key] = prepared

        validation_prepared = (
            prepared_datasets[pipeline_key]
        )

        # 6. Load fitted classification model

        model_class = MODEL_CLASSES[algorithm]

        model = model_class.load(
            model_path.as_uri()
        )

        predictions = create_scored_predictions(
            model,
            validation_prepared
        ).cache()

        assert predictions.count() == validation_count

        try:

            # 7. Evaluate threshold configurations

            threshold_results = evaluate_thresholds(
                predictions
            )

            best_threshold = max(
                threshold_results,
                key=lambda result: (
                    result["f1_score"],
                    result["recall"],
                    result["threshold"]
                )
            )

            optimal_threshold = (
                best_threshold["threshold"]
            )

            # 8. Verify optimized predictions

            optimized_predictions = predictions.withColumn(
                "prediction",
                F.when(
                    F.col("score") >= optimal_threshold,
                    1.0
                ).otherwise(0.0)
            )

            optimized_metrics = evaluate_binary_predictions(
                optimized_predictions
            )

            for metric in ["tn", "fp", "fn", "tp"]:

                assert (
                    optimized_metrics[metric]
                    == best_threshold[metric]
                )

            default_metrics = candidate["metrics"]

            assert abs(
                optimized_metrics["pr_auc"]
                - default_metrics["pr_auc"]
            ) < 1e-6

            assert abs(
                optimized_metrics["roc_auc"]
                - default_metrics["roc_auc"]
            ) < 1e-6

            # 9. Display top five thresholds

            print(
                f"\n===== THRESHOLD RESULTS: {experiment_id} ====="
            )

            print("Algorithm:", algorithm)
            print("Optimal Threshold:", optimal_threshold)

            top_thresholds = sorted(
                threshold_results,
                key=lambda result: (
                    result["f1_score"],
                    result["recall"],
                    result["threshold"]
                ),
                reverse=True
            )[:5]

            top_rows = [
                (
                    result["threshold"],
                    round(result["precision"], 6),
                    round(result["recall"], 6),
                    round(result["f1_score"], 6),
                    round(result["balanced_accuracy"], 6)
                )
                for result in top_thresholds
            ]

            spark.createDataFrame(
                top_rows,
                [
                    "threshold",
                    "precision",
                    "recall",
                    "f1_score",
                    "balanced_accuracy"
                ]
            ).show(truncate=False)

            # 10. Store threshold sweep results

            for result in threshold_results:

                all_threshold_results.append({
                    "algorithm": algorithm,
                    "experiment_id": experiment_id,
                    **result
                })

            optimized_results.append({
                "algorithm": algorithm,
                "experiment_id": experiment_id,
                "class_weighted": candidate["class_weighted"],
                "feature_configuration": candidate[
                    "feature_configuration"
                ],
                "feature_dimensions": candidate[
                    "feature_dimensions"
                ],
                "model_path": candidate["model_path"],
                "preprocessing_path": candidate[
                    "preprocessing_path"
                ],
                "parameters": candidate["parameters"],
                "default_threshold": 0.5,
                "optimal_threshold": optimal_threshold,
                "default_metrics": default_metrics,
                "optimized_metrics": optimized_metrics
            })

        finally:

            predictions.unpersist()

    # 11. Compare default and optimized thresholds

    print("\n===== THRESHOLD OPTIMIZATION COMPARISON =====")

    comparison_rows = [
        (
            result["experiment_id"],
            result["default_threshold"],
            result["optimal_threshold"],
            round(
                result["default_metrics"]["f1_score"], 6
            ),
            round(
                result["optimized_metrics"]["f1_score"], 6
            ),
            round(
                result["optimized_metrics"]["f1_score"]
                - result["default_metrics"]["f1_score"],
                6
            )
        )
        for result in optimized_results
    ]

    spark.createDataFrame(
        comparison_rows,
        [
            "experiment_id",
            "default_threshold",
            "optimal_threshold",
            "default_f1",
            "optimized_f1",
            "f1_improvement"
        ]
    ).orderBy(
        "optimized_f1",
        ascending=False
    ).show(truncate=False)

    # 12. Optimized classification performance

    print("\n===== OPTIMIZED CLASSIFICATION PERFORMANCE =====")

    performance_rows = []

    for result in optimized_results:

        metrics = result["optimized_metrics"]

        performance_rows.append(
            (
                result["experiment_id"],
                result["optimal_threshold"],
                round(metrics["accuracy"], 6),
                round(metrics["precision"], 6),
                round(metrics["recall"], 6),
                round(metrics["specificity"], 6),
                round(metrics["f1_score"], 6),
                round(metrics["balanced_accuracy"], 6),
                round(metrics["roc_auc"], 6),
                round(metrics["pr_auc"], 6)
            )
        )

    spark.createDataFrame(
        performance_rows,
        [
            "experiment_id",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "specificity",
            "f1_score",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc"
        ]
    ).orderBy(
        "pr_auc",
        ascending=False
    ).show(truncate=False)

    # 13. Optimized confusion matrices

    print("\n===== OPTIMIZED CONFUSION MATRICES =====")

    confusion_rows = [
        (
            result["experiment_id"],
            result["optimized_metrics"]["tn"],
            result["optimized_metrics"]["fp"],
            result["optimized_metrics"]["fn"],
            result["optimized_metrics"]["tp"]
        )
        for result in optimized_results
    ]

    spark.createDataFrame(
        confusion_rows,
        [
            "experiment_id",
            "tn",
            "fp",
            "fn",
            "tp"
        ]
    ).show(truncate=False)

    # 14. Compare against F1 benchmark

    print("\n===== F1-SCORE BENCHMARK COMPARISON =====")

    benchmark_rows = [
        (
            result["experiment_id"],
            round(always_delayed_f1, 6),
            round(
                result["optimized_metrics"]["f1_score"],
                6
            ),
            round(
                result["optimized_metrics"]["f1_score"]
                - always_delayed_f1,
                6
            )
        )
        for result in optimized_results
    ]

    spark.createDataFrame(
        benchmark_rows,
        [
            "experiment_id",
            "benchmark_f1",
            "optimized_f1",
            "improvement"
        ]
    ).orderBy(
        "optimized_f1",
        ascending=False
    ).show(truncate=False)

    # 15. Save optimization results

    assert len(optimized_results) == 4
    assert len(all_threshold_results) == 396

    results_path = (
        RESULTS_DIR /
        "ml_threshold_optimization_results.json"
    )

    sweep_path = (
        RESULTS_DIR /
        "ml_threshold_sweep_results.json"
    )

    with open(
        results_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            optimized_results,
            file,
            indent=4
        )

    with open(
        sweep_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            all_threshold_results,
            file,
            indent=4
        )

    print("\n===== SAVED THRESHOLD OPTIMIZATION RESULTS =====")

    print("Optimized Results:", results_path)
    print("Threshold Sweep:", sweep_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
