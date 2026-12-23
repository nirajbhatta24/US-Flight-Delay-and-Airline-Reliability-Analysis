
import json

from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT

spark = create_spark(
    "US Flight Analysis - ML Comparative Evaluation"
)

RESULTS_DIR = PROJECT_ROOT / "results"


def load_results(filename):

    with open(
        RESULTS_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


try:

    # 1. Load previous experiment results

    baseline_results = load_results(
        "ml_baseline_metrics.json"
    )

    tuning_results = load_results(
        "ml_hyperparameter_tuning_results.json"
    )

    optimized_results = load_results(
        "ml_threshold_optimization_results.json"
    )

    original_results = {
        result["algorithm"]: result
        for result in tuning_results
        if result["experiment_id"] in [
            "LR01", "DT01", "RF01", "GBT01"
        ]
    }

    tuned_experiments = {
        result["experiment_id"]: result
        for result in tuning_results
    }

    baseline_pr = baseline_results[
        "validation_delay_prevalence"
    ]

    baseline_f1 = next(
        result["f1_score"]
        for result in baseline_results["benchmarks"]
        if result["benchmark"] == "Always Delayed"
    )

    assert len(tuning_results) == 14
    assert len(optimized_results) == 4

    # 2. Rank optimized model candidates

    ranked_results = sorted(
        optimized_results,
        key=lambda result: (
            result["optimized_metrics"]["pr_auc"],
            result["optimized_metrics"]["roc_auc"],
            result["optimized_metrics"]["f1_score"]
        ),
        reverse=True
    )

    # 3. Final development performance comparison

    print("\n===== OPTIMIZED MODEL COMPARISON =====")

    comparison_rows = []

    for rank, result in enumerate(
        ranked_results,
        start=1
    ):

        metrics = result["optimized_metrics"]

        comparison_rows.append(
            (
                rank,
                result["algorithm"],
                result["experiment_id"],
                result["optimal_threshold"],
                round(metrics["accuracy"], 6),
                round(metrics["precision"], 6),
                round(metrics["recall"], 6),
                round(metrics["f1_score"], 6),
                round(metrics["balanced_accuracy"], 6),
                round(metrics["roc_auc"], 6),
                round(metrics["pr_auc"], 6)
            )
        )

    comparison_df = spark.createDataFrame(
        comparison_rows,
        [
            "rank",
            "algorithm",
            "experiment_id",
            "threshold",
            "accuracy",
            "precision",
            "recall",
            "f1_score",
            "balanced_accuracy",
            "roc_auc",
            "pr_auc"
        ]
    )

    comparison_df.orderBy(
        "rank"
    ).show(truncate=False)

    # 4. Original versus optimized models

    print("\n===== ORIGINAL VS OPTIMIZED PERFORMANCE =====")

    improvement_rows = []

    for result in ranked_results:

        algorithm = result["algorithm"]

        original = original_results[
            algorithm
        ]["metrics"]

        optimized = result["optimized_metrics"]

        improvement_rows.append(
            (
                algorithm,
                round(original["f1_score"], 6),
                round(optimized["f1_score"], 6),
                round(
                    optimized["f1_score"]
                    - original["f1_score"], 6
                ),
                round(original["recall"], 6),
                round(optimized["recall"], 6),
                round(original["pr_auc"], 6),
                round(optimized["pr_auc"], 6),
                round(
                    optimized["pr_auc"]
                    - original["pr_auc"], 6
                )
            )
        )

    spark.createDataFrame(
        improvement_rows,
        [
            "algorithm",
            "original_f1",
            "optimized_f1",
            "f1_change",
            "original_recall",
            "optimized_recall",
            "original_pr_auc",
            "optimized_pr_auc",
            "pr_auc_change"
        ]
    ).show(truncate=False)

    # 5. Statistical benchmark comparison

    print("\n===== STATISTICAL BENCHMARK COMPARISON =====")

    benchmark_rows = []

    for result in ranked_results:

        metrics = result["optimized_metrics"]

        pr_improvement = (
            metrics["pr_auc"] - baseline_pr
        )

        relative_improvement = (
            pr_improvement / baseline_pr
        ) * 100.0

        benchmark_rows.append(
            (
                result["experiment_id"],
                round(baseline_pr, 6),
                round(metrics["pr_auc"], 6),
                round(pr_improvement, 6),
                round(relative_improvement, 4),
                round(
                    metrics["f1_score"] - baseline_f1,
                    6
                )
            )
        )

    spark.createDataFrame(
        benchmark_rows,
        [
            "experiment_id",
            "baseline_pr_auc",
            "model_pr_auc",
            "absolute_pr_improvement",
            "relative_pr_improvement_pct",
            "f1_improvement"
        ]
    ).show(truncate=False)

    # 6. Operational delay detection analysis

    print("\n===== OPERATIONAL DELAY DETECTION =====")

    operational_rows = []

    for result in ranked_results:

        metrics = result["optimized_metrics"]

        tn = metrics["tn"]
        fp = metrics["fp"]
        fn = metrics["fn"]
        tp = metrics["tp"]

        total_alerts = tp + fp

        false_alert_percentage = (
            fp * 100.0 / total_alerts
            if total_alerts else 0.0
        )

        operational_rows.append(
            (
                result["experiment_id"],
                total_alerts,
                tp,
                fp,
                fn,
                tn,
                round(metrics["recall"] * 100.0, 4),
                round(false_alert_percentage, 4)
            )
        )

    spark.createDataFrame(
        operational_rows,
        [
            "experiment_id",
            "total_delay_alerts",
            "correct_alerts",
            "false_alerts",
            "missed_delays",
            "correct_non_delays",
            "delay_detection_pct",
            "false_alert_pct"
        ]
    ).show(truncate=False)

    # 7. Computational performance

    print("\n===== COMPUTATIONAL PERFORMANCE =====")

    computation_rows = []

    for result in ranked_results:

        selected = tuned_experiments[
            result["experiment_id"]
        ]

        original = original_results[
            result["algorithm"]
        ]

        computation_rows.append(
            (
                result["algorithm"],
                result["experiment_id"],
                round(
                    original["metrics"][
                        "training_time_seconds"
                    ], 4
                ),
                round(
                    selected["metrics"][
                        "training_time_seconds"
                    ], 4
                ),
                round(
                    selected["metrics"][
                        "prediction_time_seconds"
                    ], 4
                ),
                selected["feature_dimensions"]
            )
        )

    spark.createDataFrame(
        computation_rows,
        [
            "algorithm",
            "experiment_id",
            "original_training_seconds",
            "selected_training_seconds",
            "selected_prediction_seconds",
            "feature_dimensions"
        ]
    ).show(truncate=False)

    # 8. Best model by evaluation criterion

    print("\n===== BEST MODEL BY EVALUATION METRIC =====")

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

    metric_leaders = []

    for metric in metric_names:

        best = max(
            ranked_results,
            key=lambda result:
                result["optimized_metrics"][metric]
        )

        metric_leaders.append(
            (
                metric,
                best["algorithm"],
                best["experiment_id"],
                round(
                    best["optimized_metrics"][metric],
                    6
                )
            )
        )

    spark.createDataFrame(
        metric_leaders,
        [
            "evaluation_metric",
            "best_algorithm",
            "experiment_id",
            "metric_value"
        ]
    ).show(truncate=False)

    # 9. Final candidate ranking

    print("\n===== FINAL VALIDATION CANDIDATE RANKING =====")

    ranking_rows = []

    for rank, result in enumerate(
        ranked_results,
        start=1
    ):

        metrics = result["optimized_metrics"]

        ranking_rows.append(
            (
                rank,
                result["algorithm"],
                result["experiment_id"],
                result["class_weighted"],
                result["optimal_threshold"],
                round(metrics["pr_auc"], 6),
                round(metrics["f1_score"], 6)
            )
        )

    spark.createDataFrame(
        ranking_rows,
        [
            "rank",
            "algorithm",
            "experiment_id",
            "class_weighted",
            "optimal_threshold",
            "pr_auc",
            "f1_score"
        ]
    ).orderBy(
        "rank"
    ).show(truncate=False)

    # 10. Record excluded configurations

    print("\n===== ITERATION LIMIT REVIEW =====")

    for result in tuning_results:

        if result["iteration_limit_reached"]:

            print(
                "Experiment:",
                result["experiment_id"]
            )

            print(
                "Algorithm:",
                result["algorithm"]
            )

            print(
                "Validation PR-AUC:",
                round(result["metrics"]["pr_auc"], 6)
            )

            print(
                "Status: Excluded from automatic selection"
            )

    # 11. Save comparative evaluation

    output = {
        "evaluation_dataset": "Validation",
        "primary_selection_metric": "pr_auc",
        "threshold_selection_metric": "f1_score",
        "validation_records": 73925,
        "total_model_configurations": len(tuning_results),
        "no_skill_pr_auc": baseline_pr,
        "always_delayed_f1": baseline_f1,
        "ranked_candidates": [
            {
                "rank": rank,
                **result
            }
            for rank, result in enumerate(
                ranked_results,
                start=1
            )
        ],
        "excluded_experiments": [
            result["experiment_id"]
            for result in tuning_results
            if result["iteration_limit_reached"]
        ]
    }

    output_path = (
        RESULTS_DIR /
        "ml_comparative_evaluation.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(output, file, indent=4)

    print("\n===== SAVED COMPARATIVE EVALUATION =====")

    print("Results Path:", output_path)

finally:

    spark.catalog.clearCache()
    spark.stop()
