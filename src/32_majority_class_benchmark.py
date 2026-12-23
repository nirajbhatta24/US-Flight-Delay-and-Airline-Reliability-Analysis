
import json

from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT
from flight_ml_features import register_ml_view
from flight_ml_split import split_ml_data
from flight_ml_evaluation import evaluate_binary_predictions

spark = create_spark(
    "US Flight Analysis - Majority Class Benchmark"
)

try:
    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    # 1. Training class distribution

    training_distribution = (
        train_df.groupBy("label")
        .count()
        .orderBy(F.desc("count"), F.asc("label"))
        .collect()
    )

    majority_class = float(
        training_distribution[0]["label"]
    )

    training_count = sum(
        row["count"]
        for row in training_distribution
    )

    delayed_count = sum(
        row["count"]
        for row in training_distribution
        if row["label"] == 1.0
    )

    training_prevalence = (
        delayed_count / training_count
    )

    print("\n===== BENCHMARK CONFIGURATION =====")

    print("Training Records:", training_count)
    print("Majority Class:", majority_class)
    print(
        "Training Delay Prevalence:",
        round(training_prevalence, 6)
    )
    print("Evaluation Dataset: Validation")

    # 2. Validation class prevalence

    validation_labels = validation_df.select(
        "label"
    ).cache()

    validation_statistics = validation_labels.agg(
        F.count("*").alias("total"),
        F.avg("label").alias("delay_prevalence")
    ).first()

    validation_count = validation_statistics["total"]

    validation_prevalence = float(
        validation_statistics["delay_prevalence"]
    )

    print("\n===== VALIDATION REFERENCE =====")

    print("Validation Records:", validation_count)
    print(
        "Validation Delay Prevalence:",
        round(validation_prevalence, 6)
    )
    print(
        "No-Skill PR Reference:",
        round(validation_prevalence, 6)
    )

    # 3. Construct benchmark predictions

    majority_predictions = (
        validation_labels
        .withColumn(
            "prediction",
            F.lit(majority_class)
        )
        .withColumn(
            "score",
            F.lit(training_prevalence)
        )
    )

    always_delayed_predictions = (
        validation_labels
        .withColumn(
            "prediction",
            F.lit(1.0)
        )
        .withColumn(
            "score",
            F.lit(training_prevalence)
        )
    )

    # 4. Evaluate both benchmarks

    benchmarks = [
        (
            "Majority Class",
            majority_predictions
        ),
        (
            "Always Delayed",
            always_delayed_predictions
        )
    ]

    results = []

    for name, predictions in benchmarks:

        metrics = evaluate_binary_predictions(
            predictions
        )

        results.append({
            "benchmark": name,
            **metrics
        })

    # 5. Confusion matrix comparison

    print("\n===== BENCHMARK CONFUSION MATRIX =====")

    results_df = spark.createDataFrame(results)

    results_df.select(
        "benchmark",
        "tn",
        "fp",
        "fn",
        "tp"
    ).show(truncate=False)

    # 6. Classification metric comparison

    print("\n===== BENCHMARK CLASSIFICATION METRICS =====")

    metric_columns = [
        "accuracy",
        "precision",
        "recall",
        "specificity",
        "f1_score",
        "balanced_accuracy",
        "roc_auc",
        "pr_auc"
    ]

    results_df.select(
        "benchmark",
        *[
            F.round(column, 6).alias(column)
            for column in metric_columns
        ]
    ).show(truncate=False)

    # 7. Save benchmark metrics

    output_path = (
        PROJECT_ROOT /
        "results" /
        "ml_baseline_metrics.json"
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output = {
        "evaluation_dataset": "Validation",
        "training_records": training_count,
        "validation_records": validation_count,
        "training_delay_prevalence": training_prevalence,
        "validation_delay_prevalence": validation_prevalence,
        "benchmarks": results
    }

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(output, file, indent=4)

    print("\n===== SAVED BENCHMARK RESULTS =====")
    print(output_path)

    # Silent internal validation

    assert training_count == 342562
    assert validation_count == 73925
    assert majority_class == 0.0

    for result in results:
        assert (
            result["tn"] +
            result["fp"] +
            result["fn"] +
            result["tp"]
        ) == validation_count

finally:
    spark.catalog.clearCache()
    spark.stop()
