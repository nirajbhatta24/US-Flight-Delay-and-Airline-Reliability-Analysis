
from pyspark.sql import functions as F

from flight_common import create_spark
from flight_ml_features import register_ml_view
from flight_ml_split import split_ml_data

spark = create_spark(
    "US Flight Analysis - ML Dataset Splitting"
)

try:
    ml_df = register_ml_view(spark)
    ml_df.cache()

    total_records = ml_df.count()

    (
        train_df,
        validation_df,
        test_df,
        train_end,
        validation_end
    ) = split_ml_data(ml_df)

    datasets = [
        ("Training", train_df, 70.0),
        ("Validation", validation_df, 15.0),
        ("Testing", test_df, 15.0)
    ]

    # 1. Dataset splitting configuration

    print("\n===== DATASET SPLITTING CONFIGURATION =====")

    print("Splitting Method: Chronological")
    print("Training Ratio: 70%")
    print("Validation Ratio: 15%")
    print("Testing Ratio: 15%")

    print(f"Training End Date: {train_end}")
    print(f"Validation End Date: {validation_end}")

    # 2. Dataset distribution

    print("\n===== DATASET SPLIT DISTRIBUTION =====")

    split_results = []

    for name, dataset, target_ratio in datasets:

        statistics = dataset.agg(
            F.count("*").alias("flight_count"),
            F.min("flight_date").alias("start_date"),
            F.max("flight_date").alias("end_date")
        ).first()

        count = statistics["flight_count"]

        actual_ratio = count * 100.0 / total_records

        split_results.append(
            (
                name,
                count,
                target_ratio,
                round(actual_ratio, 4),
                round(actual_ratio - target_ratio, 4),
                statistics["start_date"],
                statistics["end_date"]
            )
        )

    split_summary = spark.createDataFrame(
        split_results,
        [
            "dataset",
            "flight_count",
            "target_percentage",
            "actual_percentage",
            "difference_pp",
            "start_date",
            "end_date"
        ]
    )

    split_summary.show(truncate=False)

    # 3. Training and validation class distribution

    print("\n===== DEVELOPMENT CLASS DISTRIBUTION =====")

    development_df = (
        train_df.withColumn(
            "dataset", F.lit("Training")
        )
        .unionByName(
            validation_df.withColumn(
                "dataset", F.lit("Validation")
            )
        )
    )

    class_counts = (
        development_df
        .groupBy("dataset", "label")
        .count()
        .withColumnRenamed("count", "flight_count")
    )

    dataset_totals = (
        class_counts.groupBy("dataset")
        .agg(
            F.sum("flight_count").alias("total_flights")
        )
    )

    class_distribution = (
        class_counts
        .join(dataset_totals, "dataset")
        .withColumn(
            "flight_class",
            F.when(
                F.col("label") == 0.0,
                "On Time"
            ).otherwise("Delayed")
        )
        .withColumn(
            "percentage",
            F.round(
                F.col("flight_count")
                * 100.0 / F.col("total_flights"),
                4
            )
        )
        .select(
            "dataset",
            "label",
            "flight_class",
            "flight_count",
            "percentage"
        )
        .orderBy("dataset", "label")
    )

    class_distribution.show(truncate=False)

    # 4. Chronological coverage

    print("\n===== MONTHLY DATASET COVERAGE =====")

    coverage_df = (
        development_df.select("flight_date", "dataset")
        .unionByName(
            test_df.select("flight_date")
            .withColumn("dataset", F.lit("Testing"))
        )
        .withColumn(
            "month",
            F.date_format("flight_date", "yyyy-MM")
        )
        .groupBy("month", "dataset")
        .count()
        .withColumnRenamed("count", "flight_count")
        .orderBy("month", "dataset")
    )

    coverage_df.show(30, truncate=False)

    # Silent internal validation

    assert sum(
        row[1] for row in split_results
    ) == total_records

    assert all(
        row[1] > 0 for row in split_results
    )

    assert (
        split_results[0][6] < split_results[1][5]
    )

    assert (
        split_results[1][6] < split_results[2][5]
    )

    assert train_df.columns == validation_df.columns
    assert validation_df.columns == test_df.columns

finally:
    spark.catalog.clearCache()
    spark.stop()
