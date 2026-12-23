
from pyspark.sql import functions as F

from flight_common import create_spark

from flight_ml_features import (
    register_ml_view,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES,
    PREDICTIVE_FEATURES,
    TARGET_COLUMN
)

spark = create_spark(
    "US Flight Analysis - ML Feature Preparation"
)

try:
    ml_df = register_ml_view(spark)
    ml_df.cache()

    total_records = ml_df.count()

    # 1. ML dataset overview

    print("\n===== ML DATASET OVERVIEW =====")

    print(f"Eligible ML Records: {total_records:,}")
    print(f"ML Dataset Attributes: {len(ml_df.columns)}")
    print(f"Predictive Features: {len(PREDICTIVE_FEATURES)}")
    print(f"Categorical Features: {len(CATEGORICAL_FEATURES)}")
    print(f"Numerical Features: {len(NUMERICAL_FEATURES)}")
    print(f"Target Variable: {TARGET_COLUMN}")

    # 2. Dataset schema

    print("\n===== ML DATASET SCHEMA =====")

    ml_df.printSchema()

    # 3. Selected features

    print("\n===== SELECTED PREDICTIVE FEATURES =====")

    print("\nCategorical Features:")

    for feature in CATEGORICAL_FEATURES:
        print(feature)

    print("\nNumerical Features:")

    for feature in NUMERICAL_FEATURES:
        print(feature)

    # 4. Target class distribution

    print("\n===== TARGET CLASS DISTRIBUTION =====")

    class_distribution = (
        ml_df.groupBy("label")
        .count()
        .withColumnRenamed("count", "flight_count")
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
                * 100.0 / total_records,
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
    )

    class_distribution.show(truncate=False)

    # 5. Missing value validation

    print("\n===== ML FEATURE COMPLETENESS =====")

    validation_columns = (
        PREDICTIVE_FEATURES + [TARGET_COLUMN]
    )

    missing_counts = ml_df.agg(
        *[
            F.sum(
                F.when(
                    F.col(column).isNull(), 1
                ).otherwise(0)
            ).alias(column)
            for column in validation_columns
        ]
    ).first()

    completeness_rows = [
        (
            column,
            total_records - missing_counts[column],
            missing_counts[column],
            round(
                (
                    total_records - missing_counts[column]
                ) * 100.0 / total_records,
                4
            )
        )
        for column in validation_columns
    ]

    completeness_df = spark.createDataFrame(
        completeness_rows,
        [
            "feature",
            "available_values",
            "missing_values",
            "completeness_percentage"
        ]
    )

    completeness_df.show(12, truncate=False)

    # 6. Categorical feature cardinality

    print("\n===== CATEGORICAL FEATURE CARDINALITY =====")

    cardinalities = ml_df.agg(
        *[
            F.countDistinct(column).alias(column)
            for column in CATEGORICAL_FEATURES
        ]
    ).first()

    cardinality_df = spark.createDataFrame(
        [
            (column, cardinalities[column])
            for column in CATEGORICAL_FEATURES
        ],
        ["feature", "unique_categories"]
    )

    cardinality_df.show(truncate=False)

    # 7. Numerical feature statistics

    print("\n===== NUMERICAL FEATURE STATISTICS =====")

    ml_df.select(
        *NUMERICAL_FEATURES
    ).summary(
        "count",
        "min",
        "max",
        "mean",
        "stddev"
    ).show(truncate=False)

    # 8. Data quality audit

    print("\n===== ML DATA QUALITY AUDIT =====")

    (
        ml_df.groupBy(
            "arrival_arithmetic_mismatch_flag"
        )
        .count()
        .withColumnRenamed(
            "count", "flight_count"
        )
        .orderBy(
            "arrival_arithmetic_mismatch_flag"
        )
        .show(truncate=False)
    )

    # 9. Sample ML records

    print("\n===== SAMPLE ML RECORDS =====")

    ml_df.show(10, truncate=False)

    # Silent validation

    assert total_records == 489636
    assert len(ml_df.columns) == 15
    assert len(PREDICTIVE_FEATURES) == 11

    assert all(
        missing_counts[column] == 0
        for column in validation_columns
    )

finally:
    spark.catalog.clearCache()
    spark.stop()
