
import math

from pyspark.ml import Pipeline
from pyspark.ml.stat import Summarizer
from pyspark.sql import functions as F

from flight_common import create_spark
from flight_ml_features import (
    register_ml_view,
    NUMERICAL_FEATURES
)
from flight_ml_split import split_ml_data
from flight_ml_preprocessing import (
    build_numerical_stages
)

spark = create_spark(
    "US Flight Analysis - ML Numerical Scaling"
)

try:
    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    train_df = train_df.cache()

    # 1. Create numerical preprocessing pipeline

    numerical_pipeline = Pipeline(
        stages=build_numerical_stages()
    )

    # Fit exclusively on training data

    numerical_model = numerical_pipeline.fit(
        train_df
    )

    scaler_model = numerical_model.stages[1]

    # 2. Transform training and validation datasets

    train_scaled = numerical_model.transform(
        train_df
    ).cache()

    validation_scaled = numerical_model.transform(
        validation_df
    ).cache()

    # 3. Numerical preprocessing configuration

    print("\n===== NUMERICAL PREPROCESSING CONFIGURATION =====")

    print("Fitting Dataset: Training")
    print("Numerical Features:", len(NUMERICAL_FEATURES))
    print("Vector Column: numerical_features")
    print("Scaled Column: scaled_numerical_features")
    print("Mean Centering:", scaler_model.getWithMean())
    print("Standard Deviation Scaling:", scaler_model.getWithStd())

    # 4. VectorAssembler sample

    print("\n===== VECTORASSEMBLER SAMPLE =====")

    train_scaled.select(
        *NUMERICAL_FEATURES,
        "numerical_features"
    ).show(5, truncate=False)

    # 5. Training scaler parameters

    print("\n===== STANDARD SCALER PARAMETERS =====")

    training_means = scaler_model.mean.toArray()
    training_stds = scaler_model.std.toArray()

    parameter_rows = [
        (
            feature,
            round(float(mean), 6),
            round(float(std), 6)
        )
        for feature, mean, std in zip(
            NUMERICAL_FEATURES,
            training_means,
            training_stds
        )
    ]

    parameter_df = spark.createDataFrame(
        parameter_rows,
        [
            "feature",
            "training_mean",
            "training_standard_deviation"
        ]
    )

    parameter_df.show(truncate=False)

    # 6. StandardScaler sample

    print("\n===== STANDARDSCALER SAMPLE =====")

    train_scaled.select(
        "numerical_features",
        "scaled_numerical_features",
        "label"
    ).show(10, truncate=False)

    # 7. Training feature statistics after scaling

    print("\n===== STANDARDISED TRAINING STATISTICS =====")

    train_statistics = train_scaled.select(
        Summarizer.metrics(
            "mean", "std"
        ).summary(
            F.col("scaled_numerical_features")
        ).alias("statistics")
    ).first()["statistics"]

    scaled_train_means = train_statistics["mean"].toArray()
    scaled_train_stds = train_statistics["std"].toArray()

    train_rows = [
        (
            feature,
            round(float(mean), 6),
            round(float(std), 6)
        )
        for feature, mean, std in zip(
            NUMERICAL_FEATURES,
            scaled_train_means,
            scaled_train_stds
        )
    ]

    spark.createDataFrame(
        train_rows,
        [
            "feature",
            "scaled_mean",
            "scaled_standard_deviation"
        ]
    ).show(truncate=False)

    # 8. Validation feature statistics after scaling

    print("\n===== STANDARDISED VALIDATION STATISTICS =====")

    validation_statistics = validation_scaled.select(
        Summarizer.metrics(
            "mean", "std"
        ).summary(
            F.col("scaled_numerical_features")
        ).alias("statistics")
    ).first()["statistics"]

    scaled_validation_means = (
        validation_statistics["mean"].toArray()
    )

    scaled_validation_stds = (
        validation_statistics["std"].toArray()
    )

    validation_rows = [
        (
            feature,
            round(float(mean), 6),
            round(float(std), 6)
        )
        for feature, mean, std in zip(
            NUMERICAL_FEATURES,
            scaled_validation_means,
            scaled_validation_stds
        )
    ]

    spark.createDataFrame(
        validation_rows,
        [
            "feature",
            "scaled_mean",
            "scaled_standard_deviation"
        ]
    ).show(truncate=False)

    # 9. Numerical vector dimension

    print("\n===== NUMERICAL VECTOR DIMENSIONS =====")

    sample = train_scaled.select(
        "numerical_features",
        "scaled_numerical_features"
    ).first()

    print(
        "Original Numerical Vector:",
        sample["numerical_features"].size
    )

    print(
        "Scaled Numerical Vector:",
        sample["scaled_numerical_features"].size
    )

    # Silent internal validation

    assert train_scaled.count() == 342562
    assert validation_scaled.count() == 73925

    assert sample["numerical_features"].size == 6
    assert sample["scaled_numerical_features"].size == 6

    assert all(
        math.isfinite(float(value)) and value > 0
        for value in training_stds
    )

    assert all(
        abs(float(value)) < 1e-6
        for value in scaled_train_means
    )

    assert all(
        abs(float(value) - 1.0) < 1e-6
        for value in scaled_train_stds
    )

finally:
    spark.catalog.clearCache()
    spark.stop()
