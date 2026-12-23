
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.stat import Correlation
from pyspark.ml.regression import LinearRegression

from flight_common import create_spark
from flight_ml_features import (
    register_ml_view,
    NUMERICAL_FEATURES,
    TARGET_COLUMN
)
from flight_ml_split import split_ml_data

spark = create_spark(
    "US Flight Analysis - ML Feature Correlation"
)

CORRELATION_THRESHOLD = 0.80

try:
    ml_df = register_ml_view(spark)

    train_df, _, _, train_end, _ = split_ml_data(ml_df)

    train_df = train_df.select(
        *NUMERICAL_FEATURES,
        TARGET_COLUMN
    ).cache()

    # 1. Correlation analysis overview

    print("\n===== CORRELATION ANALYSIS OVERVIEW =====")

    print(f"Training Records: {train_df.count():,}")
    print(f"Training End Date: {train_end}")
    print(f"Numerical Features: {len(NUMERICAL_FEATURES)}")
    print(f"Correlation Threshold: {CORRELATION_THRESHOLD}")

    # 2. Assemble diagnostic correlation vector

    correlation_columns = (
        NUMERICAL_FEATURES + [TARGET_COLUMN]
    )

    assembler = VectorAssembler(
        inputCols=correlation_columns,
        outputCol="correlation_vector"
    )

    vector_df = assembler.transform(train_df).select(
        "correlation_vector"
    ).cache()

    # 3. Pearson correlation matrix

    print("\n===== PEARSON CORRELATION MATRIX =====")

    pearson_matrix = Correlation.corr(
        vector_df,
        "correlation_vector",
        "pearson"
    ).first()[0].toArray()

    feature_count = len(NUMERICAL_FEATURES)

    pearson_rows = [
        (
            feature,
            *[
                round(float(pearson_matrix[i, j]), 4)
                for j in range(feature_count)
            ]
        )
        for i, feature in enumerate(NUMERICAL_FEATURES)
    ]

    spark.createDataFrame(
        pearson_rows,
        ["feature"] + NUMERICAL_FEATURES
    ).show(truncate=False)

    # 4. Spearman correlation matrix

    print("\n===== SPEARMAN CORRELATION MATRIX =====")

    spearman_matrix = Correlation.corr(
        vector_df,
        "correlation_vector",
        "spearman"
    ).first()[0].toArray()

    spearman_rows = [
        (
            feature,
            *[
                round(float(spearman_matrix[i, j]), 4)
                for j in range(feature_count)
            ]
        )
        for i, feature in enumerate(NUMERICAL_FEATURES)
    ]

    spark.createDataFrame(
        spearman_rows,
        ["feature"] + NUMERICAL_FEATURES
    ).show(truncate=False)

    vector_df.unpersist()

    # 5. Pairwise feature correlation

    print("\n===== PAIRWISE FEATURE CORRELATION =====")

    pairwise_rows = []

    for i in range(feature_count):
        for j in range(i + 1, feature_count):

            pearson_value = float(pearson_matrix[i, j])
            spearman_value = float(spearman_matrix[i, j])

            pairwise_rows.append(
                (
                    NUMERICAL_FEATURES[i],
                    NUMERICAL_FEATURES[j],
                    round(pearson_value, 4),
                    round(spearman_value, 4),
                    round(abs(pearson_value), 4),
                    (
                        "High Correlation"
                        if abs(pearson_value)
                        >= CORRELATION_THRESHOLD
                        else "Below Threshold"
                    )
                )
            )

    pairwise_df = spark.createDataFrame(
        pairwise_rows,
        [
            "feature_1",
            "feature_2",
            "pearson_correlation",
            "spearman_correlation",
            "absolute_pearson",
            "assessment"
        ]
    )

    pairwise_df.orderBy(
        "absolute_pearson",
        ascending=False
    ).show(15, truncate=False)

    # 6. Numerical feature and target correlation

    print("\n===== FEATURE TARGET CORRELATION =====")

    target_index = feature_count

    target_rows = [
        (
            feature,
            round(float(
                pearson_matrix[i, target_index]
            ), 4),
            round(float(
                spearman_matrix[i, target_index]
            ), 4),
            round(abs(float(
                pearson_matrix[i, target_index]
            )), 4)
        )
        for i, feature in enumerate(NUMERICAL_FEATURES)
    ]

    target_df = spark.createDataFrame(
        target_rows,
        [
            "feature",
            "pearson_correlation",
            "spearman_correlation",
            "absolute_pearson"
        ]
    )

    target_df.orderBy(
        "absolute_pearson",
        ascending=False
    ).show(truncate=False)

    # 7. Variance Inflation Factor analysis

    print("\n===== VARIANCE INFLATION FACTOR ANALYSIS =====")

    vif_rows = []

    for feature in NUMERICAL_FEATURES:

        remaining_features = [
            column
            for column in NUMERICAL_FEATURES
            if column != feature
        ]

        vif_assembler = VectorAssembler(
            inputCols=remaining_features,
            outputCol="vif_features"
        )

        vif_df = vif_assembler.transform(
            train_df
        ).select(
            feature,
            "vif_features"
        )

        regression = LinearRegression(
            featuresCol="vif_features",
            labelCol=feature,
            predictionCol="vif_prediction",
            regParam=0.0,
            elasticNetParam=0.0,
            fitIntercept=True,
            solver="normal"
        )

        model = regression.fit(vif_df)

        r_squared = float(model.summary.r2)

        vif = (
            float("inf")
            if 1.0 - r_squared <= 1e-10
            else 1.0 / (1.0 - r_squared)
        )

        if vif >= 10:
            assessment = "High Multicollinearity"
        elif vif >= 5:
            assessment = "Moderate Multicollinearity"
        else:
            assessment = "Low Multicollinearity"

        vif_rows.append(
            (
                feature,
                round(r_squared, 4),
                round(vif, 4),
                assessment
            )
        )

    vif_df = spark.createDataFrame(
        vif_rows,
        [
            "feature",
            "r_squared",
            "vif",
            "assessment"
        ]
    )

    vif_df.orderBy(
        "vif",
        ascending=False
    ).show(truncate=False)

finally:
    spark.catalog.clearCache()
    spark.stop()
