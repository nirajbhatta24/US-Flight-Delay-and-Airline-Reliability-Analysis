
from pyspark.sql import functions as F
from pyspark.ml import Pipeline

from flight_common import create_spark
from flight_ml_features import (
    register_ml_view,
    CATEGORICAL_FEATURES
)
from flight_ml_split import split_ml_data
from flight_ml_preprocessing import (
    INDEXED_FEATURES,
    ENCODED_FEATURES,
    build_categorical_stages
)

spark = create_spark(
    "US Flight Analysis - ML Categorical Encoding"
)

try:
    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    train_df = train_df.cache()

    # 1. Fit categorical preprocessing pipeline

    categorical_pipeline = Pipeline(
        stages=build_categorical_stages()
    )

    categorical_model = categorical_pipeline.fit(
        train_df
    )

    indexer_model = categorical_model.stages[0]
    encoder_model = categorical_model.stages[1]

    # 2. Transform development datasets

    train_encoded = categorical_model.transform(
        train_df
    )

    validation_encoded = categorical_model.transform(
        validation_df
    )

    # 3. Categorical encoding configuration

    print("\n===== CATEGORICAL ENCODING CONFIGURATION =====")

    print("Fitting Dataset: Training")
    print("Category Ordering: frequencyDesc")
    print("StringIndexer Invalid Handling: keep")
    print("OneHotEncoder Drop Last: False")

    # 4. Training category mappings

    print("\n===== TRAINING CATEGORY MAPPINGS =====")

    labels_array = indexer_model.labelsArray

    mapping_rows = []

    for feature, labels in zip(
        CATEGORICAL_FEATURES,
        labels_array
    ):
        for index, category in enumerate(labels):
            mapping_rows.append(
                (feature, category, index)
            )

        mapping_rows.append(
            (feature, "__unknown", len(labels))
        )

    mapping_df = spark.createDataFrame(
        mapping_rows,
        ["feature", "category", "category_index"]
    )

    mapping_df.filter(
        F.col("feature") == "airline_code"
    ).orderBy(
        "category_index"
    ).show(20, truncate=False)

    print("\n===== WEEKDAY CATEGORY MAPPINGS =====")

    mapping_df.filter(
        F.col("feature") == "weekday_name"
    ).orderBy(
        "category_index"
    ).show(truncate=False)

    # 5. Categorical vector dimensions

    print("\n===== CATEGORICAL VECTOR DIMENSIONS =====")

    category_sizes = encoder_model.categorySizes

    dimension_rows = [
        (
            feature,
            len(labels),
            len(labels),
            int(vector_size)
        )
        for feature, labels, vector_size in zip(
            CATEGORICAL_FEATURES,
            labels_array,
            category_sizes
        )
    ]

    dimension_df = spark.createDataFrame(
        dimension_rows,
        [
            "feature",
            "known_categories",
            "unknown_category_index",
            "vector_dimension"
        ]
    )

    dimension_df.show(truncate=False)

    print(
        "Total Categorical Vector Dimensions:",
        sum(category_sizes)
    )

    # 6. Sample StringIndexer transformation

    print("\n===== STRINGINDEXER SAMPLE =====")

    train_encoded.select(
        "airline_code",
        "airline_code_index",
        "origin",
        "origin_index",
        "dest",
        "dest_index",
        "weekday_name",
        "weekday_name_index",
        "sched_arr_hour_category",
        "sched_arr_hour_category_index"
    ).show(10, truncate=False)

    # 7. Sample OneHotEncoder transformation

    print("\n===== ONEHOTENCODER SAMPLE =====")

    train_encoded.select(
        "airline_code",
        "airline_code_encoded",
        "origin",
        "origin_encoded",
        "weekday_name",
        "weekday_name_encoded"
    ).show(10, truncate=False)

    # 8. Unseen category validation

    print("\n===== UNSEEN CATEGORY ANALYSIS =====")

    unseen_rows = []
    dataset_counts = {}

    for dataset_name, dataset in [
        ("Training", train_encoded),
        ("Validation", validation_encoded)
    ]:

        statistics = dataset.agg(
            F.count("*").alias("total_records"),
            *[
                F.count(
                    F.when(
                        F.col(index_column) == len(labels),
                        1
                    )
                ).alias(feature)
                for feature, index_column, labels in zip(
                    CATEGORICAL_FEATURES,
                    INDEXED_FEATURES,
                    labels_array
                )
            ]
        ).first()

        total_records = statistics["total_records"]
        dataset_counts[dataset_name] = total_records

        for feature in CATEGORICAL_FEATURES:

            unseen_count = statistics[feature]

            unseen_rows.append(
                (
                    dataset_name,
                    feature,
                    total_records,
                    unseen_count,
                    round(
                        unseen_count * 100.0
                        / total_records,
                        4
                    )
                )
            )

    unseen_df = spark.createDataFrame(
        unseen_rows,
        [
            "dataset",
            "feature",
            "total_records",
            "unseen_values",
            "unseen_percentage"
        ]
    )

    unseen_df.orderBy(
        "dataset", "feature"
    ).show(10, truncate=False)

    # Silent internal validation

    assert dataset_counts["Training"] == 342562
    assert dataset_counts["Validation"] == 73925

    assert all(
        row[3] == 0
        for row in unseen_rows
        if row[0] == "Training"
    )

    assert all(
        column in train_encoded.columns
        for column in ENCODED_FEATURES
    )

    sample = train_encoded.select(
        *ENCODED_FEATURES
    ).first()

    for column, expected_size in zip(
        ENCODED_FEATURES,
        category_sizes
    ):
        assert sample[column].size == expected_size
        assert sample[column].numNonzeros() == 1

finally:
    spark.catalog.clearCache()
    spark.stop()
