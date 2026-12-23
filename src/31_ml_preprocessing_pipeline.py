
from pyspark.ml.linalg import SparseVector

from flight_common import create_spark

from flight_ml_features import (
    register_ml_view,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

from flight_ml_split import split_ml_data

from flight_ml_preprocessing import (
    build_preprocessing_pipeline,
    load_preprocessing_model,
    PREPROCESSING_MODEL_PATH,
    ENCODED_FEATURES
)

spark = create_spark(
    "US Flight Analysis - ML Preprocessing Pipeline"
)

try:
    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    train_df = train_df.cache()

    # 1. Build and fit the complete pipeline

    pipeline = build_preprocessing_pipeline()

    pipeline_model = pipeline.fit(train_df)

    # 2. Transform development datasets

    train_prepared = pipeline_model.transform(
        train_df
    )

    validation_prepared = pipeline_model.transform(
        validation_df
    )

    # 3. Pipeline configuration

    print("\n===== ML PREPROCESSING PIPELINE =====")

    stage_rows = [
        (
            index,
            stage.__class__.__name__
        )
        for index, stage in enumerate(
            pipeline_model.stages,
            start=1
        )
    ]

    spark.createDataFrame(
        stage_rows,
        ["stage_number", "pipeline_stage"]
    ).show(truncate=False)

    # 4. Final feature vector dimensions

    print("\n===== FINAL FEATURE VECTOR DIMENSIONS =====")

    encoder_model = pipeline_model.stages[1]

    categorical_dimensions = sum(
        encoder_model.categorySizes
    )

    numerical_dimensions = len(
        NUMERICAL_FEATURES
    )

    expected_dimensions = (
        categorical_dimensions
        + numerical_dimensions
    )

    train_sample = train_prepared.select(
        "features"
    ).first()["features"]

    validation_sample = validation_prepared.select(
        "features"
    ).first()["features"]

    print(
        "Categorical Dimensions:",
        categorical_dimensions
    )

    print(
        "Numerical Dimensions:",
        numerical_dimensions
    )

    print(
        "Total Feature Dimensions:",
        train_sample.size
    )

    print(
        "Validation Feature Dimensions:",
        validation_sample.size
    )

    # 5. Prepared dataset schema

    print("\n===== MODEL INPUT SCHEMA =====")

    model_columns = [
        "flight_date",
        "flight_number",
        "airline_code",
        "origin",
        "dest",
        "arrival_arithmetic_mismatch_flag",
        "features",
        "label"
    ]

    train_prepared.select(
        *model_columns
    ).printSchema()

    # 6. Sample final feature vectors

    print("\n===== FINAL FEATURE VECTOR SAMPLE =====")

    train_prepared.select(
        "airline_code",
        "origin",
        "dest",
        "features",
        "label"
    ).show(5, truncate=False)

    # 7. Sparse vector representation

    print("\n===== FEATURE VECTOR REPRESENTATION =====")

    vector_type = type(train_sample).__name__
    nonzero_values = train_sample.numNonzeros()

    sparsity = (
        1.0 - nonzero_values / train_sample.size
    ) * 100.0

    print("Vector Type:", vector_type)
    print("Vector Dimensions:", train_sample.size)
    print("Nonzero Values:", nonzero_values)
    print("Zero Values:", train_sample.size - nonzero_values)
    print(f"Vector Sparsity: {sparsity:.4f}%")

    # 8. Silent internal validation

    assert len(pipeline_model.stages) == 5

    assert categorical_dimensions == 754
    assert numerical_dimensions == 6
    assert expected_dimensions == 760

    assert train_sample.size == expected_dimensions
    assert validation_sample.size == expected_dimensions

    assert isinstance(
        train_sample,
        SparseVector
    )

    final_inputs = (
        pipeline_model.stages[-1].getInputCols()
    )

    assert final_inputs == (
        ENCODED_FEATURES
        + ["scaled_numerical_features"]
    )

    assert "label" not in final_inputs

    # 9. Save fitted preprocessing pipeline

    PREPROCESSING_MODEL_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    pipeline_model.write().overwrite().save(
        PREPROCESSING_MODEL_PATH.as_uri()
    )

    # 10. Verify saved pipeline

    reloaded_model = load_preprocessing_model()

    verification_df = train_df.limit(10).cache()
    verification_df.count()

    original_vectors = pipeline_model.transform(
        verification_df
    ).select("features").collect()

    reloaded_vectors = reloaded_model.transform(
        verification_df
    ).select("features").collect()

    assert original_vectors == reloaded_vectors

    print("\n===== SAVED PREPROCESSING PIPELINE =====")

    print(
        "Model Path:",
        PREPROCESSING_MODEL_PATH
    )

    print(
        "Saved Pipeline Stages:",
        len(reloaded_model.stages)
    )

    print(
        "Reloaded Feature Dimensions:",
        reloaded_vectors[0]["features"].size
    )

finally:
    spark.catalog.clearCache()
    spark.stop()
