
from time import perf_counter

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from flight_ml_features import register_ml_view
from flight_ml_split import split_ml_data
from flight_ml_preprocessing import load_preprocessing_model
from flight_ml_evaluation import evaluate_binary_predictions


def prepare_development_data(spark):

    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    preprocessing_model = load_preprocessing_model()

    train_prepared = preprocessing_model.transform(
        train_df
    ).select("features", "label").cache()

    validation_prepared = preprocessing_model.transform(
        validation_df
    ).select("features", "label").cache()

    assert train_prepared.count() == 342562
    assert validation_prepared.count() == 73925

    return train_prepared, validation_prepared


def create_scored_predictions(model, dataset):

    return model.transform(dataset).select(
        "label",
        "prediction",
        vector_to_array(
            F.col("probability")
        )[1].alias("score")
    )


def train_and_evaluate(
    estimator,
    train_prepared,
    validation_prepared
):

    # Model training

    training_start = perf_counter()

    model = estimator.fit(train_prepared)

    training_time = perf_counter() - training_start

    # Validation predictions

    prediction_start = perf_counter()

    predictions = create_scored_predictions(
        model,
        validation_prepared
    ).cache()

    try:
        prediction_count = predictions.count()

        prediction_time = (
            perf_counter() - prediction_start
        )

        # Model evaluation

        metrics = evaluate_binary_predictions(
            predictions
        )

        assert (
            metrics["tn"] +
            metrics["fp"] +
            metrics["fn"] +
            metrics["tp"]
        ) == prediction_count

        metrics["training_time_seconds"] = (
            training_time
        )

        metrics["prediction_time_seconds"] = (
            prediction_time
        )

    finally:
        predictions.unpersist()

    return model, metrics
