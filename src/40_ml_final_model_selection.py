
import json

from pyspark.ml import PipelineModel

from pyspark.ml.classification import (
    LogisticRegressionModel
)

from pyspark.ml.functions import vector_to_array
from pyspark.sql import functions as F

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_features import (
    register_ml_view,
    CATEGORICAL_FEATURES,
    NUMERICAL_FEATURES
)

from flight_ml_split import split_ml_data

from flight_ml_evaluation import (
    evaluate_binary_predictions
)

spark = create_spark(
    "US Flight Analysis - Final Model Selection"
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

try:

    # 1. Load comparative evaluation results

    comparison_path = (
        RESULTS_DIR /
        "ml_comparative_evaluation.json"
    )

    with open(
        comparison_path,
        "r",
        encoding="utf-8"
    ) as file:

        comparison = json.load(file)

    candidates = comparison["ranked_candidates"]

    # 2. Select final model using validation PR-AUC

    selected = max(
        candidates,
        key=lambda result: (
            result["optimized_metrics"]["pr_auc"],
            result["optimized_metrics"]["roc_auc"],
            result["optimized_metrics"]["f1_score"]
        )
    )

    algorithm = selected["algorithm"]
    experiment_id = selected["experiment_id"]

    threshold = float(
        selected["optimal_threshold"]
    )

    validation_metrics = selected[
        "optimized_metrics"
    ]

    assert experiment_id == "LR05"
    assert algorithm == "Logistic Regression"

    assert comparison[
        "total_model_configurations"
    ] == 14

    print("\n===== FINAL MODEL SELECTION =====")

    print("Selected Algorithm:", algorithm)
    print("Selected Experiment:", experiment_id)
    print("Selection Metric: PR-AUC")
    print("Optimal Threshold:", threshold)

    print(
        "Validation PR-AUC:",
        round(validation_metrics["pr_auc"], 6)
    )

    # 3. Load fitted preprocessing and classifier

    preprocessing_path = (
        PROJECT_ROOT /
        selected["preprocessing_path"]
    )

    classifier_path = (
        PROJECT_ROOT /
        selected["model_path"]
    )

    preprocessing_model = PipelineModel.load(
        preprocessing_path.as_uri()
    )

    classifier = LogisticRegressionModel.load(
        classifier_path.as_uri()
    )

    classifier.setThreshold(threshold)

    # 4. Combine fitted stages

    final_pipeline = PipelineModel(
        stages=(
            preprocessing_model.stages
            + [classifier]
        )
    )

    print("\n===== FINAL MODEL PIPELINE =====")

    stage_rows = [
        (
            index,
            stage.__class__.__name__
        )
        for index, stage in enumerate(
            final_pipeline.stages,
            start=1
        )
    ]

    spark.createDataFrame(
        stage_rows,
        ["stage_number", "pipeline_stage"]
    ).show(truncate=False)

    # 5. Save the combined pipeline

    final_pipeline_path = (
        MODELS_DIR /
        "final_delay_pipeline"
    )

    final_pipeline.write().overwrite().save(
        final_pipeline_path.as_uri()
    )

    # 6. Reload saved final pipeline

    reloaded_pipeline = PipelineModel.load(
        final_pipeline_path.as_uri()
    )

    final_classifier = (
        reloaded_pipeline.stages[-1]
    )

    assert len(reloaded_pipeline.stages) == 6
    assert final_classifier.numFeatures == 760

    assert abs(
        final_classifier.getThreshold()
        - threshold
    ) < 1e-10

    # 7. Reload validation dataset

    ml_df = register_ml_view(spark)

    (
        train_df,
        validation_df,
        _,
        train_end,
        validation_end
    ) = split_ml_data(ml_df)

    # 8. Verify saved model on validation data

    predictions = (
        reloaded_pipeline.transform(validation_df)
        .select(
            "label",
            F.col("prediction").alias(
                "native_prediction"
            ),
            vector_to_array(
                F.col("probability")
            )[1].alias("score")
        )
        .withColumn(
            "prediction",
            F.when(
                F.col("score") >= threshold,
                1.0
            ).otherwise(0.0)
        )
        .cache()
    )

    validation_count = predictions.count()

    assert validation_count == 73925

    verified_metrics = evaluate_binary_predictions(
        predictions
    )

    # 9. Verify against saved evaluation results

    for metric in ["tn", "fp", "fn", "tp"]:

        assert (
            verified_metrics[metric]
            == validation_metrics[metric]
        )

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

    for metric in metric_names:

        assert abs(
            verified_metrics[metric]
            - validation_metrics[metric]
        ) < 1e-6

    print("\n===== FINAL VALIDATION PERFORMANCE =====")

    metric_rows = [
        (
            metric,
            round(verified_metrics[metric], 6)
        )
        for metric in metric_names
    ]

    spark.createDataFrame(
        metric_rows,
        ["metric", "value"]
    ).show(truncate=False)

    # 10. Verify classification threshold behaviour

    native_mismatches = predictions.filter(
        F.col("native_prediction")
        != F.col("prediction")
    ).count()

    print("\n===== FINAL THRESHOLD VERIFICATION =====")

    print("Classification Threshold:", threshold)

    print(
        "Decision Rule:",
        "Predict delayed when score >= threshold"
    )

    print(
        "Native Prediction Mismatches:",
        native_mismatches
    )

    # 11. Final confusion matrix

    print("\n===== FINAL VALIDATION CONFUSION MATRIX =====")

    confusion_rows = [
        (
            "Actual Non-Delayed",
            verified_metrics["tn"],
            verified_metrics["fp"]
        ),
        (
            "Actual Delayed",
            verified_metrics["fn"],
            verified_metrics["tp"]
        )
    ]

    spark.createDataFrame(
        confusion_rows,
        [
            "actual_class",
            "predicted_non_delayed",
            "predicted_delayed"
        ]
    ).show(truncate=False)

    # 12. Save final model configuration

    final_configuration = {
        "algorithm": algorithm,
        "experiment_id": experiment_id,
        "classification_type": "Binary Classification",

        "selection_metric": "pr_auc",
        "threshold_selection_metric": "f1_score",

        "optimal_threshold": threshold,
        "decision_rule": "score >= threshold",

        "target_variable": "label",

        "class_definitions": {
            "0": "Arrival delay below 15 minutes",
            "1": "Arrival delay of 15 minutes or more"
        },

        "training_records": 342562,
        "validation_records": validation_count,
        "reserved_test_records": 73149,

        "training_end_date": train_end.isoformat(),

        "validation_end_date": (
            validation_end.isoformat()
        ),

        "split_ratios": {
            "training": 0.70,
            "validation": 0.15,
            "testing": 0.15
        },

        "categorical_features": CATEGORICAL_FEATURES,
        "numerical_features": NUMERICAL_FEATURES,

        "predictive_feature_count": (
            len(CATEGORICAL_FEATURES)
            + len(NUMERICAL_FEATURES)
        ),

        "feature_dimensions": (
            final_classifier.numFeatures
        ),

        "class_weighted": selected["class_weighted"],

        "parameters": {
            **selected["parameters"],
            "threshold": threshold
        },

        "source_classifier_path": (
            selected["model_path"]
        ),

        "source_preprocessing_path": (
            selected["preprocessing_path"]
        ),

        "final_pipeline_path": (
            final_pipeline_path.relative_to(
                PROJECT_ROOT
            ).as_posix()
        ),

        "pipeline_stages": [
            stage.__class__.__name__
            for stage in reloaded_pipeline.stages
        ],

        "validation_metrics": verified_metrics,

        "native_prediction_mismatches": (
            native_mismatches
        ),

        "total_model_configurations": (
            comparison["total_model_configurations"]
        )
    }

    configuration_path = (
        MODELS_DIR /
        "final_model_config.json"
    )

    with open(
        configuration_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            final_configuration,
            file,
            indent=4
        )

    print("\n===== SAVED FINAL MODEL =====")

    print("Final Pipeline:", final_pipeline_path)
    print("Model Configuration:", configuration_path)

    predictions.unpersist()

finally:

    spark.catalog.clearCache()
    spark.stop()
