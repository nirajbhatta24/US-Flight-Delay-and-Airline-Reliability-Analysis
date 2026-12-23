
import json

from pyspark.sql import functions as F

from pyspark.ml.classification import (
    LogisticRegression,
    DecisionTreeClassifier,
    RandomForestClassifier,
    GBTClassifier
)

from flight_common import create_spark, PROJECT_ROOT

from flight_ml_features import (
    register_ml_view,
    NUMERICAL_FEATURES
)

from flight_ml_split import split_ml_data

from flight_ml_preprocessing import (
    load_preprocessing_model,
    build_preprocessing_pipeline
)

from flight_ml_training import train_and_evaluate

spark = create_spark(
    "US Flight Analysis - ML Hyperparameter Tuning"
)

RESULTS_DIR = PROJECT_ROOT / "results"
MODELS_DIR = PROJECT_ROOT / "models"

TUNED_MODELS_DIR = MODELS_DIR / "tuned_models"

TUNED_MODELS_DIR.mkdir(
    parents=True,
    exist_ok=True
)

FULL_PIPELINE = MODELS_DIR / "ml_preprocessing_pipeline"

REDUCED_PIPELINE = (
    MODELS_DIR / "ml_preprocessing_pipeline_reduced"
)

RESULTS_PATH = (
    RESULTS_DIR / "ml_hyperparameter_tuning_results.json"
)

results = []


def relative_path(path):

    return path.relative_to(
        PROJECT_ROOT
    ).as_posix()


def save_results():

    with open(
        RESULTS_PATH,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(results, file, indent=4)


def load_original_result(
    experiment_id,
    algorithm,
    filename,
    model_directory
):

    with open(
        RESULTS_DIR / filename,
        "r",
        encoding="utf-8"
    ) as file:

        original = json.load(file)

    return {
        "experiment_id": experiment_id,
        "algorithm": algorithm,
        "feature_configuration": "Full",
        "feature_dimensions": original["feature_dimensions"],
        "class_weighted": False,
        "parameters": original["parameters"],
        "total_iterations": original.get("total_iterations"),
        "iteration_limit_reached": original.get(
            "iteration_limit_reached",
            False
        ),
        "model_path": relative_path(
            MODELS_DIR / model_directory
        ),
        "preprocessing_path": relative_path(
            FULL_PIPELINE
        ),
        "metrics": original["metrics"]
    }


try:

    # 1. Load chronological development datasets

    ml_df = register_ml_view(spark)

    train_df, validation_df, _, _, _ = split_ml_data(
        ml_df
    )

    # 2. Calculate balanced class weights

    class_counts = {
        float(row["label"]): row["count"]
        for row in train_df.groupBy("label").count().collect()
    }

    training_count = sum(class_counts.values())

    weight_0 = (
        training_count / (2.0 * class_counts[0.0])
    )

    weight_1 = (
        training_count / (2.0 * class_counts[1.0])
    )

    print("\n===== BALANCED CLASS WEIGHTS =====")

    weight_rows = [
        (
            0.0,
            class_counts[0.0],
            round(weight_0, 6)
        ),
        (
            1.0,
            class_counts[1.0],
            round(weight_1, 6)
        )
    ]

    spark.createDataFrame(
        weight_rows,
        ["label", "training_records", "class_weight"]
    ).show(truncate=False)

    # 3. Prepare full development features

    preprocessing_model = load_preprocessing_model()

    train_full = (
        preprocessing_model.transform(train_df)
        .select("features", "label")
        .withColumn(
            "class_weight",
            F.when(
                F.col("label") == 1.0,
                F.lit(weight_1)
            ).otherwise(F.lit(weight_0))
        )
        .cache()
    )

    validation_full = (
        preprocessing_model.transform(validation_df)
        .select("features", "label")
        .cache()
    )

    assert train_full.count() == 342562
    assert validation_full.count() == 73925

    # 4. Load four existing model results

    original_models = [
        (
            "LR01",
            "Logistic Regression",
            "ml_logistic_regression_metrics.json",
            "logistic_regression_base"
        ),
        (
            "DT01",
            "Decision Tree",
            "ml_decision_tree_metrics.json",
            "decision_tree_classifier"
        ),
        (
            "RF01",
            "Random Forest",
            "ml_random_forest_metrics.json",
            "random_forest_classifier"
        ),
        (
            "GBT01",
            "Gradient-Boosted Trees",
            "ml_gradient_boosted_trees_metrics.json",
            "gradient_boosted_trees_classifier"
        )
    ]

    for configuration in original_models:

        results.append(
            load_original_result(*configuration)
        )

    save_results()

    # 5. Define tuning configurations

    lr_parameters = {
        "family": "binomial",
        "maxIter": 1000,
        "regParam": 0.01,
        "elasticNetParam": 0.0,
        "threshold": 0.5,
        "tol": 1e-5,
        "standardization": False
    }

    dt_parameters = {
        "maxDepth": 8,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "impurity": "gini",
        "seed": 42,
        "maxMemoryInMB": 128
    }

    rf_parameters = {
        "numTrees": 50,
        "maxDepth": 8,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "impurity": "gini",
        "featureSubsetStrategy": "sqrt",
        "subsamplingRate": 1.0,
        "bootstrap": True,
        "seed": 42,
        "maxMemoryInMB": 128
    }

    gbt_parameters = {
        "maxIter": 20,
        "maxDepth": 5,
        "maxBins": 32,
        "minInstancesPerNode": 20,
        "stepSize": 0.1,
        "lossType": "logistic",
        "featureSubsetStrategy": "all",
        "subsamplingRate": 1.0,
        "seed": 42,
        "maxMemoryInMB": 128
    }

    experiments = [
        (
            "LR02",
            "Logistic Regression",
            LogisticRegression,
            lr_parameters,
            False
        ),
        (
            "LR03",
            "Logistic Regression",
            LogisticRegression,
            lr_parameters,
            True
        ),
        (
            "DT02",
            "Decision Tree",
            DecisionTreeClassifier,
            dt_parameters,
            True
        ),
        (
            "DT03",
            "Decision Tree",
            DecisionTreeClassifier,
            {
                **dt_parameters,
                "maxDepth": 10
            },
            False
        ),
        (
            "RF02",
            "Random Forest",
            RandomForestClassifier,
            rf_parameters,
            True
        ),
        (
            "RF03",
            "Random Forest",
            RandomForestClassifier,
            {
                **rf_parameters,
                "featureSubsetStrategy": "onethird"
            },
            False
        ),
        (
            "GBT02",
            "Gradient-Boosted Trees",
            GBTClassifier,
            gbt_parameters,
            True
        ),
        (
            "GBT03",
            "Gradient-Boosted Trees",
            GBTClassifier,
            {
                **gbt_parameters,
                "maxIter": 30
            },
            False
        )
    ]

    # 6. Define reusable experiment function

    def run_experiment(
        experiment_id,
        algorithm,
        estimator_class,
        parameters,
        weighted,
        training_data,
        validation_data,
        feature_configuration,
        preprocessing_path
    ):

        model_parameters = {
            "featuresCol": "features",
            "labelCol": "label",
            **parameters
        }

        if weighted:
            model_parameters["weightCol"] = "class_weight"

        print(
            f"\n===== EXPERIMENT {experiment_id} ====="
        )

        print("Algorithm:", algorithm)
        print("Feature Configuration:", feature_configuration)
        print("Class Weighted:", weighted)

        for parameter, value in parameters.items():
            print(f"{parameter}: {value}")

        estimator = estimator_class(
            **model_parameters
        )

        model, metrics = train_and_evaluate(
            estimator,
            training_data,
            validation_data
        )

        total_iterations = None
        iteration_limit_reached = False

        if algorithm == "Logistic Regression":

            total_iterations = (
                model.summary.totalIterations
            )

            iteration_limit_reached = (
                total_iterations >= parameters["maxIter"]
            )

            print(
                "Total Iterations:",
                total_iterations
            )

            print(
                "Iteration Limit Reached:",
                iteration_limit_reached
            )

        model_path = (
            TUNED_MODELS_DIR / experiment_id
        )

        model.write().overwrite().save(
            model_path.as_uri()
        )

        result = {
            "experiment_id": experiment_id,
            "algorithm": algorithm,
            "feature_configuration": feature_configuration,
            "feature_dimensions": model.numFeatures,
            "class_weighted": weighted,
            "parameters": model_parameters,
            "total_iterations": total_iterations,
            "iteration_limit_reached": iteration_limit_reached,
            "model_path": relative_path(model_path),
            "preprocessing_path": relative_path(
                preprocessing_path
            ),
            "metrics": metrics
        }

        if weighted:
            result["class_weights"] = {
                "0": weight_0,
                "1": weight_1
            }

        results.append(result)

        save_results()

        print(
            "PR-AUC:",
            round(metrics["pr_auc"], 6)
        )

        print(
            "ROC-AUC:",
            round(metrics["roc_auc"], 6)
        )

        print(
            "F1-score:",
            round(metrics["f1_score"], 6)
        )

        print(
            "Recall:",
            round(metrics["recall"], 6)
        )

        print(
            "Training Time (seconds):",
            round(metrics["training_time_seconds"], 4)
        )

        return result

    # 7. Execute full-feature experiments

    for experiment in experiments:

        run_experiment(
            *experiment,
            training_data=train_full,
            validation_data=validation_full,
            feature_configuration="Full",
            preprocessing_path=FULL_PIPELINE
        )

    train_full.unpersist()
    validation_full.unpersist()

    # 8. Prepare reduced feature configuration

    reduced_numerical_features = [
        feature
        for feature in NUMERICAL_FEATURES
        if feature != "distance"
    ]

    reduced_pipeline = build_preprocessing_pipeline(
        numerical_features=reduced_numerical_features
    )

    reduced_model = reduced_pipeline.fit(
        train_df
    )

    reduced_model.write().overwrite().save(
        REDUCED_PIPELINE.as_uri()
    )

    train_reduced = (
        reduced_model.transform(train_df)
        .select("features", "label")
        .cache()
    )

    validation_reduced = (
        reduced_model.transform(validation_df)
        .select("features", "label")
        .cache()
    )

    assert train_reduced.count() == 342562
    assert validation_reduced.count() == 73925

    reduced_sample = train_reduced.select(
        "features"
    ).first()["features"]

    assert reduced_sample.size == 759

    # 9. Feature ablation experiment

    run_experiment(
        "LR04",
        "Logistic Regression",
        LogisticRegression,
        lr_parameters,
        False,
        training_data=train_reduced,
        validation_data=validation_reduced,
        feature_configuration="Without Distance",
        preprocessing_path=REDUCED_PIPELINE
    )

    # 10. Compare all experiments

    print("\n===== HYPERPARAMETER TUNING RESULTS =====")

    comparison_rows = [
        (
            result["experiment_id"],
            result["algorithm"],
            result["feature_configuration"],
            result["class_weighted"],
            round(result["metrics"]["pr_auc"], 6),
            round(result["metrics"]["roc_auc"], 6),
            round(result["metrics"]["f1_score"], 6),
            round(result["metrics"]["recall"], 6)
        )
        for result in results
    ]

    comparison_df = spark.createDataFrame(
        comparison_rows,
        [
            "experiment_id",
            "algorithm",
            "features",
            "weighted",
            "pr_auc",
            "roc_auc",
            "f1_score",
            "recall"
        ]
    )

    comparison_df.orderBy(
        "pr_auc",
        ascending=False
    ).show(13, truncate=False)

    # 11. Feature ablation comparison

    print("\n===== FEATURE ABLATION COMPARISON =====")

    ablation_rows = [
        (
            result["experiment_id"],
            result["feature_configuration"],
            result["feature_dimensions"],
            round(result["metrics"]["pr_auc"], 6),
            round(result["metrics"]["roc_auc"], 6),
            round(result["metrics"]["f1_score"], 6)
        )
        for result in results
        if result["experiment_id"] in ["LR02", "LR04"]
    ]

    spark.createDataFrame(
        ablation_rows,
        [
            "experiment_id",
            "features",
            "vector_dimensions",
            "pr_auc",
            "roc_auc",
            "f1_score"
        ]
    ).show(truncate=False)

    # 12. Logistic Regression iteration analysis

    print("\n===== LOGISTIC REGRESSION ITERATION ANALYSIS =====")

    convergence_rows = [
        (
            result["experiment_id"],
            result["total_iterations"],
            result["parameters"]["maxIter"],
            result["iteration_limit_reached"]
        )
        for result in results
        if result["algorithm"] == "Logistic Regression"
    ]

    spark.createDataFrame(
        convergence_rows,
        [
            "experiment_id",
            "total_iterations",
            "maximum_iterations",
            "iteration_limit_reached"
        ]
    ).show(truncate=False)

    # 13. Best candidate per algorithm

    print("\n===== BEST CANDIDATE PER ALGORITHM =====")

    best_rows = []

    for algorithm in [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "Gradient-Boosted Trees"
    ]:

        candidates = [
            result
            for result in results
            if result["algorithm"] == algorithm
        ]

        eligible = [
            result
            for result in candidates
            if not result["iteration_limit_reached"]
        ]

        if eligible:

            best = max(
                eligible,
                key=lambda result: result["metrics"]["pr_auc"]
            )

            status = "Candidate"

        else:

            best = max(
                candidates,
                key=lambda result: result["metrics"]["pr_auc"]
            )

            status = "Provisional - review iterations"

        best_rows.append(
            (
                algorithm,
                best["experiment_id"],
                round(best["metrics"]["pr_auc"], 6),
                status
            )
        )

    spark.createDataFrame(
        best_rows,
        [
            "algorithm",
            "best_experiment",
            "pr_auc",
            "status"
        ]
    ).orderBy(
        "pr_auc",
        ascending=False
    ).show(truncate=False)

    assert len(results) == 13

    # 14. Saved experiment results

    print("\n===== SAVED TUNING RESULTS =====")

    print("Results Path:", RESULTS_PATH)
    print("Tuned Models:", TUNED_MODELS_DIR)
    print("Reduced Pipeline:", REDUCED_PIPELINE)

finally:

    spark.catalog.clearCache()
    spark.stop()
