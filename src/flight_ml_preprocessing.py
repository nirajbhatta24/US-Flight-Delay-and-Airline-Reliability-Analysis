
from pyspark.ml.feature import (
    StringIndexer,
    OneHotEncoder
)

from flight_ml_features import CATEGORICAL_FEATURES

INDEXED_FEATURES = [
    f"{column}_index"
    for column in CATEGORICAL_FEATURES
]

ENCODED_FEATURES = [
    f"{column}_encoded"
    for column in CATEGORICAL_FEATURES
]


def build_categorical_stages():

    indexer = StringIndexer(
        inputCols=CATEGORICAL_FEATURES,
        outputCols=INDEXED_FEATURES,
        handleInvalid="keep",
        stringOrderType="frequencyDesc"
    )

    encoder = OneHotEncoder(
        inputCols=INDEXED_FEATURES,
        outputCols=ENCODED_FEATURES,
        dropLast=False,
        handleInvalid="error"
    )

    return [indexer, encoder]



from pyspark.ml.feature import (
    VectorAssembler,
    StandardScaler
)

from flight_ml_features import NUMERICAL_FEATURES


def build_numerical_stages(
    numerical_features=None
):
    if numerical_features is None:
        numerical_features = NUMERICAL_FEATURES

    assembler = VectorAssembler(
        inputCols=numerical_features,
        outputCol="numerical_features",
        handleInvalid="error"
    )

    scaler = StandardScaler(
        inputCol="numerical_features",
        outputCol="scaled_numerical_features",
        withMean=True,
        withStd=True
    )

    return [assembler, scaler]



from pyspark.ml import Pipeline, PipelineModel
from flight_common import PROJECT_ROOT

PREPROCESSING_MODEL_PATH = (
    PROJECT_ROOT / "models" / "ml_preprocessing_pipeline"
)


def build_preprocessing_pipeline(
    numerical_features=None
):
    categorical_stages = build_categorical_stages()

    numerical_stages = build_numerical_stages(
        numerical_features
    )

    final_assembler = VectorAssembler(
        inputCols=ENCODED_FEATURES + [
            "scaled_numerical_features"
        ],
        outputCol="features",
        handleInvalid="error"
    )

    return Pipeline(
        stages=(
            categorical_stages
            + numerical_stages
            + [final_assembler]
        )
    )


def load_preprocessing_model():

    return PipelineModel.load(
        PREPROCESSING_MODEL_PATH.as_uri()
    )
