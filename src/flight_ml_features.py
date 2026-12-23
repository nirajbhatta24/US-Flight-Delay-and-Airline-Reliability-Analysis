
from pyspark.sql import functions as F
from flight_storage import load_analytical_data

CATEGORICAL_FEATURES = [
    "airline_code",
    "origin",
    "dest",
    "weekday_name",
    "sched_arr_hour_category"
]

NUMERICAL_FEATURES = [
    "distance",
    "sched_elapsed_time",
    "dep_time_sin",
    "dep_time_cos",
    "month_sin",
    "month_cos"
]

PREDICTIVE_FEATURES = (
    CATEGORICAL_FEATURES + NUMERICAL_FEATURES
)

TARGET_COLUMN = "label"

METADATA_COLUMNS = [
    "flight_date",
    "flight_number",
    "arrival_arithmetic_mismatch_flag"
]


def register_ml_view(spark):

    analytical_df = load_analytical_data(spark)

    analytical_df.createOrReplaceTempView(
        "flights_analytical"
    )

    ml_df = (
        analytical_df
        .filter(
            (F.col("arrival_eligible_flag") == 1)
            & (F.col("arrival_delayed_flag").isin(0, 1))
            & (F.col("distance") > 0)
            & (F.col("sched_elapsed_time") > 0)
        )
        .withColumn(
            "sched_arr_hour_category",
            F.col("sched_arr_hour").cast("string")
        )
        .withColumn(
            "label",
            F.col("arrival_delayed_flag").cast("double")
        )
        .select(
            "flight_date",
            "flight_number",
            *CATEGORICAL_FEATURES,
            *NUMERICAL_FEATURES,
            TARGET_COLUMN,
            "arrival_arithmetic_mismatch_flag"
        )
    )

    ml_df.createOrReplaceTempView("flights_ml")

    return ml_df
