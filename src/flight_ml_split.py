
from pyspark.sql import functions as F

TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15


def split_ml_data(ml_df):

    # Calculate daily flight counts

    daily_counts = (
        ml_df.groupBy("flight_date")
        .count()
        .orderBy("flight_date")
        .collect()
    )

    total_records = sum(
        row["count"] for row in daily_counts
    )

    # Calculate cumulative flight counts

    cumulative_counts = []
    running_total = 0

    for row in daily_counts:
        running_total += row["count"]

        cumulative_counts.append(
            (row["flight_date"], running_total)
        )

    # Identify chronological boundaries

    train_target = total_records * TRAIN_RATIO

    validation_target = total_records * (
        TRAIN_RATIO + VALIDATION_RATIO
    )

    train_end = min(
        cumulative_counts,
        key=lambda row: abs(row[1] - train_target)
    )[0]

    validation_end = min(
        cumulative_counts,
        key=lambda row: abs(
            row[1] - validation_target
        )
    )[0]

    # Training dataset

    train_df = ml_df.filter(
        F.col("flight_date") <= F.lit(train_end)
    )

    # Validation dataset

    validation_df = ml_df.filter(
        (F.col("flight_date") > F.lit(train_end))
        & (
            F.col("flight_date")
            <= F.lit(validation_end)
        )
    )

    # Testing dataset

    test_df = ml_df.filter(
        F.col("flight_date") > F.lit(validation_end)
    )

    return (
        train_df,
        validation_df,
        test_df,
        train_end,
        validation_end
    )
