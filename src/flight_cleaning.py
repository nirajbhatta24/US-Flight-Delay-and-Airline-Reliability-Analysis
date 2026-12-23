
from flight_common import register_raw_view


def register_cleaned_view(spark):

    df = register_raw_view(spark)

    # Preserve the original column order
    cleaned_columns = []

    for column in df.columns:

        if column == "sched_elapsed_time":

            cleaned_columns.append("""
                CASE
                    WHEN sched_elapsed_time <= 0
                    THEN CAST(NULL AS INT)
                    ELSE sched_elapsed_time
                END AS sched_elapsed_time
            """)

        else:

            cleaned_columns.append(f"`{column}`")

    column_sql = ", ".join(cleaned_columns)


    # ==========================================
    # SPARK SQL DATA CLEANING
    # ==========================================

    spark.sql(f"""

        CREATE OR REPLACE TEMP VIEW flights_cleaned AS

        WITH quality_flags AS (

            SELECT *,

                sched_elapsed_time
                    AS sched_elapsed_time_original,


                CASE

                    WHEN sched_elapsed_time <= 0
                    THEN 1 ELSE 0

                END AS invalid_sched_duration_flag,


                CASE

                    WHEN cancelled = 0
                     AND diverted = 0
                     AND sched_elapsed_time > 0
                     AND arr_delay IS NOT NULL
                     AND dep_delay IS NOT NULL
                     AND actual_elapsed_time IS NOT NULL

                     AND arr_delay <> (

                         dep_delay
                         + actual_elapsed_time
                         - sched_elapsed_time

                     )

                    THEN 1 ELSE 0

                END AS arrival_arithmetic_mismatch_flag,


                CASE

                    WHEN cancelled = 0
                     AND diverted = 0
                     AND arr_del15 = 1

                     AND arr_delay <> (

                         carrier_delay
                         + weather_delay
                         + nas_delay
                         + security_delay
                         + late_aircraft_delay

                     )

                    THEN 1 ELSE 0

                END AS delay_cause_mismatch_flag


            FROM flights_raw

        )

        SELECT

            {column_sql},

            sched_elapsed_time_original,

            invalid_sched_duration_flag,

            arrival_arithmetic_mismatch_flag,

            delay_cause_mismatch_flag,


            invalid_sched_duration_flag
                + arrival_arithmetic_mismatch_flag
                + delay_cause_mismatch_flag
                AS quality_issue_count,


            CASE

                WHEN cancelled = 0
                 AND diverted = 0
                 AND arr_delay IS NOT NULL

                THEN CASE

                    WHEN arr_delay >= 120
                    THEN 1 ELSE 0

                END

                ELSE CAST(NULL AS INT)

            END AS extreme_arrival_delay_flag

        FROM quality_flags

    """)

    return spark.table("flights_cleaned")
