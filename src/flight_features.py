
from flight_cleaning import register_cleaned_view


def register_analytical_view(spark):

    register_cleaned_view(spark)


    # ==========================================
    # 1. TEMPORAL FEATURE ENGINEERING
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW flights_temporal AS

        WITH time_conversion AS (

            SELECT *,

                TRUNC(flight_date, 'MONTH')
                    AS month_start,

                QUARTER(flight_date)
                    AS quarter,

                CASE
                    WHEN month IN (12, 1, 2)
                        THEN 'Winter'
                    WHEN month IN (3, 4, 5)
                        THEN 'Spring'
                    WHEN month IN (6, 7, 8)
                        THEN 'Summer'
                    ELSE 'Autumn'
                END AS season,

                DATE_FORMAT(flight_date, 'EEEE')
                    AS weekday_name,

                CASE
                    WHEN day_of_week IN (6, 7)
                    THEN 1 ELSE 0
                END AS is_weekend,

                CASE
                    WHEN sched_dep_time = 2400
                    THEN 0

                    ELSE CAST(
                        FLOOR(sched_dep_time / 100) * 60
                        + PMOD(sched_dep_time, 100)
                        AS INT
                    )
                END AS sched_dep_minute_of_day,

                CASE
                    WHEN sched_arr_time = 2400
                    THEN 0

                    ELSE CAST(
                        FLOOR(sched_arr_time / 100) * 60
                        + PMOD(sched_arr_time, 100)
                        AS INT
                    )
                END AS sched_arr_minute_of_day

            FROM flights_cleaned

        ),

        hourly_features AS (

            SELECT *,

                CAST(
                    FLOOR(sched_dep_minute_of_day / 60)
                    AS INT
                ) AS sched_dep_hour,

                CAST(
                    FLOOR(sched_arr_minute_of_day / 60)
                    AS INT
                ) AS sched_arr_hour

            FROM time_conversion

        )

        SELECT *,

            CASE

                WHEN sched_dep_hour BETWEEN 0 AND 5
                    THEN 'Overnight'

                WHEN sched_dep_hour BETWEEN 6 AND 11
                    THEN 'Morning'

                WHEN sched_dep_hour BETWEEN 12 AND 17
                    THEN 'Afternoon'

                ELSE 'Evening'

            END AS departure_period,


            SIN(
                2 * PI() * sched_dep_minute_of_day
                / 1440.0
            ) AS dep_time_sin,


            COS(
                2 * PI() * sched_dep_minute_of_day
                / 1440.0
            ) AS dep_time_cos,


            SIN(
                2 * PI() * (month - 1) / 12.0
            ) AS month_sin,


            COS(
                2 * PI() * (month - 1) / 12.0
            ) AS month_cos

        FROM hourly_features

    """)


    # ==========================================
    # 2. GEOGRAPHICAL AND OPERATIONAL FEATURES
    # ==========================================

    spark.sql("""

        CREATE OR REPLACE TEMP VIEW flights_analytical AS

        WITH flight_categories AS (

            SELECT *,

                CONCAT(origin, '-', dest)
                    AS route_id,


                CASE

                    WHEN distance < 500
                        THEN 'Short Distance'

                    WHEN distance < 1500
                        THEN 'Medium Distance'

                    WHEN distance < 3000
                        THEN 'Long Distance'

                    ELSE 'Very Long Distance'

                END AS distance_band,


                CASE

                    WHEN cancelled = 1
                     AND diverted = 0
                        THEN 'Cancelled'

                    WHEN cancelled = 0
                     AND diverted = 1
                        THEN 'Diverted'

                    WHEN cancelled = 0
                     AND diverted = 0
                        THEN 'Completed'

                    ELSE 'Unknown'

                END AS flight_outcome,


                CASE

                    WHEN cancelled = 0
                     AND diverted = 0
                     AND arr_del15 IN (0, 1)
                     AND arr_delay IS NOT NULL

                    THEN 1 ELSE 0

                END AS arrival_eligible_flag

            FROM flights_temporal

        )

        SELECT *,


            CASE

                WHEN arrival_eligible_flag = 1
                THEN arr_del15

                ELSE CAST(NULL AS INT)

            END AS arrival_delayed_flag,


            CASE

                WHEN arrival_eligible_flag = 1
                THEN 1 - arr_del15

                ELSE CAST(NULL AS INT)

            END AS arrival_on_time_flag,


            CASE

                WHEN flight_outcome = 'Cancelled'
                    THEN 'Cancelled'

                WHEN flight_outcome = 'Diverted'
                    THEN 'Diverted'

                WHEN arrival_eligible_flag = 0
                    THEN 'Unknown'

                WHEN arr_delay < 0
                    THEN 'Early Arrival'

                WHEN arr_delay = 0
                    THEN 'Exactly On Time'

                WHEN arr_delay BETWEEN 1 AND 14
                    THEN 'Minor Delay (1-14 min)'

                WHEN arr_delay BETWEEN 15 AND 59
                    THEN 'Moderate Delay (15-59 min)'

                WHEN arr_delay BETWEEN 60 AND 119
                    THEN 'Severe Delay (60-119 min)'

                WHEN arr_delay >= 120
                    THEN 'Extreme Delay (120+ min)'

                ELSE 'Unknown'

            END AS arrival_severity,


            CASE

                WHEN arrival_eligible_flag = 1
                 AND dep_delay IS NOT NULL

                THEN dep_delay - arr_delay

                ELSE CAST(NULL AS INT)

            END AS delay_recovery_minutes,


            CASE

                WHEN arrival_eligible_flag = 1
                 AND dep_delay >= 15

                THEN CASE

                    WHEN arr_del15 = 0
                    THEN 1 ELSE 0

                END

                ELSE CAST(NULL AS INT)

            END AS recovered_to_on_time_flag,


            CASE

                WHEN arrival_eligible_flag = 1

                THEN GREATEST(arr_delay, 0)

                ELSE CAST(NULL AS INT)

            END AS positive_arrival_delay_minutes


        FROM flight_categories

    """)

    return spark.table("flights_analytical")
